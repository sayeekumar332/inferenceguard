"""Compare disabled, independently cold, and warm prefix-cache observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

from inferenceguard.http_client import (
    HttpInferenceClient,
    InferenceResponseError,
    InferenceTransportError,
)
from inferenceguard.prefix_cache_metrics import (
    calculate_cache_delta,
    fetch_prefix_cache_metrics_text,
    parse_prefix_cache_metrics,
)


def origin(endpoint: str) -> str:
    parsed = urlsplit(endpoint)
    return f"{parsed.scheme}://{parsed.netloc}"


def run_experiment(
    endpoints,
    *,
    model,
    prompt,
    max_tokens,
    timeout,
    metadata,
    include_logprobs=False,
    logprob_tolerance=1e-3,
    _before_request=None,
):
    """Collect observations. Cache state and isolation are operator assertions."""
    if (
        not isinstance(logprob_tolerance, (int, float))
        or isinstance(logprob_tolerance, bool)
        or not math.isfinite(logprob_tolerance)
        or logprob_tolerance < 0
    ):
        raise ValueError("logprob_tolerance must be finite and nonnegative")
    options = {"include_logprobs": True} if include_logprobs else {}
    clients = {
        name: HttpInferenceClient(url, timeout_seconds=timeout, include_token_ids=True, **options)
        for name, url in endpoints.items()
    }
    if _before_request is None and len({origin(url) for url in endpoints.values()}) != 3:
        raise ValueError("Use three distinct server origins for the three controls")
    observations = []
    sequence = (
        (
            ("disabled", "disabled"),
            ("cold_a", "enabled_a"),
            ("warm_a", "enabled_a"),
            ("cold_b", "enabled_b"),
        )
        if _before_request is not None
        else (
            ("disabled", "disabled"),
            ("cold_a", "enabled_a"),
            ("cold_b", "enabled_b"),
            ("warm_a", "enabled_a"),
        )
    )
    for label, server in sequence:
        if _before_request is not None:
            _before_request(label)
        entry = {
            "label": label,
            "server": server,
            "observation": None,
            "metrics_before": None,
            "metrics_after": None,
            "cache_delta": None,
            "errors": [],
        }
        base = origin(endpoints[server])
        try:
            entry["metrics_before"] = fetch_prefix_cache_metrics_text(base, timeout=min(timeout, 5))
        except (RuntimeError, ValueError, OSError) as exc:
            entry["errors"].append(f"metrics before: {type(exc).__name__}")
        try:
            entry["observation"] = asdict(
                clients[server].generate(model=model, prompt=prompt, max_tokens=max_tokens)
            )
            if not include_logprobs:
                entry["observation"].pop("logprobs", None)
        except (InferenceTransportError, InferenceResponseError) as exc:
            entry["errors"].append(f"inference: {type(exc).__name__}")
        try:
            entry["metrics_after"] = fetch_prefix_cache_metrics_text(base, timeout=min(timeout, 5))
        except (RuntimeError, ValueError, OSError) as exc:
            entry["errors"].append(f"metrics after: {type(exc).__name__}")
        if entry["metrics_before"] is not None and entry["metrics_after"] is not None:
            try:
                before = parse_prefix_cache_metrics(entry["metrics_before"])
                after = parse_prefix_cache_metrics(entry["metrics_after"])
                entry["cache_delta"] = calculate_cache_delta(before, after)
            except ValueError as exc:
                entry["errors"].append(f"invalid metrics: {exc}")
        observations.append(entry)

    by_label = {entry["label"]: entry for entry in observations}
    comparisons = {}
    for label, left, right in (
        ("disabled_vs_cold", "disabled", "cold_a"),
        ("cold_vs_cold", "cold_a", "cold_b"),
        ("cold_vs_warm", "cold_a", "warm_a"),
    ):
        a, b = by_label[left]["observation"], by_label[right]["observation"]
        if a is None or b is None:
            comparisons[label] = {"tokens": "UNAVAILABLE", "finish_reason": "UNAVAILABLE"}
        else:
            tokens = (
                "UNAVAILABLE"
                if a["token_ids"] is None or b["token_ids"] is None
                else ("MATCH" if a["token_ids"] == b["token_ids"] else "DIFFER")
            )
            comparisons[label] = {
                "tokens": tokens,
                "finish_reason": "MATCH" if a["finish_reason"] == b["finish_reason"] else "DIFFER",
            }
        if include_logprobs:
            detail = {
                "status": "UNAVAILABLE",
                "first_difference_index": None,
                "max_abs_delta": None,
            }
            if (
                a is not None
                and b is not None
                and a["logprobs"] is not None
                and b["logprobs"] is not None
            ):
                if a["token_ids"] != b["token_ids"]:
                    detail["status"] = "NOT_COMPARABLE"
                else:
                    diffs = [abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"], strict=True)]
                    detail["max_abs_delta"] = max(diffs, default=0.0)
                    detail["first_difference_index"] = next(
                        (i for i, delta in enumerate(diffs) if delta > logprob_tolerance), None
                    )
                    detail["status"] = (
                        "DIFFER" if detail["first_difference_index"] is not None else "MATCH"
                    )
            comparisons[label]["logprobs"] = detail
    conditions = []
    disabled_delta = by_label["disabled"]["cache_delta"]
    if disabled_delta is not None and disabled_delta["hits"] > 0:
        conditions.append("disabled: measured cache hits contradict the declared configuration")
    for label in ("cold_a", "cold_b"):
        delta = by_label[label]["cache_delta"]
        if delta is None or delta["queries"] <= 0 or delta["hits"] != 0:
            conditions.append(f"{label}: expected positive queries and zero measured hits")
    warm_delta = by_label["warm_a"]["cache_delta"]
    if warm_delta is None or warm_delta["hits"] <= 0:
        conditions.append("warm_a: positive measured cache hits required")
    if any(
        entry["observation"] is None or entry["observation"]["token_ids"] is None
        for entry in observations
    ):
        conditions.append("One or more token observations are unavailable")
    if include_logprobs and any(
        entry["observation"] is None or entry["observation"]["logprobs"] is None
        for entry in observations
    ):
        conditions.append("One or more log-probability observations are unavailable")
    # Disabled metrics are not required; the disabled setting is operator-attested.
    if conditions:
        verdict = "INCONCLUSIVE"
    elif any(
        values["tokens"] == "DIFFER"
        or values["finish_reason"] == "DIFFER"
        or (include_logprobs and values["logprobs"]["status"] == "DIFFER")
        for values in comparisons.values()
    ):
        verdict = "FAIL"
    else:
        verdict = "PASS"
    return {
        "schema_version": "1.0",
        "verdict": verdict,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "request": {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "logprobs_requested": include_logprobs,
            "logprob_tolerance": logprob_tolerance if include_logprobs else None,
        },
        "endpoints": endpoints,
        "environment": metadata,
        "observations": observations,
        "comparisons": comparisons,
        "inconclusive_reasons": conditions,
        "limitations": [
            "Cache-disabled configuration, fresh servers, identical configurations, "
            "and workload isolation are operator assertions.",
            "Metrics may be server-wide and cannot prove per-request attribution "
            "on a shared server.",
            (
                "Sampled-token log probabilities do not establish equality of full logits "
                "or semantic correctness."
                if include_logprobs
                else "Log probabilities are not collected; token matches do not establish "
                "numerical identity."
            ),
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("disabled", "enabled-a", "enabled-b"):
        parser.add_argument("--" + flag, required=True, help="Server /v1/completions URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-file", required=True, type=Path)
    parser.add_argument(
        "--metadata",
        required=True,
        type=Path,
        help="JSON object recording pinned versions, hardware and server settings",
    )
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument(
        "--logprobs", action="store_true", help="Require sampled-token log probabilities"
    )
    parser.add_argument("--logprob-tolerance", type=float, default=1e-3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if not 1 <= args.max_tokens <= 8192:
            raise ValueError("max-tokens must be between 1 and 8192")
        if (
            args.prompt_file.stat().st_size > 1024 * 1024
            or args.metadata.stat().st_size > 1024 * 1024
        ):
            raise ValueError("Input file exceeds 1 MiB")
        prompt = args.prompt_file.read_text(encoding="utf-8")
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or not metadata:
            raise ValueError("metadata must be a nonempty JSON object")
        report = run_experiment(
            {"disabled": args.disabled, "enabled_a": args.enabled_a, "enabled_b": args.enabled_b},
            model=args.model,
            prompt=prompt,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            metadata=metadata,
            include_logprobs=args.logprobs,
            logprob_tolerance=args.logprob_tolerance,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError) as exc:
        print(f"Experiment error: {exc}", file=sys.stderr)
        return 2
    print(f"{report['verdict']}: report={args.output}")
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[report["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
