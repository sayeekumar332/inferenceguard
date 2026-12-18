"""Collect offline-comparable evidence from a completion endpoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from inferenceguard.core import ValidationError, validate_run
from inferenceguard.http_client import InferenceResponseError, InferenceTransportError
from inferenceguard.repeatability import CompletionClient

MAX_INPUT_BYTES = 8 * 1024 * 1024


def load_cases(path: Path) -> list[dict[str, str]]:
    """Load a bounded JSON array of unique IDs and exact prompt strings."""
    with path.open("rb") as stream:
        raw = stream.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValidationError("Cases file exceeds 8 MiB")
    try:
        cases = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValidationError("Cases file must contain valid UTF-8 JSON") from exc
    if not isinstance(cases, list) or not 1 <= len(cases) <= 10000:
        raise ValidationError("Cases must be an array containing 1..10000 items")
    ids: set[str] = set()
    for item in cases:
        if not isinstance(item, dict) or set(item) != {"id", "prompt"}:
            raise ValidationError("Each case must contain exactly id and prompt")
        if not isinstance(item["id"], str) or not item["id"].strip():
            raise ValidationError("Case ID must be a nonempty string")
        if item["id"] in ids:
            raise ValidationError("Case IDs must be unique")
        if not isinstance(item["prompt"], str):
            raise ValidationError("Case prompt must be a string")
        ids.add(item["id"])
    return cases


def collect_run(
    client: CompletionClient,
    cases: list[dict[str, str]],
    *,
    model: str,
    model_revision: str,
    tokenizer: str,
    tokenizer_revision: str,
    max_tokens: int,
    require_logprobs: bool = False,
) -> dict[str, Any]:
    """Collect genuine generated IDs; never return incomplete evidence."""
    metadata = {
        "model_id": model,
        "model_revision": model_revision,
        "tokenizer_id": tokenizer,
        "tokenizer_revision": tokenizer_revision,
        "sampling": {"temperature": 0, "max_tokens": max_tokens},
    }
    # Validate metadata and bounds before making any network requests.
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or not 1 <= max_tokens <= 8192
    ):
        raise ValidationError("max_tokens must be between 1 and 8192")
    placeholder = {
        "schema_version": "1.1",
        "metadata": metadata,
        "cases": [
            {
                "id": case["id"],
                "prompt_hash": "pending",
                "tokens": [],
                "logprobs": None,
                "finish_reason": None,
            }
            for case in cases
        ],
    }
    validate_run(placeholder)
    results = []
    for case in cases:
        try:
            observation = client.generate(model=model, prompt=case["prompt"], max_tokens=max_tokens)
        except (InferenceTransportError, InferenceResponseError) as exc:
            raise ValidationError(
                f"Inference failed for case {case['id']!r}: {type(exc).__name__}"
            ) from exc
        if observation.token_ids is None:
            raise ValidationError(f"Token IDs unavailable for case {case['id']!r}")
        if require_logprobs and observation.logprobs is None:
            raise ValidationError(f"Log probabilities unavailable for case {case['id']!r}")
        digest = hashlib.sha256(case["prompt"].encode("utf-8")).hexdigest()
        results.append(
            {
                "id": case["id"],
                "prompt_hash": "sha256:" + digest,
                "tokens": list(observation.token_ids),
                "logprobs": list(observation.logprobs)
                if observation.logprobs is not None
                else None,
                "finish_reason": observation.finish_reason,
            }
        )
    run = {"schema_version": "1.1", "metadata": metadata, "cases": results}
    validate_run(run)
    if len(json.dumps(run, ensure_ascii=False).encode("utf-8")) > MAX_INPUT_BYTES:
        raise ValidationError("Collected run exceeds the 8 MiB comparison input limit")
    return run
