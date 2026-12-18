"""Verify archived T4 counter and comparison evidence is internally consistent."""

import json
from pathlib import Path

import pytest

from inferenceguard.prefix_cache_metrics import calculate_cache_delta, parse_prefix_cache_metrics

EVIDENCE = Path(__file__).parents[1] / "experiments/colab_t4_control/evidence"


@pytest.mark.parametrize("filename", ["run_1.json", "run_2.json"])
def test_t4_evidence_matches_raw_counters_and_observations(filename):
    report = json.loads((EVIDENCE / filename).read_text(encoding="utf-8"))
    observations = {item["label"]: item for item in report["observations"]}
    assert report["verdict"] == "FAIL"
    assert not report["inconclusive_reasons"]
    for entry in observations.values():
        before = parse_prefix_cache_metrics(entry["metrics_before"])
        after = parse_prefix_cache_metrics(entry["metrics_after"])
        assert calculate_cache_delta(before, after) == entry["cache_delta"]
        assert not entry["errors"]
    assert observations["cold_a"]["cache_delta"]["hits"] == 0
    assert observations["cold_b"]["cache_delta"]["hits"] == 0
    assert observations["warm_a"]["cache_delta"]["hits"] == 368
    outputs = [item["observation"] for item in observations.values()]
    assert len({tuple(item["token_ids"]) for item in outputs}) == 1
    assert all(item["finish_reason"] == "length" for item in outputs)
    cold = observations["cold_a"]["observation"]["logprobs"]
    warm = observations["warm_a"]["observation"]["logprobs"]
    delta = max(abs(a - b) for a, b in zip(cold, warm, strict=True))
    assert delta == pytest.approx(0.008487701416015625)
    assert delta == report["comparisons"]["cold_vs_warm"]["logprobs"]["max_abs_delta"]


def test_repeated_t4_observations_match_across_runs():
    a, b = (json.loads((EVIDENCE / f"run_{i}.json").read_text()) for i in (1, 2))
    for x, y in zip(a["observations"], b["observations"], strict=True):
        assert x["label"] == y["label"]
        assert x["observation"] == y["observation"]
        assert x["cache_delta"] == y["cache_delta"]
