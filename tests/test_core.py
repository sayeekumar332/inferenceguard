import copy
import json

import pytest

from inferenceguard.cli import main, render_html
from inferenceguard.core import Policy, ValidationError, compare_runs, load_run


def sample():
    return {
        "schema_version": "1.0",
        "metadata": {
            "model_id": "fixture-model",
            "model_revision": "abc123",
            "tokenizer_id": "fixture-tokenizer",
            "tokenizer_revision": "abc123",
            "sampling": {"temperature": 0, "max_tokens": 2, "seed": 42},
        },
        "cases": [
            {
                "id": "case-1",
                "prompt_hash": "sha256:123",
                "tokens": [7, 8],
                "logprobs": [-0.1, -0.2],
            }
        ],
    }


def test_identical_pass():
    a = sample()
    assert compare_runs(a, copy.deepcopy(a), Policy())["verdict"] == "PASS"


def test_corrupted_tokens_fail():
    a, b = sample(), sample()
    b["cases"][0]["tokens"] = [7, 9]
    report = compare_runs(a, b, Policy())
    assert report["verdict"] == "FAIL"
    assert "Generated token IDs differ" in report["cases"][0]["reasons"]


def test_metadata_mismatch_incompatible():
    a, b = sample(), sample()
    b["metadata"]["model_revision"] = "different"
    assert compare_runs(a, b, Policy())["verdict"] == "INCOMPATIBLE"


def test_prompt_fingerprint_fail():
    a, b = sample(), sample()
    b["cases"][0]["prompt_hash"] = "sha256:other"
    assert compare_runs(a, b, Policy())["verdict"] == "FAIL"


def test_logprobs_tolerance():
    a, b = sample(), sample()
    b["cases"][0]["logprobs"][0] += 0.01
    assert compare_runs(a, b, Policy(logprob_abs_tolerance=0.001))["verdict"] == "FAIL"
    assert compare_runs(a, b, Policy(logprob_abs_tolerance=0.02))["verdict"] == "PASS"


def test_invalid_nonfinite_policy():
    with pytest.raises(ValidationError):
        Policy(logprob_abs_tolerance=float("nan"))


def test_duplicate_case_rejected():
    a = sample()
    a["cases"].append(copy.deepcopy(a["cases"][0]))
    with pytest.raises(ValidationError):
        compare_runs(a, sample(), Policy())


def test_different_case_sets_are_incompatible():
    a, b = sample(), sample()
    b["cases"][0]["id"] = "other"
    assert compare_runs(a, b, Policy())["verdict"] == "INCOMPATIBLE"


def test_html_escapes_case_identifiers():
    a = sample()
    a["cases"][0]["id"] = "<script>alert(1)</script>"
    report = compare_runs(a, a, Policy())
    rendered = render_html(report)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_cli_exit_codes(tmp_path):
    a = sample()
    path_a, path_b, report = (tmp_path / x for x in ("a.json", "b.json", "report.json"))
    path_a.write_text(json.dumps(a))
    path_b.write_text(json.dumps(a))
    args = [
        "compare",
        "--reference",
        str(path_a),
        "--candidate",
        str(path_b),
        "--output",
        str(report),
    ]
    assert main(args) == 0
    assert json.loads(report.read_text())["verdict"] == "PASS"
    a["cases"][0]["tokens"] = [5, 6]
    path_b.write_text(json.dumps(a))
    assert main(args) == 1
    a["metadata"]["model_id"] = "another-model"
    path_b.write_text(json.dumps(a))
    assert main(args) == 2


def test_nan_json_rejected(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"value": NaN}')
    with pytest.raises(ValidationError):
        load_run(bad)


def version_11(reason):
    run = sample()
    run["schema_version"] = "1.1"
    run["cases"][0]["finish_reason"] = reason
    return run


@pytest.mark.parametrize(
    ("reference_reason", "candidate_reason", "verdict"),
    [
        ("stop", "stop", "PASS"),
        ("stop", "length", "FAIL"),
        (None, None, "PASS"),
        (None, "stop", "FAIL"),
        ("length", "length", "PASS"),
    ],
)
def test_finish_reason_comparison(reference_reason, candidate_reason, verdict):
    report = compare_runs(version_11(reference_reason), version_11(candidate_reason), Policy())
    assert report["verdict"] == verdict
    if verdict == "FAIL":
        assert "Finish reason differs" in report["cases"][0]["reasons"]


def test_mixed_schema_versions_are_incompatible():
    assert compare_runs(sample(), version_11("stop"), Policy())["verdict"] == "INCOMPATIBLE"
    assert compare_runs(version_11("stop"), sample(), Policy())["verdict"] == "INCOMPATIBLE"


@pytest.mark.parametrize("reason", [True, 1, [], {}])
def test_invalid_finish_reason_is_rejected(reason):
    with pytest.raises(ValidationError):
        compare_runs(version_11(reason), version_11("stop"), Policy())


def test_missing_finish_reason_is_rejected():
    run = version_11("stop")
    del run["cases"][0]["finish_reason"]
    with pytest.raises(ValidationError):
        compare_runs(run, version_11("stop"), Policy())


def test_cli_finish_reason_mismatch_and_mixed_versions(tmp_path):
    reference = version_11("stop")
    candidate = version_11("length")
    a, b, report = (tmp_path / name for name in ("a.json", "b.json", "report.json"))
    a.write_text(json.dumps(reference))
    b.write_text(json.dumps(candidate))
    args = ["compare", "--reference", str(a), "--candidate", str(b), "--output", str(report)]
    assert main(args) == 1
    assert "Finish reason differs" in json.loads(report.read_text())["cases"][0]["reasons"]
    b.write_text(json.dumps(sample()))
    assert main(args) == 2
    assert json.loads(report.read_text())["verdict"] == "INCOMPATIBLE"
