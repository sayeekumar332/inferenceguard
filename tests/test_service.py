import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from inferenceguard.service import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def run():
    return json.loads((Path(__file__).parents[1] / "examples/reference.json").read_text())


def test_evaluation_and_health(client, run):
    assert client.get("/health").json() == {"status": "ok"}
    response = client.post("/evaluate", json={"reference": run, "candidate": run})
    assert response.status_code == 200
    assert response.json()["verdict"] == "PASS"


def test_invalid_run_is_rejected(client, run):
    response = client.post("/evaluate", json={"reference": {}, "candidate": run})
    assert response.status_code == 422


def test_failure_and_incompatible_verdicts(client, run):
    candidate = copy.deepcopy(run)
    candidate["cases"][0]["tokens"][0] += 1
    assert (
        client.post("/evaluate", json={"reference": run, "candidate": candidate}).json()["verdict"]
        == "FAIL"
    )
    candidate["metadata"]["model_id"] = "another-model"
    assert (
        client.post("/evaluate", json={"reference": run, "candidate": candidate}).json()["verdict"]
        == "INCOMPATIBLE"
    )


def test_policy_validation(client, run):
    response = client.post(
        "/evaluate",
        json={"reference": run, "candidate": run, "policy": {"logprob_abs_tolerance": -1}},
    )
    assert response.status_code == 422


def test_finish_reason_and_version_contract(client, run):
    reference = copy.deepcopy(run)
    reference["schema_version"] = "1.1"
    reference["cases"][0]["finish_reason"] = "stop"
    candidate = copy.deepcopy(reference)
    candidate["cases"][0]["finish_reason"] = "length"
    response = client.post("/evaluate", json={"reference": reference, "candidate": candidate})
    assert response.status_code == 200
    assert response.json()["verdict"] == "FAIL"
    assert "Finish reason differs" in response.json()["cases"][0]["reasons"]
    response = client.post("/evaluate", json={"reference": run, "candidate": candidate})
    assert response.json()["verdict"] == "INCOMPATIBLE"
    del candidate["cases"][0]["finish_reason"]
    assert (
        client.post("/evaluate", json={"reference": reference, "candidate": candidate}).status_code
        == 422
    )
