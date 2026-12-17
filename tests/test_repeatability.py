"""Tests for repeated inference response comparison."""

import pytest

from inferenceguard.http_client import (
    InferenceObservation,
    InferenceResponseError,
    InferenceTransportError,
)
from inferenceguard.repeatability import run_repeatability


class FakeClient:
    """Controlled mock client that returns a sequence of observations."""

    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def generate(self, model, prompt, max_tokens=32):
        self.requests.append((model, prompt, max_tokens))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, InferenceObservation):
            return response
        return InferenceObservation(text=response, finish_reason="stop")


def test_identical_responses_pass():
    client = FakeClient(["A", "A", "A"])
    result = run_repeatability(client, model="test", prompt="hello")

    assert result.verdict == "PASS"
    assert result.completed == 3
    assert result.mismatch_indices == ()
    assert len(client.requests) == 3
    assert len(set(client.requests)) == 1


def test_first_request_differs():
    client = FakeClient(["A", "B", "B"])
    result = run_repeatability(client, model="test", prompt="hello")

    assert result.verdict == "FAIL"
    assert result.mismatch_indices == (1, 2)


def test_last_request_differs():
    client = FakeClient(["A", "A", "B"])
    result = run_repeatability(client, model="test", prompt="hello")

    assert result.verdict == "FAIL"
    assert result.mismatch_indices == (2,)


def test_transport_failure_is_inconclusive():
    client = FakeClient(["A", InferenceTransportError("server unavailable"), "A"])
    result = run_repeatability(client, model="test", prompt="hello")

    assert result.verdict == "INCONCLUSIVE"
    assert result.completed == 1
    assert result.error == "Request 2: InferenceTransportError"
    assert len(client.requests) == 2


def test_detected_regression_survives_transport_failure():
    client = FakeClient(["A", "B", InferenceTransportError("connection lost")])
    result = run_repeatability(client, model="test", prompt="hello")

    assert result.verdict == "FAIL"
    assert result.error == "Request 3: InferenceTransportError"
    assert result.mismatch_indices == (1,)
    assert result.completed == 2


@pytest.mark.parametrize("count", [0, 1, -1, 1001, True, 2.5])
def test_invalid_repeat_count_rejected(count):
    client = FakeClient(["A", "A"])

    with pytest.raises(ValueError):
        run_repeatability(client, model="test", prompt="hello", repeats=count)


@pytest.mark.parametrize("mode", ["text", "tokens"])
@pytest.mark.parametrize("error_type", [InferenceTransportError, InferenceResponseError])
@pytest.mark.parametrize("diverged", [False, True])
def test_collection_failure_preserves_observed_verdict(mode, error_type, diverged):
    observations = [
        InferenceObservation("A", "stop", (10,)),
        InferenceObservation("B" if diverged else "A", "stop", (20,) if diverged else (10,)),
    ]
    client = FakeClient([*observations, error_type("unavailable")])
    result = run_repeatability(client, model="test", prompt="hello", comparison_mode=mode)

    assert result.verdict == ("FAIL" if diverged else "INCONCLUSIVE")
    assert result.mismatch_indices == ((1,) if diverged else ())
    assert result.observations == tuple(observations)
    assert (result.completed, result.requested) == (2, 3)
    assert result.error == f"Request 3: {error_type.__name__}"


@pytest.mark.parametrize("mode", ["text", "tokens"])
@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("stop", "length", "FAIL"),
        ("stop", None, "FAIL"),
        (None, "stop", "FAIL"),
        (None, None, "PASS"),
        ("length", "length", "PASS"),
    ],
)
def test_finish_reason_equality_is_required(mode, first, second, expected):
    client = FakeClient(
        [
            InferenceObservation("A", first, (10,)),
            InferenceObservation("A", second, (10,)),
        ]
    )
    result = run_repeatability(
        client, model="test", prompt="hello", repeats=2, comparison_mode=mode
    )
    assert result.verdict == expected
    assert result.mismatch_indices == ((1,) if expected == "FAIL" else ())


@pytest.mark.parametrize("mode", ["text", "tokens"])
def test_finish_and_output_mismatch_is_counted_once(mode):
    client = FakeClient(
        [
            InferenceObservation("A", "stop", (10,)),
            InferenceObservation("B", "length", (20,)),
            InferenceResponseError("invalid response"),
        ]
    )
    result = run_repeatability(client, model="test", prompt="hello", comparison_mode=mode)
    assert result.verdict == "FAIL"
    assert result.mismatch_indices == (1,)
    assert result.completed == 2
    assert result.error == "Request 3: InferenceResponseError"
