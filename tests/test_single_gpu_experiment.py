"""Single-GPU control sequence and managed server tests."""

import pytest

from experiments.cache_control import run_experiment as control
from experiments.colab_t4_control import run_experiment as sequential
from inferenceguard.http_client import InferenceObservation


def test_sequential_controls_keep_warm_request_on_cold_server(monkeypatch):
    state = {"active": None, "requests": 0, "transitions": []}

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def generate(self, model, prompt, max_tokens):
            state["requests"] += 1
            return InferenceObservation("x", "stop", (1, 2), (-0.2, -0.3))

    def before(label):
        state["transitions"].append(label)
        if label != "warm_a":
            state["active"] = label
            state["requests"] = 0
        else:
            assert state["active"] == "cold_a"
            assert state["requests"] == 1

    def metrics(base, timeout):
        n = state["requests"]
        hits = 7 if state["active"] == "cold_a" and n == 2 else 0
        return f"vllm:prefix_cache_queries_total {n * 8}\nvllm:prefix_cache_hits_total {hits}\n"

    monkeypatch.setattr(control, "HttpInferenceClient", Client)
    monkeypatch.setattr(control, "fetch_prefix_cache_metrics_text", metrics)
    report = control.run_experiment(
        dict.fromkeys(("disabled", "enabled_a", "enabled_b"), sequential.ENDPOINT),
        model="m",
        prompt="x",
        max_tokens=2,
        timeout=2,
        metadata={},
        include_logprobs=True,
        _before_request=before,
    )
    assert state["transitions"] == ["disabled", "cold_a", "warm_a", "cold_b"]
    assert report["verdict"] == "PASS"
    assert report["comparisons"]["cold_vs_warm"]["logprobs"]["status"] == "MATCH"


def test_same_server_origin_rejected_without_lifecycle_hook():
    with pytest.raises(ValueError, match="distinct"):
        control.run_experiment(
            dict.fromkeys(("disabled", "enabled_a", "enabled_b"), sequential.ENDPOINT),
            model="m",
            prompt="x",
            max_tokens=2,
            timeout=2,
            metadata={},
        )


def test_warm_request_rejects_missing_server(tmp_path):
    manager = sequential.Servers(tmp_path)
    with pytest.raises(RuntimeError, match="exited"):
        manager.before("warm_a")


def test_port_rebind_after_tcp_connection():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        listener.listen()
        with socket.create_connection(("127.0.0.1", port)) as client:
            conn, _ = listener.accept()
            with conn:
                conn.shutdown(socket.SHUT_WR)
                client.recv(1)
    sequential.wait_for_port(port, timeout=0)


def test_active_listener_is_not_reused():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        with pytest.raises(RuntimeError, match="still in use"):
            sequential.wait_for_port(listener.getsockname()[1], timeout=0)
