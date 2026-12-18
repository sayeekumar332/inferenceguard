"""Controlled cache experiment evidence tests."""

import json

import pytest

from experiments.cache_control import run_experiment as experiment
from inferenceguard.http_client import InferenceObservation, InferenceTransportError

ENDPOINTS = {
    "disabled": "http://off:8000/v1/completions",
    "enabled_a": "http://a:8000/v1/completions",
    "enabled_b": "http://b:8000/v1/completions",
}


def simulate(
    monkeypatch, *, warm_hits=7, warm_tokens=(1, 2), missing_tokens=False, missing_metrics=False
):
    counts = {"http://off:8000": 0, "http://a:8000": 0, "http://b:8000": 0}

    class Client:
        def __init__(self, endpoint, timeout_seconds, include_token_ids):
            self.base = experiment.origin(endpoint)

        def generate(self, model, prompt, max_tokens):
            counts[self.base] += 1
            if missing_tokens and self.base == "http://b:8000":
                return InferenceObservation("x", "stop")
            tokens = (
                warm_tokens if self.base == "http://a:8000" and counts[self.base] == 2 else (1, 2)
            )
            return InferenceObservation("x", "stop", tokens)

    def metrics(base, timeout):
        if missing_metrics and base == "http://a:8000":
            raise RuntimeError("unavailable")
        n = counts[base]
        hits = warm_hits if base == "http://a:8000" and n >= 2 else 0
        return f"vllm:prefix_cache_queries_total {n * 8}\nvllm:prefix_cache_hits_total {hits}\n"

    monkeypatch.setattr(experiment, "HttpInferenceClient", Client)
    monkeypatch.setattr(experiment, "fetch_prefix_cache_metrics_text", metrics)


def run():
    return experiment.run_experiment(
        ENDPOINTS, model="m", prompt="hello", max_tokens=8, timeout=2, metadata={"gpu": "simulated"}
    )


def test_verified_cache_controls_pass_and_retain_raw_snapshots(monkeypatch):
    simulate(monkeypatch)
    report = run()
    assert report["verdict"] == "PASS"
    assert [entry["label"] for entry in report["observations"]] == [
        "disabled",
        "cold_a",
        "cold_b",
        "warm_a",
    ]
    assert report["observations"][3]["cache_delta"]["hits"] == 7
    assert "vllm:prefix_cache_hits_total 7" in report["observations"][3]["metrics_after"]
    assert report["comparisons"]["cold_vs_warm"]["tokens"] == "MATCH"


def test_warm_token_regression_is_detected(monkeypatch):
    simulate(monkeypatch, warm_tokens=(1, 3))
    report = run()
    assert report["verdict"] == "FAIL"
    assert report["comparisons"]["cold_vs_warm"]["tokens"] == "DIFFER"


@pytest.mark.parametrize(
    "settings",
    [
        {"warm_hits": 0},
        {"missing_metrics": True},
        {"missing_tokens": True},
    ],
)
def test_unverified_evidence_is_inconclusive(monkeypatch, settings):
    simulate(monkeypatch, **settings)
    report = run()
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["inconclusive_reasons"]


def test_rejects_shared_origins(monkeypatch):
    simulate(monkeypatch)
    with pytest.raises(ValueError, match="distinct"):
        experiment.run_experiment(
            dict.fromkeys(ENDPOINTS, ENDPOINTS["disabled"]),
            model="m",
            prompt="x",
            max_tokens=8,
            timeout=2,
            metadata={},
        )


def test_cli_writes_evidence(monkeypatch, tmp_path):
    simulate(monkeypatch)
    prompt, metadata, output = (
        tmp_path / name for name in ("prompt.txt", "env.json", "result.json")
    )
    prompt.write_text("hello")
    metadata.write_text(json.dumps({"gpu": "simulated"}))
    assert (
        experiment.main(
            [
                "--disabled",
                ENDPOINTS["disabled"],
                "--enabled-a",
                ENDPOINTS["enabled_a"],
                "--enabled-b",
                ENDPOINTS["enabled_b"],
                "--model",
                "m",
                "--prompt-file",
                str(prompt),
                "--metadata",
                str(metadata),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert json.loads(output.read_text())["verdict"] == "PASS"


def test_failed_inference_is_inconclusive(monkeypatch):
    simulate(monkeypatch)

    class Failure:
        def __init__(self, *args, **kwargs):
            pass

        def generate(self, *args, **kwargs):
            raise InferenceTransportError("failed")

    monkeypatch.setattr(experiment, "HttpInferenceClient", Failure)
    assert run()["verdict"] == "INCONCLUSIVE"


def test_real_http_cache_control(tmp_path):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    servers = []
    threads = []

    def start_server(cache_enabled):
        state = {"queries": 0, "hits": 0, "requests": 0}

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = (
                    f"vllm:prefix_cache_queries_total {state['queries']}\n"
                    f"vllm:prefix_cache_hits_total {state['hits']}\n"
                ).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert request["return_token_ids"] is True
                state["queries"] += 8
                if cache_enabled and state["requests"]:
                    state["hits"] += 7
                state["requests"] += 1
                body = json.dumps(
                    {
                        "choices": [
                            {"index": 0, "text": "x", "finish_reason": "stop", "token_ids": [1, 2]}
                        ]
                    }
                ).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        servers.append(server)
        threads.append(thread)
        thread.start()
        return f"http://127.0.0.1:{server.server_port}/v1/completions"

    try:
        endpoints = {
            "disabled": start_server(False),
            "enabled_a": start_server(True),
            "enabled_b": start_server(True),
        }
        report = experiment.run_experiment(
            endpoints,
            model="m",
            prompt="hello",
            max_tokens=8,
            timeout=2,
            metadata={"gpu": "simulated"},
        )
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join(timeout=2)
    assert report["verdict"] == "PASS"
    assert report["observations"][3]["cache_delta"]["hits"] == 7


def test_hits_on_disabled_server_invalidate_setup(monkeypatch):
    simulate(monkeypatch)
    read = experiment.fetch_prefix_cache_metrics_text

    def metrics(base, timeout):
        text = read(base, timeout)
        if base == "http://off:8000" and "queries_total 8" in text:
            return text.replace("hits_total 0", "hits_total 1")
        return text

    monkeypatch.setattr(experiment, "fetch_prefix_cache_metrics_text", metrics)
    report = run()
    assert report["verdict"] == "INCONCLUSIVE"
    assert any("disabled" in reason for reason in report["inconclusive_reasons"])
