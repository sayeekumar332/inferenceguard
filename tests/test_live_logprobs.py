"""Live sampled-token log-probability collection and comparison."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from experiments.cache_control import run_experiment as experiment
from inferenceguard import cli
from inferenceguard.http_client import HttpInferenceClient, InferenceResponseError


@pytest.fixture
def server():
    state = {"logprobs": [-0.2, -0.3], "tokens": [1, 2], "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state["requests"].append(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            )
            choice = {
                "index": 0,
                "text": "ok",
                "finish_reason": "stop",
                "token_ids": state["tokens"],
                "logprobs": {"token_logprobs": state["logprobs"]},
            }
            payload = json.dumps({"choices": [choice]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{http.server_port}/v1/completions", state
    http.shutdown()
    http.server_close()
    thread.join(timeout=2)


def test_http_logprobs_are_requested_and_aligned(server):
    url, state = server
    client = HttpInferenceClient(url, include_token_ids=True, include_logprobs=True)
    response = client.generate("m", "prompt")
    assert response.logprobs == (-0.2, -0.3)
    assert state["requests"][0]["logprobs"] == 1
    assert state["requests"][0]["return_token_ids"] is True


@pytest.mark.parametrize(
    "values", [[-0.2], [-0.2, None], [-0.2, True], [-0.2, float("nan")], "bad"]
)
def test_invalid_logprobs_rejected(server, values):
    url, state = server
    state["logprobs"] = values
    client = HttpInferenceClient(url, include_token_ids=True, include_logprobs=True)
    with pytest.raises(InferenceResponseError):
        client.generate("m", "prompt")


def test_missing_logprobs_are_unavailable(server):
    url, state = server
    state["logprobs"] = None
    client = HttpInferenceClient(url, include_token_ids=True, include_logprobs=True)
    assert client.generate("m", "prompt").logprobs is None


def test_collected_logprobs_find_numeric_drift(server, tmp_path):
    url, state = server
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([{"id": "one", "prompt": "hello"}]))
    base, candidate, report = [
        tmp_path / f"{name}.json" for name in ("base", "candidate", "report")
    ]

    def collect(path):
        return cli.main(
            [
                "collect",
                "--endpoint",
                url,
                "--model",
                "m",
                "--model-revision",
                "r",
                "--tokenizer",
                "t",
                "--tokenizer-revision",
                "tr",
                "--cases",
                str(cases),
                "--logprobs",
                "--output",
                str(path),
            ]
        )

    assert collect(base) == 0
    state["logprobs"] = [-0.2, -0.4]
    assert collect(candidate) == 0
    assert json.loads(base.read_text())["cases"][0]["logprobs"] == [-0.2, -0.3]
    assert (
        cli.main(
            [
                "compare",
                "--reference",
                str(base),
                "--candidate",
                str(candidate),
                "--output",
                str(report),
            ]
        )
        == 1
    )
    assert (
        "Log-probability tolerance exceeded"
        in json.loads(report.read_text())["cases"][0]["reasons"]
    )
    state["logprobs"] = None
    assert collect(tmp_path / "missing.json") == 2
    assert not (tmp_path / "missing.json").exists()


def test_controlled_experiment_reports_drift_and_missing(monkeypatch):
    calls = {}

    class Client:
        def __init__(self, url, timeout_seconds, include_token_ids, include_logprobs):
            self.url = url
            calls[url] = 0

        def generate(self, model, prompt, max_tokens):
            from inferenceguard.http_client import InferenceObservation

            calls[self.url] += 1
            prob = -0.4 if "a:8000" in self.url and calls[self.url] == 2 else -0.3
            return InferenceObservation("ok", "stop", (1, 2), (-0.2, prob))

    def metrics(base, timeout):
        url = base + "/v1/completions"
        n = calls[url]
        hits = 7 if "a:8000" in url and n >= 2 else 0
        return f"vllm:prefix_cache_queries_total {n * 8}\nvllm:prefix_cache_hits_total {hits}\n"

    monkeypatch.setattr(experiment, "HttpInferenceClient", Client)
    monkeypatch.setattr(experiment, "fetch_prefix_cache_metrics_text", metrics)
    urls = {
        name: f"http://{host}:8000/v1/completions"
        for name, host in (("disabled", "off"), ("enabled_a", "a"), ("enabled_b", "b"))
    }
    report = experiment.run_experiment(
        urls,
        model="m",
        prompt="hi",
        max_tokens=2,
        timeout=2,
        metadata={"gpu": "simulated"},
        include_logprobs=True,
        logprob_tolerance=0.001,
    )
    detail = report["comparisons"]["cold_vs_warm"]["logprobs"]
    assert report["verdict"] == "FAIL"
    assert detail["status"] == "DIFFER"
    assert detail["first_difference_index"] == 1
    assert detail["max_abs_delta"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("warm_ids", "warm_probs", "expected", "status"),
    [
        ((1, 3), (-0.2, -0.4), "FAIL", "NOT_COMPARABLE"),
        ((1, 2), None, "INCONCLUSIVE", "UNAVAILABLE"),
        ((1, 2), (-0.2, -0.3001), "PASS", "MATCH"),
    ],
)
def test_cache_probability_comparison_boundaries(
    monkeypatch, warm_ids, warm_probs, expected, status
):
    from inferenceguard.http_client import InferenceObservation

    calls = {}

    class Client:
        def __init__(self, url, timeout_seconds, include_token_ids, include_logprobs):
            self.url = url
            calls[url] = 0

        def generate(self, model, prompt, max_tokens):
            calls[self.url] += 1
            warm = "a:8000" in self.url and calls[self.url] == 2
            return InferenceObservation(
                "ok",
                "stop",
                warm_ids if warm else (1, 2),
                warm_probs if warm else (-0.2, -0.3),
            )

    def metrics(base, timeout):
        url = base + "/v1/completions"
        n = calls[url]
        hits = 7 if "a:8000" in url and n >= 2 else 0
        return f"vllm:prefix_cache_queries_total {n * 8}\nvllm:prefix_cache_hits_total {hits}\n"

    monkeypatch.setattr(experiment, "HttpInferenceClient", Client)
    monkeypatch.setattr(experiment, "fetch_prefix_cache_metrics_text", metrics)
    urls = {
        name: f"http://{host}:8000/v1/completions"
        for name, host in (("disabled", "off"), ("enabled_a", "a"), ("enabled_b", "b"))
    }
    report = experiment.run_experiment(
        urls,
        model="m",
        prompt="hi",
        max_tokens=2,
        timeout=2,
        metadata={"gpu": "simulated"},
        include_logprobs=True,
    )
    assert report["verdict"] == expected
    assert report["comparisons"]["cold_vs_warm"]["logprobs"]["status"] == status
