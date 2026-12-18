"""Live collection and offline comparison integration tests."""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from inferenceguard import cli
from inferenceguard.core import load_run


def test_collect_http_and_compare(tmp_path):
    requests = []
    token_ids = [[1, 2], [1, 2], [1, 3], None]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            choice = {"index": 0, "text": "same", "finish_reason": "stop"}
            ids = token_ids[len(requests) - 1]
            if ids is not None:
                choice["token_ids"] = ids
            response = json.dumps({"choices": [choice]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([{"id": "one", "prompt": "Hello"}]))
    baseline, matching, changed, missing = [
        tmp_path / f"{name}.json" for name in ("base", "match", "changed", "missing")
    ]

    def collect(output):
        return cli.main(
            [
                "collect",
                "--endpoint",
                f"http://127.0.0.1:{server.server_port}/v1/completions",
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
                "--output",
                str(output),
            ]
        )

    try:
        assert collect(baseline) == 0
        assert collect(matching) == 0
        assert collect(changed) == 0
        assert collect(missing) == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert not missing.exists()
    run = load_run(baseline)
    assert run["cases"][0]["prompt_hash"] == "sha256:" + hashlib.sha256(b"Hello").hexdigest()
    assert run["cases"][0]["tokens"] == [1, 2]
    assert run["schema_version"] == "1.1"
    assert run["cases"][0]["finish_reason"] == "stop"
    assert "Hello" not in baseline.read_text()
    assert all(req["return_token_ids"] is True and req["temperature"] == 0 for req in requests)

    report = tmp_path / "report.json"

    def compare(candidate):
        return cli.main(
            [
                "compare",
                "--reference",
                str(baseline),
                "--candidate",
                str(candidate),
                "--output",
                str(report),
            ]
        )

    assert compare(matching) == 0
    assert compare(changed) == 1
    candidate = load_run(matching)
    candidate["metadata"]["model_revision"] = "other"
    matching.write_text(json.dumps(candidate))
    assert compare(matching) == 2
    assert json.loads(report.read_text())["verdict"] == "INCOMPATIBLE"


@pytest.mark.parametrize(
    "cases",
    [
        [],
        [{"id": "a", "prompt": "x"}, {"id": "a", "prompt": "y"}],
        [{"id": "a", "prompt": 2}],
        [{"id": "a", "prompt": "x", "extra": 1}],
    ],
)
def test_bad_cases_fail_before_network(tmp_path, cases):
    source = tmp_path / "cases.json"
    source.write_text(json.dumps(cases))
    output = tmp_path / "run.json"
    assert (
        cli.main(
            [
                "collect",
                "--endpoint",
                "http://127.0.0.1:1/v1/completions",
                "--model",
                "m",
                "--model-revision",
                "r",
                "--tokenizer",
                "t",
                "--tokenizer-revision",
                "tr",
                "--cases",
                str(source),
                "--output",
                str(output),
            ]
        )
        == 2
    )
    assert not output.exists()
