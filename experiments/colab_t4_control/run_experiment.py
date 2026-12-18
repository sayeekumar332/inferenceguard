"""Run controlled cache comparisons on one GPU using fresh sequential servers."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from experiments.cache_control.run_experiment import run_experiment

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
ENDPOINT = "http://127.0.0.1:8000/v1/completions"
PROMPT = (
    "An inference regression test compares token output and log probabilities "
    "across independently cold and warmed prefix cache requests. "
    "The cache counters are collected before and after every request. "
) * 12 + "Explain the importance of observing reproducible inference behavior."


def wait_for_port(port: int = 8000, timeout: float = 30) -> None:
    """Wait for a stopped server to release its port, permitting TIME_WAIT."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", port))
            return
        except OSError as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Port {port} is still in use after shutdown") from exc
            time.sleep(0.5)


class Servers:
    """Own at most one server process group, preserving per-start logs."""

    def __init__(self, output: Path, timeout: int = 600, *, batch_invariant: bool = False):
        self.output = output
        self.timeout = timeout
        self.process = None
        self.log = None
        self.commands = []
        if not isinstance(batch_invariant, bool):
            raise ValueError("batch_invariant must be a boolean")
        self.server_environment = os.environ.copy()
        self.server_environment["VLLM_BATCH_INVARIANT"] = "1" if batch_invariant else "0"
        self.recorded_environment = {
            key: self.server_environment.get(key)
            for key in ("VLLM_BATCH_INVARIANT", "VLLM_ATTENTION_BACKEND", "CUDA_VISIBLE_DEVICES")
        }

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait()
            self.process = None
        if self.log is not None:
            self.log.close()
            self.log = None

    def before(self, label):
        if label == "warm_a":
            if self.process is None or self.process.poll() is not None:
                raise RuntimeError("Cold server exited before the warm request")
            return
        self.close()
        wait_for_port()
        cache_flag = (
            "--no-enable-prefix-caching" if label == "disabled" else "--enable-prefix-caching"
        )
        command = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            MODEL,
            "--revision",
            REVISION,
            "--tokenizer-revision",
            REVISION,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--dtype",
            "float16",
            "--max-model-len",
            "2048",
            "--gpu-memory-utilization",
            "0.75",
            cache_flag,
        ]
        self.commands.append(command)
        self.log = (self.output / f"{label}.log").open("w", encoding="utf-8")
        self.process = subprocess.Popen(  # noqa: S603
            command,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=self.server_environment,
        )
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"{label} server exited before readiness; inspect log")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as response:  # noqa: S310
                    if response.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(2)
        raise RuntimeError(f"{label} server readiness timed out; inspect log")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--logprob-tolerance", type=float, default=0.001)
    parser.add_argument(
        "--batch-invariant",
        choices=("on", "off"),
        default="off",
        help="Set VLLM_BATCH_INVARIANT explicitly for all server processes",
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    servers = Servers(args.output_dir, batch_invariant=args.batch_invariant == "on")
    metadata = {
        "model": MODEL,
        "model_revision": REVISION,
        "tokenizer_revision": REVISION,
        "batch_invariant_requested": args.batch_invariant,
        "server_environment": servers.recorded_environment,
        "generation_config": "Server/model default; inspect server logs",
        "request_parameters_not_explicitly_set": ["seed", "top_p", "top_k"],
        "controls": "sequential fresh servers on one loopback endpoint",
        "python_version": sys.version,
    }
    try:
        smi = shutil.which("nvidia-smi")
        if smi is None:
            raise RuntimeError("nvidia-smi not found; select a GPU runtime")
        metadata.update(
            {
                "vllm_version": version("vllm"),
                "torch_version": version("torch"),
                "gpu_and_driver": subprocess.run(  # noqa: S603, S607
                    [
                        smi,
                        "--query-gpu=name,uuid,driver_version,memory.total",
                        "--format=csv,noheader",
                    ],
                    check=True,
                    text=True,
                    capture_output=True,
                ).stdout.strip(),
            }
        )
        report = run_experiment(
            dict.fromkeys(("disabled", "enabled_a", "enabled_b"), ENDPOINT),
            model=MODEL,
            prompt=PROMPT,
            max_tokens=24,
            timeout=120,
            metadata=metadata,
            include_logprobs=True,
            logprob_tolerance=args.logprob_tolerance,
            _before_request=servers.before,
        )
        report["environment"]["server_commands"] = servers.commands
        report["limitations"].append(
            "Controls run sequentially across fresh processes, not concurrently. "
            "The requested batch-invariant setting is recorded but not independently verified; "
            "inspect server logs for backend support and effective configuration."
        )
        (args.output_dir / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"{report['verdict']}: report={args.output_dir / 'report.json'}")
        return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[report["verdict"]]
    except (
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
        PackageNotFoundError,
    ) as exc:
        (args.output_dir / "failure.json").write_text(
            json.dumps(
                {
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "server_commands": servers.commands,
                    "environment": metadata,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Experiment error: {exc}", file=sys.stderr)
        return 2
    finally:
        servers.close()


if __name__ == "__main__":
    raise SystemExit(main())
