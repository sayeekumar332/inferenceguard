# InferenceGuard

**AI Inference Regression Detection & Evidence-Based Verification**

**Version:** `0.1.0a0` | **Stage:** Alpha | **License:** MIT | **Python:** 3.11+

InferenceGuard is an open-source Python verification tool for detecting inference-output regressions, evaluating repeatability, and producing inspectable engineering evidence. It provides **offline reference-versus-candidate comparison**, **live HTTP completion checks**, **generated token-ID verification**, and **optional vLLM prefix-cache observability**.

It helps inference engineers compare compatible inference runs across serving configurations, pinpoint divergent requests, and retain evidence they can review or use in CI. Offline comparisons currently require matching model and tokenizer revisions. Its focus is repeatable, measurable verification of inference behavior.

## What is implemented

| Capability | Status |
|---|---|
| Offline differential verification | Reference/candidate schema and metadata validation; aligned cases; prompt fingerprints |
| Token-level comparison | Generated token-ID identity and mismatch detection |
| Log-probability comparison | Optional sampled-token log-probability collection and comparison with configurable absolute tolerance |
| Live HTTP repeatability | Sequential repeated calls to OpenAI-compatible `/v1/completions` endpoints |
| Response comparison modes | `text` or `tokens`; finish-reason equality in both modes; genuine token IDs required for token comparison |
| Regression verdict preservation | Observed mismatches remain `FAIL` if later requests fail or token evidence is missing |
| Prefix-cache observability | Optional `--observe-prefix-cache`, reading vLLM Prometheus `/metrics` counters around requests |
| Controlled cache investigation | Cache-disabled, independently cold, and warm comparisons with token IDs, sampled-token log probabilities, and raw cache-counter snapshots |
| Batch-invariant control | Sequential runner explicitly selects and records the requested vLLM batch-invariant mode; hardware and backend support must be verified |
| Evidence | Machine-readable JSON reports; optional offline HTML report |
| Customer demonstrations | Three locally reproducible scenarios using simulated HTTP completion responses |
| Hardware verification | Real NVIDIA Tesla T4 / vLLM experiments with archived evidence |
| Automated quality checks | **170 tests passed** on the completed P5.2 milestone; Ruff lint and formatting; GitHub Actions CI |

### Interpretation of outcomes

| Outcome | Exit code | Meaning |
|---|---:|---|
| `PASS` | `0` | Selected inference comparisons passed |
| `FAIL` | `1` | A selected comparison invariant was violated |
| `INCOMPATIBLE` | `2` | Offline evidence or metadata cannot be defensibly compared |
| `INCONCLUSIVE` | `2` | Repeatability evidence was incomplete or unavailable, with no observed mismatch |
| Input/execution error | `2` | Command or validation did not complete |

For live `repeat` checks, **an observed regression takes precedence over incomplete evidence**. A text/token mismatch or a finish-reason difference produces `FAIL` (exit `1`), even if a later request fails or token IDs are missing elsewhere in the run. The JSON report retains `error`, `completed`, `requested`, observations, and zero-based `mismatch_indices` so consumers can assess collection completeness separately.

Finish reasons are compared exactly against the first response in both modes. For example, `stop` versus `length`, or `null` versus `stop`, is a mismatch even when the compared outputs match. Matching `length` or `null` reasons satisfy the repeatability check; they do not establish successful completion.

| Live-run example | Verdict | Report evidence |
|---|---|---|
| Matching outputs and finish reasons across all requests | `PASS` | No mismatches |
| Request 2 differs; request 3 encounters a transport error | `FAIL` | Mismatch index `[1]`, `completed: 2`, and an error |
| Matching outputs, but request 2 changes from `stop` to `length` | `FAIL` | Mismatch index `[1]` |
| Token IDs are missing, with no observed output or finish-reason mismatch | `INCONCLUSIVE` | Missing-token error |

**Important:** When cache observability is requested, it is a *separate result* within the JSON report. The `cache_observability.status` value can be `AVAILABLE`, `PARTIAL`, or `UNAVAILABLE`. An inference `PASS` can coexist with `UNAVAILABLE` cache metrics; automation that requires metrics must check this status independently.

## Quick start

Requires Python 3.11 or later. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
```

### 1. Offline reference/candidate comparison

```bash
inferenceguard compare \
  --reference examples/reference.json \
  --candidate examples/candidate_fault.json \
  --output reports/result.json \
  --html reports/result.html
```

The deliberately faulty candidate should produce `FAIL` (exit code `1`). Comparing the reference file against itself should produce `PASS`. The checker validates compatible model/tokenizer and sampling metadata, case alignment, prompt fingerprints, generated token IDs, and optional log-probability observations.

### 2. Live completion repeatability: text

Requires an accessible OpenAI-compatible completion endpoint:

```bash
inferenceguard repeat \
  --endpoint http://127.0.0.1:8000/v1/completions \
  --model example-model \
  --prompt "Hello" \
  --repeats 3 \
  --comparison-mode text \
  --output reports/repeatability.json
```

Repeated requests use temperature zero. InferenceGuard compares generated text and finish reasons against the first response and records each mismatching request index once.

### 3. Live token-ID repeatability and prefix-cache observability

For a compatible inference endpoint that provides **genuine generated token IDs**:

```bash
inferenceguard repeat \
  --endpoint http://127.0.0.1:8000/v1/completions \
  --model example-model \
  --prompt "Hello" \
  --repeats 3 \
  --comparison-mode tokens \
  --observe-prefix-cache \
  --output reports/token_cache_report.json
```

In token mode the HTTP adapter requests and parses supported token-ID responses; token IDs must actually be supplied by the server. Not every OpenAI-compatible backend supports this. Missing token observations produce `INCONCLUSIVE` when no mismatch has been observed. Any observed token-ID or finish-reason mismatch preserves `FAIL` despite missing evidence. InferenceGuard does not reconstruct missing IDs from response text.

With `--observe-prefix-cache`, InferenceGuard also attempts to obtain cache-counter deltas from the server's Prometheus `/metrics` endpoint. Failure to read the metrics is recorded explicitly and does not silently change the inference comparison verdict.

## Collect a live baseline

Create a JSON array of cases with unique `id` and `prompt` strings (see
[examples/prompts.json](examples/prompts.json)). Against a server that returns
genuine generated token IDs:

```bash
inferenceguard collect --endpoint http://127.0.0.1:8000/v1/completions \
  --model example-model --model-revision revision-1 \
  --tokenizer example-tokenizer --tokenizer-revision revision-1 \
  --cases examples/prompts.json --output reports/baseline.json
# Repeat against the candidate server, saving reports/candidate.json.
inferenceguard compare --reference reports/baseline.json \
  --candidate reports/candidate.json --output reports/comparison.json
```

Collection sends non-streaming temperature-zero requests and records exact UTF-8
prompt SHA-256 fingerprints, generated token IDs, finish reasons, and user-supplied model and
tokenizer revisions. It does not retain prompts. Add `--logprobs` to require
sampled-token log probabilities from a compatible server; missing or malformed
values cause collection to fail. Both runs must collect them for numerical
comparison. The existing `compare --logprob-tolerance` sets the absolute
tolerance for aligned token log probabilities.
Missing token IDs or failed requests cause an error with no new run written.
Revisions must identify the actual deployed artifacts; the server does not
verify these labels. Both runs need identical model, tokenizer, revision and
sampling metadata for comparison. A matching run yields PASS; differing token
IDs or finish reasons yield FAIL; incompatible metadata or case sets yield INCOMPATIBLE.
Collected runs use schema 1.1. Existing 1.0 runs remain comparable to each other,
but comparing a 1.0 run to a 1.1 run is INCOMPATIBLE because 1.0 lacks finish
reasons. In 1.1, null finish reasons match each other but differ from a string;
a matching reason does not prove successful completion.

## LangChain integration

An optional [LangChain response verification adapter](examples/langchain_demo/README.md) compares plain-text AIMessage responses and, when requested, finish reasons. It reports token-ID and log-probability checks as unavailable rather than inferring provider-specific evidence. The local demo requires no model or GPU.

## Controlled cache experiment

The [cache-control experiment guide](experiments/cache_control/README.md) describes how to compare independently cold, warm, and cache-disabled servers while retaining raw metrics and explicit evidence limitations.

## T4 cold-versus-warm numerical investigation

Two controlled runs on the same Google Colab Tesla T4 used vLLM `0.33.0`, Qwen3-0.6B, FP16, and temperature zero. Each run compared cache-disabled, independently cold, and warm requests. All four responses per run had identical 24-token sequences and matching finish reasons. Cold-versus-cold sampled-token log probabilities matched exactly; cold-versus-warm values differed by a maximum absolute **0.008487701416015625**, above the configured `0.001` tolerance. Both cold requests recorded 0 cache-hit tokens; the warm request recorded **368 hits out of 370 queried tokens**. The same observations were recorded in the second run.

The `FAIL` verdict reflects the chosen numerical comparison policy; it does not indicate a server crash. These are two trials in one Colab session on the same T4, not independent hardware validation. Sampled-token log probabilities do not cover all vocabulary logits, and the measurements do not establish root cause or reproduce the upstream H100 token-output mismatch. See the [T4 experiment report](experiments/colab_t4_control/EXPERIMENT_REPORT.md) and its filtered metric evidence.

The [single-GPU experiment guide](experiments/colab_t4_control/README.md) describes the sequential runner and `--batch-invariant on|off` control. The requested setting is recorded but must be verified in server logs; batch-invariant mode requires supported hardware and vLLM versions. No batch-invariant H100 result is claimed.

## Earlier NVIDIA Tesla T4 verification

InferenceGuard has been exercised against an actual GPU-backed vLLM server. A separate managed-server experiment used:

| Parameter | Recorded value |
|---|---|
| GPU | NVIDIA Tesla T4 |
| Inference server | vLLM `0.33.0` |
| Model | `Qwen/Qwen3-0.6B` |
| Precision | FP16 |
| Temperature | `0` |
| Request count | 3 |
| Generated tokens | 24 per request |
| Prefix caching | Enabled |

### Observed repeatability and cache reuse

| Request | Prefix-cache query tokens | Cache-hit tokens |
|---|---:|---:|
| 1 (cold) | 563 | 0 |
| 2 (warm) | 563 | 560 |
| 3 (warm) | 563 | 560 |
| **Total** | **1,689** | **1,120** |

All three calls completed and returned **identical generated token-ID sequences**: zero mismatches. The recorded aggregate prefix-cache token-hit ratio was **66.31%**. These are Prometheus counter-derived observations, **not** measurements of latency improvements or cost savings.

The experiment report describes setup, managed server lifecycle, source evidence, validation, diagnostics, and limitations. The recorded counters were independently checked for internal consistency; raw before-and-after Prometheus metric snapshots were not retained.

**Evidence for this separate run:** [vLLM 0.33.0 / Tesla T4 experiment report](experiments/vllm_cache_observability_t4/T4_EXPERIMENT_REPORT.md).

**Earlier case study:** [Tesla T4 cache-enabled and cache-disabled comparison](experiments/t4_qwen3_0_6b/README.md) documents a distinct controlled experiment, including cache-on/cache-off output comparison. Do not conflate the measurements from these separate runs.

### Engineering relevance to vLLM regression investigations

[vLLM issue #40896](https://github.com/vllm-project/vllm/issues/40896) illustrates why comparing the first response against later identical requests is valuable. InferenceGuard implements that comparison, detects token-ID differences, and records cache observations to support investigation. Our Tesla T4 experiments demonstrate these verification methods with actual inference and cache reuse under the recorded configurations. The upstream H100 issue is a motivating scenario rather than a failure we claim to have reproduced.

## Reproducible customer demonstrations (P5.2)

Three local scenarios send actual HTTP requests to a **simulated** completion server and exercise the real InferenceGuard CLI. **These scripts do not execute a language model; their token IDs are simulated.** They complement, but do not replace, the real-GPU evidence above.

| Demonstration | Expected inference verdict | Additional observation | Exit |
|---|---|---|---:|
| Healthy inference | `PASS` | Three matching simulated token-ID sequences | `0` |
| Injected token regression | `FAIL` | One changed token ID in response 2, despite unchanged text; mismatch index `[1]` | `1` |
| Unavailable cache metrics | `PASS` | Cache status `UNAVAILABLE`, explicit errors and null deltas | `0` |

Run from the repository root:

```bash
python -m demos.customer_demo.healthy_demo \
  --output /tmp/inferenceguard_healthy_demo.json

python -m demos.customer_demo.regression_demo \
  --output /tmp/inferenceguard_regression_demo.json

python -m demos.customer_demo.metrics_unavailable_demo \
  --output /tmp/inferenceguard_metrics_unavailable.json
```

The regression example **intentionally exits with code 1**. For prerequisites, expected reports, verification commands, and limitations, see the [Customer Demonstration Guide](demos/customer_demo/README.md).

## Verification and development

As of the merged P5.2 milestone, **170 automated tests passed**, along with `ruff check .` and `ruff format --check .`. Development uses feature branches, pull requests, protected `main`, GitHub Actions, and incremental test-driven verification.

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python -m build
```

## Scope and next validation steps

InferenceGuard is an **independent verification layer** for inference outputs and cache observations. It is not a patch to vLLM internals. The current evidence demonstrates the implemented checks and real-server integration under the documented Tesla T4 configurations.

Future validation priorities include additional model/backend compatibility, high-concurrency and distributed workloads, and cross-GPU repeatability. Token-ID checks require genuine server-provided IDs; missing cache measurements must be treated as unavailable, not as zero reuse. The observed 66.31% cache-hit ratio is a measured token-counter ratio, not a measured speedup or cost saving. Temperature-zero matching on the tested workloads does not establish universal determinism.

## Evaluation service

Install the optional service dependencies with `pip install '.[service]'` and start the
service with `uvicorn inferenceguard.service:app --host 127.0.0.1 --port 8000`.
`GET /health` checks availability. `POST /evaluate` accepts JSON containing `reference`
and `candidate` run objects and an optional `policy` with `logprob_abs_tolerance` and
`require_token_identity`. It returns the existing comparison result, including PASS,
FAIL, or INCOMPATIBLE verdicts. Invalid input returns HTTP 422. Interactive API
documentation is available at `/docs`.


## Documentation

- [Architecture and specification](docs/architecture.md)
- [Threat model and verification boundaries](docs/threat-model.md)
- [GitHub repository governance](docs/github-governance.md)
- [Controlled T4 cold/warm numerical investigation](experiments/colab_t4_control/EXPERIMENT_REPORT.md)
- [Single-GPU runner and batch-invariant control](experiments/colab_t4_control/README.md)
- [Managed-server NVIDIA Tesla T4 experiment](experiments/vllm_cache_observability_t4/T4_EXPERIMENT_REPORT.md)
- [Earlier Tesla T4 experiment](experiments/t4_qwen3_0_6b/README.md)
- [Customer demonstrations](demos/customer_demo/README.md)
- [Related vLLM issue #40896](https://github.com/vllm-project/vllm/issues/40896)

## License

MIT License.

**InferenceGuard turns inference-output differences into measurable, repeatable, machine-checkable engineering evidence.**
