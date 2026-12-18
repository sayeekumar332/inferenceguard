# T4 cold and warm prefix-cache investigation

Two completed experiments on the same Google Colab NVIDIA Tesla T4 observed
identical generated token IDs and a repeatable cold-versus-warm sampled-token
log-probability difference. This is a numerical observation under the
conditions below; it is not a reproduction of the token-output mismatch in
[vLLM issue #40896](https://github.com/vllm-project/vllm/issues/40896).

## Setup

- GPU: NVIDIA Tesla T4, 15,360 MiB; driver 580.82.07.
- vLLM 0.33.0; Python 3.13.18; FP16.
- Model: `Qwen/Qwen3-0.6B`, model and tokenizer revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Temperature 0, maximum 24 generated tokens, sampled-token log probabilities
  requested, absolute comparison tolerance 0.001.
- InferenceGuard commit `e26c934`; prompt is defined in
  [run_experiment.py](run_experiment.py), with SHA-256
  `453b1870fe7f548d647ba50b70e6fa22b075a899fef90c698a659797c7c0f3cb`.
- Both completed runs used the same Colab runtime and GPU. Each run started
  three fresh vLLM server processes sequentially, with no other workload
  intentionally sent to the server.

## Procedure

1. Start a fresh server with prefix caching disabled and issue one request.
2. Restart with prefix caching enabled. Issue the same request once with a
   cold cache and once more against the same server with a warm cache.
3. Restart another fresh cache-enabled server and issue a second independent
   cold request.
4. Capture token IDs, finish reasons, sampled-token log probabilities, and
   Prometheus snapshots before and after each request. Compare the disabled
   request with the first cold request, the two cold requests, and the cold
   and warm requests.
5. Repeat the complete procedure with fresh processes. The notebook and
   instructions are in the [experiment guide](README.md).

## Results

Both runs produced the same token IDs and sampled-token log-probability arrays
for each corresponding condition. All four responses within each run had
identical 24-token sequences and finish reason `length`.

| Comparison | Token IDs | Finish reason | Sampled-token log probabilities |
|---|---|---|---|
| Disabled vs. cold A | Match | Match | Match; maximum absolute delta 0 |
| Cold A vs. cold B | Match | Match | Match; maximum absolute delta 0 |
| Cold A vs. warm A | Match | Match | Differ; maximum absolute delta 0.008487701416015625 |

The cold/warm difference first exceeded the chosen 0.001 tolerance at
zero-based generated-token index 0. The first-token values were
-1.9387588500976562 (cold) and -1.9458808898925781 (warm); the maximum
difference occurred at zero-based generated-token index 6. The experiment verdict is `FAIL` because at least one selected
comparison exceeded the configured tolerance. This is a comparison verdict,
not evidence that the server crashed.

Cache-counter deltas were identical in both runs:

| Condition | Query tokens | Hit tokens |
|---|---:|---:|
| Cache disabled | 0 | 0 |
| Cold A | 370 | 0 |
| Warm A | 370 | 368 |
| Cold B | 370 | 0 |

The warm cache-hit fraction was 368/370, approximately 99.46%; this is a
counter-derived token ratio, not a latency or cost improvement.

## Evidence and limitations

[Run 1](evidence/run_1.json) and [run 2](evidence/run_2.json) preserve
observations, comparison reports, server commands, and the raw
prefix-cache query/hit metric lines from before and after each request.
For publication, the GPU UUID was removed, unrelated metrics and full
environment logs were omitted, and the original ZIP hashes were recorded.
The original ZIPs were retained separately by the experiment operator.

Both runs were conducted within a single Colab session on the same GPU and
therefore are repeated trials, not independent machines or architectures.
Server-wide metrics could include unrelated traffic; isolation was an
operator-observed condition, not proven by the counters. The selected-token
log probabilities do not cover all vocabulary logits. The fixed tolerance
is an experiment setting, not an established universal correctness limit.
The cause of the difference remains unverified, and temperature-zero matching
does not establish universal determinism.

The first attempt stopped after the cache-disabled request because the runner
incorrectly rejected a port still in TIME_WAIT following server shutdown.
The restart check was corrected and tested before both completed runs. The
earlier attempt's original ZIP remains a local troubleshooting artifact.
