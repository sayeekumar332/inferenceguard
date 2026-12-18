# Controlled prefix-cache experiment

Compare token IDs and finish reasons across cache-disabled, independently
cold, and warm requests. This is an investigation harness; it does not modify
vLLM or prove the root cause of a discrepancy.

Run three **dedicated, freshly started** compatible vLLM servers with the same
pinned model, tokenizer, sampling and serving configuration. Disable prefix
caching on the first and enable it on the other two. Configure distinct ports
and ensure no other traffic reaches the servers. Do not send warm-up inference
requests to the enabled servers. Health checks alone must not populate the
prompt cache.

Create a prompt file and a JSON metadata file recording at least the GPU,
driver, CUDA/PyTorch/vLLM versions or image digest, model and tokenizer
revisions, and the exact server commands. Then run from the repository root:

```bash
python -m experiments.cache_control.run_experiment \
  --disabled http://127.0.0.1:8000/v1/completions \
  --enabled-a http://127.0.0.1:8001/v1/completions \
  --enabled-b http://127.0.0.1:8002/v1/completions \
  --model Qwen/Qwen3-0.6B --prompt-file prompt.txt \
  --metadata environment.json --output evidence/cache_control.json
```

The runner sends one request to each server, then repeats the prompt on server
A. It saves genuine returned token IDs, finish reasons, full raw metrics
snapshots around each request, parsed deltas, a prompt SHA-256 hash, operator
metadata and explicit limitations. Generated responses, metrics, endpoints and
metadata can contain sensitive information: review them before sharing.

A valid comparison requires positive query deltas and zero hits for both cold
requests, a positive hit delta for the warm request, and token IDs for every
request. Incomplete evidence is INCONCLUSIVE (exit 2), even if a mismatch
was observed; the comparisons still retain that observation. A completed
comparison with any differing tokens or finish reason is FAIL (exit 1);
matching observations are PASS (exit 0). Missing metrics on the disabled
server are retained as errors but do not invalidate the measured enabled
controls. Observed hits on the disabled server contradict the declared setup
and make the experiment inconclusive. Cache-disabled configuration, fresh server startup, matching model
revisions and isolation are operator assertions, not verified automatically.
Server-wide counters may include other traffic. Check backend metric semantics
and versions before attributing a hit to a request.

Add `--logprobs --logprob-tolerance 0.001` to request and require sampled-token
log probabilities from a compatible server. The report compares them only when
both generated token-ID sequences match exactly, recording the maximum absolute
delta and the first zero-based index exceeding the tolerance. Missing values
make the experiment INCONCLUSIVE; differing token IDs make the numerical
comparison NOT_COMPARABLE. A log-probability PASS covers sampled tokens, not
all vocabulary logits, and does not establish numerical identity or semantic
correctness. Server versions and log-probability semantics must be pinned and
verified for a real experiment. It does not reset caches, launch servers,
or authenticate metadata. This repository's automated tests simulate server
responses and do not constitute GPU evidence.
