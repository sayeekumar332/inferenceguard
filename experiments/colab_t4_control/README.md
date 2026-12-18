# Single-GPU Colab T4 experiment

See the [completed T4 experiment report](EXPERIMENT_REPORT.md) and its filtered, independently checkable evidence.

This starts one vLLM server at a time on the same GPU: cache disabled; a fresh
cache-enabled server for its cold and warm requests; then a second fresh
cache-enabled server for a cold control. It uses the same validation and raw
metrics evidence as the cache-control experiment. It requires actual generated
token IDs and sampled-token log probabilities; missing or unsupported data
is inconclusive.

The included notebook installs vLLM 0.33.0, the version used in the earlier
T4 experiment, and pins Qwen3-0.6B to revision
`c1899de289a04d12100db370d81485cdf75e47ca`. Colab images, drivers and
package compatibility can change; this setup is **not yet validated** on a
new runtime. The vLLM install can take considerable time and download
multiple large packages. GPU availability and runtime duration are not
guaranteed.

Open `colab_t4.ipynb` in Colab, select a T4 runtime, and run cells in order.
Do not run other inference workloads on the GPU. The notebook downloads the
model, runs three sequential server processes, and produces a downloadable ZIP
containing reports and logs. Its GitHub branch reference is a development
branch; verify the printed commit hash before using results as evidence.
Use a fresh output directory for each run; the runner refuses to overwrite it.

Server startup failure creates `failure.json` and per-server logs. Review all
files for sensitive information before sharing them. A PASS means only that the
selected token, finish-reason and sampled-token log-probability checks passed
under the observed cache conditions. It does not reproduce the original
H100/Qwen3-8B report or prove numerical identity over all model logits.


## Batch-invariant control

The runner sets `VLLM_BATCH_INVARIANT=0` explicitly by default. On compatible
hardware and vLLM versions, pass `--batch-invariant on` to set it to `1`
for every newly started server. Use separate output directories and run both
modes under otherwise identical conditions:

```bash
python -m experiments.colab_t4_control.run_experiment --output-dir evidence/default --batch-invariant off
python -m experiments.colab_t4_control.run_experiment --output-dir evidence/invariant --batch-invariant on
```

The report records the requested mode, the selected server environment
variables, vLLM and PyTorch versions, GPU and driver, model revisions, server
commands and request settings. The mode in metadata is the requested setting,
not proof that the backend applied it: inspect the logs. Other inherited
environment settings and model generation configuration can also affect
results; capture and review them when preparing an experiment. Failures
retain the requested mode and settings in `failure.json`.

T4 GPUs have compute capability 7.5 and are not supported for batch-invariant
mode under the current vLLM documentation; run the invariant control only on
supported hardware and check the requirements for the pinned vLLM version.
An unsupported startup is an experiment failure, not a passing comparison.
