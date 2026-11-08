# Rift

Rift studies transformer attention, feed-forward execution, and GPU decoding against the original dense model. Current research uses a pinned BF16 Qwen2.5-3B-Instruct checkpoint on Sonion. Earlier Ollama experiments with `qwen3.5:4b`, a vLLM adapter, and Transformers sparse-prefill integration remain available.

## Cross-layer attention research

The Qwen2.5-3B experiment modifies attention inside Transformers. It inspects adjacent heads on calibration prompts, freezes a mapping, and evaluates structural matching and learned rank-limited correction on held-out fresh prompts. Each receiving layer keeps its own K/V and native decode cache. Stock SDPA is the performance baseline.

```powershell
python -m rift.reuse_experiment --output cross-layer.json
```

Use a CUDA build of PyTorch 2.10 and Transformers 5.22.1. The command defaults to the pinned `Qwen/Qwen2.5-3B-Instruct` checkpoint. Add `--model <snapshot> --local-files-only` for a local copy. See the [experiment method](docs/cross-layer-method.md) and [Sonion results](docs/cross-layer-results.md).

Phase II adds a Triton replay backend that removes the quadratic donor map and retains fused dense attention for the remaining heads. Use `python -m rift.phase2_experiment --output phase2.json` to benchmark it on the same checkpoint. [Dataflow and reproduction](docs/phase2-replay.md) · [Phase II results](docs/phase2-results.md)

Phase III compares target-only sparsity, donor-guided routing and donor-score replay with matched Triton kernels. It also tests selective Q projection and grouped complement attention while preserving native decoding. Use `python -m rift.phase3_experiment --output phase3.json` for the comparison. [Phase III results and reproduction](docs/phase3-results.md)

Phase IV benchmarks predictive FFN sparsity in Qwen2.5. It compares fused dense execution, packed static weights, and target- or cross-layer-predicted channel blocks. The same harness tests FFN and conservative attention combinations with separate calibration, validation, and held-out prompts. [Phase IV results and reproduction](docs/phase4-results.md)

Phase V measures which FFN channels remain important across domains and compares a stable packed core with two adaptive residual profiles. The experiment includes matched-width static controls, causal routing, and a confidence policy that can restore full-width computation. [Phase V results and reproduction](docs/phase5-results.md)

Phase VI fuses full-width gate and up projections with SwiGLU, benchmarks CUDA Graph prefill, and measures how FFN omission errors affect downstream likelihood. The evaluation reserves 80 new held-out prompts before freezing the policies. [Phase VI results and reproduction](docs/phase6-results.md)

Phase VII tests native Blackwell FP8, MXFP8, and NVFP4 inference, plus single-forward verification for model and prompt-lookup drafting. It separates prefill, decode, and fixed-work requests and compares against standalone CUDA serving controls. [Phase VII results and reproduction](docs/phase7-results.md)

Phase VIII adds opt-in BF16 graph decoding and compares same-source GGUF presets and mixed precision. The graph reached parity with pinned llama.cpp BF16 and passed the practical gate on 48 held-out cases. The quantized arms were faster and exceeded the predefined quality limits. [Phase VIII results and reproduction](docs/phase8-results.md)

Phase IX adds bounded BF16 serving with isolated CUDA graph workspaces, request cancellation, and loopback token streaming. The ordinary graph passes the practical gate on 120 newly reserved cases, but serving results do not establish a repeatable advantage over pinned llama.cpp. All five Q8_0 restoration schedules fail independent quality checks. Native BF16 remains the default and graph execution requires explicit selection. [Phase IX results, raw evidence, and reproduction](docs/phase9-results.md)

Phase X qualifies shared BF16 batching across capacities and active populations. Internal decode scales strongly, but every tested mode loses designated correct answers on fresh pre-final cases despite passing KL/NLL limits. The phase stops before shared-service deployment and preserves its 192 reserved final cases unexecuted. Native repeats also expose answer variability in the original backend. [Phase X evidence and stop decision](docs/phase10-results.md)

## Run on Sonion

Use a copy of the repository on Sonion with the installed Ollama model and Python 3.11 or newer.

```powershell
python -m rift --config configs/sonion.toml plan
python -m rift --config configs/sonion.toml run "Reply with exactly RIFT_OK" --max-tokens 16
python -m rift --config configs/sonion.toml serve --port 8765
```

The server is for single-tenant loopback experiments. It keeps one engine loaded and accepts `GET /plan` and `POST /generate` with JSON such as `{"prompt":"What is 2 + 2?","max_tokens":16}`. Invoke it from Sonion or forward its loopback port via SSH.

## Reproduce the measurements

Run sequentially from Sonion so the client timings exclude Tailscale and SSH. The KV comparison starts one isolated Ollama process per arm and verifies the requested cache types from their allocation logs.

```powershell
python -m rift.benchmark --output prefix.json
python -m rift.kv_experiment --output kv.json
```

See [the measurements and raw outputs](docs/sonion-results.md) for model identity, workload details and limitations.

## Optional runtimes and tensor tests

- On a [supported vLLM GPU host](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/), install vLLM in an isolated environment and select `configs/vllm.toml`. This configuration points to the Hugging Face checkpoint. It has not been run on Sonion.
- Install the `transformers` extra in an environment with the appropriate PyTorch build to run `configs/qwen-sparse.toml`. The sparse hook is tested with a miniature Qwen3.5 checkpoint on CPU. Full-checkpoint speed and quality on Sonion are unmeasured.
- Run the complete suite with `python -m unittest discover -s tests -v` in the Transformers environment. The base environment skips the optional tensor/model tests.

[Architecture and integration status](docs/architecture.md) · [Attention research](docs/attention-research.md) · [Cache research](docs/cache-research.md)
