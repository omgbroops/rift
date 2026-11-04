# Cross-layer reuse on Sonion

Rift ran Qwen2.5-3B-Instruct in PyTorch and Transformers on Sonion's RTX 5060 Ti. All arms used the original checkpoint at revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` in BF16, PyTorch 2.10.0+cu128 and Transformers 5.22.1. [Checkpoint](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1)

Each arm prefills the same six held-out prose and registry prompts, spanning 1,765 to 2,874 tokens. The model and kernels are warm. Every timed request starts with an empty cache. Wall time includes the full model forward, target K/V writes, donor materialization and head gathers. Tokenization, calibration and greedy decoding run outside the timed region.

## Fresh prefill

Five repeats per prompt and arm produced 210 measured forwards. Speed is the median of per-prompt ratios of median wall times, relative to dense cuDNN. Memory is the maximum prefill allocation above the start of the call, as tracked by PyTorch.

| Arm | Relative speed | Peak extra allocation | Exact retrieval |
| --- | ---: | ---: | ---: |
| Dense cuDNN | 1.000× | 330 MiB | 6/6 |
| Default Windows SDPA dispatch | 0.405× | 1,411 MiB | 6/6 |
| Split dense control | 0.985× | 399 MiB | 6/6 |
| Same-index reuse | 0.991× | 399 MiB | 6/6 |
| Independent head matching | 0.991× | 384 MiB | 6/6 |
| One-to-one structural matching | 0.990× | 399 MiB | 6/6 |
| Learned rank-eight correction | 0.982× | 400 MiB | 5/6 |

On the longest prompt, structural reuse took **454.7 ms** against **449.9 ms** for fused dense and **457.6 ms** for the split dense control. Across prompts, it was 0.6% faster than the matched split control and roughly 1% slower than fused dense. The one-to-one arm used about 69 MiB more prefill allocation than fused dense.

Structural reuse removed two explicit full-width QK and two softmax dispatches relative to the split dense control on the profiled prompt. The longest prompt bypassed full-width QK on eight target heads, equivalent to 4.23 billion logical causal QK multiply-accumulates. This count describes the omitted products and excludes donor preparation and other work. ATen dispatch events identified cuDNN and math attention in the two dense arms. Windows CUPTI initialization failed, so the report uses operator counts and CUDA event timings without a hardware kernel trace.

## Alignment

The calibration selected layers **24 → 25** and **34 → 35** (zero-based), with four receiving heads in each. Mean normalized squared error of the receiver head outputs on held-out prefixes was **0.212** for one-to-one matching, **0.215** for independent matching and **0.579** for same-index reuse. The global and independent assignments differed at one selected head. One of the eight structurally matched heads exceeded the calibration threshold on the held-out prefixes.

The learned correction lowered mean head error from 0.200 to 0.150 on layers 34 → 35 and raised it from 0.224 to 0.378 on layers 24 → 25. It also misspelled one of the six exact retrieval answers. The pilot establishes a matching signal relative to head index and a concrete cost of retaining explicit donor maps. Six synthetic retrieval prompts and short held-out prefixes provide a narrow quality check.

```powershell
python -m rift.reuse_experiment --repetitions 5 --output cross-layer.json
```

[Raw timings, profiler dispatch and calibration matrices](../experiments/sonion-qwen25-cross-layer.json) · [Method and arm definitions](cross-layer-method.md)
