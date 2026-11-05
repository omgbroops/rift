# Phase VII architectural inference acceleration on Sonion

## Scope and reference

Phase VII started at `5a445ab`. The controlled reference is the Phase VI full-width projection epilogue for fresh BF16 prefill and native cached BF16 decoding. The checkpoint is Qwen2.5-3B-Instruct at `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Weight hashes, software versions, and model bytes are in the raw reports. The experiments used Windows, PyTorch `2.10.0+cu128`, Transformers `5.22.1`, and `triton-windows==3.6.0.post26`. PyTorch selected cuDNN first for causal SDPA. Low-precision paths keep attention scores, softmax, RoPE, residuals, and the native K/V cache in the original format. The original BF16 weights are kept alongside the experiment's packed weights.

Prefill, decode, and request speed are separate objectives. The fixed-work matrix is 512/128, 2,048/256, 4,096/128, and 8,192/256 input/output tokens. Sustained generation also includes 32, 256, and 512 outputs at 512 input tokens. Fixed-work trials continue to their cap after EOS and store the first EOS position. The separate task-quality trials use normal EOS stopping. TTFT in PyTorch begins with IDs on device. Serving TTFT includes loopback transport and streaming overhead.

The 73-case reservation preceded model outputs. It contains 11 training, 11 calibration, 11 development, and 40 held-out examples. Held-out has 9 Qasper, 7 MultiFieldQA, and 24 synthetic cases covering code tracing, arithmetic, factual QA, instruction constraints, document retrieval, policy reasoning, and constrained writing. Source documents are disjoint from the Phase VI reservation and the historical hashes it includes. MultiFieldQA allows 384–12,288 tokens to reach untouched documents. Qasper uses 2,500–8,192. The training partition is reserved for a learned method. The quantization policies use the calibration split and the development gates. Seeds, IDs, hashes, and exact fixed-work token sequences are pinned by the generator. [Reservation manifest](../experiments/sonion-phase7-splits.json) · [Pinned LongBench data](https://huggingface.co/datasets/zai-org/LongBench/tree/f72191f71cd6fcd0da8a54f0915078efda579449)

## Hardware and feasibility

Sonion's RTX 5060 Ti reported 36 SMs, compute capability 12.0, 16,311 MiB of VRAM, and driver 610.88. NVIDIA specifies 448 GB/s for the 128-bit GDDR7 interface. The measured device copy delivered 192 GB/s when counting both reads and writes of a 256 MiB tensor. That is a workload measurement, with different traffic and scheduling from a model forward. The reference parameters occupy 6.17 GB. Reading them once per generated token at 65 tok/s requires roughly 401 GB/s before K/V reads and launches. The nominal bandwidth leaves little margin for ordinary BF16 decode to reach the target on its own. Speculation can amortize that traffic, and lower-precision weights can reduce it. The vendor's 759 AI TOPS rating and isolated Tensor Core rates describe different operating conditions. [NVIDIA GPU specifications](https://www.nvidia.com/en-gb/geforce/graphics-cards/50-series/rtx-5060-family/) · [Hardware and kernel probe](../experiments/sonion-phase7-probe.json)

| Candidate | Real execution path | Prefill prospect | Decode prospect | Memory and quality cost | Phase VII decision |
| --- | --- | --- | --- | --- | --- |
| Optimized BF16 | Phase VI Triton epilogue, cuBLAS down projection, cuDNN attention | Measured reference. Phase VI fusion leaves most arithmetic intact | Near a bandwidth limit at 65 tok/s with full weight reads | 6.17 GB parameters and BF16 K/V | Controlled reference |
| FP8 and MXFP8 | E4M3 activation and weight operands. Native `_scaled_mm`; E8M0 block scales for MXFP8 | Plausible large gain with broad coverage. Measured MXFP8 FFN 2.38× at 4,096 | Half-size weight operands; short GEMMs and conversion can limit gains | 1 B/value plus MX scale bytes. Cumulative numerical error | Integrated and quality-gated |
| NVFP4 | E2M1 × E2M1 Tensor Cores with 16-value E4M3 scales | Measured FFN 2.85×. Model-wide 2× requires accelerating beyond FFNs | Smaller weight reads, plus conversion, epilogue, and launch costs | 0.5625 B/value before padding and global factors. Largest approximation | Integrated and quality-gated |
| INT4/INT8 weight-only | GGUF Q4_K_M practical control through GGML CUDA | Depends on weight unpacking and GEMM dispatch. Native FP4 arithmetic is a separate path | Plausible >2× from bandwidth. Q4 practical control exceeded 65 tok/s | Mixed Q4_K_M tensor types and distinct K/V/runtime behavior | Benchmark existing implementations |
| Pretrained small draft | 0.5B Qwen and a single batched BF16 verifier per iteration | Target prompt prefill stays full, with an extra draft warmup | Plausible when accepted tokens amortize both serial draft calls and verification | 0.99 GB draft parameters and a second cache | Prototype and measure |
| Prompt lookup | Host n-gram index and the same verifier | Full target prefill | Plausible for copying and repeated patterns. Strongly workload-dependent | Small host index. BF16 target verification | Prototype and measure |
| Target-assisted draft | EAGLE-family learned heads or LayerSkip-style trained early exit | Full target prefill | Plausible with low drafter cost and high acceptance | Trained checkpoint-specific components and verification | Feasibility only for this checkpoint |
| Learned approximate blocks | Small surrogate for an FFN or transformer block | With FFNs at roughly two-thirds of prefill, cutting total latency in half requires removing about three quarters of FFN time. A low-coverage surrogate has a much lower ceiling | Broad layer skipping could reduce reads, with large quality risk | Offline training, surrogate weights and sensitive downstream changes | Parked after hardware paths showed credible throughput |
| Optimized engines | Windows Ollama and standalone llama.cpp CUDA. vLLM and TensorRT-LLM need a separate provisioned Linux stack here | Engine, dtype, and kernel dependent | Strong practical controls | BF16 and Q4 formats kept distinct | Measure the runnable Windows engines |

The 4,096-token isolated BF16 FFN used 11.82 ms with the Phase VI epilogue. Tensor-scale FP8 used 7.39 ms, MXFP8 4.96 ms and NVFP4 4.15 ms, including activation quantization. Those correspond to effective projection rates of about 47, 75, 112, and 134 TFLOP/s when total FFN time is the denominator. The 8,192-token medians were 27.84, 14.91, 10.02, and 8.60 ms. At one token, the same four arms used approximately 0.744, 0.513, 0.581 and 0.674 ms. The per-shape profiles separate conversion, gate/up, SwiGLU plus conversion, and down. Phase VI's CUPTI device failure limits hardware-counter attribution on this Windows stack.

At 8,192 tokens, the native BF16 cache occupies 288 MiB by tensor shape across 36 layers and two K/V heads. The projection weights dominate the memory budget at these lengths. The controlled matrix therefore kept BF16 K/V. Standalone serving results record their separately selected cache formats.

PyTorch accepted tensor-wise FP8, MXFP8, and NVFP4 GEMMs on SM120. Its row-wise FP8 entry point returned an unsupported-device error. NVFP4 uses packed operands and swizzled block scales in the GEMM. The FP4 path does not materialize a dequantized BF16 weight. CUTLASS documents SM120's block-scaled MMA and provides a GeForce-specific control implementation. TorchAO's format documentation and PyTorch's low-precision interface informed the scale layout. vLLM documents SM120 NVFP4 kernels and WSL as its Windows path. Sonion's WSL sees the GPU but has no pip, CUDA Toolkit, vLLM, or TensorRT-LLM installation, and Docker integration is inactive in that distro. TensorRT-LLM's published pip prerequisites include a Linux CUDA stack. TensorRT-RTX and Model Optimizer are separate NVIDIA components. The Phase VII serving timings cover the Windows engines that were run. [CUTLASS SM120](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/blackwell_functionality.md) · [TorchAO NVFP4 format](https://github.com/pytorch/ao/blob/main/torchao/prototype/mx_formats/nvfp4_tensor.py) · [vLLM platform support](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) · [TensorRT-LLM installation](https://nvidia.github.io/TensorRT-LLM/installation/linux.html) · [NVIDIA Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer)

## Native mixed precision

Rift's experimental `MixedPlan` packs the selected original linear weights once, converts activations with Triton and submits scaled low-precision GEMMs. Tensor-scale FP8 uses power-of-two scales chosen from the 11 calibration cases. MXFP8 computes one E8M0 scale for each group of 32 activations. NVFP4 uses calibrated tensor factors plus E4M3 factors for each group of 16, with BF16 output restoration. Gate and up share a converted input where they receive the same tensor, as do Q/K/V projections at the same precision. The original modules are restored when the serial experiment lease closes. Mixed scopes test FFNs alone, all eligible projections and the language head, BF16 boundary layers, and FP4 down projections with MXFP8 elsewhere.

The development gate used 11 examples and paired prefill at 4,096 and 8,192 tokens. It requires forced KL ≤0.015 and reference NLL increase ≤0.05 for each case, preserves designated dense-correct answers, and sets a 1.15× lower confidence bound for prefill. All six approximate policies failed quality. Full NVFP4 and FP4 down with MXFP8 had median prefill ratios near 2×, with intervals spanning 2×. Quantization calibration took 10.0 seconds and per-policy weight preparation ranged from 46 to 189 ms. The 4,096-token full NVFP4 profile attributed 17.9 ms to activation conversion and 130.3 ms to GEMMs and BF16 restoration. [Development observations, calibration scales, and paired trials](../experiments/sonion-phase7-quant-dev.json)

The calibration activation peak reached 4,288 at the layer 2 down projection. At layer 19 the highest case-level down-projection peak was 3.03× the median case's peak. Block scales localize the impact of outliers, while the end-to-end comparisons show substantial residual error even with block-wise scaling. Development selected MXFP8 full and NVFP4 FFN as the best quality controls in their respective families, prioritizing dense-correct retention before threshold violations. Full NVFP4 remained the speed-boundary control. The development decision left BF16 selected.

| Development policy | Prefill speedup [95% interval] | KL/NLL breaches | Dense-correct losses | Worst NLL increase |
| --- | ---: | ---: | ---: | ---: |
| Tensor FP8 FFN | 1.395× [1.372, 1.413] | 4/11 | 1 | 0.510 |
| MXFP8 full | 1.867× [1.810, 1.946] | 7/11 | 0 | 1.307 |
| MXFP8 with BF16 boundary layers | 1.723× [1.660, 1.768] | 7/11 | 1 | 0.933 |
| NVFP4 full | 2.012× [1.903, 2.154] | 9/11 | 2 | 4.119 |
| NVFP4 FFN | 1.812× [1.788, 1.865] | 9/11 | 1 | 1.074 |
| NVFP4 down with MXFP8 elsewhere | 2.008× [1.843, 2.087] | 9/11 | 2 | 1.058 |

### Independent prefill and quality

Each held-out precision arm was paired with the BF16 epilogue in the same process, with one packed model staged at a time. The baseline therefore includes the arm's resident allocations but executes its original weights. Four prompt lengths and three shuffled rounds measured fresh wall time after warmup. The long-prefill interval bootstraps the 4,096 and 8,192 shapes and their paired rounds. These are fixed-shape intervals rather than an estimate over the full distribution of user prompts.

| Precision | 4,096-token BF16 → candidate | 8,192-token BF16 → candidate | Long-prefill ratio [95% interval] | Added packed VRAM |
| --- | ---: | ---: | ---: | ---: |
| MXFP8 full | 673.3 → 348.5 ms | 1,549.4 → 829.6 ms | 1.896× [1.846, 1.953] | 3,035 MiB |
| NVFP4 FFN | 678.3 → 372.6 ms | 1,630.0 → 876.9 ms | 1.844× [1.768, 1.890] | 1,306 MiB |
| NVFP4 full | 665.4 → 319.8 ms | 1,559.4 → 778.5 ms | 2.038× [1.985, 2.127] | 1,655 MiB |

Full NVFP4 reached the target as a point estimate. The interval includes values below 2×, and the policy failed quality. MXFP8 peaked at 10,133 MiB PyTorch allocation, full NVFP4 at 8,739 MiB, and NVFP4 FFN at 8,389 MiB. Those peaks include the BF16 reference and native K/V. They describe the live experimental footprint, with 5,886 MiB of original parameters resident. At 512 tokens, the measured ratios were 1.25×, 1.38×, and 1.12× respectively. The speed advantage is much larger in the compute-heavy prefill regime.

| Precision | Mean / worst forced KL | Mean / worst reference NLL increase | Budget breaches | Dense-correct losses | Greedy changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| MXFP8 full | 0.137 / 1.661 | 0.080 / 1.666 | 28/40 | 0 | 17/40 |
| NVFP4 FFN | 0.527 / 7.718 | 0.047 / 6.343 | 36/40 | 5 | 29/40 |
| NVFP4 full | 0.840 / 13.987 | 0.059 / 12.736 | 35/40 | 5 | 27/40 |

BF16 matched 11 strict answers. MXFP8 preserved those matches while exceeding the numerical budget on most cases. Qasper mean token F1 was 0.464 for BF16, 0.329 for MXFP8, 0.237 for FFN-only NVFP4 and 0.212 for full NVFP4. MultiFieldQA means were 0.225, 0.218, 0.285 and 0.243 respectively. Both NVFP4 scopes lost the same five designated correct answers, including three synthetic retrieval answers, and had their largest likelihood regression on the same Qasper question. The aggregate NLL can look favorable because some examples improve while others regress sharply. Per-token KL, layerwise final-position hidden reconstruction, individual NLL changes, task scores, and raw outputs are in the held-out artifact. [Held-out mixed-precision evaluation](../experiments/sonion-phase7-quant-heldout.json)

### Warm fixed-work requests

Full NVFP4 ran the four fixed-work shapes after a full output-length warmup. Full MXFP8 ran the shortest and longest shapes under the same protocol. The first figure in each pair is BF16 with that policy's pack staged. Timed results use two randomized paired rounds per shape.

| Input/output | BF16 / NVFP4 TTFT | BF16 / NVFP4 decode tok/s | BF16 / NVFP4 request |
| --- | ---: | ---: | ---: |
| 512/128 | 85 / 74 ms | 25.28 / 14.58 | 5.11 / 8.78 s |
| 2,048/256 | 307 / 130 ms | 25.07 / 14.44 | 10.48 / 17.79 s |
| 4,096/128 | 653 / 313 ms | 25.24 / 14.72 | 5.68 / 8.94 s |
| 8,192/256 | 1,537 / 770 ms | 24.12 / 14.27 | 12.11 / 18.63 s |

NVFP4's paired TTFT ratio was 2.04× [1.20, 2.37] and its end-to-end ratio was 0.613× [0.580, 0.650]. Full MXFP8 generated 15.4 and 15.6 tok/s, with a paired end-to-end ratio of 0.654× [0.626, 0.682]. The model path converts activations and dispatches scaled operations for each decode step. The isolated one-token GEMM savings were too small to offset complete model execution. For the 8,192/256 BF16 request, even halving prefill with identical decode would save only about 6% of wall time. The decode tests retained native BF16 caches, reaching 297 MiB at 8,192+255 cached tokens. Every low-bit fixed-work sequence differed from its paired BF16 control. [Warm mixed-precision request measurements](../experiments/sonion-phase7-quant-decode.json)

## Speculative verification

The draft checkpoint is Qwen2.5-0.5B-Instruct at `7ae557604adf67be50417f59c2c2f167def9a775`. The tokenizer files are identical to the target's and both model heads have width 151,936. The verifier keeps one emitted token pending. One causal target call scores that token plus the draft block, which yields a target decision at every proposal position and one bonus position. A rejection crops both dynamic caches to the committed prefix. The control sends each greedy token to the next native forward on device, without reading it back to the host between decode steps.

The stochastic mode accepts each draft sample with probability $\min(1,p_i/q_i)$ and samples from the normalized positive residual $[p_i-q_i]_+$ at rejection. Lookup proposals use point-mass draft distributions. Controlled tests cover deterministic greedy parity after rejection, bonus emission, cache rollback, and empirical target marginals for both draft distributions. Distribution preservation is a property of the algorithm given the same conditional target probabilities. The hardware comparison measures actual greedy agreement separately because BF16 batched verification and native single-token decode can have different rounding. [Leviathan et al.](https://arxiv.org/abs/2211.17192) · [Chen et al.](https://arxiv.org/abs/2302.01318) · [Transformers prompt lookup](https://huggingface.co/docs/transformers/v5.20.2/assisted_decoding)

The proposal sweep uses 2, 4, 6, and 8 candidates on a technical briefing and a copy-heavy task. It chooses one length per draft method using paired decode time before the fixed-work matrix and independent quality cases. Profitability depends on the entire round time, including serial draft calls, parallel verification, synchronizing the acceptance decision and cropping. An average of $a$ accepted proposals produces $1+a$ output tokens per target call, so reaching 2× requires total round time below half of $(1+a)$ ordinary decode steps. The EAGLE and LayerSkip approaches have trained draft features or exits. They were reviewed as possible amortization strategies for this target. [EAGLE-3](https://arxiv.org/abs/2503.01840) · [LayerSkip](https://arxiv.org/abs/2404.16710)

Both draft methods selected a maximum of six candidates. On the briefing pilot, lookup accepted 2 of 121 proposals and the small model accepted 26 of 116. On the copy pilot, lookup accepted 33 of 63 and the small model accepted 40 of 40. The two paired lookup speedups on the copy were 3.28× and 2.71×, and the faster lookup trial reached 69.9 tok/s. On the briefing they were 1.11× and 0.93×. This illustrates the difference between a continuation copied from the prompt and open-ended generation. All pilot token sequences matched the paired BF16 control. The eight-token warmup does not populate every dynamic K/V shape seen later in a request. The first and later rounds had substantially different times and are preserved in the raw data.

| Input/output | BF16 tok/s, rounds 1 / 2 | Lookup tok/s, rounds 1 / 2 | 0.5B draft tok/s, rounds 1 / 2 | Lookup / model tokens per verification |
| --- | ---: | ---: | ---: | ---: |
| 512/128 | 3.05 / 25.88 | 4.18 / 9.66 | 2.35 / 12.00 | 1.10 / 2.65 |
| 2,048/256 | 2.09 / 25.86 | 3.69 / 6.95 | 1.88 / 12.56 | 1.19 / 2.66 |
| 4,096/128 | 3.18 / 24.87 | 1.88 / 23.27 | 1.92 / 11.56 | 1.07 / 2.47 |
| 8,192/256 | 3.08 / 24.91 | 2.44 / 6.72 | 1.63 / 13.26 | 1.17 / 2.93 |
| 512/32 | 24.31 / 25.82 | 14.95 / 22.43 | 6.64 / 9.18 | 1.00 / 1.72 |
| 512/256 | 4.07 / 24.55 | 5.72 / 10.37 | 3.09 / 14.36 | 1.34 / 3.31 |
| 512/512 | 3.31 / 24.48 | 8.26 / 10.32 | 2.94 / 11.38 | 1.96 / 4.10 |

Across seven fixed-work shapes the paired request ratio was 0.874× [0.547, 1.370] for lookup and 0.620× [0.467, 0.696] for the model draft. The paired decode ratios were 0.873× [0.532, 1.372] and 0.618× [0.464, 0.692]. The intervals combine the two shuffled rounds and shapes. Round-two BF16 was about 25 tok/s, below the Phase VI historical result near 33 tok/s. The shorter warmup and strong round dependence limit fine comparisons. The sustained run reached 512 output tokens and the first-EOS diagnostic recorded no early EOS in this matrix.

A target-only retrospective audit compared the Phase VI fixed-token loop and the Phase VII device-argmax loop with eight decode steps on three lengths. The respective median rates were 24.87/25.33 at 512 input tokens, 24.53/25.86 at 4,096, and 23.10/25.10 at 8,192. The historical 33 tok/s therefore remains a historical reference. The slower absolute rate reproduced with both current loop forms and without the draft or packs resident. The cause of the cross-run drift was outside the resolution of this audit. [Native reference loop audit](../experiments/sonion-phase7-reference-audit.json)

Lookup acceptance ranged from 2% to 6% on the four main requests. The model draft accepted about 25% to 33%, but its serial proposals and verification synchronization erased the benefit of scoring several positions at once. The measured target-call time includes host submission and the synchronization that reads the decision. The largest realistic draft request used about 7,626 MiB peak PyTorch allocation, including 942 MiB of resident draft parameters. At 8,192/256, median total rollback time was about 30 ms per draft request across its rounds. Per-round proposal counts, verify spans, rejection statistics, cache sizes, and outputs are available. Hardware launch counts remain unavailable through CUPTI on this stack.

Both methods exactly reproduced greedy outputs on the ten independent short quality cases, one per domain. Fixed-work token sequences differed from the paired native control in 13 of 14 lookup trials and 10 of 14 model-draft trials. Native repeats diverged on five of seven shapes. These differences are reported separately from the deterministic verifier tests and prevent a blanket claim of identical BF16 hardware generation. [Speculation sweep, paired request timings, and held-out outputs](../experiments/sonion-phase7-speculation.json)

## Serving controls

Ollama 0.40.10 ran the installed Qwen2.5-3B Q4_K_M GGUF, digest `5ee4f07cdb9beadbbb293e85803c569b01bd37ed059d2715faa7bb405f31caa6`. Each timing warmed an otherwise fresh runner with a distinct prefix. Its own counters matched the exact input and output caps. The engine reported 2,452 MiB in VRAM. Across two rounds, the median decode rates were 146.4, 137.8, 136.8 and 76.1 tok/s for the four requested shapes. The last shape varied substantially between rounds. This is a practical low-bit control with different weights, kernels, and runtime settings from the BF16 target. [Raw Ollama request and runner timings](../experiments/sonion-phase7-serving.json)

Ollama's separate held-out evaluation preserved 10 of the 11 BF16 exact answers. Qasper mean F1 was 0.219 and MultiFieldQA mean F1 was 0.226. This used the same blob as the standalone Q4_K_M control. [Raw Ollama task evaluation](../experiments/sonion-phase7-serving-quality.json)

Standalone llama.cpp `b12119` (`6f1e65437`) ran both the pinned target converted to GGUF BF16 and the installed Q4_K_M blob. The BF16 conversion used the same release's `convert_hf_to_gguf.py --outtype bf16`, with SHA-256 `3d16c70dbda04383c48a09c5fb8ee0b4862676ef401d501c7339e7012736ff49`. The engine accepted the exact prompt token IDs, disabled prefix reuse and used Flash Attention, one slot, and a 16,384-token context. BF16 used BF16 K/V, and Q4_K_M used F16 K/V. The server timings use `ignore_eos` to reach the output cap. The task-score run used ordinary stopping. [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12119)

| Input/output | BF16 server TTFT / request | BF16 prefill / decode tok/s | Q4_K_M server TTFT / request | Q4_K_M prefill / decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| 512/128 | 146 ms / 2.46 s | 5,699 / 54.8 | 106 ms / 0.98 s | 7,484 / 145.0 |
| 2,048/256 | 461 ms / 5.20 s | 5,737 / 53.8 | 345 ms / 2.19 s | 7,440 / 138.0 |
| 4,096/128 | 778 ms / 3.18 s | 5,573 / 52.8 | 609 ms / 1.57 s | 7,182 / 132.3 |
| 8,192/256 | 1,662 ms / 6.83 s | 5,263 / 49.4 | 1,316 ms / 3.29 s | 6,642 / 129.0 |

Standalone BF16 was faster end to end than warmed PyTorch on all four matched lengths. The separately run medians imply about 1.77×–2.07× for these requests. This is an engine comparison without a randomized cross-engine uncertainty interval. The BF16 server retained all 11 strict-correct answers, with 13 changed greedy outputs, Qasper mean F1 0.451 and MultiFieldQA F1 0.195. Q4_K_M reached 129–145 tok/s and retained 10 of the 11 exact answers. It lost the same Qasper item that was most sensitive to NVFP4 and had mean Qasper F1 0.219 and MultiFieldQA F1 0.220. Serving quality is measured at the task level. The numerical gate uses full PyTorch target logits. [BF16 server raw timings and outputs](../experiments/sonion-phase7-llama-bf16.json) · [Q4_K_M server raw timings and outputs](../experiments/sonion-phase7-llama-q4.json)

Verbose reloads confirmed all 37 model layers on the GPU. BF16 allocated 5,886 MiB for the model, 576 MiB for its 16,384-token cache and 101 MiB for the compute buffer. Q4_K_M allocated 1,835, 576, and 97 MiB respectively. Device-wide usage after an 8,192/8 request rose approximately 6,751 MiB over idle for BF16 and 2,653 MiB for Q4_K_M, including runtime overhead and the desktop. [BF16 memory audit](../experiments/sonion-phase7-llama-bf16-memory.json) · [Q4_K_M memory audit](../experiments/sonion-phase7-llama-q4-memory.json)

## Architecture selection

The deployment choice for Rift is the pinned BF16 model. Keep native low-precision GEMMs and the speculative verifier available through explicit experiment entry points. The near-2× NVFP4 prefill shows that the GPU can support the throughput target at this width. The 40-case likelihood and retrieval failures rule out that policy at the specified quality level. The tested speculative methods preserve the algorithm's target rule and have an economic advantage on copying. Their general-purpose requests leave the overall BF16 target out of reach. The independently measured serving results set a stronger performance reference for any future claim about practical inference speed.

The Phase VII contribution is a native Windows SM120 inference path and a controlled separation of large-shape Tensor Core speed, single-token dispatch economics, and downstream quality. The formats, scaling conventions, and rejection-and-correction algorithm follow established methods. The open research questions are whether an activation scheme can retain most of the long-prefill gain while passing likelihood gates, and whether a low-overhead BF16 verifier can use the runtime advantages visible in standalone serving.

All 118 tests passed, including six new tests covering native low-precision kernels, projection lease restoration, batched greedy verification, native cache rollback, prompt lookup and sampled correction.

## Reproduce on Sonion

Run GPU jobs serially. The draft model is the public BF16 `Qwen/Qwen2.5-0.5B-Instruct` at the revision above. The original target checkpoint remains at its existing path.

```powershell
$py = 'C:/Users/Eric Qin/rift-lab/.cross-layer-env/Scripts/python.exe'
$model = 'C:/Users/Eric Qin/rift-lab/models/qwen25-3b-instruct'
$draft = 'C:/Users/Eric Qin/rift-lab/models/qwen25-05b-instruct'
$archive = 'C:/Users/Eric Qin/rift-lab/longbench-f72191f.zip'
$out = 'experiments/sonion-phase7'
& $py -m rift.phase7_workloads --model $model --archive $archive
& $py -m rift.phase7_serving --model $model --output "$out-serving.json"
& $py -m rift.phase7_serving --model $model --archive $archive --output "$out-serving-quality.json"
& $py -m rift.phase7_probe --model $model --output "$out-probe.json"
& $py -m rift.phase7_quant --model $model --archive $archive --output "$out-quant-dev.json"
& $py -m rift.phase7_quant --model $model --archive $archive --development "$out-quant-dev.json" --output "$out-quant-heldout.json"
& $py -m rift.phase7_decode --model $model --archive $archive --draft $draft --output "$out-speculation.json"
& $py -m rift.phase7_decode --model $model --archive $archive --quant-development "$out-quant-dev.json" --quant-heldout "$out-quant-heldout.json" --output "$out-quant-decode.json"
& $py -m rift.phase7_decode --model $model --archive $archive --reference-audit --output "$out-reference-audit.json"
& $py -m unittest discover -s tests
```

For the standalone controls, use the `b12119` Windows CUDA release with the CUDA 13 runtime DLL directory on `PATH`. Convert the pinned local target with the same release's conversion script, its `gguf-py` package on `PYTHONPATH`, and the converter's dependencies. The model paths below refer to the local converted file and the exact installed Ollama blob.

```powershell
$root = 'C:/Users/Eric Qin/rift-lab/phase7-llama'
$server = "$root/bin/llama-server.exe"
$bf16 = "$root/qwen25-3b-pinned-bf16.gguf"
$q4 = 'C:/Users/Eric Qin/.ollama/models/blobs/sha256-5ee4f07cdb9beadbbb293e85803c569b01bd37ed059d2715faa7bb405f31caa6'
$env:PATH = 'C:/Users/Eric Qin/AppData/Local/Programs/Ollama/lib/ollama/cuda_v13;' + $env:PATH
& $py -m rift.phase7_llama --model $model --archive $archive --binary $server --gguf $bf16 --cache-type bf16 --output "$out-llama-bf16.json"
& $py -m rift.phase7_llama --model $model --archive $archive --binary $server --gguf $q4 --cache-type f16 --output "$out-llama-q4.json"
& $py -m rift.phase7_llama --model $model --archive $archive --binary $server --gguf $bf16 --cache-type bf16 --audit-only --output "$out-llama-bf16-memory.json"
& $py -m rift.phase7_llama --model $model --archive $archive --binary $server --gguf $q4 --cache-type f16 --audit-only --output "$out-llama-q4-memory.json"
```
