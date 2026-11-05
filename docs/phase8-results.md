# Phase VIII — BF16 decoding and quality-aware mixed precision

Phase VIII compares a Rift-native batch-one BF16 decoder with the pinned llama.cpp CUDA backend. It also compares same-source GGUF precision policies against the original PyTorch model and the BF16 GGUF. The deployment reference is Qwen2.5-3B-Instruct at `aa8e72537993ba99e69dfaafa59ed015b17504d1`.

## Experimental controls

Sonion ran Windows with an RTX 5060 Ti 16 GB, driver `610.88`, compute capability `12.0`, PyTorch `2.10.0+cu128`, Transformers `5.22.1`, and Triton for Windows `3.6.0.post26`. The native comparison uses llama.cpp `b12119` at `6f1e6543704bc5b080c7a98e7b6f707b31f6ed51`. The BF16 GGUF SHA-256 is `3d16c70dbda04383c48a09c5fb8ee0b4862676ef401d501c7339e7012736ff49`. [Pinned release](https://github.com/ggml-org/llama.cpp/releases/tag/b12119)

Fresh batch-one requests use the same frozen input IDs, BF16 cache, and checkpoint geometry. Fixed-output requests include the first greedy token and continue through any emitted EOS until their cap. Natural-EOS requests use the pinned Qwen generation config. Timings separate setup, the first request, prefill, TTFT, decode, and request wall time. The in-process llama.cpp C API records timing inside its worker, outside the Python JSON transport. The loopback HTTP experiment records a separate server request wall time.

The [split manifest](../experiments/sonion-phase8-splits.json) freezes 11 cases each for analysis, calibration, development, and validation and 48 held-out cases. The held-out set has 32 deterministic synthetic cases, 10 Qasper documents, and 6 MultiFieldQA documents. The synthetic tasks include factual QA, code tracing, arithmetic, policy instructions, exact constraints, retrieval, summarization, and an operator handoff. These samples support comparisons on their specific tasks. The short synthetic coding and arithmetic cases have limited coverage of general coding and reasoning. Document hashes exclude inputs used in Phases III–VII. Likelihood comparisons use up to 32 forced reference tokens and the full 151,936-token vocabulary.

The strict per-case budgets are mean forced KL ≤0.015 and reference NLL increase ≤0.05. The practical budgets are ≤0.08 KL, ≤0.25 NLL increase, at most 0.05 mean F1 decrease in each document domain, and zero losses of designated BF16-correct answers. Finalist selection uses development and validation. Held-out results use the frozen candidate file hashes.

## Decoder diagnosis

The first Torch profile measured median warmed native steps of 31.46 ms at 512 input tokens, 34.02 ms at 4,096, and 33.62 ms at 8,192. Each median came from three uninstrumented 12-step trials. The final synchronization accounted for roughly 1.5 ms of each entire 12-step trial. Host submission time includes concurrent GPU work and can include throttling as queued work backs up.

| Instrumented region | 512 tokens | 4,096 tokens | 8,192 tokens |
|---|---:|---:|---:|
| Q/K/V projections combined | 4.29 ms | 5.04 ms | 4.68 ms |
| Attention, RoPE, and attention dispatch remainder | 10.18 ms | 9.24 ms | 11.73 ms |
| Output projection | 1.93 ms | 1.62 ms | 1.84 ms |
| Gate and up projections | 9.61 ms | 8.99 ms | 9.20 ms |
| SiLU and multiply/FFN dispatch | 1.21 ms | 0.96 ms | 0.99 ms |
| Down projection | 4.55 ms | 4.55 ms | 4.75 ms |
| Normalization | 7.63 ms | 6.58 ms | 8.02 ms |
| K/V append | 1.39 ms | 1.40 ms | 1.71 ms |
| Logits | 1.46 ms | 1.53 ms | 1.49 ms |
| Device token selection | 0.008 ms | 0.007 ms | 0.007 ms |

CUPTI returned `CUPTI_ERROR_INVALID_DEVICE` on this Windows configuration. The table uses event spans from an instrumented single step. Host enqueue gaps can appear inside these intervals, and instrumentation increased full-step spans to 42–46 ms. The residual attention column includes RoPE and dispatch. Torch's CPU trace counts 253 linear calls, 73 RMSNorm reductions, 36 cuDNN attention calls, and 145 concatenations including dynamic K/V growth and RoPE. These are framework events. The available telemetry does not resolve a hardware kernel count or exact DRAM traffic. [Raw Torch profile](../experiments/sonion-phase8-torch-profile.json)

The BF16 cache holds 36 KiB per input token across the 36 layers. At 8,192 tokens, concatenating it can read and rewrite about 576 MiB per decode step before attention reads the cache. This estimate uses the logical tensors and assumes a full copy. Static append writes the new 36 KiB. On the host, PyTorch 2.10's standard cuDNN SDPA plan key also includes exact tensor dimensions and strides. New K/V lengths can trigger execution-plan construction. Warm fixed-shape experiments include a complete first pass through their decode positions so this cost is visible in the cold data and separate from repeated requests. [PyTorch 2.10 cuDNN attention implementation](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cudnn/MHA.cpp#L1341-L1382)

A five-second nonblocking CPU stack sample taken during the long Torch warmup found 47 of 49 samples in `sdpa_attention_forward`. The sampled stack stops at the Python-to-native SDPA call. The profiler locates the warmup stall in that call, and the source identifies plan construction on cache misses as a plausible cause. The sample does not instrument the cuDNN planner itself. [Warmup stacks](../experiments/sonion-phase8-torch-warmup-stack.txt)

The pinned GGML Qwen2 graph creates attention and SwiGLU operations from the same logical projections. Its CUDA dispatcher includes the narrow BF16 `MMVF` matvec path, quantized `MMVQ`, matched gate/up/GLU fusion, RMSNorm/weight multiplication fusion, and eligible RoPE/cache-write fusions. These are source-level dispatch paths with shape and consumer constraints. Qwen2 uses rotary embeddings on Q/K and preallocated cache rows. Its weights stay resident in CUDA buffers during generation. The C API exposes graph reuse counters and synchronized evaluation times. It copies requested FP32 logits to a pinned host output buffer before the greedy sampler consumes them. The sampler interval can therefore include waiting for GPU evaluation and the logits copy. [Qwen2 graph](https://github.com/ggml-org/llama.cpp/blob/6f1e6543704bc5b080c7a98e7b6f707b31f6ed51/src/models/qwen2.cpp), [CUDA dispatcher](https://github.com/ggml-org/llama.cpp/blob/6f1e6543704bc5b080c7a98e7b6f707b31f6ed51/ggml/src/ggml-cuda/ggml-cuda.cu), [context and output transfer](https://github.com/ggml-org/llama.cpp/blob/6f1e6543704bc5b080c7a98e7b6f707b31f6ed51/src/llama-context.cpp)

The 6.17 GB BF16 weight payload and NVIDIA's rated 448 GB/s imply about 13.8 ms to stream one full model equivalent from DRAM at rated bandwidth. Actual traffic includes K/V and activations and can benefit from caching. This roofline is a useful scale comparison for batch-one execution. [NVIDIA RTX 5060 Ti specifications](https://www.nvidia.com/en-gb/geforce/graphics-cards/50-series/rtx-5060-family/)

The fully offloaded GGML control reached median 56.47, 54.39, and 53.37 decode tokens/s at 512, 4,096, and 8,192 input tokens. With CUDA Graphs disabled, the corresponding medians were 51.91, 48.52, and 45.40 tokens/s. Each toggle used a fresh process and three warmed 64-token requests per length. Graph capture helped more at longer context and explained part of the gap. [Graphs enabled](../experiments/sonion-phase8-ggml-graphs-on.json), [graphs disabled](../experiments/sonion-phase8-ggml-graphs-off.json)

With CUDA Graphs enabled and CUDA fusion disabled, the medians were 56.78, 54.17, and 51.39 tokens/s. Fusion had a smaller measured effect than graph capture in these process launches. The source exposes several eligible fusion rules, and this toggle does not resolve how many individual rules ran for this checkpoint. [Fusion disabled](../experiments/sonion-phase8-ggml-fusion-off.json)

An explicit-sync diagnostic split out the wait before sampling. At those lengths, the synchronized waits were 15.87, 17.25, and 17.81 ms per decode step. Greedy sampling after synchronization took 0.67, 0.82, and 0.67 ms per token. That wait spans device execution and synchronization. Native evaluation counters cover overlapping work and the GGML reuse counter counts the reused compute graph, so neither counter gives a separate CUDA Graph replay time. The initial offload smoke was discarded after its allocation log showed CPU-resident weights. The validated control checks both CUDA weights and the BF16 CUDA cache before timing.

The separate BF16 `llama-server` probe streamed two natural-EOS validation cases over loopback. The median client wall time beyond the server's reported prefill and prediction intervals was 3.02 ms for code tracing and 14.63 ms for the longer summary. The residual includes server scheduling, serialization, network transport, and client receipt. These runs were local and unloaded by other inference requests. They do not establish a network-wide or concurrent serving overhead. [Raw HTTP runs](../experiments/sonion-phase8-transport.json)

## Rift's BF16 decoder

The opt-in decoder keeps the same Phase VI prefill and original weights. A preallocated BF16 K/V workspace receives the fresh prompt cache. Each single-token step writes one position, computes rotary embeddings for that position, and uses a two-pass Triton grouped-query attention over valid cache tiles. A device position controls both the write and the mask. RMSNorm preserves Qwen's BF16 cast before weight multiplication. Greedy argmax, cache position, and output ID accumulation remain on the GPU for fixed-output replay. Natural-EOS requests synchronize to check the token after each step. The static eager control runs the same decode operations without graph replay.

The graph is captured once for a bounded cache capacity and reused serially across requests. Replay resets the position and copies the current prompt cache. The causality test overwrites inactive cache rows with NaNs, then verifies the same short request reproduces its earlier output after a longer intervening request. The benchmark reports graph setup, prompt cache copy within decode time, allocator peaks, and output copy time separately. [Decoder](../rift/phase8_graph.py), [dense GQA kernel](../rift/kernels/decode_attention.py), [regression tests](../tests/test_phase8.py)

The projection microbenchmark rotates through 12 original FFN weight sets, larger than the GPU's last-level cache, and uses CUDA Graphs for every arm. Each number is the median of five trials, with eight replays per trial.

| One-token projection arm | CUDA time for 12 layers | Effective weight GB/s |
|---|---:|---:|
| PyTorch gate linear | 1.376 ms | 393.2 |
| PyTorch gate `mv` | 1.382 ms | 391.4 |
| Triton gate GEMV | 1.438 ms | 376.3 |
| PyTorch gate/up and SwiGLU | 2.810 ms | 385.1 |
| Triton fused gate/up/SwiGLU | 2.787 ms | 388.2 |
| PyTorch full FFN | 4.342 ms | 373.9 |
| Triton fused gate/up/SwiGLU with PyTorch down | 4.309 ms | 376.7 |

PyTorch's batch-one gate projection already moved the logical equivalent of 88% of rated peak memory bandwidth in this test. The measured fused full FFN improvement was under 1%, with a maximum absolute BF16 output difference of 0.0625 across the sampled inputs and layers. Rift's graph decoder retains the stock projections. The effective bandwidth is calculated from logical weights and CUDA events. It includes relevant compute and launch overhead. [Raw rotating-weight results](../experiments/sonion-phase8-gemv.json)

### Matched BF16 results

Two fresh process rounds used reversed engine order and randomized request order within each round. Each input used the longest scheduled continuation during warmup to populate all shorter positions for that same input. The following rows are medians across both launches. Decode throughput excludes the first token and request time includes prefill and output collection. [Paired estimates](../experiments/sonion-phase8-bf16-paired.json), [raw trials](../experiments/sonion-phase8-bf16-timing)

| Input / output tokens | Torch decode tok/s | Rift graph tok/s | GGUF BF16 tok/s | Torch request | Rift graph request | GGUF BF16 request |
|---|---:|---:|---:|---:|---:|---:|
| 512 / 128 | 30.79 | 59.07 | 57.89 | 4.20 s | 2.23 s | 2.28 s |
| 2,048 / 256 | 32.69 | 58.43 | 57.77 | 8.09 s | 4.65 s | 4.76 s |
| 4,096 / 128 | 31.66 | 57.84 | 55.10 | 4.64 s | 2.80 s | 3.01 s |
| 8,192 / 256 | 32.21 | 56.52 | 52.32 | 9.29 s | 5.84 s | 6.38 s |
| 512 / 32 | 31.62 | 58.99 | 58.48 | 1.06 s | 0.61 s | 0.61 s |
| 512 / 256 | 31.55 | 59.02 | 58.96 | 8.17 s | 4.40 s | 4.42 s |
| 512 / 512 | 32.93 | 58.88 | 57.52 | 15.61 s | 8.76 s | 8.97 s |
| 512 / 1,024 | 31.07 | 58.78 | 58.57 | 33.07 s | 17.48 s | 17.57 s |

Rift graph speedups over Torch were 1.847× in decode (paired bootstrap 95% interval 1.777–1.903) and 1.767× per request (1.671–1.871). Against GGUF BF16, they were 1.017× in decode (1.002–1.051) and 1.023× per request (1.004–1.072). The strongest end-to-end gains were 1.076× at 4,096/128 and 1.093× at 8,192/256. The 512/1,024 estimate was 1.005× and its two paired ratios ranged from 0.969 to 1.041. This closes the earlier roughly 2× BF16 decode gap in these trials. Two process launches give limited information about between-launch variation. The intervals resample matched prompts and rounds and should be interpreted within that design.

Graph TTFT was 80.3, 283.1, 604.5, and 1,325.0 ms on the four primary shapes. GGUF BF16 measured 86.9, 336.9, 706.9, and 1,503.9 ms. The natural code-tracing request emitted four tokens in each engine and took 200 ms with the graph, 256 ms with Torch, and 250 ms with GGUF BF16. Summary request times were 923, 1,624, and 923 ms, with an engine-dependent EOS count on one round. Natural requests are separate from the fixed-work speedup.

Graph capture added 2.34–2.46 seconds of setup. The 8,448-position graph reserves 297 MiB of BF16 cache. Across fixed and natural requests, peak Torch allocator use was 6.47 GiB for native and 6.77 GiB for graph (6.70 and 7.07 GiB reserved). GGUF BF16 logged 5,886 MiB of CUDA model weights, 576 MiB of BF16 K/V at its 16,384-position capacity, and 329 MiB of CUDA compute buffer. These are runtime reservations, while the Torch peak includes live tensors and can vary by shape. The second launch's full suite warmup took 645 seconds for Torch, 35 seconds for the graph, and 35 seconds for GGUF BF16. On that launch's first 8,192/256 request, the three times were 98.94, 6.85, and 7.11 seconds. Warm Torch timings above exclude the first-seen plan cost.

Two supplemental static eager launches used the same four primary shapes and seeds. They reuse the matching Torch and graph rows from the primary run. The static bundle alone reached 41.71–45.52 tok/s and a paired 1.381× decode gain over Torch (1.295–1.478). Replay of the same static step added 1.309× (1.291–1.360). The eager static bundle changes cache append, attention, and normalization together. Its effect cannot be assigned to any one of those changes. The added replay gain isolates framework submission and execution scheduling for the same operations. [Static trials](../experiments/sonion-phase8-static-timing), [paired static comparisons](../experiments/sonion-phase8-static-comparison.json)

A separate 32-step dispatch diagnostic reproduced the cold cost. cuDNN averaged 353–366 ms per step on first-seen decode lengths and 30.3–30.4 ms once warmed. Default SDPA selected the math implementation and reached 38.1–44.7 ms warmed. Keeping cuDNN in the primary baseline uses the faster warmed stock configuration. [SDPA dispatch diagnostic](../experiments/sonion-phase8-torch-sdpa.json)

### BF16 graph quality

| Split | Cases | Mean / worst forced KL | Worst NLL increase | Strict breaches | Practical gate | Greedy changes |
|---|---:|---:|---:|---:|---|---:|
| Validation | 11 | 0.00051 / 0.00321 | 0.0453 | 0 | Pass | 1 |
| Held out | 48 | 0.00052 / 0.00512 | 0.0568 | 2 | Pass | 4 |

The held-out graph preserved all 13 designated correct BF16 answers and both document-domain mean F1 scores. Its strict breaches were `coding/2` and `coding/3` with NLL increases of 0.0518 and 0.0568. Both were already incorrect under Torch. Against a separate native one-token-at-a-time reference, the first case's NLL change was −0.0151 and the second case remained +0.0568. The worst held-out forced KL against that sequential reference was 0.00450. The largest relative hidden-state MSE over held-out steps was 0.00379. The arithmetic and cache layout changes preserve the model and BF16 storage while allowing small numerical differences. [Raw graph logits and task diagnostics](../experiments/sonion-phase8-graph-quality.json.gz)

## Same-source quantization controls

| Preset | Tensor bits per weight | File bytes |
|---|---:|---:|
| Q8_0 | 8.5018 | 3,285,475,968 |
| Q6_K | 6.5645 | 2,538,158,720 |
| Q5_K_M | 5.7522 | 2,224,814,720 |
| Q4_K_M | 4.9876 | 1,929,902,720 |

The standard presets have their upstream per-tensor mixtures. The inventory uses the aggregate size of all packed tensor payloads divided by logical parameters, with GGUF headers excluded from the bits-per-weight calculation. Every matrix-assisted model comes from the same BF16 source and the same importance matrix. `llama-imatrix` processed 40 consecutive 512-token chunks from the 11-case calibration corpus in 36.1 seconds including setup. The cap consumed the first 20,480 tokens and truncated the tail of the final document. The corpus includes code, instructions, reasoning, retrieval, and real long documents. The matrix changed 252 tensor payloads each in Q6_K, Q5_K_M, and Q4_K_M. The Q8_0 payload was identical for all 434 tensors, while the GGUF metadata and file hashes differed. [Preset tensor inventories](../experiments/sonion-phase8-gguf-base.json), [matrix-assisted inventories](../experiments/sonion-phase8-gguf-imatrix.json), [calibration provenance](../experiments/sonion-phase8-calibration.json)

The pinned GGML batch-one quantized path packs model weights once. The narrow CUDA path quantizes live activations to Q8_1, then selects the dot product for each stored weight type. Scales and unpacking are consumed within the vector kernel. For larger token batches, the dispatcher can select different matrix multiplication routes. Phase VII's native NVFP4 path instead uses live FP4 activation conversion and Blackwell block-scaled matmul. The two paths have different conversion, layout, and launch costs. [MMVQ and Q8_1 dispatch](https://github.com/ggml-org/llama.cpp/blob/6f1e6543704bc5b080c7a98e7b6f707b31f6ed51/ggml/src/ggml-cuda/mmvq.cu), [Phase VII NVFP4 results](phase7-results.md)

## Tensor sensitivity and allocation

The analysis measures relative weight MSE for all 253 quantizable matrices across the four presets. It also intervenes on one matrix at a time by dequantizing its actual Q4_K_M payload into the original Torch BF16 parameter and restoring that parameter after each intervention. The 43 interventions cover Q, K, V, attention output, FFN gate/up/down at layers 0, 7, 14, 21, 28, and 35, and the tied embedding and language-model head. The four prompts in each of the analysis and development subsets cover factual QA, code tracing, arithmetic, and Qasper. Original BF16 and dequantized tensors were checked for compatible layout before each substitution. The per-matrix cost table records logical projection MACs and a one-pass weight-stream estimate at rated bandwidth. Whole-model timing measures the cost of the actual packed kernels.

| Single-tensor ranking | Analysis/development Spearman | Top-10 overlap |
|---|---:|---:|
| Mean forced KL | 0.71 | 5/10 |
| Mean signed NLL increase | −0.19 | 2/10 |
| Mean absolute NLL change | 0.34 | 2/10 |
| Mean KL + 0.1 × absolute NLL change | 0.62 | 4/10 |

The largest analysis mean KL came from layer 7 FFN down (0.0171), layer 14 FFN gate (0.0163), and layer 0 attention V (0.0132). Those values dropped to 0.0041, 0.0031, and 0.0031 on the development inputs. Layer 7 FFN up was more stable at 0.0079 and 0.0078. The rankings show useful family and depth differences alongside sizable input dependence. The interventions perturb one weight matrix in an otherwise BF16 model, so their effects can differ from the joint errors of quantizing all layers. [Raw per-case sensitivity](../experiments/sonion-phase8-sensitivity.json.gz)

The schedule scales each matrix's predicted improvement in relative weight MSE by a measured sensitivity-per-MSE coefficient. It interpolates within projection families between sampled layers and ranks positive benefit per added packed byte. It upgrades Q4_K_M toward the Q5_K_M byte budget and Q5_K_M toward the Q6_K budget. A seeded random allocation uses the same Q4_K_M base and byte budget. Every matrix type in each mixed file is checked against the requested layout, including original preset types on untouched matrices. The allocation uses analysis metrics only. Development and validation grade the resulting full models.

The Q4-based schedule upgraded 151 matrices to Q6_K and 18 to Q8_0, reaching 5.7505 bits per weight against Q5_K_M's 5.7522. The Q5-based schedule upgraded 193 matrices to Q6_K and 30 to Q8_0, reaching 6.5617 against Q6_K's 6.5645. [Verified mixed tensor inventories](../experiments/sonion-phase8-gguf-mixed.json)

The random Q4-based control upgraded 63 matrices and reached 5.7521 bits per weight. The two ranked builds and the random control took 49.2, 50.6, and 48.2 seconds to quantize. Each final file is within 0.05% of its designated preset's file size.

## Preset development and validation

The table shows numerical breach counts out of 11 cases per split and the number of designated BF16-correct answers lost in validation. The practical gate also considers per-domain F1. [Per-case quality files](../experiments/sonion-phase8-quality), [original BF16 repeat files](../experiments/sonion-phase8-bf16-teacher.json.gz)

| Arm | Strict development / validation | Practical numerical development / validation | Validation correct answers lost |
|---|---:|---:|---:|
| GGUF BF16 | 0 / 1 | 0 / 0 | 0 |
| Q8_0 | 3 / 4 | 1 / 1 | 0 |
| Q8_0 with matrix | 3 / 4 | 1 / 1 | 0 |
| Q6_K | 4 / 7 | 1 / 2 | 0 |
| Q6_K with matrix | 5 / 5 | 1 / 2 | 0 |
| Q5_K_M | 6 / 7 | 2 / 3 | 0 |
| Q5_K_M with matrix | 7 / 7 | 3 / 4 | 0 |
| Q4_K_M | 9 / 10 | 8 / 7 | 1 |
| Q4_K_M with matrix | 8 / 8 | 3 / 4 | 0 |
| Sensitivity-ranked Q4 mix | 8 / 8 | 4 / 5 | 1 |
| Sensitivity-ranked Q5 mix | 5 / 6 | 1 / 2 | 0 |
| Size-matched random Q4 mix | 9 / 10 | 4 / 7 | 0 |

The importance matrix helped Q4_K_M on practical numerical breach count and restored one designated validation answer. It also raised Q4_K_M's worst validation reference NLL increase from 0.32 to 2.74. The two Q8_0 payloads gave identical quality rows in both splits. Q8_0 increased NLL by 0.666 on the development policy case while preserving its answer. The change was 0.697 against the same-engine BF16 GGUF, so the outlier persists after controlling for runtime drift.

The ranked Q4 mix reduced mean validation KL from 0.3581 for the random allocation to 0.1215. Q5_K_M at the same size had mean validation KL of 0.1381 and fewer practical breaches. The ranked Q4 mix also lost a designated correct validation answer. The ranked Q5 mix and Q6_K had the same practical numerical breach counts, while the mix's worst development NLL increase was higher (0.748 versus 0.520). Neither ranked policy cleared both selection splits.

The repeat control generated a second answer and forced continuation for one case per domain per split. Repeated Torch BF16 produced two changed greedy answers in calibration and zero in the other four splits. Those two cases retained identical forced logits at the measured reference positions. This is evidence for measuring forced likelihood and greedy text separately.

## Quantized request performance

The 12 GGUF arms ran in two fresh process rounds with reversed order, matching BF16 K/V, 16,384 context capacity, and the four primary fixed workloads. Request time is the median of the four shape medians. The speedup column uses paired request times and resamples shape and round. Its estimate can differ from the ratio of aggregate medians. [Raw quantized timings](../experiments/sonion-phase8-quant-timing), [paired comparisons](../experiments/sonion-phase8-quant-paired.json)

| GGUF arm | Decode tok/s | Request median | Paired request speedup over BF16 [95%] | CUDA weights |
|---|---:|---:|---:|---:|
| BF16 | 59.3 | 3.716 s | 1.000× | 5,886 MiB |
| Q8_0 | 98.6 | 2.288 s | 1.614× [1.542, 1.673] | 3,128 MiB |
| Q8_0 with matrix | 98.5 | 2.291 s | 1.613× [1.545, 1.678] | 3,128 MiB |
| Q6_K | 119.1 | 2.055 s | 1.787× [1.620, 1.987] | 2,415 MiB |
| Q6_K with matrix | 118.9 | 2.058 s | 1.784× [1.629, 1.978] | 2,415 MiB |
| Q5_K_M | 130.6 | 1.854 s | 1.981× [1.792, 2.166] | 2,116 MiB |
| Q5_K_M with matrix | 130.0 | 1.860 s | 1.974× [1.787, 2.206] | 2,116 MiB |
| Q4_K_M | 141.0 | 1.745 s | 2.103× [1.875, 2.401] | 1,835 MiB |
| Q4_K_M with matrix | 141.0 | 1.742 s | 2.105× [1.872, 2.392] | 1,835 MiB |
| Sensitivity-ranked Q4 mix | 128.5 | 1.918 s | 1.913× [1.721, 2.157] | 2,115 MiB |
| Sensitivity-ranked Q5 mix | 118.1 | 2.053 s | 1.789× [1.640, 1.973] | 2,414 MiB |
| Size-matched random Q4 mix | 128.2 | 1.902 s | 1.929× [1.738, 2.154] | 2,116 MiB |

Every arm logged a 576 MiB BF16 K/V buffer and a 329 MiB CUDA compute reservation. An effective weight-stream calculation gives about 366 GB/s for BF16, 323 GB/s for Q8_0, and 271 GB/s for Q4_K_M. Packed kernels complete more tokens while moving fewer bytes per token. Their lower logical bandwidth is consistent with unpacking and scale arithmetic, although the available Windows telemetry does not measure hardware traffic or attribute the remaining cost among kernels. Unlike the native Phase VII NVFP4 path that reached roughly 14–15 tok/s, GGML's narrow packed dot products retained the throughput benefit at batch one. The engines differ in activation format, dispatch, and cache implementation, so this historical NVFP4 comparison cannot isolate the effect of quantization format alone. [Phase VII low-precision profiles](phase7-results.md)

Prefill throughput and TTFT are shown below as tokens/s and milliseconds in each cell. BF16 rows use the BF16 comparison block. The GGUF precision rows use the quantization block. Q8_0 delivered the fastest prefill among these arms, while Q4_K_M led sustained decoding.

| Backend | 512 input | 2,048 input | 4,096 input | 8,192 input |
|---|---:|---:|---:|---:|
| Rift Phase VI Torch BF16 | 6,439 / 79.7 | 7,172 / 285.8 | 6,557 / 627.2 | 5,978 / 1,372.8 |
| Rift BF16 graph | 6,392 / 80.3 | 7,239 / 283.1 | 6,778 / 604.5 | 6,183 / 1,325.0 |
| llama.cpp BF16 | 5,934 / 86.9 | 6,092 / 336.9 | 5,801 / 706.9 | 5,450 / 1,503.9 |
| Q8_0 | 8,826 / 58.7 | 8,731 / 235.3 | 8,351 / 491.2 | 7,658 / 1,070.5 |
| Q6_K | 6,917 / 74.6 | 6,860 / 299.1 | 6,635 / 618.0 | 6,179 / 1,326.4 |
| Q5_K_M | 7,925 / 65.4 | 7,881 / 260.6 | 7,591 / 540.3 | 6,992 / 1,172.3 |
| Q4_K_M | 7,996 / 64.7 | 7,915 / 259.4 | 7,650 / 536.0 | 7,053 / 1,162.2 |
| Ranked Q4 mix | 7,167 / 72.1 | 7,145 / 287.3 | 6,903 / 594.1 | 6,411 / 1,278.5 |
| Ranked Q5 mix | 7,075 / 73.0 | 7,045 / 291.4 | 6,834 / 599.9 | 6,348 / 1,291.2 |

The candidate schedules and model hashes were frozen after both selection splits and the paired timing sweep. BF16 GGUF was the only arm eligible under the practical gate. All 12 frozen arms were then scored on the held-out split as fixed comparisons. [Frozen selection](../experiments/sonion-phase8-finalists.json)

### Sustained quantized decode

The supplemental 512-input sustained run used a fresh process for each arm and one warmed trial per cap. The primary paired intervals above remain the comparison for repeated runs. In this supplemental launch, BF16 GGUF reached 61.3 tok/s for 1,024 outputs, above its primary paired median and consistent with a near-parity short-context result for Rift's graph. Q4_K_M reached 150.4 tok/s at 1,024 outputs. Q6_K's larger variation across caps warrants using the paired results for precision comparisons. The ranked mixes ran in a separate supplemental block. [Raw sustained preset runs](../experiments/sonion-phase8-quant-sustained), [raw sustained mixed runs](../experiments/sonion-phase8-mixed-sustained)

| Backend | 32 outputs | 128 outputs | 256 outputs | 512 outputs | 1,024 outputs |
|---|---:|---:|---:|---:|---:|
| BF16 GGUF | 61.1 | 61.3 | 61.4 | 61.3 | 61.3 |
| Q8_0 | 103.8 | 104.0 | 104.0 | 102.8 | 103.7 |
| Q6_K | 103.6 | 114.5 | 117.5 | 101.0 | 110.1 |
| Q5_K_M | 140.1 | 140.0 | 140.9 | 139.6 | 135.5 |
| Q4_K_M | 149.0 | 153.3 | 153.2 | 152.4 | 150.4 |
| Ranked Q4 mix | 133.3 | 137.3 | 138.7 | 137.0 | 136.2 |
| Ranked Q5 mix | 128.4 | 127.7 | 127.1 | 128.1 | 126.7 |

### Memory audit

The isolated memory audit sampled device-wide GPU use at roughly 100 ms during one warmed 8,192/256 request per arm. Windows desktop allocations contribute to the sampled peaks, and short transients can fall between samples. The engine buffers and Torch allocator counters give separate allocation-level measurements. [Raw memory samples](../experiments/sonion-phase8-memory.json)

| Backend | Device-wide sampled peak | Increase over pre-load device reading |
|---|---:|---:|
| BF16 GGUF | 9,520 MiB | 6,957 MiB |
| Q8_0 | 6,740 MiB | 4,205 MiB |
| Q6_K | 6,060 MiB | 3,491 MiB |
| Q5_K_M | 5,777 MiB | 3,177 MiB |
| Q4_K_M | 5,503 MiB | 2,889 MiB |
| Ranked Q4 mix | 5,820 MiB | 3,191 MiB |
| Ranked Q5 mix | 6,128 MiB | 3,469 MiB |

At the same shape, Rift's eager static and graph workspaces added 297.3 and 305.7 MiB of live allocator memory after model load, including 297 MiB of BF16 cache each. The graph added 8.4 MiB of live allocations over eager static in this audit. Both peaked near 6.77 GiB of Torch allocations during the request. Their sampled whole-device peaks were 9,846 and 9,889 MiB respectively.

## Held-out speed and quality frontier

The table joins primary fixed-work timing with quality on the 48 new cases. The Rift rows use the matched BF16 launches. The GGUF rows use the separate paired quantization launches. Compare each speedup within its paired block. The full frontier also includes per-shape prefill throughput, TTFT, decode, and allocations. [Machine-readable frontier](../experiments/sonion-phase8-frontier.json), [per-case likelihood and output](../experiments/sonion-phase8-quality)

| Backend | Primary request | Mean / worst forced KL | Worst NLL increase | Strict / practical numerical breaches | Correct lost / greedy changed | Qasper / MultiFieldQA F1 |
|---|---:|---:|---:|---:|---:|---:|
| Rift Phase VI Torch BF16 | 6.364 s | reference | reference | 0 / 0 | 0 / 0 | .229 / .358 |
| Rift BF16 graph | 3.724 s | .00052 / .00512 | .0568 | 2 / 0 | 0 / 4 | .229 / .358 |
| llama.cpp BF16 | 3.716 s | .0040 / .0598 | .0808 | 5 / 0 | 0 / 10 | .235 / .349 |
| Q8_0 | 2.288 s | .0115 / .0922 | .7226 | 16 / 4 | 0 / 16 | .265 / .381 |
| Q8_0 with matrix | 2.291 s | .0115 / .0922 | .7226 | 16 / 4 | 0 / 16 | .265 / .381 |
| Q6_K | 2.055 s | .0324 / .4088 | 1.4105 | 26 / 10 | 0 / 17 | .226 / .383 |
| Q6_K with matrix | 2.058 s | .0198 / .1267 | 1.1776 | 27 / 10 | 0 / 17 | .275 / .347 |
| Q5_K_M | 1.854 s | .0690 / .4716 | 1.3530 | 32 / 15 | 0 / 25 | .243 / .419 |
| Q5_K_M with matrix | 1.860 s | .0460 / .5504 | .8082 | 29 / 16 | 1 / 20 | .160 / .368 |
| Q4_K_M | 1.745 s | .1927 / 1.5702 | 1.7348 | 38 / 27 | 0 / 28 | .295 / .440 |
| Q4_K_M with matrix | 1.742 s | .1456 / 1.3238 | 1.4409 | 37 / 17 | 2 / 27 | .185 / .336 |
| Sensitivity-ranked Q4 mix | 1.918 s | .0802 / .7646 | .7569 | 35 / 14 | 0 / 24 | .237 / .375 |
| Sensitivity-ranked Q5 mix | 2.053 s | .0276 / .1941 | 1.4867 | 25 / 10 | 0 / 21 | .254 / .368 |
| Size-matched random Q4 mix | 1.902 s | .1512 / .7403 | .9447 | 36 / 28 | 0 / 24 | .214 / .397 |

For request latency against worst KL, the GGUF frontier moves from calibrated Q4_K_M through Q5_K_M, the ranked Q5 mix, calibrated Q6_K, Q8_0, and BF16. For latency against worst NLL it moves through calibrated Q4_K_M, Q5_K_M, calibrated Q5_K_M, the ranked Q4 mix, Q8_0, and BF16. These describe tradeoffs on single quality axes. The practical deployment gate additionally requires preservation of designated answers and document-domain F1. The quantized configurations remained ineligible. Q8_0 had the fewest practical numerical breaches among quantized arms, and its worst held-out NLL increase was 0.723 on `policy/3`. Identical Q8_0 weight payloads produced identical quality on all three scored splits.

The largest held-out first-token KL was 0 for the graph, 0.1196 for BF16 GGUF, 0.1844 for Q8_0, and 1.9648 for Q4_K_M. The graph shares the exact original prefill. The gate uses mean forced KL per case, and the first-token values provide a separate view of prompt-end drift.

The ranked Q4 mix improved mean KL over the same-size random allocation and halved its practical breach count, from 28 to 14. Against Q5_K_M at similar size, it reduced worst NLL from 1.353 to 0.757 but raised worst KL from 0.472 to 0.765 and took longer. The ranked Q5 mix lowered worst KL versus Q6_K from 0.409 to 0.194 with similar runtime, but both had 10 practical breaches and the mix had higher worst NLL. The allocation method showed a benefit over one random control with no consistent quality advantage over the presets.

The original BF16 model and graph solved 4/4 exact constraint, distant retrieval, and short factual cases. Both got 0/4 on each of the synthetic coding, arithmetic, and policy domains. BF16 GGUF improved code tracing to 1/4 and matched the other exact counts. Q6_K reached 1/4 on coding and arithmetic. Calibrated Q4_K_M lost one synthetic retrieval answer and the Qasper exact answer for `db4afd55783aaf6d069c5228152492cf0804e9cf310cb238`. That Qasper case also regressed under calibrated Q5_K_M. Summary phrase coverage was 1.00 for both BF16 backends and the graph, .92 for uncalibrated Q5_K_M and the ranked Q4 mix, and .75 for uncalibrated Q4_K_M. Long-form phrase coverage was 1.00 for these arms. Four synthetic prompts per domain and zero original correct answers in three domains limit what their exact scores can establish. The per-token likelihood and document comparisons provide additional quality evidence within this sample.

## Deployment decision

Keep the original Torch BF16 path as the strict reference and default. The graph decoder is the strongest Rift-native opt-in for the tested batch-one workload under the practical quality budget. It reaches BF16 llama.cpp parity, improves longer fixed requests, and preserves all designated answers in the held-out split. The two strict NLL breaches and the limited coding and reasoning sample warrant retaining the original path for workloads that require the stricter budget. The graph prototype targets this Qwen2 geometry on CUDA and owns a serial, bounded request workspace.

The BF16 GGUF is a viable upstream serving option under the same practical gate. It retains the option to use the tested server interface and has a smaller setup burden on this host. Its held-out numerical drift is larger than Rift's graph path in this study. The faster quantized arms remain experimental. Q8_0 is the closest measured quantized quality point, while the mixed and importance-matrix policies expose narrower tradeoffs that fail the predefined gate. Quantized timing gains come from the upstream CUDA kernels and packing. The study leaves BF16 graph execution and upstream quantized execution as separate paths.

The main remaining measurement limits are two fresh timing launches per arm, a single Windows GPU, synthetic task coverage, and unavailable CUPTI kernel counters. The source inspection and controlled toggles support dispatch, planning, and cache movement as major contributors to the earlier BF16 gap. They leave exact kernel counts, DRAM traffic, and performance under concurrent serving open.

## Reproduction

Run from the repository root. Use the original checkpoint, LongBench archive, and BF16 conversion described in the [Phase VII reproduction instructions](phase7-results.md#reproduce-on-sonion). Supply the pinned llama.cpp `gguf-py` source directory on `PYTHONPATH` and the CUDA 13 runtime directory on `PATH`. The benchmark C ABI verifies both `llama.dll` and `ggml-cuda.dll` and checks that weights and cache actually reside on CUDA0. The Torch and native engine processes use separate OpenMP runtimes.

```powershell
$lab = 'C:/Users/Eric Qin/rift-lab/phase8'
$root = 'C:/Users/Eric Qin/rift-lab/phase7-llama'
$cuda = 'C:/Users/Eric Qin/AppData/Local/Programs/Ollama/lib/ollama/cuda_v13'
$py = 'C:/Users/Eric Qin/rift-lab/.cross-layer-env/Scripts/python.exe'
$model = 'C:/Users/Eric Qin/rift-lab/models/qwen25-3b-instruct'
$archive = 'C:/Users/Eric Qin/rift-lab/longbench-f72191f.zip'
$bf16 = "$root/qwen25-3b-pinned-bf16.gguf"
$common = @('--model', $model, '--archive', $archive)
$vendor = @('--binary-dir', "$root/bin", '--cuda-dir', $cuda, '--bf16', $bf16, '--models', "$lab/models")
$references = @('--references', "$lab/references", '--teachers', $lab, '--llama-references', "$lab/llama-references")
$env:PATH = "$root/bin;$cuda;" + $env:PATH
$env:PYTHONPATH = "$root/git-source/gguf-py"
New-Item -ItemType Directory -Force $lab | Out-Null

& $py -m rift.phase8_data @common --token-output "$lab/tokens.json.gz" --calibration-output "$lab/calibration.txt"
& "$root/bin/llama-imatrix.exe" -m $bf16 -f "$lab/calibration.txt" -o "$lab/imatrix.gguf" -ngl 99 -c 512 -b 512 -ub 512 -t 8 --chunks 40
& $py -m rift.phase8_quantize --binary "$root/bin/llama-quantize.exe" --source $bf16 --directory "$lab/models" --output "$lab/presets.json"
& $py -m rift.phase8_quantize --binary "$root/bin/llama-quantize.exe" --source $bf16 --directory "$lab/models" --imatrix "$lab/imatrix.gguf" --output "$lab/imatrix-presets.json"
& $py -m rift.phase8_sensitivity @common --source $bf16 --directory "$lab/models" --output "$lab/sensitivity.json"
& $py -m rift.phase8_schedule --binary "$root/bin/llama-quantize.exe" --source $bf16 --directory "$lab/models" --controls "$lab/presets.json" --sensitivity "$lab/sensitivity.json" --output "$lab/mixed.json"

& $py -m rift.phase8_profile --model $model --output "$lab/torch-profile.json"
& $py -m rift.phase8_profile --model $model --dispatch-ablation --lengths 512 4096 --output "$lab/torch-sdpa.json"
& $py -m rift.phase8_ggml_probe --model $model --binary-dir "$root/bin" --cuda-dir $cuda --gguf $bf16 --output "$lab/graphs-on.json"
& $py -m rift.phase8_ggml_probe --model $model --binary-dir "$root/bin" --cuda-dir $cuda --gguf $bf16 --no-graphs --output "$lab/graphs-off.json"
& $py -m rift.phase8_ggml_probe --model $model --binary-dir "$root/bin" --cuda-dir $cuda --gguf $bf16 --no-fusion --output "$lab/fusion-off.json"
& $py -m rift.phase8_gemv @common --output "$lab/gemv.json"
& $py -m rift.phase8_transport @common --binary "$root/bin/llama-server.exe" --cuda-dir $cuda --gguf $bf16 --output "$lab/transport.json"

foreach ($split in 'analysis','calibration','development','validation','heldout') {
    & $py -m rift.phase8_quality @common --split $split --references "$lab/references" --repeat --output "$lab/teacher-$split.json"
}
$arms = @('llama-bf16', 'q8_0', 'q6_k', 'q5_k_m', 'q4_k_m', 'q8_0-imatrix', 'q6_k-imatrix', 'q5_k_m-imatrix', 'q4_k_m-imatrix', 'mixed-q4', 'mixed-q5', 'mixed-q4-random')
& $py -m rift.phase8_eval_suite @common @vendor @references --directory "$lab/quality" --splits development validation --arms @arms
& $py -m rift.phase8_matrix @common @vendor --directory "$lab/timing" --arms torch rift-graph llama-bf16 --rounds 2 --repeats 1 --output "$lab/bf16-timing.json"
& $py -m rift.phase8_matrix @common @vendor --directory "$lab/static-timing" --arms rift-static --rounds 2 --repeats 1 --quick --output "$lab/static-timing.json"
& $py -m rift.phase8_matrix @common @vendor --directory "$lab/quant-timing" --arms @arms --rounds 2 --repeats 1 --quick --output "$lab/quant-timing.json"
& $py -m rift.phase8_freeze --quality "$lab/quality" --timing "$lab/quant-timing" --arms @arms --output "$lab/finalists.json"
& $py -m rift.phase8_eval_suite @common @vendor @references --directory "$lab/quality" --splits heldout --reservation "$lab/finalists.json" --arms @arms
& $py -m rift.phase8_quality @common --graph --split heldout --references "$lab/references" --teacher "$lab/teacher-heldout.json" --output "$lab/graph-quality.json"
& $py -m rift.phase8_frontier --reservation "$lab/finalists.json" --quality "$lab/quality" --timing "$lab/quant-timing" --output "$lab/frontier.json"
& $py -m rift.phase8_matrix @common @vendor --directory "$lab/quant-sustained" --arms llama-bf16 q8_0 q6_k q5_k_m q4_k_m --rounds 1 --repeats 1 --output "$lab/quant-sustained.json"
& $py -m rift.phase8_matrix @common @vendor --directory "$lab/mixed-sustained" --arms mixed-q4 mixed-q5 --rounds 1 --repeats 1 --output "$lab/mixed-sustained.json"
& $py -m rift.phase8_memory @common @vendor --arms llama-bf16 q8_0 q6_k q5_k_m q4_k_m mixed-q4 mixed-q5 --output "$lab/memory.json"
```

The GGUF builders require fresh output filenames. The held-out suite verifies the candidate hashes in the frozen selection and reads original logits from local `.npy` files. The per-case reports retain token-level KL and likelihood changes, generated IDs, and task scores.

The final Sonion regression run passed 123 tests and 78 subtests. The new tests cover token-level likelihood math, fixed-work accounting, precision budgets and verification, Qwen tensor mapping, graph replay, stale-cache causality, and natural EOS.

## Provenance and licensing

The Rift graph decoder, split-K GQA kernel, and evaluation harness are local implementations. The C API binding mirrors the pinned public ABI and calls the separately distributed upstream CUDA backend. The GGUF inventory and reconstruction analysis import the pinned upstream Python reader and dequantizer. The baseline, importance matrix, GGUF conversions, and quantized execution use the MIT-licensed llama.cpp distribution. The repository retains source and result manifests. [Public API](https://github.com/ggml-org/llama.cpp/blob/6f1e6543704bc5b080c7a98e7b6f707b31f6ed51/include/llama.h), [upstream license](https://github.com/ggml-org/llama.cpp/blob/6f1e6543704bc5b080c7a98e7b6f707b31f6ed51/LICENSE)
