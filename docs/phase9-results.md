# Phase IX — BF16 serving and Q8_0 quality recovery

Phase IX separates two questions. The BF16 track tests request isolation, numerical fidelity, and serving performance with the original weights. The Q8_0 track separates weight reconstruction from packed-kernel arithmetic, then tests verified BF16 restorations under a fixed byte budget.

All 360 recorded full-checkpoint graph serving requests agreed with their seed-matched serial graph controls, and the ordinary graph passed the practical gate on 120 newly reserved cases. The queued request ratios against pinned BF16 GGUF were 0.993× in the initial block and 1.028× in the current block, with both uncertainty intervals crossing parity. Concurrent serving produced mixed results across transports and continued to cost more CPU than the upstream server. This phase establishes a tested local interface, while a repeatable serving advantage remains unproven. Every Q8 restoration failed the independent quality gate. Original native BF16 remains the default; the ordinary graph remains an explicit practical-quality option.

## Environment and reference

Sonion ran Windows on an AMD Ryzen 7 8700F with eight cores and sixteen logical processors, and an RTX 5060 Ti 16 GB, compute capability 12.0, with NVIDIA driver 610.88, PyTorch `2.10.0+cu128`, Transformers `5.22.1`, and Triton for Windows `3.6.0.post26`. The canonical model is original dense PyTorch BF16 Qwen2.5-3B-Instruct at `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Phase VI's prefill epilogue is a separate control and the prefill path for the graph backends. The upstream reference is llama.cpp `b12119` at `6f1e6543704bc5b080c7a98e7b6f707b31f6ed51`, with BF16 K/V and FlashAttention enabled. Its original BF16 GGUF has SHA-256 `3d16c70dbda04383c48a09c5fb8ee0b4862676ef401d501c7339e7012736ff49`. [Phase VI](phase6-results.md), [Phase VII](phase7-results.md), [Phase VIII](phase8-results.md), [pinned llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12119)

Rift implements the workspace engine, batched prototype, numerical probes, and experiment selection. GGUF conversion, packed arithmetic, FlashAttention, and llama.cpp scheduling come from the pinned upstream release. The repository carries the code, model hashes, and evaluation evidence. Generated GGUF weights stay local on Sonion under the pinned checkpoint's Qwen Research license. [Pinned model license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE), [llama.cpp license](https://github.com/ggml-org/llama.cpp/blob/b12119/LICENSE)

## Evaluation reservation

The revised frozen manifest reserves 21 cases each for training, calibration, development, and validation, and 120 held-out cases. The final slice contains 16 Qasper, 10 MultiFieldQA, 24 GSM8K, 22 HumanEval, and 48 synthetic cases. LongBench documents are disjoint from the source hashes through Phase VIII and from each other across splits. GSM8K and HumanEval use disjoint examples from their pinned public releases. The synthetic splits use distinct seeds and include multistep ordering, factual QA, code tracing, distant retrieval, instructions, summarization, constrained generation, and an operator handoff. Prompt and reference token IDs can be regenerated and matched against the manifest hashes.

| Held-out domain | Cases | Prompt token range | Natural output cap |
|---|---:|---:|---:|
| Synthetic code tracing | 6 | 1,046–2,226 | 12 |
| Synthetic ordering | 6 | 60–61 | 12 |
| Constrained generation | 6 | 781–3,040 | 12 |
| Distant retrieval | 6 | 773–3,032 | 12 |
| Handoff policy | 6 | 796–3,055 | 12 |
| Summary | 6 | 781–3,040 | 48 |
| Long-form instruction | 6 | 791–3,050 | 72 |
| Short factual QA | 6 | 37 | 8 |
| Qasper | 16 | 2,561–7,044 | 48 |
| MultiFieldQA | 10 | 4,735–13,541 | 48 |
| GSM8K | 24 | 78–146 | 512 |
| HumanEval | 22 | 115–374 | 192 |

The synthetic long-form slice is a short instruction diagnostic under a 72-token cap. It does not establish unrestricted long-form quality. Longer generated sequences appear in GSM8K and the separate fixed-work controls. The frozen caps remain part of the reported evaluation, and the report distinguishes these scopes.

The initial development pilot capped GSM8K at 160 generated tokens. All five original-BF16 development answers were truncated, including one immediately after its final `####` marker. Before candidate selection and final evaluation, the revised reservation raised only GSM8K's output cap to 512. Sources, splits, tokenized prompts, forced references, timing requests, and quality thresholds remained identical. All candidates and the original teacher were rerun on development and validation under the revised manifest. The original reservation and pilot outputs are retained separately. The revised teacher run also exposed two mathematically correct development answers rejected by the initial last-line-only parser because the model added a sentence after its `####` answer. Final mathematical grading uses the last such answer marker, with final-line format adherence reported separately. The teacher outputs were rescored and preserved before candidate selection. The held-out reservation fingerprints the evaluator source. The historical Q8 probes cap their diagnostic generation at 48 tokens, so the cap revision leaves those controls unchanged. The final generation cap is 192 for executable HumanEval. Forced reference likelihood covers at most 96 tokens for GSM8K and HumanEval, and 32 for other tasks. These caps limit conclusions about complete long solutions. [Original reservation](../experiments/sonion-phase9-splits.json), [revised reservation](../experiments/sonion-phase9-splits-v2.json), [pilot outputs](../experiments/sonion-phase9-quality)

HumanEval grades the complete generated implementation against the upstream tests in an isolated WSL/Linux `bwrap` namespace. The grader mounts the read-only system runtime, omits host home and Windows drives, unshares networking, and bounds wall time, CPU, memory, subprocesses, and output. GSM8K grades the final numeric answer separately from forced likelihood on the reference reasoning. Code tracing and executable code generation are reported separately. Public benchmark cases may have appeared in model pretraining. The reservation controls Phase IX selection leakage. [Revised split manifest](../experiments/sonion-phase9-splits-v2.json), [HumanEval source](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf), [GSM8K source](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c)

The final GSM8K parser normalizes comma separators and optional currency signs after `####`, then compares exact decimal values. Thus `7` and `7.00` receive the same mathematical score. All saved development and validation generations were rescored before freezing candidates, with the prior scoring reports archived. This changes grading of recorded text while preserving the generated token sequences and likelihood measurements. A response that omits both the answer marker and a bare final numeric line remains incomplete under this protocol. The observed task accuracy includes these format and output-cap limitations. [Grading audit](../experiments/sonion-phase9-grading.json), [pre-normalization scoring archive](../experiments/sonion-phase9-grading-pilot)

The strict gate keeps mean forced KL ≤0.015 and reference NLL increase ≤0.05 on every case and preserves all designated BF16-correct answers. The practical gate keeps mean forced KL ≤0.08 and NLL increase ≤0.25 per case, no more than 0.05 mean F1 loss in either document QA domain, and zero designated correct-answer losses. The grading also records task completion, first-token KL, per-token reference likelihood, first greedy divergence, and p95 case degradation. The old Phase VIII failures are retrospective probes.

## Track A — Where BF16 first differs

The original two strict cases reproduced under matched token prefixes. Phase VIII static eager and graph replay produced the same reference NLL change on both. The first case already shifts when PyTorch scores one continuation token at a time instead of as a batch. The second has stable native sequential and batched scores. [Per-operator and per-token BF16 probe](../experiments/sonion-phase9-bf16-diagnosis.json)

| Phase VIII case | Native sequential vs Phase VI batched NLL | Static eager and graph vs batched | Compensated graph vs batched |
|---|---:|---:|---:|
| `coding/2` | +0.06683 | +0.05176 | −0.00972 |
| `coding/3` | +0.00000 | +0.05676 | +0.00000 |

For both cases the first layer's input RMSNorm, Q/K/V projections on the same normalized hidden state, rotary K result, and K/V append agreed. The first same-state difference appeared in the grouped attention output, before its output projection. Same-state SwiGLU, down projection, and residual arithmetic were also checked. An FP64 attention oracle holds the same BF16 Q/K/V inputs fixed and compares probability rounding, output BF16 rounding, and backend reduction. The stock split-K Triton path casts block softmax numerators to BF16 for the value Tensor Core dot. The experimental compensated path adds a second BF16 dot for the low part of each numerator. It is a uniform operator change and was evaluated on the new splits after the old-case probe. It can improve the FP64 approximation without reproducing cuDNN's reduction order.

At the first layer of `coding/2`, native, ordinary Triton, and compensated attention had FP64-relative NMSE of 2.423, 2.423, and 2.397 × 10⁻⁶. For `coding/3` they were 2.796, 2.798, and 2.678 × 10⁻⁶. The largest absolute output difference from FP64 was approximately 0.0077 and 0.0071 respectively for all three BF16 outputs. Thus compensation improves this local reconstruction measure modestly while changing downstream likelihood substantially. These probes localize a numerical mechanism on the measured states. They do not establish a universal cause for every later output change.

The extended same-state probe captures both native rotary outputs and separately replays attention output, gate, and up projections. It also measures explicit FP32 scores and softmax against FP64 with TF32 disabled. At the first layer of `coding/2` and `coding/3`, score NMSE was 2.64 and 2.59 × 10⁻¹⁵, softmax NMSE was 6.94 and 9.61 × 10⁻¹³, and rounding the FP64 probabilities to BF16 produced NMSE of 1.48 and 2.46 × 10⁻⁶. Both rotary comparisons and the same-state output projection matched exactly there. These explicit probability controls are separate from the opaque vendor kernel's internal probabilities. [Extended score, softmax, and projection probe](../experiments/sonion-phase9-attention-score-probe.json)

Native reproducibility also depends on execution conditions. The 12 within-process quality repeats matched exactly, but the current native cold/hot and cross-process timing controls contain greedy differences despite identical reserved inputs. Native recheck A and B first diverged at zero-based output positions 45, 126, 32, and 156 for 8,192/256, 512/128, 4,096/128, and 2,048/256. The isolated and queued graph controls matched on all 16 paired fixed-work sequences, including the longer continuations.

A controlled replay repeated attention eight times on exactly the same tensor objects at every layer of the two old outliers. CPU dispatcher traces identified cuDNN for prefill and ordinary decode. In the extended replay, configured cuDNN varied at layer 34 of `coding/2` by up to 0.001953 and layer 8 of `coding/3` by up to 0.000488. Setting only `torch.backends.cudnn.deterministic=True` still produced variation in the latter state. Enabling global deterministic algorithms for the attention calls selected the math backend and produced 8/8 exact repeats at every sampled layer. This isolates one source of numerical variability without changing request state. It does not attribute every sequence difference to that one operation or validate a fully deterministic model backend. The frozen reference, gates, and serving configuration remain as evaluated. [Repeated attention control](../experiments/sonion-phase9-attention-repeat-probe.json), [global determinism control](../experiments/sonion-phase9-attention-strict-probe.json), [PyTorch's SDPA numerical and determinism notes](https://docs.pytorch.org/docs/2.10/generated/torch.nn.functional.scaled_dot_product_attention.html)

CUPTI reported unavailable CUDA profiler activities on this Windows installation. The backend identification above uses CPU dispatcher events; no hardware-instruction or GPU-kernel activity profile is claimed. The ordinary timing trials use host clocks and CUDA events separately. The numerical quality results compare to the fixed recorded teacher execution and do not estimate variation across every possible vendor execution plan.

## Track A — Request ownership and endpoint

`RiftEngine` owns one model and a bounded pending queue. Each worker has its own CUDA stream, static cache, graph instance, scratch, and output buffers. Capture happens during setup with private graph pools. Per-request state is written on the owning stream. The worker synchronizes before returning the workspace after completion, cancellation, or a recoverable request failure. The caller receives immutable token IDs. A failed synchronization disables admission. The production modes support one worker or multiple isolated workspaces over shared read-only weights.

The process-wide owner lock also protects Rift's temporary model and attention dispatch changes. Admission validates vocabulary IDs, greedy sampling, output lengths, duplicate active request IDs, and total context before queueing. At capacity the engine rejects admission instead of growing memory without a bound. Shutdown waits for owning workers; cancellation is observed between decode steps and synchronizes outstanding work before reuse. The endpoint bounds simultaneous connections and request bodies. This is a local greedy service with a deliberately small schema. Authentication, public network deployment, persistent session caches, sampling, and distributed scheduling have not been implemented or evaluated.

The loopback service binds to `127.0.0.1` and accepts exactly one of text `prompt` or integer `input_ids` on `POST /generate`. Optional `max_new_tokens`, `request_id`, `stream`, and greedy `temperature: 0` control a request. Text uses the original chat template. Streaming returns newline-delimited JSON with `accepted`, `token`, and `done` events. `GET /health` reports readiness and selected backend. `DELETE /requests/{id}` requests cancellation. Native BF16 is the default. Explicit `--fallback native` handles an unsupported requested graph backend at setup, with the reason in readiness output. Fixed-output generation is exposed separately through the benchmark API. [Serving engine](../rift/serving/engine.py), [loopback endpoint](../rift/serving/server.py), [PyTorch CUDA Graph semantics](https://docs.pytorch.org/docs/2.10/notes/cuda.html#cuda-graphs)

### Shared batched graph investigation

Multiple isolated workspaces produced little aggregate gain in the first serving block. A separate prototype therefore generalized graph decode to 2, 4, or 8 private K/V planes inside one captured batch. Each slot has independent token and position state. One owner advances the graph, admits waiting requests into free slots, and resets completed slots. It performs each new prompt's prefill sequentially, pausing the active decode batch during admission. Inactive slots execute a dummy row at position zero. This avoids live K/V context copies between batch slots while retaining the overhead of computing inactive rows. [Batched slot implementation](../rift/phase8_graph.py), [FIFO prototype and raw trial collection](../rift/phase9_batch_probe.py)

| Captured batch slots | Two arrivals, aggregate tok/s | Four arrivals | Eight arrivals | K/V allocation | Largest measured Torch allocation |
|---|---:|---:|---:|---:|---:|
| 2 | 82.1–83.0 | 80.2–82.2 | 70.3–70.5 | 0.633 GiB | 7.409 GiB |
| 4 | 83.4–83.5 | 106.7–107.6 | 103.0–110.0 | 1.266 GiB | 8.049 GiB |
| 8 | 84.3–85.2 | 104.0–106.9 | 155.3–160.0 | 2.531 GiB | 9.325 GiB |

The six trials for each captured batch alternated poisoned and ordinary inactive tails. All 84 returned requests matched their independently executed reference at the same captured batch size, including requests admitted into recycled slots. Across these trials, agreement with batch-one generation was 0/28 for two slots and 8/28 each for four and eight slots. This prevents promoting the raw throughput result through the serving selector's exact batch-one agreement gate. Batch shape changes GEMM execution and BF16 rounding. Greedy mismatch alone cannot determine whether the resulting quality is acceptable. The prototype's results cover the FIFO driver and same-batch token agreement. Independent forced-likelihood evaluation and an HTTP implementation remain required for a serving decision. Its trial order differs from the paired serving trials below. The serving-interface comparison covers serialization and independent workspaces. [Raw batch study](../experiments/sonion-phase9-batched-probe.json)

### Cache switching, setup, and workspace memory

A separate movement-only probe measures saving one request's valid K/V prefix and loading another into a fixed workspace. It uses seeded BF16 normal values, 72 cache planes, ten randomized trials per length, and three warmups per length. Each switch includes 144 plane copies and four scalar copies. The final loaded prefix and token/position tags are checked. This is an unfused copy reference; it performs no model inference and establishes no serving-throughput result.

| Valid prefix tokens | Logical bytes copied | Median GPU-event span ms | Median synchronized wall ms | p95 wall ms |
|---|---:|---:|---:|---:|
| 512 | 36 MiB + 32 bytes | 2.010 | 2.042 | 2.384 |
| 2,048 | 144 MiB + 32 bytes | 1.908 | 1.926 | 2.026 |
| 4,096 | 288 MiB + 32 bytes | 2.488 | 2.506 | 2.543 |
| 8,192 | 576 MiB + 32 bytes | 4.203 | 4.234 | 4.414 |

The 8,192-token switch costs about 24% of an isolated graph decode step at that length, before useful decoding. The probe retains two 324 MiB persistent caches plus a 324 MiB workspace, or 972 MiB total. This is the measured implementation's allocation. A fused swap or another state layout could change launch and storage costs. The current result supports preserving the verified isolated-workspace service while treating a copy-scheduled service as further engineering. [Copy implementation and raw trials](../rift/phase9_cache_switch.py), [copy results](../experiments/sonion-phase9-cache-switch.json)

An instrumented ordinary decoder constructor took 846.0 ms: 6.0 ms summed cache-allocation host spans, 22.3 ms inside graph capture, and 817.7 ms for remaining setup, including warmup and other preparation. The 72 cache allocations total 324 MiB; total additional Torch allocation was 332.8 MiB. Allocation GPU-event spans sum to 7.0 ms and include host allocation delays. These spans describe an instrumented constructor with an already loaded model. The normal timing arms use the uninstrumented constructor and show different first-use costs. [Setup probe](../rift/phase9_setup_probe.py), [allocation rows and capture span](../experiments/sonion-phase9-setup-profile.json)

| Isolated workspaces | Resident static K/V | Largest measured Torch allocation | Largest Torch reservation | Largest ready/end total-device sample |
|---|---:|---:|---:|---:|
| 1 | 0.316 GiB | 6.797 GiB | 7.260 GiB | 12,661 MiB |
| 2 | 0.633 GiB | 7.436 GiB | 8.428 GiB | 13,951 MiB |
| 4 | 1.266 GiB | 8.722 GiB | 11.326 GiB | 15,561 MiB |

The two original four-workspace processes prepared their first workspace in 1,031.2 and 713.5 ms, with subsequent workspaces taking 87.6–104.7 ms each. The initial one-workspace process took 4,591.3 ms. The final fully warmed four-workspace processes took 1,525.4 and 1,345.5 ms for their first workspace, followed by 90.8–104.8 ms for each remaining workspace. Graph capture is bounded by workspace count and borrows the original model weights. Torch peaks include model weights and transient fresh-prefill state. Total-device samples include the Windows desktop, differ across dates, and do not represent continuously sampled hardware peaks. Eight simultaneous arrivals use four active workspaces and a queue. Eight separate graph workspaces were not validated on this 16 GB card. [Workspace and allocation evidence](../experiments/sonion-phase9-timing)

The two original four-workspace runs completed ten cancellation measurements after four emitted tokens on a 512-token prompt. Cancel-to-result time ranged from 17.15 to 20.38 ms, with median about 18.25 ms. These measurements cancel one active request outside the full load wave. Backpressure and cancellation immediately before or during replay are covered separately by the automated adversarial tests. The full-checkpoint EOS smoke returned identical direct and streamed tokens and stopped with `eos`. [Four-workspace confirmation](../experiments/sonion-phase9-timing/graph-4-b.json)

A separate full-model endpoint smoke exercised text prompts through the original chat template, JSON and streamed natural generation, invalid-cap rejection, cancellation after the first streamed token, and subsequent workspace reuse. Both native and ordinary graph returned the same Paris answer with EOS; JSON and streaming matched within each backend. The graph smoke enabled NaN poisoning of inactive cache entries. This validates the small endpoint flow with the original model, independently of the synthetic load inputs. [Smoke implementation](../rift/phase9_serving_smoke.py), [recorded endpoint checks](../experiments/sonion-phase9-serving-smoke.json)

## Track B — Isolating weight reconstruction and packed execution

The diagnosis used four prior practical failures, matched non-failing examples of the same task and similar input length, and the two old BF16 decode outliers. It compared original versus reconstructed weights within PyTorch and within pinned llama.cpp. The latter comparison uses a BF16 GGUF created from the existing Q8_0 payload. All 253 reconstructed matrices match nearest-even BF16 rounding of the dequantized Q8_0 values, and every original unquantized tensor keeps its original bytes. PyTorch reconstruction changes only an in-memory model. The original checkpoint stays intact. [Reconstruction verification](../experiments/sonion-phase9-q8-dequant.json), [Torch diagnosis](../experiments/sonion-phase9-q8-torch.json.gz)

On the four old failures, running the reconstructed weights through PyTorch shifted reference NLL by +0.064, +0.232, +0.062, and +0.078, in the order policy/0, reasoning/1, policy/3, and Qasper. The perturbation was visible by the first transformer layer, where last-token prefill NMSE was approximately 0.00005–0.00006. All four retained the original short greedy sequence in this control. In the tied language head, quantizing the same incoming activation into Q8_1 blocks shifted first-token reference NLL by amounts of both signs. That control isolates one arithmetic step at a fixed state. The packed-versus-reconstructed llama.cpp comparison includes internal activation quantization, arithmetic, and their downstream interactions.

| Old case | Original GGUF BF16 ΔNLL | Reconstructed GGUF BF16 ΔNLL | Packed Q8_0 ΔNLL | Packed forced KL | First reference token | Original Torch → packed probability and rank |
|---|---:|---:|---:|---:|---|---|
| `policy/0` | −0.201 | +0.100 | +0.021 | 0.0922 | `H` | 1.66e−6 → 1.59e−6, 33 → 41 |
| `reasoning/1` | +0.081 | +0.159 | +0.435 | 0.0735 | `4` | 6.34% → 4.10%, 5 → 5 |
| `policy/3` | −0.003 | +0.079 | +0.723 | 0.0018 | `H` | 0.520% → 0.123%, 2 → 3 |
| Qasper `db4afd55…` | −0.029 | −0.051 | +0.333 | 0.0522 | `Un` | 14.43% → 5.32%, 2 → 3 |

All comparisons in the table use original PyTorch BF16 with the historical Phase VI prefill path as the reference. The largest token-level reference NLL increase under packed Q8_0 came from the first prediction for each failure. The same top token survived on those four first predictions, even when the reference fell in rank. Policy/0 breached the KL limit, with most distribution drift also on its first prediction. The other three breached the NLL limit. The reconstructed weights stayed within both practical numerical bounds on these cases in both engines. The packed control directly isolates the effect of switching from reconstructed BF16 execution to Q8_0 execution with the same stored quantized source. It cannot assign that effect to one CUDA operator. The first-layer result refers to the PyTorch weight perturbation. The pinned llama.cpp C interface does not expose intermediate hidden states for the packed control. Matched non-failures included a policy case that gained +0.328 NLL from packed execution versus its reconstructed control while remaining within +0.25 against original Torch. This shows why the runtime delta and the deployment gate answer different questions. Repeated llama.cpp BF16 scores and natural and fixed generations matched within backend for both historical coding outliers. [Raw same-engine comparisons](../experiments/sonion-phase9-q8-native.json.gz)

Eight development cases across distinct task families provided the restoration ranking. The Torch experiment replaces one tensor at a time in both directions. It tests damage from adding Q8_0 weight error to an otherwise original model and recovery from removing it from the reconstructed model. The GGUF arms restore the positively ranked tensors within a 320 MiB cap, a seeded alternative of identical added weight size, the leading tensor family, whole layers, or the tied embedding and output head. The whole-layer control contains layers 1, 2, 3, and 21. Layer 21 had positive measured recovery. Untested layers received a zero score and the ascending-index tie break filled the remaining budget with layers 1–3. This is a bounded allocation control. Only 14 individual tensors were probed, which limits conclusions about the best possible precision schedule. The builder checks each output tensor type and compares the packed bytes to the original BF16 or standard Q8_0 payload as applicable. The experiment reused the established Q8_0 payload directly. [Diagnostic implementation](../rift/phase9_q8.py), [restoration builder](../rift/phase9_restore.py)

The frozen restorations were also run on the 12 historical probes and eight development cases. The table isolates the original four Q8 failures from that diagnostic run. Whole-layer restoration fixes three of these four numerical breaches, yet still fails the independent evaluation. The attention-output family reduces policy/0 KL from 0.0922 to 0.0088 while increasing its NLL change from +0.0210 to +0.4183. Precision recovery therefore changes different error measures in different directions. This retrospective result cannot substitute for the new held-out gate. [Twenty-case restoration diagnosis](../experiments/sonion-phase9-q8-restoration-diagnosis.json.gz)

| Arm | Practical numerical breaches on the four old Q8 failures | Largest reference NLL increase on those four |
|---|---:|---:|
| GGUF BF16 | 0 | +0.0808 |
| Standard Q8_0 | 4 | +0.7226 |
| Ranked restoration | 2 | +0.6743 |
| Same-size seeded alternative | 3 | +0.6694 |
| Attention output family | 2 | +0.5463 |
| Four whole layers | 1 | +0.4116 |
| Tied embedding and head | 3 | +0.6113 |

| Restoration | BF16 matrices | Added stored weight | Quantizer invocation wall time |
|---|---:|---:|---:|
| Ranked | 4 | 28.125 MiB | 58.20 s |
| Same-size seeded alternative | 4 | 28.125 MiB | 53.99 s |
| Attention output family | 36 | 135.000 MiB | 50.27 s |
| Four whole layers | 28 | 275.625 MiB | 58.83 s |
| Tied embedding and head | 1 | 278.203 MiB | 62.24 s |

These are quantizer invocation times. Inventory and payload verification run additionally and do not have a separate preparation timer. Model conversion is inherited from the pinned original GGUF. The alternatives are loaded one at a time; there are no simultaneously resident restoration profiles or extra correction parameters. Standard Q8 and the family control report CUDA model buffers of 3,127.61 and 3,262.61 MiB, respectively. Their one-sequence BF16 K/V allocation is 324.00 MiB and compute buffer is 321.77 MiB. The family allocation therefore adds the measured 135 MiB to resident GPU weights. Native buffer logs also record host-mapped and output allocations. [Verified storage and preparation inventory](../experiments/sonion-phase9-q8-restorations.json), [Q8 resident buffers](../experiments/sonion-phase9-timing/q8-recheck-a.json), [family resident buffers](../experiments/sonion-phase9-timing/q8-family-recheck-a.json)

## Timing methodology

Fixed work uses exact matched input token IDs, greedy selection, fresh K/V state, and a fixed continuation length through EOS. The four primary shapes are 512/128, 2,048/256, 4,096/128, and 8,192/256. The supplemental shapes extend the short prompt to 32, 512, and 1,024 output tokens and the long prompt to 512 output tokens. The C ABI exposes synchronized prefill, first token, decode, and host sampling. Rift times the engine and host-facing API separately. The concurrency runs use natural EOS with identical prompt IDs and output caps, with direct calls and loopback JSON or streaming where supported. Measured output lengths can differ across runtimes, so concurrency throughput and elapsed wave latency are reported separately from fixed-work speedup. The server arm uses four llama.cpp slots with a 9,216-token budget per slot. The serialized and isolated Rift engines each preallocate 9,216 positions per workspace.

Quality runs include longer real documents. The graph allocates 11,520 positions for development/validation and 13,824 for held-out evaluation, based on the longest prompt and requested output budget. The native GGUF quality context is 16,384. All use BF16 K/V. The checked-in service configuration uses 9,216 and rejects longer requests, while the CLI supports a larger explicit context up to 16,384. Timing conclusions apply to the listed shapes. The standalone graph control measures `StaticDecoder.request` directly, including sampling and output copy. The queued graph control additionally includes request construction and worker dispatch. The C ABI fixed-work wall time is measured inside its isolated worker, and HTTP timing includes client transport and server scheduling.

Fresh-process arms use counterbalanced order and paired seeds for prompt ordering. Fixed-work ratios use a paired bootstrap over shape and trial. Serving ratios pair waves by input order, transport, client count, and trial. The two launch pairs give coarse intervals. CUDA allocator peaks and total device memory are reported separately. Sampled total device memory on Windows includes unrelated desktop allocations. [Benchmark harness](../rift/phase9_benchmark.py), [raw timings](../experiments/sonion-phase9-timing)

## Frozen development and validation decision

Selection combined 21 development and 21 validation cases. The rule prefers strict-eligible arms, then practical-eligible arms, then the lowest median request latency on the four primary shapes. Both graph arms passed the practical gate and retained all designated correct answers. Each failed the strict NLL limit on one code-tracing example per split. Compensation improved the two old outliers but retained the new strict failures. First-token forced KL was zero on these new code cases for both graphs. The NLL increase appeared on the second forced digit. The ordinary graph had the lower primary latency and became the frozen graph candidate. [Frozen reservation](../experiments/sonion-phase9-finalists.json), [per-case selection data](../experiments/sonion-phase9-quality-v2)

| Arm | Practical numerical breaches / 42 | Designated answer losses | Worst forced KL | Worst NLL increase | Primary decode tok/s | Added stored BF16 weight |
|---|---:|---:|---:|---:|---:|---:|
| Rift graph | 0 | 0 | 0.00108 | +0.0619 | 54.9 | 0 |
| Compensated graph | 0 | 0 | 0.00092 | +0.0624 | 54.6 | 0 |
| llama.cpp BF16 | 3 | 0 | 0.1110 | +0.3148 | 56.5 | — |
| Q8_0 | 2 | 0 | 0.2963 | +0.7113 | 97.0 | 0 |
| Ranked restoration | 2 | 0 | 0.1632 | +0.7396 | 95.6 | 28.125 MiB |
| Same-size seeded alternative | 2 | 0 | 0.1864 | +0.5541 | 93.2 | 28.125 MiB |
| Attention output family | 2 | 0 | 0.1331 | +0.4462 | 92.8 | 135.000 MiB |
| Four whole layers | 2 | 0 | 0.1158 | +0.5413 | 89.7 | 275.625 MiB |
| Tied embedding and head | 2 | 0 | 0.3961 | +1.1510 | 86.5 | 278.203 MiB |
| Q6_K | 4 | 0 | 0.3677 | +0.2945 | 116.7 | — |

Decode rates are medians across all eight primary-shape measurements in two fresh processes. They include the selected backend's sampling and host behavior. Restoration sizes are additions relative to standard Q8_0, with one model resident at a time. None of the quantized arms met the selection gates. The attention-output family reduced development/validation worst NLL increase by approximately 37% while retaining about 96% of Q8_0's primary decode rate. It remained numerically ineligible. It was frozen as the sustained diagnostic control. The 14-tensor weight-only ranking produced a worse worst-case NLL result than the identically sized random allocation. Restoring the tied head also worsened both extremes. These controls give no support for fitting a large learned correction from the weight-only objective. No correction parameters were trained or added to serving.

The scheduler rule requires exact batch-one output agreement, at least 5% more direct throughput at four arrivals, and no more than 10% additional p95 latency over serialization. The frozen counts were 90/90 matching comparisons for one workspace, 90/90 for two, and 45/45 for four. Four workspaces won the selection block. This measures active request capacity over shared read-only model weights. It does not validate the separate batched prototype. All ten candidate and control arms remain reserved for final quality measurement, including the ineligible quantized arms. The final dataset and evaluator sources were frozen before any candidate held-out run.

## Held-out scope and native reproducibility

Original BF16 generated 13,072 tokens over the 120 final cases. The repeated native run for one case in each of 12 domains reproduced both likelihoods and greedy token IDs exactly. The baseline answered 12/24 GSM8K cases under the fixed answer parser and passed 8/22 executed HumanEval cases. Two GSM8K generations reached the 512-token cap, and 11 lacked a parsed completed numeric answer. Fourteen HumanEval generations reached 192 tokens, and 12 failed to produce a parseable complete entry point. These caps restrict the coding and mathematical conclusions. The final evaluation retains the predefined caps. Any follow-up with longer limits needs a separate reservation.

The baseline's synthetic code-tracing, ordering, and handoff-policy exact-match counts were zero in their six-case slices. These remain in the full-sample numerical and output comparisons. The designated-correct regression analysis therefore has little coverage of those slices. Native Qasper mean F1 was 0.322 over 16 cases and MultiFieldQA mean F1 was 0.414 over ten. The six synthetic scenarios generate related task variants, and public benchmark pretraining exposure remains possible. The 120-case result supports a bounded gate decision with these limitations. The 1,024-token through-EOS timing runs extend performance coverage, while quality conclusions apply to the recorded natural-generation caps. [Native held-out outputs and repeats](../experiments/sonion-phase9-quality-v2/torch-heldout.json.gz)

## Independent BF16 and standard Q8 results

The frozen ordinary graph passed both held-out gates on all 120 cases and retained all 40 designated BF16-correct answers. Its worst forced KL was 0.00497 and its worst reference NLL increase was +0.0168. Twenty-seven decoded responses changed. The graph retained 12/24 GSM8K answers and 8/22 HumanEval passes, with the same successful examples as the teacher. Qasper mean F1 matched the teacher, and MultiFieldQA mean F1 increased by 0.0008. These outcomes apply to the recorded caps and graders. The known strict failures in development and the retrospective probes continue to restrict the graph to an opt-in tier. [Graph held-out data](../experiments/sonion-phase9-quality-v2/graph-heldout.json.gz)

The compensated graph passed the practical held-out gate and retained all designated answers. Its worst KL improved to 0.00209, while one Qasper case exceeded the strict NLL limit at +0.0609. Twenty-one decoded responses changed. The compensated operator's success on the two old outliers therefore gave incomplete evidence for broader numerical agreement. The ordinary graph remains the candidate selected before final evaluation. [Compensated control](../experiments/sonion-phase9-quality-v2/graph-compensated-heldout.json.gz)

Pinned llama.cpp BF16 retained all designated answers but exceeded the practical NLL limit on Qasper `43279ddf…`, at +0.4671. Standard Q8_0 retained them as well and exceeded practical numerical limits on four cases. Its worst KL was 0.1002 and worst NLL increase was +0.5358, with 45 decoded responses changed. Two failures were synthetic handoff-policy cases and two were Qasper cases. The Qasper `43279ddf…` failure already appeared in BF16 GGUF. Its additional Q8 NLL change was approximately +0.0687 relative to that runtime, which distinguishes baseline drift from the total change against original PyTorch. [BF16 control](../experiments/sonion-phase9-quality-v2/llama-bf16-heldout.json.gz), [Q8 control](../experiments/sonion-phase9-quality-v2/q8-heldout.json.gz)

| Held-out arm | Practical numerical breaches / 120 | Lost designated answers / 40 | Worst forced KL | Worst NLL increase | p95 NLL increase | Changed decoded responses |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary graph | 0 | 0 | 0.00497 | +0.01678 | +0.00811 | 27 |
| Compensated graph | 0 | 0 | 0.00209 | +0.06093 | +0.00995 | 21 |
| llama.cpp BF16 | 1 | 0 | 0.02517 | +0.46709 | +0.11536 | 34 |
| Q8_0 | 4 | 0 | 0.10022 | +0.53576 | +0.14671 | 45 |
| Ranked restoration | 5 | 1 | 0.09554 | +0.57700 | +0.13756 | 42 |
| Same-size seeded alternative | 7 | 0 | 0.09779 | +0.55856 | +0.17204 | 48 |
| Attention output family | 5 | 0 | 0.11644 | +0.61399 | +0.17950 | 49 |
| Four whole layers | 5 | 0 | 0.03443 | +0.59171 | +0.17894 | 38 |
| Tied embedding and head | 5 | 1 | 0.10665 | +0.67748 | +0.13712 | 44 |
| Q6_K | 12 | 1 | 0.21159 | +1.33280 | +0.38050 | 63 |

Every tested restoration had a larger held-out NLL maximum than standard Q8_0. The family restoration's development improvement reversed on held-out inputs. The scalar KL maximum also increased from 0.10022 to 0.11644. Whole-layer restoration reduced the KL maximum but still increased the NLL maximum and left five practical numerical breaches. The predefined quality decision therefore rejects all quantized arms. The table includes controls that failed selection, as reserved before final evaluation. [Complete per-case quality outputs](../experiments/sonion-phase9-quality-v2)

| Task and metric | Original Torch | Ordinary graph | GGUF BF16 | Q8_0 | Family restoration | Q6_K |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K parsed correct / 24 | 12 | 12 | 14 | 15 | 17 | 17 |
| HumanEval passes / 22 | 8 | 8 | 8 | 8 | 8 | 9 |
| Synthetic code tracing correct / 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| Synthetic ordering correct / 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| Constrained generation correct / 6 | 6 | 6 | 6 | 6 | 6 | 6 |
| Distant retrieval correct / 6 | 6 | 6 | 6 | 6 | 6 | 6 |
| Handoff-policy correct / 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| Short factual correct / 6 | 5 | 5 | 5 | 5 | 5 | 5 |
| Summary required-phrase coverage / 6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Long-form required-phrase coverage / 6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Qasper mean F1 / 16 cases | 0.3222 | 0.3222 | 0.3225 | 0.3284 | 0.3284 | 0.2635 |
| MultiFieldQA mean F1 / 10 cases | 0.4140 | 0.4148 | 0.3945 | 0.3945 | 0.4140 | 0.3995 |

Required-phrase coverage checks three recorded facts in the synthetic summary and long-form responses. It does not grade overall factuality, completeness, prose quality, or an unrestricted long generation.

| Additional diagnostic | Original Torch | Ordinary graph | GGUF BF16 | Q8_0 | Family restoration | Q6_K |
|---|---:|---:|---:|---:|---:|---:|
| Maximum first-token KL | 0 | 0 | 0.03017 | 0.15222 | 0.12378 | 0.31568 |
| Mean reference NLL change | 0 | −0.00270 | +0.00061 | −0.02358 | −0.02111 | −0.02669 |
| GSM8K parsed complete / 24 | 13 | 13 | 15 | 16 | 19 | 20 |
| GSM8K reached cap / 24 | 2 | 2 | 2 | 2 | 1 | 1 |
| HumanEval complete entry point / 22 | 10 | 11 | 10 | 10 | 11 | 11 |
| HumanEval reached cap / 22 | 14 | 13 | 14 | 13 | 13 | 14 |

Completion and reaching the cap are separate indicators and can overlap. Matching the native first-token distribution in the graph does not imply matching the full continuation. Conversely, Q8's lower mean reference NLL coexists with its failed per-case budgets. The gates retain the individual-tail and correct-answer criteria.

Higher aggregate parsed-answer counts in some quantized arms coexist with failed numerical limits and individual losses. Three designated-answer regressions illustrate the grading scope. Ranked restoration changed GSM8K/1182 from a parseable `#### 1800` answer to a correct boxed `1800` after the words `#### Final Answer`, which the frozen parser rejects. Tied-head restoration's GSM8K/322 response contained the correct intermediate value `9` but reached its cap before completing the requested answer. Q6_K changed Qasper `65e11f98…` from `English-German dataset` to `Multi30K`, moving the benchmark answer F1 from 1 to 0. These are recorded respectively as format, completion, and benchmark answer losses. Q6_K also exceeded the Qasper domain mean F1 budget, with a decrease of about 0.0587. The raw text and scores remain available for review. [Ranked case](../experiments/sonion-phase9-quality-v2/q8-ranked-heldout.json.gz), [tied-head case](../experiments/sonion-phase9-quality-v2/q8-tied-head-heldout.json.gz), [Q6 cases](../experiments/sonion-phase9-quality-v2/q6-heldout.json.gz)

The source audit compared every element of all 253 GGUF matrices to the original BF16 safetensors, with exact equality throughout. The existing Phase VIII reconstruction inventory covers those same 253 Q8 matrices. Its Q8 file SHA-256 matches the frozen Phase IX model. Relative weight MSE ranges from 0.0000287 to 0.0000902, with median 0.0000307. The inventory and the new execution controls together support examining weight reconstruction and packed arithmetic separately. [Full matrix mapping audit](../experiments/sonion-phase9-weight-mapping.json), [per-matrix reconstruction inventory](../experiments/sonion-phase8-sensitivity.json.gz), [matching Q8 provenance](../experiments/sonion-phase8-quant-timing/q8_0-0.json)

One pinned BF16 worker aborted with a CUDA error after its 70-case progress log, while a CPU-only source audit was active. The cause remains unresolved. An interrupted retry left no completed report and no running experiment process. The subsequent fresh process completed all 120 cases under the frozen configuration. Reported metrics use that complete run. Native ERROR messages and request fingerprints now reach stderr to retain useful detail after a worker abort. Performance trials ran separately from the CPU audit. [Failure and recovery record](../experiments/sonion-phase9-runtime-failure.json)

## Initial fixed-work measurements

The initial two fresh-process blocks give the following medians. Request time includes sampling and output transfer. Decode rate excludes prefill and counts the subsequent output tokens. All eight shapes use fresh caches and the original BF16 precision.

| Input / output tokens | Queued graph request ms | GGUF BF16 request ms | Queued graph decode tok/s | GGUF BF16 decode tok/s |
|---|---:|---:|---:|---:|
| 512 / 128 | 2,391.2 | 2,245.8 | 55.06 | 58.83 |
| 2,048 / 256 | 4,914.6 | 4,817.1 | 55.29 | 57.08 |
| 4,096 / 128 | 2,937.8 | 2,950.4 | 55.15 | 57.02 |
| 8,192 / 256 | 6,378.3 | 6,500.1 | 52.59 | 50.98 |
| 512 / 32 | 614.3 | 623.5 | 58.17 | 57.78 |
| 512 / 512 | 9,290.2 | 9,053.9 | 55.52 | 57.04 |
| 512 / 1,024 | 18,449.6 | 17,605.0 | 55.70 | 58.44 |
| 8,192 / 512 | 11,006.0 | 11,161.4 | 53.75 | 52.79 |

Across the four primary shapes the paired request ratio is 0.993×, with a 95% bootstrap interval of 0.938–1.030×. The compensated graph is 0.985×, interval 0.928–1.051×. Neither establishes a queued request advantage over pinned GGUF BF16 in these trials. The ordinary graph's prefill/engine TTFT medians are 82.8/83.3, 298.6/299.4, 627.3/628.4, and 1,515.9/1,517.3 ms in primary shape order. GGUF BF16 gives 85.1/85.8, 340.7/341.2, 720.7/721.5, and 1,496.9/1,497.8 ms. Fixed-work TTFT here has no prior queued request. Serving TTFT additionally includes admission delay. [Initial graph trials](../experiments/sonion-phase9-timing/graph-1-a.json), [second graph process](../experiments/sonion-phase9-timing/graph-1-b.json), [matched BF16 control](../experiments/sonion-phase9-timing/llama-4-a.json), [second BF16 process](../experiments/sonion-phase9-timing/llama-4-b.json)

Late sustained Q8 measurements were slower than the initial block. For example, the 512/128 Q8 request took 1,543.9 ms, compared with 1,366.9 and 1,297.9 ms initially. Idle device memory increased from approximately 2,800 to 4,350 MiB. The recorded driver and GPU remained the same; the cause of the environmental change is unresolved. A separate plan reserves two counterbalanced fresh BF16 and queued-graph reference processes for the later supplementary comparisons. Candidate choice, quality thresholds, and held-out data remain frozen. [Late reference plan](../experiments/sonion-phase9-late-plan.json), [sustained Q8 timing](../experiments/sonion-phase9-timing/q8-sustained-a.json), [sustained family-restoration timing](../experiments/sonion-phase9-timing/q8-family-sustained-a.json)

The app execution session ended again before the remaining serving block completed. On November 6, both execution handles were absent and no experiment process remained. The completed earlier Q8 serving run and the one-wave partial family run are retained in a separate directory. Both quantized serving arms are repeated in the current block, with two additional counterbalanced fixed-work processes for native PyTorch, Q8, and the family restoration. Current paired ratios use these rechecks with the current BF16 reference. Earlier sustained timings remain separate. The initial comparisons use the November 4–5 block. Native serving confirmation is reported by launch because its two runs span the interruption. This limits comparisons across dates, even with unchanged token schedules and software. [Interruption and recovery plan](../experiments/sonion-phase9-timing-recovery.json), [preserved earlier and partial serving runs](../experiments/sonion-phase9-interrupted-timing)

## Current fixed-work confirmation

The current process block confirms all eight shapes. The native column uses the two-process primary control on the four main shapes and one extended native process on the four supplementary shapes marked with an asterisk. Other columns are medians of two fresh processes. Values are complete request milliseconds, with identical reserved prompt IDs and output counts.

| Input / output | Native Torch | Queued graph | GGUF BF16 | Q8_0 | Family restoration |
|---|---:|---:|---:|---:|---:|
| 512 / 128 | 3,585.5 | 2,336.2 | 2,402.9 | 1,278.5 | 1,408.4 |
| 2,048 / 256 | 7,323.0 | 4,790.6 | 4,900.2 | 2,994.9 | 3,277.4 |
| 4,096 / 128 | 4,512.6 | 2,944.5 | 3,108.3 | 2,002.2 | 2,070.2 |
| 8,192 / 256 | 9,094.1 | 6,386.1 | 6,392.8 | 4,133.4 | 4,435.7 |
| 512 / 32 | 1,208.1* | 647.0 | 692.1 | 391.2 | 435.7 |
| 512 / 512 | 15,892.7* | 9,080.1 | 9,786.3 | 5,264.5 | 5,544.9 |
| 512 / 1,024 | 32,737.5* | 18,238.0 | 19,036.9 | 10,682.6 | 11,242.5 |
| 8,192 / 512 | 18,122.5* | 10,879.1 | 11,396.8 | 6,840.7 | 7,360.6 |

The current graph's primary prefill/engine TTFT pairs are 81.8/82.2, 283.1/283.8, 637.3/638.1, and 1,489.3/1,490.5 ms. GGUF BF16 gives 116.5/117.0, 444.6/445.4, 815.1/815.7, and 1,473.5/1,474.1 ms. Decode rates are 56.4, 56.6, 55.2, and 52.2 tok/s for the queued graph and 55.8, 57.3, 55.4, and 51.8 for BF16 GGUF. The inverse decode rate gives time per subsequent output token; request throughput also includes prefill. [Current graph trials](../experiments/sonion-phase9-timing/graph-late-a.json), [second graph trial](../experiments/sonion-phase9-timing/graph-late-b.json), [current BF16 control](../experiments/sonion-phase9-timing/llama-late-a.json), [extended native control](../experiments/sonion-phase9-timing/native-long-a.json)

| Arm | Initial primary request ratio to BF16 GGUF | Initial 95% interval | Current ratio | Current 95% interval |
|---|---:|---:|---:|---:|
| Queued ordinary graph | 0.993× | 0.938–1.030 | 1.028× | 0.978–1.085 |
| Standalone ordinary graph | — | — | 1.086× | 1.044–1.116 |
| Compensated graph | 0.985× | 0.928–1.051 | — | — |
| Standard Q8_0 | 1.657× | 1.600–1.729 | 1.605× | 1.495–1.879 |
| Ranked restoration | 1.652× | 1.583–1.701 | — | — |
| Same-size seeded alternative | 1.639× | 1.537–1.719 | — | — |
| Attention output family | 1.602× | 1.553–1.649 | 1.504× | 1.432–1.704 |
| Four whole layers | 1.539× | 1.461–1.605 | — | — |
| Tied embedding and head | 1.523× | 1.476–1.572 | — | — |
| Q6_K | 1.833× | 1.663–2.054 | — | — |
| Native Torch primary control | 0.521×, one launch | — | 0.680× | 0.652–0.703 |

The standalone/current queued graph comparison returned identical IDs in all 16 matched fixed requests. The observed standalone request advantage over the queued API was 1.049×, interval 1.021–1.095×. These controls ran in separate process groups within the current block; their difference includes execution state and workspace behavior as well as caller overhead. In particular, the engine conservatively retains the fresh prefill cache during generation, while the direct decoder releases that cache after copying it to static storage. The experiments do not isolate every contributor to the gap. [Paired intervals, output comparisons, and Pareto points](../experiments/sonion-phase9-frontier.json)

The Pareto outputs include original native BF16 at zero self-relative error. A nondominated point does not establish practical eligibility. The apparent speed of each quantized allocation must be read with its failed quality gate. The ordinary graph's practical pass and the reference implementation's numerical variability also limit any claim of exact BF16 equivalence.

Cold preparation is material. Native primary warmup requests took 38.7, 77.1, 40.4, and 79.5 seconds in primary length order in one process, while its matched hot requests took 3.58, 7.24, 4.53, and 9.11 seconds. The extended 512/1,024 warmup took 369.2 seconds. Much of that first-use wall time appeared inside host submission calls. Those spans include blocking inside backend calls and are not CPU-instruction accounting. Raw cold requests remain separate from steady-state ratios. Model loading, native worker initialization, and graph preparation have separate scoped timers; these exclude some interpreter and harness/tokenizer setup and must not be read as complete process-start-to-ready measurements. [Primary cold and hot traces](../experiments/sonion-phase9-timing/native-recheck-a.json), [longer cold trace](../experiments/sonion-phase9-timing/native-long-a.json)

The extended native control compares longer greedy token sequences directly. Graph and GGUF controls match only one of its eight complete sequences, with many initial prefixes shared. At 512/1,024, the ordinary graph and BF16 GGUF first differ from that native run at zero-based output position 59, while standard and restored Q8 first differ at 57. These are fixed-through-EOS diagnostics, not semantic long-form scores. Native rechecks also vary, as discussed in the reproducibility section. The held-out quality conclusions continue to apply to the frozen natural-generation caps.

## Serving confirmation with complete warmup

The original mixed warmup did not establish that every workspace had processed every prefill length. A separate confirmation explicitly warmed all sixteen combinations of four prompt lengths and four workspaces or llama.cpp slots, then ran the original mixed warmup before timed waves. Each warmup request used fresh K/V, two generated tokens, and no reused prompt prefix. The coverage and elapsed preparation time are recorded. This changes preparation for the performance confirmation; the frozen candidate, weights, quality sources, and quality gates remain unchanged. [Warmup implementation](../rift/phase9_benchmark.py), [confirmation protocol](../experiments/sonion-phase9-full-warm-plan.json)

The first November 6 attempt left one completed upstream run and a partial graph run after the execution session ended. Both are preserved. On November 7 all four confirmation processes were rerun together in ABBA order: upstream A, Rift A, Rift B, upstream B. Seeds 97153 and 97154 select paired input schedules and randomized wave order. The protocol record was written after timing had begun in the first attempt; it is not a preregistration of every performance measurement. No candidate or quality threshold was selected from these confirmations. Their results are kept separate from earlier timing windows. [Preserved first attempt](../experiments/sonion-phase9-interrupted-timing/full-warm-20261106), [Rift A](../experiments/sonion-phase9-timing/graph-4-warm-a.json), [Rift B](../experiments/sonion-phase9-timing/graph-4-warm-b.json), [upstream A](../experiments/sonion-phase9-timing/llama-warm-a.json), [upstream B](../experiments/sonion-phase9-timing/llama-warm-b.json)

Rift's complete per-workspace warmup took 15.99 and 15.49 seconds; upstream's explicit per-slot warmup took 12.68 and 11.91 seconds. These are additional to loading, graph construction, and the following mixed warmup. Rift model loading took 11.21 and 12.11 seconds. Upstream server start-to-ready took 9.41 and 4.74 seconds. These timer scopes differ and do not establish comparable full process startup latency. Cold preparation is excluded from the steady-state table, but retained in the raw records.

The following cells are median aggregate generated tokens per second over two fresh-process waves per setting. Each wave has the stated number of simultaneous arrivals. With eight arrivals both services have four active workspaces or slots. These are natural-generation workloads, separate from fixed-through-EOS timing.

| Backend and interface | 1 arrival | 2 arrivals | 4 arrivals | 8 arrivals |
|---|---:|---:|---:|---:|
| Rift four workspaces, direct | 48.90 | 47.00 | 51.68 | 51.96 |
| Rift four workspaces, JSON | 48.65 | 46.98 | 51.67 | 51.70 |
| Rift four workspaces, NDJSON | 48.84 | 46.94 | 51.69 | 51.53 |
| Pinned GGUF BF16, JSON | 48.78 | 51.85 | 69.57 | 77.73 |
| Pinned GGUF BF16, SSE | 48.43 | 51.75 | 63.72 | 71.27 |

Paired throughput ratios divide Rift by upstream. The intervals use 2,000 paired bootstrap draws from the two launch pairs. Two pairs give coarse uncertainty estimates and little information about variation on other days. In these confirmation waves output counts happened to match: 128 tokens for one arrival, 512/384 for the two two-arrival schedules, 768 for four arrivals, and 1,536 for eight. Matching counts do not establish identical output quality.

| Arrivals | JSON ratio, 95% interval | Streaming ratio, 95% interval |
|---|---:|---:|
| 1 | 1.000× [0.979, 1.022] | 1.013× [0.979, 1.048] |
| 2 | 0.910× [0.871, 0.949] | 0.911× [0.874, 0.947] |
| 4 | 0.743× [0.723, 0.764] | 0.819× [0.739, 0.899] |
| 8 | 0.665× [0.660, 0.670] | 0.728× [0.667, 0.789] |

Each cell below is p50 / p95 / maximum request latency in seconds. p50 and p95 are medians of the two per-wave statistics; maximum is the largest observed request. A p95 calculated from at most eight requests is a small-sample descriptive statistic, not an operational tail-latency guarantee.

| Arrivals | Rift JSON | Upstream JSON | Rift NDJSON | Upstream SSE |
|---|---|---|---|---|
| 1 | 2.666 / 2.666 / 2.973 | 2.674 / 2.674 / 3.040 | 2.653 / 2.653 / 2.947 | 2.699 / 2.699 / 3.090 |
| 2 | 8.882 / 9.427 / 10.247 | 7.962 / 8.541 / 8.929 | 8.887 / 9.434 / 10.236 | 7.982 / 8.558 / 8.951 |
| 4 | 12.691 / 14.854 / 14.873 | 9.287 / 11.038 / 11.339 | 12.691 / 14.849 / 14.860 | 9.901 / 12.161 / 13.361 |
| 8 | 20.854 / 29.699 / 29.753 | 9.848 / 19.738 / 19.885 | 20.244 / 28.975 / 29.911 | 9.830 / 21.694 / 23.610 |

Streaming makes client-observed first-token latency available. Engine TTFT includes Rift queueing; the queue column is measured directly. The pinned server's public timing response does not isolate queue delay, so its queue time is not inferred from the total request residual.

| Arrivals | Rift median queue ms | Rift engine TTFT ms | Rift client TTFT ms | Upstream client TTFT ms |
|---|---:|---:|---:|---:|
| 1 | 0.18 | 355.5 | 359.7 | 448.1 |
| 2 | 0.26 | 1,872.8 | 1,886.7 | 1,777.0 |
| 4 | 0.22 | 2,317.4 | 2,330.5 | 3,047.3 |
| 8 | 5,239.86 | 7,431.6 | 7,518.9 | 3,137.4 |

Rift's HTTP residual is client wall time minus engine total, whose scope already includes engine queueing. It includes connection, serialization, and work outside that engine timer. Upstream's residual subtracts its reported prefill and decode spans and therefore also contains unobserved queue/scheduling work. These residuals cannot be compared as pure transport costs. Differences between whole JSON and streaming waves also include scheduling and execution-state variation.

| Arrivals | Rift JSON residual ms | Rift NDJSON residual ms | Upstream JSON combined residual ms | Upstream SSE combined residual ms |
|---|---:|---:|---:|---:|
| 1 | 19.2 | 4.6 | 45.8 | 54.4 |
| 2 | 12.0 | 13.5 | 485.4 | 489.4 |
| 4 | 19.1 | 9.3 | 1,051.1 | 1,148.7 |
| 8 | 47.5 | 95.1 | 2,391.0 | 2,442.4 |

CPU utilization is process CPU seconds divided by elapsed wave seconds, expressed as occupied logical cores. Rift's streaming process consumed 0.98, 1.76, 3.25, and 3.39 cores for one, two, four, and eight arrivals, respectively. This process includes the client, HTTP threads, and engine. The separate pinned server consumed 0.98, 0.99, 0.98, and 0.99 cores; its client consumed under 0.01 core. These measurements identify a larger host cost in Rift at concurrency, without an instruction-level attribution. Host submission and synchronization spans are also retained per request. Synchronized host waiting is not GPU execution accounting. [Aggregated metrics and paired intervals](../experiments/sonion-phase9-frontier.json)

For historical comparison, the original preparation protocol produced the following direct-call rates. The four-workspace row has one initial launch; the one- and two-workspace rows have two. Native A and B ran in different timing windows. These rows are not pooled with the complete-warmup confirmation or represented as a matched new native comparison.

| Original-protocol direct arm | 1 arrival | 2 arrivals | 4 arrivals | 8 arrivals |
|---|---:|---:|---:|---:|
| Native BF16, launch A | 25.11 | 25.65 | 25.84 | 26.31 |
| Native BF16, launch B | 23.85 | 22.37 | 24.40 | 24.26 |
| Rift, one workspace | 49.67 | 44.22 | 46.73 | 45.96 |
| Rift, two workspaces | 47.19 | 45.93 | 49.47 | 50.00 |
| Rift, four workspaces, initial launch | 54.16 | 43.00 | 52.70 | 54.59 |

Across the serialized, two-workspace, original four-workspace, and fully warmed four-workspace groups, all 360 returned graph sequences matched their seed-matched serialized graph controls. This total includes the thirty direct serialized control requests themselves; the remaining 330 are comparisons outside that direct control arm. It spans direct calls, JSON, and NDJSON, with adversarial scheduling and exception cases tested separately. No cross-request contamination was observed in these checks. The result does not establish unrestricted production safety.

Upstream serving has a separate numerical limitation. None of the 60 fully warmed HTTP responses matched the corresponding C ABI fixed-generation prefix, and JSON versus SSE matched on 20/30 paired responses. Earlier BF16 HTTP windows matched on 15/30 and 18/30; Q8 and the family control each matched on 8/30. The raw IDs are integers and the divergence occurs after shared prefixes, so this is not merely response formatting. Batching, chunking, and different execution shapes are possible contributors, but no single cause was isolated. All measured HTTP requests processed their full fresh prompt. Consequently the C ABI quality gates are not transferred to upstream HTTP outputs, and the serving result is not claimed as a quality-matched replacement comparison. The quality-speed frontier uses C ABI timings with C ABI quality. Rift's serving outputs do retain the separately evaluated batch-one graph controls.

The complete-warmup experiment gives no general serving advantage for Rift: single-arrival throughput is near parity, and two through eight arrivals favor the pinned server. Isolated batch-one graphs increase host work without obtaining the reuse of a shared batched decode. The separate batched prototype shows a possible architectural direction, but its numerical and held-out quality gaps prevent promoting its throughput numbers. The current contribution is the bounded, tested interface and explicit deployment tier, alongside this negative serving comparison.

## Deployment policy and research scope

The original native PyTorch BF16 path remains the default. The ordinary graph is available through explicit backend selection under the practical quality tier. Its held-out strict pass does not erase the strict development failures or establish numerical identity across inputs. Compensation remains an experimental control. The multiple-workspace service uses the same batch-one mathematics as the quality-tested decoder; the shared batched prototype remains outside the selected policy.

No Q8 restoration qualifies for deployment. Development evidence supported measuring the attention-output family control, but independent evaluation rejected its apparent recovery. A larger trained correction would need an identifiable error mechanism and a measured advantage over precision restoration. The current mixed-sign, runtime-dependent errors and unsuccessful independent restoration results give insufficient support for that step. There are no trained correction parameters, correction GEMMs, or correction-training costs in the serving path. Training and calibration examples remain reserved for a separately justified follow-up.

The serving implementation and numerical investigation extend Rift's own code. Tensor restoration uses established mixed-precision allocation and upstream GGUF operators. This work demonstrates an implementation and a controlled negative recovery result. It makes no claim of a new quantization algorithm. The batched throughput result motivates further independent quality work, and the operator probe motivates studying reduction fidelity and execution shape together.

## Final verification

The final Sonion regression run passed 140 tests and 78 subtests in 23.22 seconds. The Phase VIII tests and experiment files remain unchanged. The final audit revalidated all ten 120-case held-out reports against their frozen backend, model, source, and manifest fingerprints; the development/validation selection files; complete warmup coverage in all four confirmation runs; and serial output agreement. It also recomputed SHA-256 for both original BF16 safetensors shards, original BF16 GGUF, standard Q8 and Q6, and all five restoration files. Every expected fingerprint matched. The checked-in audit records the code commit and test-source hashes. The complete-model text/stream/cancellation smoke is separate from the regression test count. [Final machine-readable audit](../experiments/sonion-phase9-final-audit.json), [full-model endpoint smoke](../experiments/sonion-phase9-serving-smoke.json)

## Deliverable evidence index

| Requested deliverable | Implementation and recorded evidence |
|---|---|
| 1. Numerical-parity investigation | [Per-operator probe](../rift/phase9_parity.py), [same-state and FP64 results](../experiments/sonion-phase9-bf16-diagnosis.json) |
| 2. BF16 serving API | [Request, handle, response, and engine](../rift/serving/engine.py), [local HTTP schema](../rift/serving/server.py) |
| 3. Request isolation | Private streams and writable state in the engine; [concurrent and poisoned-tail tests](../tests/test_phase9_serving.py) |
| 4. Graph workspace management | [Static decoder](../rift/phase8_graph.py), exclusive leases through synchronized worker execution |
| 5. Concurrency and cancellation tests | [Adversarial regression tests](../tests/test_phase9_serving.py), cancellation rows in serving timings |
| 6. Real serving measurements | Direct, JSON, and NDJSON waves in [raw timing runs](../experiments/sonion-phase9-timing) |
| 7. Matched llama.cpp benchmarks | Pinned four-slot controls, BF16 K/V, fresh prompts, matched arrival seeds in the same timing directory |
| 8. Q8 error localization | [Torch weight substitutions](../experiments/sonion-phase9-q8-torch.json.gz), [same-engine runtime comparisons](../experiments/sonion-phase9-q8-native.json.gz) |
| 9. Weight-versus-runtime controls | [Dequantization verifier](../experiments/sonion-phase9-q8-dequant.json), [original matrix audit](../experiments/sonion-phase9-weight-mapping.json), Phase VIII reconstruction inventory |
| 10. Selective BF16 restoration | [Builder and payload verifier](../rift/phase9_restore.py), [five allocation inventories](../experiments/sonion-phase9-q8-restorations.json) |
| 11. Optional learned correction | Rejected at the diagnostic decision rule; no fitted correction or modified checkpoint |
| 12. Quality-speed comparison | [Paired aggregation and Pareto axes](../rift/phase9_frontier.py), [final frontier](../experiments/sonion-phase9-frontier.json) |
| 13. Expanded evaluation | [Pinned source and split generator](../rift/phase9_data.py), [source-disjoint manifest](../experiments/sonion-phase9-splits-v2.json) |
| 14. Frozen held-out experiment | [Pre-evaluation candidate reservation](../experiments/sonion-phase9-finalists.json), fingerprints enforced by the evaluator |
| 15. Paired timing results | [Fresh-process trials](../experiments/sonion-phase9-timing), explicit timing-period filters in the aggregator |
| 16. Per-example quality | [Teacher and ten full candidate/control reports](../experiments/sonion-phase9-quality-v2), token likelihoods, generated IDs, answers, graders, and first divergence |
| 17. Memory and setup | Timing allocation peaks and native buffer logs; [cache-switch probe](../experiments/sonion-phase9-cache-switch.json), [instrumented setup spans](../experiments/sonion-phase9-setup-profile.json) |
| 18. Automated regression tests | [Serving tests](../tests/test_phase9_serving.py), [split, grading, pairing, and failure tests](../tests/test_phase9_data.py), preserved earlier suite |
| 19. Deployment decisions | Native default; graph explicit practical tier; all quantized arms disabled; batched prototype remains research-only |
| 20. Reproduction | Commands below, pinned upstream release, original model revision, and manifest hashes |

## Reproduction

Use the Phase VIII Sonion environment and exact weight files. HumanEval scoring additionally needs Ubuntu WSL with `python3`, `bwrap`, and `timeout`. The loopback benchmark uses `psutil` for the pinned server's CPU utilization. Run from the repository root. These commands write experiment outputs to a separate Phase IX directory. For a new run, choose an empty output directory in `$d`; candidate reservations are immutable. [Pinned Phase VIII environment and weight preparation](phase8-results.md#reproduction)

Byte fingerprints include line endings. Git attributes preserve Python source as LF and Phase IX JSON as its original Windows CRLF. An actual `git checkout-index` export reproduced all nine checked source, manifest, reservation, and restoration-inventory fingerprints under Windows `core.autocrlf=true`. The original frozen values remain unchanged. [Checkout attributes](../.gitattributes), [export verification](../experiments/sonion-phase9-checkout-audit.json)

```powershell
$lab = 'C:/Users/Eric Qin/rift-lab'
$d = "$lab/phase9"
$vendor = "$lab/phase7-llama"
$py = "$lab/.cross-layer-env/Scripts/python.exe"
$model = "$lab/models/qwen25-3b-instruct"
$cuda = 'C:/Users/Eric Qin/AppData/Local/Programs/Ollama/lib/ollama/cuda_v13'
$bf16 = "$vendor/qwen25-3b-pinned-bf16.gguf"
$q8 = "$lab/phase8/models/q8_0.gguf"
$q6 = "$lab/phase8/models/q6_k.gguf"
$env:PATH = "$vendor/bin;$cuda;" + $env:PATH
$env:PYTHONPATH = "$vendor/git-source/gguf-py;$lab/phase8/test-deps"
New-Item -ItemType Directory -Force $d,"$d/timing" | Out-Null
Invoke-WebRequest 'https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl' -OutFile "$d/gsm8k-test.jsonl"
Invoke-WebRequest 'https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz' -OutFile "$d/humaneval.jsonl.gz"
$base = @('--model',$model,'--archive',"$lab/longbench-f72191f.zip")
$data = @('--gsm8k',"$d/gsm8k-test.jsonl",'--humaneval',"$d/humaneval.jsonl.gz")
$native = @('--binary-dir',"$vendor/bin",'--cuda-dir',$cuda)
$quality = @('--directory',"$d/quality-v2",'--references',"$d/references-v2")
$build = @('--binary',"$vendor/bin/llama-quantize.exe",'--bf16',$bf16,'--q8',$q8,'--directory',"$d/models")

& $py -m rift.phase9_data @base @data --token-output "$d/tokens-v2.json.gz"
& $py -m rift.phase9_restore @build --verify-source $model --output "$d/weight-mapping.json"
& $py -m rift.phase9_parity @base --references "$lab/phase8/references" --output "$d/bf16-parity.json"
& $py -m rift.phase9_parity @base --stages-only --attention-repeats 8 --output "$d/attention-strict-probe.json"
& $py -m rift.phase9_restore @build --dequant-only --output "$d/q8-dequant.json"
& $py -m rift.phase9_q8 @base @data --mode torch --bf16 $bf16 --q8 $q8 --logits "$d/diagnostic-logits" --output "$d/q8-torch.json.gz"
& $py -m rift.phase9_q8 @base @data @native --mode native --bf16 $bf16 --q8 $q8 --dequant "$d/models/q8-dequant-bf16.gguf" --logits "$d/diagnostic-logits" --output "$d/q8-native.json.gz"
& $py -m rift.phase9_restore @build --diagnosis "$d/q8-torch.json.gz" --output "$d/q8-restorations.json"
& $py -m rift.phase9_q8 @base @data @native --mode native --bf16 $bf16 --q8 $q8 --logits "$d/diagnostic-logits" --restorations "$d/q8-restorations.json" --models-directory "$d/models" --output "$d/q8-restoration-diagnosis.json.gz"

& $py -m rift.phase9_batch_probe @base @data --slots 2 4 8 --repeats 2 --output "$d/batched-probe.json"
& $py -m rift.phase9_benchmark @base @data --backend native --label native --quick --repeats 1 --output "$d/timing/native-a.json"
foreach ($run in 'a','b') {
    $seed = if ($run -eq 'a') {97153} else {97154}
    $order = if ($run -eq 'a') {'graph-1','graph-2','llama-4'} else {'llama-4','graph-2','graph-1'}
    foreach ($arm in $order) {
        $extra = switch ($arm) {
            'graph-1' { '--backend','graph','--workspaces','1' }
            'graph-2' { '--backend','graph','--workspaces','2','--waves-only' }
            'llama-4' { '--gguf',$bf16,'--workspaces','4' }
        }
        & $py -m rift.phase9_benchmark @base @data @native @extra --label $arm --seed $seed --repeats 1 --output "$d/timing/$arm-$run.json"
    }
    & $py -m rift.phase9_benchmark @base @data --backend graph-compensated --label graph-compensated --seed $seed --repeats 1 --fixed-only --output "$d/timing/graph-compensated-$run.json"
    & $py -m rift.phase9_benchmark @base @data --backend graph-isolated --label graph-isolated --seed $seed --repeats 1 --fixed-only --output "$d/timing/graph-isolated-$run.json"
}
& $py -m rift.phase9_benchmark @base @data --backend graph --workspaces 4 --label graph-4 --seed 97154 --repeats 1 --waves-only --output "$d/timing/graph-4-a.json"

$gguf = [ordered]@{ 'llama-bf16'=$bf16; q8=$q8; q6=$q6; 'q8-ranked'="$d/models/q8-ranked.gguf"; 'q8-random'="$d/models/q8-random.gguf"; 'q8-family'="$d/models/q8-family.gguf"; 'q8-layers'="$d/models/q8-layers.gguf"; 'q8-tied-head'="$d/models/q8-tied-head.gguf" }
foreach ($arm in 'torch','graph','graph-compensated') {
    $extra = if ($arm -eq 'torch') { @('--repeat') } else { @() }
    & $py -m rift.phase9_quality @base @data @quality @extra --backend $arm --label $arm --splits development validation
}
foreach ($arm in $gguf.Keys) {
    & $py -m rift.phase9_quality @base @data @quality @native --backend gguf --label $arm --gguf $gguf[$arm] --splits development validation
}
$order = @($gguf.Keys | Where-Object { $_ -ne 'llama-bf16' })
foreach ($run in 'a','b') {
    $seed = if ($run -eq 'a') {97153} else {97154}
    foreach ($arm in $order) {
        & $py -m rift.phase9_benchmark @base @data @native --gguf $gguf[$arm] --label $arm --seed $seed --repeats 1 --fixed-only --quick --output "$d/timing/$arm-$run.json"
    }
    [array]::Reverse($order)
}
& $py -m rift.phase9_frontier --quality "$d/quality-v2" --timing "$d/timing" --output "$d/finalists.json"
& $py -m rift.phase9_quality @base @data @quality --backend torch --label torch --splits heldout --repeat
foreach ($arm in 'graph','graph-compensated') {
    & $py -m rift.phase9_quality @base @data @quality --backend $arm --label $arm --splits heldout --reservation "$d/finalists.json"
}
foreach ($arm in $gguf.Keys) {
    & $py -m rift.phase9_quality @base @data @quality @native --backend gguf --label $arm --gguf $gguf[$arm] --splits heldout --reservation "$d/finalists.json"
}
$policy = Get-Content "$d/finalists.json" -Raw | ConvertFrom-Json
$quant = @('q8',$policy.restoration_sustained_control)
foreach ($arm in $quant) {
    & $py -m rift.phase9_benchmark @base @data @native --gguf $gguf[$arm] --label "$arm-sustained" --seed 97153 --repeats 1 --fixed-only --output "$d/timing/$arm-sustained-a.json"
}
& $py -m rift.phase9_benchmark @base @data --backend native --label native --seed 97154 --quick --repeats 1 --output "$d/timing/native-b.json"
foreach ($run in 'a','b') {
    $seed = if ($run -eq 'a') {97153} else {97154}
    foreach ($arm in $quant) {
        & $py -m rift.phase9_benchmark @base @data @native --gguf $gguf[$arm] --label "$arm-serving" --workspaces 4 --seed $seed --repeats 1 --waves-only --output "$d/timing/$arm-serving-$run.json"
    }
    [array]::Reverse($quant)
}
& $py -m rift.phase9_benchmark @base @data --backend graph --workspaces 4 --label graph-4 --seed 97153 --repeats 1 --waves-only --output "$d/timing/graph-4-b.json"
foreach ($run in 'a','b') {
    $seed = if ($run -eq 'a') {97153} else {97154}
    $order = if ($run -eq 'a') {@('native','q8','q8-family')} else {@('q8-family','q8','native')}
    foreach ($arm in $order) {
        $extra = if ($arm -eq 'native') { @('--backend','native','--quick') } else { $native + @('--gguf',$gguf[$arm]) }
        & $py -m rift.phase9_benchmark @base @data @extra --label "$arm-recheck" --seed $seed --repeats 1 --fixed-only --output "$d/timing/$arm-recheck-$run.json"
    }
}
& $py -m rift.phase9_benchmark @base @data --backend native --label native-long --seed 97153 --repeats 1 --fixed-only --output "$d/timing/native-long-a.json"
foreach ($run in 'a','b') {
    $seed = if ($run -eq 'a') {97153} else {97154}
    $order = if ($run -eq 'a') {@('llama-late','graph-late')} else {@('graph-late','llama-late')}
    foreach ($arm in $order) {
        $extra = if ($arm -eq 'llama-late') { $native + @('--gguf',$bf16,'--workspaces','4') } else { @('--backend','graph','--fixed-only') }
        & $py -m rift.phase9_benchmark @base @data @extra --label $arm --seed $seed --repeats 1 --output "$d/timing/$arm-$run.json"
    }
}
if ($policy.graph_finalist -eq 'graph-compensated') {
    foreach ($count in @(1,[int]$policy.workspace_selection.workspaces) | Select-Object -Unique) {
        & $py -m rift.phase9_benchmark @base @data --backend graph-compensated --label "graph-compensated-serving-$count" --workspaces $count --seed 97154 --repeats 1 --waves-only --output "$d/timing/graph-compensated-serving-$count-b.json"
    }
}
foreach ($run in 'a','b') {
    $seed = if ($run -eq 'a') {97153} else {97154}
    $order = if ($run -eq 'a') {@('llama-warm','graph-4-warm')} else {@('graph-4-warm','llama-warm')}
    foreach ($arm in $order) {
        $extra = if ($arm -eq 'llama-warm') { $native + @('--gguf',$bf16) } else { @('--backend','graph') }
        & $py -m rift.phase9_benchmark @base @data @extra --label $arm --workspaces 4 --waves-only --complete-warmup --seed $seed --repeats 1 --output "$d/timing/$arm-$run.json"
    }
}
& $py -m rift.phase9_frontier --quality "$d/quality-v2" --timing "$d/timing" --reservation "$d/finalists.json" --output "$d/frontier.json"
& $py -m rift.phase9_cache_switch --model $model --output "$d/cache-switch.json"
& $py -m rift.phase9_setup_probe --model $model --output "$d/setup-profile.json"
& $py -m rift.phase9_serving_smoke --model $model --output "$d/serving-smoke.json"
& $py -m pytest -q
```

Start the local service in a separate terminal. The checked-in configuration selects the original native path unless the caller chooses an experimental backend. [Serving configuration](../configs/phase9-serving.toml)

```powershell
& $py -m rift.serving.server --model $model --config configs/phase9-serving.toml --backend graph --workspaces 1
Invoke-RestMethod 'http://127.0.0.1:8091/health'
Invoke-RestMethod 'http://127.0.0.1:8091/generate' -Method Post -ContentType 'application/json' -Body (@{
    prompt='Give only the capital city of France.'
    max_new_tokens=16
    request_id='local-example'
} | ConvertTo-Json)
```
