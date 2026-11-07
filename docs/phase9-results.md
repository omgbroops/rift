# Phase IX — BF16 serving and Q8_0 quality recovery

Phase IX separates two questions. The BF16 track tests request isolation, numerical fidelity, and serving performance with the original weights. The Q8_0 track separates weight reconstruction from packed-kernel arithmetic, then tests verified BF16 restorations under a fixed byte budget.

## Environment and reference

Sonion ran Windows on an RTX 5060 Ti 16 GB, compute capability 12.0, with NVIDIA driver 610.88, PyTorch `2.10.0+cu128`, Transformers `5.22.1`, and Triton for Windows `3.6.0.post26`. The canonical model is original dense PyTorch BF16 Qwen2.5-3B-Instruct at `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Phase VI's prefill epilogue is a separate control and the prefill path for the graph backends. The upstream reference is llama.cpp `b12119` at `6f1e6543704bc5b080c7a98e7b6f707b31f6ed51`, with BF16 K/V and FlashAttention enabled. Its original BF16 GGUF has SHA-256 `3d16c70dbda04383c48a09c5fb8ee0b4862676ef401d501c7339e7012736ff49`. [Phase VI](phase6-results.md), [Phase VII](phase7-results.md), [Phase VIII](phase8-results.md), [pinned llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12119)

Rift implements the workspace engine, batched prototype, numerical probes, and experiment selection. GGUF conversion, packed arithmetic, FlashAttention, and llama.cpp scheduling come from the pinned upstream release. The repository carries the code, model hashes, and evaluation evidence. Generated GGUF weights stay local on Sonion under the pinned checkpoint's Qwen Research license. [Pinned model license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE), [llama.cpp license](https://github.com/ggml-org/llama.cpp/blob/b12119/LICENSE)

## Evaluation reservation

The revised frozen manifest reserves 21 cases each for training, calibration, development, and validation, and 120 held-out cases. The final slice contains 16 Qasper, 10 MultiFieldQA, 24 GSM8K, 22 HumanEval, and 48 synthetic cases. LongBench documents are disjoint from the source hashes through Phase VIII and from each other across splits. GSM8K and HumanEval use disjoint examples from their pinned public releases. The synthetic splits use distinct seeds and include multistep ordering, factual QA, code tracing, distant retrieval, instructions, summarization, constrained generation, and an operator handoff. Prompt and reference token IDs can be regenerated and matched against the manifest hashes.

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

For both cases the first layer's input RMSNorm, Q/K/V projections on the same normalized hidden state, rotary K result, and K/V append agreed. The first same-state difference appeared in the grouped attention output, before its output projection. Same-state SwiGLU, down projection, and residual arithmetic were also checked. An FP64 attention oracle separated input BF16 representation, probability rounding, output BF16 rounding, and backend reduction. The stock split-K Triton path casts block softmax numerators to BF16 for the value Tensor Core dot. The experimental compensated path adds a second BF16 dot for the low part of each numerator. It is a uniform operator change and was evaluated on the new splits after the old-case probe. It can improve the FP64 approximation without reproducing cuDNN's reduction order.

## Track A — Request ownership and endpoint

`RiftEngine` owns one model and a bounded pending queue. Each worker has its own CUDA stream, static cache, graph instance, scratch, and output buffers. Capture happens during setup with private graph pools. Per-request state is written on the owning stream. The worker synchronizes before returning the workspace after completion, cancellation, or a recoverable request failure. The caller receives immutable token IDs. A failed synchronization disables admission. The production modes support one worker or multiple isolated workspaces over shared read-only weights.

The process-wide owner lock also protects Rift's temporary model and attention dispatch changes. Admission validates vocabulary IDs, greedy sampling, output lengths, duplicate active request IDs, and total context before queueing. At capacity the engine rejects admission instead of growing memory without a bound. Shutdown waits for owning workers; cancellation is observed between decode steps and synchronizes outstanding work before reuse. The endpoint bounds simultaneous connections and request bodies. This is a local greedy service with a deliberately small schema. Authentication, public network deployment, persistent session caches, sampling, and distributed scheduling have not been implemented or evaluated.

The loopback service binds to `127.0.0.1` and accepts exactly one of text `prompt` or integer `input_ids` on `POST /generate`. Optional `max_new_tokens`, `request_id`, `stream`, and greedy `temperature: 0` control a request. Text uses the original chat template. Streaming returns newline-delimited JSON with `accepted`, `token`, and `done` events. `GET /health` reports readiness and selected backend. `DELETE /requests/{id}` requests cancellation. Native BF16 is the default. Explicit `--fallback native` handles an unsupported requested graph backend at setup, with the reason in readiness output. Fixed-output generation is exposed separately through the benchmark API. [Serving engine](../rift/serving/engine.py), [loopback endpoint](../rift/serving/server.py), [PyTorch CUDA Graph semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)

### Shared batched graph investigation

Multiple isolated workspaces produced little aggregate gain in the first serving block. A separate prototype therefore generalized graph decode to 2, 4, or 8 private K/V planes inside one captured batch. Each slot has independent token and position state. One owner advances the graph, admits waiting requests into free slots, and resets completed slots. It performs each new prompt's prefill sequentially, pausing the active decode batch during admission. Inactive slots execute a dummy row at position zero. This avoids live K/V context copies between batch slots while retaining the overhead of computing inactive rows. [Batched slot implementation](../rift/phase8_graph.py), [FIFO prototype and raw trial collection](../rift/phase9_batch_probe.py)

| Captured batch slots | Two arrivals, aggregate tok/s | Four arrivals | Eight arrivals | K/V allocation | Largest measured Torch allocation |
|---|---:|---:|---:|---:|---:|
| 2 | 82.1–83.0 | 80.2–82.2 | 70.3–70.5 | 0.633 GiB | 7.409 GiB |
| 4 | 83.4–83.5 | 106.7–107.6 | 103.0–110.0 | 1.266 GiB | 8.049 GiB |
| 8 | 84.3–85.2 | 104.0–106.9 | 155.3–160.0 | 2.531 GiB | 9.325 GiB |

The six trials for each captured batch alternated poisoned and ordinary inactive tails. All 84 returned requests matched their independently executed reference at the same captured batch size, including requests admitted into recycled slots. Across these trials, agreement with batch-one generation was 0/28 for two slots and 8/28 each for four and eight slots. This prevents promoting the raw throughput result through the serving selector's exact batch-one agreement gate. Batch shape changes GEMM execution and BF16 rounding. Greedy mismatch alone cannot determine whether the resulting quality is acceptable. The prototype's results cover the FIFO driver and same-batch token agreement. Independent forced-likelihood evaluation and an HTTP implementation remain required for a serving decision. Its trial order differs from the paired serving trials below. The serving-interface comparison covers serialization and independent workspaces. [Raw batch study](../experiments/sonion-phase9-batched-probe.json)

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
| Qasper mean F1 / 16 cases | 0.3222 | 0.3222 | 0.3225 | 0.3284 | 0.3284 | 0.2635 |
| MultiFieldQA mean F1 / 10 cases | 0.4140 | 0.4148 | 0.3945 | 0.3945 | 0.4140 | 0.3995 |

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

## Deployment policy and research scope

The original native PyTorch BF16 path remains the default. The ordinary graph is available through explicit backend selection under the practical quality tier. Its held-out strict pass does not erase the strict development failures or establish numerical identity across inputs. Compensation remains an experimental control. The multiple-workspace service uses the same batch-one mathematics as the quality-tested decoder; the shared batched prototype remains outside the selected policy.

No Q8 restoration qualifies for deployment. Development evidence supported measuring the attention-output family control, but independent evaluation rejected its apparent recovery. A larger trained correction would need an identifiable error mechanism and a measured advantage over precision restoration. The current mixed-sign, runtime-dependent errors and unsuccessful independent restoration results give insufficient support for that step. There are no trained correction parameters, correction GEMMs, or correction-training costs in the serving path. Training and calibration examples remain reserved for a separately justified follow-up.

The serving implementation and numerical investigation extend Rift's own code. Tensor restoration uses established mixed-precision allocation and upstream GGUF operators. This work demonstrates an implementation and a controlled negative recovery result. It makes no claim of a new quantization algorithm. The batched throughput result motivates further independent quality work, and the operator probe motivates studying reduction fidelity and execution shape together.

## Reproduction

Use the Phase VIII Sonion environment and exact weight files. HumanEval scoring additionally needs Ubuntu WSL with `python3`, `bwrap`, and `timeout`. The loopback benchmark uses `psutil` for the pinned server's CPU utilization. Run from the repository root. These commands write experiment outputs to a separate Phase IX directory. [Pinned Phase VIII environment and weight preparation](phase8-results.md#reproduction)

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
& $py -m rift.phase9_frontier --quality "$d/quality-v2" --timing "$d/timing" --reservation "$d/finalists.json" --output "$d/frontier.json"
& $py -m rift.phase9_cache_switch --model $model --output "$d/cache-switch.json"
& $py -m rift.phase9_setup_probe --model $model --output "$d/setup-profile.json"
& $py -m pytest -q
```

Start the local service in a separate terminal. The checked-in configuration selects the strict native path unless the caller chooses an experimental backend. [Serving configuration](../configs/phase9-serving.toml)

```powershell
& $py -m rift.serving.server --model $model --config configs/phase9-serving.toml --backend graph --workspaces 1
Invoke-RestMethod 'http://127.0.0.1:8091/health'
Invoke-RestMethod 'http://127.0.0.1:8091/generate' -Method Post -ContentType 'application/json' -Body (@{
    prompt='Give only the capital city of France.'
    max_new_tokens=16
    request_id='local-example'
} | ConvertTo-Json)
```
