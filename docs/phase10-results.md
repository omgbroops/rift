# Phase X — Numerically qualified shared batching

Phase X stops at the quality-feasibility gate. Shared BF16 execution reproduces the throughput opportunity and passes the measured KL/NLL limits, but every tested configuration loses designated native-correct answers. One uniform attention-precision control also fails. No shared serving backend is promoted, and the 192 final held-out cases remain unexecuted. Original native BF16 remains the default; the existing batch-one graph remains explicitly selectable under its previously reported scope.

The evidence supports execution efficiency (H1), does not satisfy the predefined full quality gate (H2), and therefore does not justify proceeding to production scheduling/prefill optimization (H3). This is a bounded negative qualification result, not proof that all BF16 batching architectures must fail. Native repeats also expose a semantic regression within the original backend, limiting attribution of every answer change solely to batching.

## Reference and scope

Work began from `f076eaf71c347d2d7924810a899907912f11d23f`, verified against `origin/main`. The original 140-test suite and Phase IX artifacts are preserved. Hardware and numerical references remain the RTX 5060 Ti 16 GB, AMD Ryzen 7 8700F, Windows, PyTorch 2.10.0+cu128, Transformers 5.22.1, Triton for Windows 3.6.0.post26, and original BF16 Qwen2.5-3B-Instruct at `aa8e72537993ba99e69dfaafa59ed015b17504d1`. The external serving control remains llama.cpp b12119. No weights, architecture, or K/V precision are changed. This phase introduces no quantization, pruning, drafting, or training. [Phase IX evidence](phase9-results.md), [Phase VIII decoder](phase8-results.md)

## Fresh reservation and frozen gates

The reservation was generated before new candidate quality outputs. Analysis, development, and validation contain 18 cases each. The final set reserves 192 new cases. Public task IDs, prompt hashes, token hashes, and document sources exclude prior experiments and are disjoint across the new splits. Original public graders are reused unchanged. Public pretraining exposure remains possible; these exclusions address Rift's experimental selection leakage.

| Domain family | Analysis | Development | Validation | Frozen held-out |
|---|---:|---:|---:|---:|
| Eight synthetic domains | 8 | 8 | 8 | 104 |
| Qasper | 1 | 1 | 1 | 16 |
| MultiFieldQA | 1 | 1 | 1 | 16 |
| GSM8K | 4 | 4 | 4 | 32 |
| HumanEval | 4 | 4 | 4 | 24 |
| Total | 18 | 18 | 18 | 192 |

The pinned archive had only 24 unseen Qasper documents and 22 unseen MultiFieldQA documents after the historical exclusions. Twenty in each dataset met the fixed length bounds. Each supplied three auxiliary documents and sixteen final documents. One eligible document per dataset remains unused. A predeclared shortage rule would replace unavailable final QA places with fresh GSM8K examples; it was not needed. The final prompt range is 37–14,145 tokens, with maximum prompt-plus-output budget 14,193. [Frozen manifest](../experiments/sonion-phase10-splits.json), [source filtering and tokenization](../rift/phase10_data.py), [reservation tests](../tests/test_phase10_data.py)

The eight synthetic domains are code tracing, multistep ordering, constraints, distant retrieval, handoff policy, factual QA, summarization, and long-form instruction following. New seeded code and ordering controls are specified before model outputs. The factual pool excludes previously used questions. These controls differ from earlier synthetic slices and are not a longitudinal accuracy comparison between phases.

Generation caps are fixed before new outputs: GSM8K 768, HumanEval 512, document QA 48, synthetic code/reasoning/constraints/retrieval/policy 32, factual QA 16, summary 128, and long-form 384. Forced likelihood covers at most 192 reference tokens for public math/code, 96 for summary/long-form, and 64 otherwise. Longer generation improves coverage relative to Phase IX, but does not establish unrestricted long-generation fidelity. Format compliance, completion, truncation, mathematical correctness, and executed-code correctness are separate diagnostics. HumanEval retains the isolated WSL/bwrap grader.

The strict numerical gate retains mean forced KL ≤0.015 and reference NLL increase ≤0.05 per gated case, with zero designated BF16-correct answer losses. The practical gate retains mean forced KL ≤0.08 and NLL increase ≤0.25 per case, no more than 0.05 mean F1 loss in either document-QA domain, and zero designated correct losses. The final manifest also fixes the performance target: throughput ratio at least 1.10, paired lower bound strictly above 1.05, p95 latency ratio at most 1.10, zero additional request failures, and at least three fresh-process pairs. Resource limits are 12 GiB peak Torch allocation, 13 GiB peak reservation, and 15,800 MiB sampled device-wide use. Serving timing uses 9,216 positions per slot; longer quality cases require an explicit context within 16,384. Device-wide measurements include Windows allocations.

## Source audit

The existing decoder is retained. Its static cache has independent leading batch planes, and Triton attention includes the batch index in Q/K/V, scratch, and output addressing. Qwen2 Q/K/V reshape uses one decode token per slot. RoPE receives one position per slot; cache writes scatter into each slot's current position. GQA maps each group of query heads to that slot's key/value head. Attention loads only positions no later than the slot's current position. The split merge reads only initialized partials for valid splits. [Decoder source](../rift/phase8_graph.py), [attention source](../rift/kernels/decode_attention.py)

The active mask gates position increment. It does not skip embeddings, projections, FFNs, attention, token selection, or writes to inactive lanes' private row zero. This is a fixed captured shape, with real inactive-row computation. The audited indexing does not itself demonstrate complete correctness; the poisoned-cache, causal-prefix, slot-placement, and exception tests are separate evidence.

The old FIFO driver lacks admission validation, cancellation, bounded queues, streaming, and exception recovery. It prefills each new request sequentially, pausing all active decode. Each admission copies 72 K/V planes plus position/token metadata. Each decode advances one graph and copies the slot token vector to the host. Its references are independent single-active runs at the same captured capacity, not a second mathematical implementation or the original-model quality reference. [Original prototype](../rift/phase9_batch_probe.py)

## Reproduction of the prototype

The first Phase X run repeats the original Phase IX workload and preparation protocol, with one repetition per setting and poisoned inactive tails. This is an exploratory reproduction, not the final fully warmed multi-process serving comparison. All 42 request sequences match their same-capacity controls.

| Captured capacity | Two arrivals tok/s | Four arrivals tok/s | Eight arrivals tok/s |
|---|---:|---:|---:|
| 2 | 83.5 | 79.5 | 71.2 |
| 4 | 84.2 | 105.5 | 105.7 |
| 8 | 83.6 | 104.9 | 153.4 |

The result reproduces the shared-execution opportunity. It does not qualify numerical or task quality. [Raw reproduction](../experiments/sonion-phase10-reproduction.json)

## Batch-shape numerical diagnosis

The first probe uses one synthetic 512-token ledger prompt, four forced decode targets, an eight-token fixed continuation, and a 768-position captured cache. Native batch-one prefill supplies an identical starting cache to the decode controls. Native batches 2/4/8 are constructed by repeating that prefix cache, isolating decode shape. This is separate from full batched prefill and from the canonical quality teacher's batched forced-continuation scoring.

Every observed batched arm first differs from native batch one at layer 0 Q projection, after exact incoming hidden state and RMSNorm. The same-input Q projection changes by at most 0.00024414, NMSE 1.0844×10⁻¹¹. Later differences grow. Eager and captured Rift outputs agree exactly across the observed layers, cache comparisons, and four full-vocabulary distributions at all three captured capacities. All eight-token greedy continuations match on this prompt.

| Decode arm | Mean forced KL to sequential native B1 | Mean reference NLL change |
|---|---:|---:|
| Native B2 | 0.001498 | +0.05435 |
| Native B4 | 0.001187 | +0.05315 |
| Native B8 | 0.001444 | +0.03759 |
| Rift B2 eager and graph | 0.001353 | +0.03244 |
| Rift B4/B8 eager and graph | 0.001228 | +0.01867 |

These values describe this four-token diagnostic; they are not final gate decisions. Native B4/B8 themselves show identical-prefix inter-lane logit differences up to 0.25. Rift's corresponding lane comparisons are exact on the sampled states. All 36 sampled population, placement, short-companion, and poisoned-cache controls retain finite active logits and identical target distributions. These controls cover the first forced decode distribution, not long-lived scheduling or every possible active population. [Diagnostic implementation](../rift/phase10_diagnosis.py), [raw layer, cache, probability, and placement measurements](../experiments/sonion-phase10-diagnosis-512.json)

Selected layer-0 FP64 controls hold incoming states and weights fixed, with TF32 disabled. Q-to-FP64 NMSE is approximately 2.84713×10⁻⁶ for both shapes. Native and Triton attention NMSE are 1.36021×10⁻⁶ and 1.36337×10⁻⁶, with the same maximum absolute error of 0.00213984. Same-state output/down/head controls also show small shape differences without a demonstrated general accuracy advantage. The narrow probe does not justify a blanket precision correction. It supports testing downstream likelihood before changing arithmetic. PyTorch documents that mathematically equivalent batched and sliced computations can differ numerically. [Numerical accuracy notes](https://docs.pytorch.org/docs/2.10/notes/numerical_accuracy.html)

## Batched likelihood evaluation

The evaluator prefills each request causally and records the full-vocabulary distribution predicting its first reference token. It initializes that slot with the first reference token, then records each next distribution before feeding the next reference token. Thus reference token t is scored from prompt plus reference tokens strictly before t. Graph-owned logits are copied before subsequent replay overwrites them. Finished lanes are released before the next replay. Groups larger than captured capacity exercise admission and recycling while other forced continuations remain live; cyclic placement rotates between groups.

Natural generation uses the same captured operator with greedy next-token selection, independent EOS, and independent caps. Separate forced and generated active-population schedules are retained. This evaluates the batch operator under changing populations; actual serving-interface output quality still requires its own measurements. [Evaluator](../rift/phase10_quality.py), [causality, slot, EOS, and recycling tests](../tests/test_phase10_quality.py)

Five focused GPU tests passed for capacities 2/4/8, short/long companions, reversed placements, cache poisoning, varying forced lengths, slot refill, future-label independence, invalid IDs, context boundaries, natural EOS, and fixed-output length. The final complete suite passed 161 tests and 78 subtests, preserving the original 140 tests. The new CPU tests cover reservation immutability, population plans, numerical comparisons, held-out authorization, and rejection of a candidate with recorded answer losses even if an aggregate pass flag contradicts them.

The expanded companion control plans cover every active count at capacities 1/2/4/8, first/last/cyclic target placements, identical and unrelated short companions, one genuine long-document companion, repeats, and more jobs than slots. Short artificial reference cycles are explicitly marked and serve as isolation controls, not task-quality evidence. A separate small full-prefill control repeats one 512-token prompt through native batches 1/2/4/8 and records last-token layer states. Seven CPU tests validate plan coverage, causal position schedules, and full-vocabulary comparison math. [Companion controls](../rift/phase10_companions.py), [plan and metric tests](../tests/test_phase10_companions.py)

## Execution interruption

Sonion rebooted at 17:19 on November 7 while canonical validation was unfinished. The reboot trigger is unknown. Completed analysis and development reports were retained; twelve partial validation NPY files and the original log were archived. Validation was restarted against the unchanged reservation and weights. A temporary current-user worker resumes unfinished selection runs after logon, preserving completed artifacts; it removes its scheduled task after selection completes. This does not mix timing windows into a paired performance claim. No final held-out cases had been evaluated at the interruption. [Recovery record](../experiments/sonion-phase10-recovery.json)

Exploratory evaluation also crossed a source-metadata extension: an explicit ordinary/compensated attention selector was added without changing ordinary execution. One four-slot analysis process imported the prior evaluator before recording the newer on-disk hash. That raw artifact is preserved with a source-transition audit identifying both Git versions. The causal forced/generation functions are AST-identical across these versions. Subsequent processes snapshot the evaluator before GPU imports, and held-out authorization checks that loaded snapshot. The affected exploratory report is not represented as sufficient frozen-source evidence. The negative selection also follows from development and validation, independently of that analysis artifact. [Source-transition record](../experiments/sonion-phase10-source-transition.json)

## Full-model companion and prefill controls

The completed matrix contains 194 control runs, 772 returned forced continuations, and 390 target comparisons against a separate same-capacity-alone control. All 390 matched bitwise. The second repeats add 195 comparisons with their corresponding first repeat, also all exact; first repeats are not counted as independent repeat comparisons. Every active count from one through each captured capacity was exercised, including all integers one through eight. Every returned active-logit matrix was finite, and every observed slot/position schedule matched the independent CPU causal simulation. This covers first/last/cyclic placement, identical and unrelated companions, a real 6,728-token analysis article, and refill while other requests remain active. It does not provide long-generation task qualification or a cancellation-capable serving scheduler. [Complete raw companion matrix](../experiments/sonion-phase10-companions.json)

The native full-prefill experiment uses the same 512-token input repeated across actual batch rows. It runs twice per shape and captures all 36 layer last-token hidden states. These controls are separate from repeating an already computed cache for decode. Against the first native B1 prefill, maximum per-slot full-vocabulary KL was 0.000856 at B2, approximately 1.15×10⁻¹³ at B4, and 0.000162 at B8. Maximum absolute logit changes were 0.5625, 0.03125, and 0.47656 respectively. The target token is a diagnostic reference, not an answer-quality label. The experiment confirms that native prefill shape can itself change numerical behavior; it does not identify a cache-indexing defect in Rift.

## Pre-final quality results and the stop gate

Each ordinary captured capacity and the compensated eight-slot control was evaluated on all 54 analysis/development/validation examples. Together with the original teacher, the raw reports record 324 case executions. The forced evaluator scores full-vocabulary distributions and the natural-generation evaluator grades the actual outputs at the frozen caps. Four- and eight-slot ordinary runs returned identical generated IDs and identical forced metrics on all 54 paired cases despite different grouping/refill schedules.

Every candidate passed the KL/NLL components of the strict thresholds on these examples. None passed the complete strict or practical gate across development and validation because the gate also requires preservation of designated correct answers. First-token KL was zero for every candidate case; divergence arose during continuation. B1 additionally exceeded the validation Qasper F1-drop limit: its one validation case fell by 0.08867, although the pooled three-case decrease was only 0.02956. The other modes had unchanged document-QA mean F1. [All raw pre-final reports](../experiments/sonion-phase10-quality), [immutable stop decision and aggregate metrics](../experiments/sonion-phase10-finalists.json)

| Captured execution | Worst forced KL / 54 | Worst ΔNLL | p95 ΔNLL | Changed greedy outputs / 54 | Lost correct answers: analysis / development / validation |
|---|---:|---:|---:|---:|---:|
| Ordinary B1 | 0.002223 | +0.02858 | +0.01518 | 20 | 1 / 0 / 1 |
| Ordinary B2 | 0.002751 | +0.02132 | +0.00982 | 17 | 1 / 1 / 1 |
| Ordinary B4 | 0.002881 | +0.03322 | +0.00974 | 16 | 1 / 2 / 1 |
| Ordinary B8 | 0.002881 | +0.03322 | +0.00974 | 16 | 1 / 2 / 1 |
| Compensated B8 | 0.001179 | +0.01374 | +0.00695 | 16 | 1 / 1 / 1 |

The compensated operator is the existing uniform high-plus-low BF16 probability dot. It changes every attention invocation identically, preserves original weights/caches, and adds no learned parameters. It reduced several likelihood errors but did not remove the task losses. It was the one bounded numerical alternative, planned after the first ordinary failures and before the wider-capacity selection results. Its B8 runtime was not qualified after the quality failure; the ordinary profiling results below do not apply to it. No prompts, output caps, parsers, or quality thresholds changed. No further precision search or correction training was attempted. [Bounded comparison plan](../experiments/sonion-phase10-precision-plan.json)

The following are pooled pre-final domain results, not held-out estimates. With only three document-QA cases per domain and twelve public math/code cases, domain estimates remain small-sample diagnostics.

| Metric | Native | B1 | B2 | B4 | B8 | Compensated B8 |
|---|---:|---:|---:|---:|---:|---:|
| Parsed GSM8K exact answers / 12 | 8 | 7 | 7 | 5 | 5 | 7 |
| Executed HumanEval passes / 12 | 9 | 10 | 8 | 8 | 8 | 9 |
| Qasper mean F1 / 3 | 0.2511 | 0.2215 | 0.2511 | 0.2511 | 0.2511 | 0.2511 |
| MultiFieldQA mean F1 / 3 | 0.4635 | 0.4635 | 0.4635 | 0.4635 | 0.4635 | 0.4635 |
| Synthetic code-tracing exact / 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| Synthetic ordering exact / 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| Handoff-policy exact / 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| Constraints, retrieval, factual: each / 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| Summary / long-form phrase coverage | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| GSM parsed completed answers / 12 | 11 | 9 | 9 | 8 | 8 | 9 |
| GSM strict final-line format / 12 | 9 | 8 | 8 | 8 | 8 | 7 |

All twelve HumanEval responses per arm produced a parseable implementation. No GSM8K or HumanEval generation reached its cap in these pre-final reports. A GSM `completed: false` means the frozen answer parser could not extract a completed numeric answer, not that generation ran out of tokens. Summary/long-form phrase coverage checks required content and is not an expert assessment of overall writing quality. The dense model's zero exact answers on several synthetic slices limits correct-answer regression coverage there.

### Per-case regressions

GSM8K/1115 asks the cost of each of two books from a $16 budget, $4 already spent, and $2 remaining. The canonical response gives `#### 5`. All tested graph modes compute the correct value but end with prose such as `#### The cost of each book is $5.` The frozen parser rejects this answer form. GSM8K/746 similarly computes the correct $28 saving but places prose immediately after the final marker. These are format/completion-under-the-parser losses, not arithmetic errors or token-cap truncations. They remain losses under the unchanged protocol.

GSM8K/443 is a substantive reasoning regression in ordinary B4/B8. The canonical response correctly makes the losing competitor ten minutes slower and obtains 59 minutes. The batched response instead makes him ten minutes faster and obtains 39. This is not fixed by accepting a different answer format.

HumanEval/100 is a substantive code regression. The canonical implementation adds two stones at every level and passes the upstream tests. The ordinary B2/B4/B8 response uses `+1` after an odd value, producing `[3, 4, 6]` for input 3 instead of `[3, 5, 7]`. The compensated control also loses this designated pass. Low forced KL does not make the executed program correct. [Representative development outputs](../experiments/sonion-phase10-quality/batch-2-development.json.gz)

### Original-native variability

Two original-native repeats were run on the analysis book question and development HumanEval/100. Their task-reference forced logits reproduced exactly: KL and ΔNLL were zero in all four comparisons. Both book responses also reproduced the canonical token sequence and correct format exactly.

HumanEval/100 behaved differently during free generation. One repeat failed execution and one passed. The failed native program adds one after an even value, producing `[4, 5, 7, 9]` for input 4 instead of `[4, 6, 8, 10]`. Its first greedy change was zero-based output position 155; the passing repeat changed at 213. Thus native free-generation variability can itself cross an answer-correctness boundary even while the separate forced task-reference scores repeat exactly. This does not relax a gate or replace the recorded teacher. It prevents attributing every code regression exclusively to shared batching. Two deliberately selected cases are a reproducibility diagnostic, not an unbiased native accuracy estimate. [Native-repeat implementation](../rift/phase10_native_repeat.py), [all repeated outputs and scores](../experiments/sonion-phase10-native-repeat.json)

## Decode scaling and host cost

The isolated ordinary-attention study retains one original model, one captured capacity, and one fresh prompt cache at a time. It tests every active population at capacities 1/2/4/8, with 512- and 8,192-token prefixes. Each configuration has two repetitions of twenty exact decode steps, after three warmup steps. EOS is deliberately ignored in this microbenchmark. It records 120 trials and 8,000 useful active decode tokens. All fixed-work counts and per-slot positions matched; token outputs repeated at the same geometry and across other active counts within each captured capacity.

The table reports useful active decode tokens per second with synchronized per-step token copies, as an EOS/cancellation loop would need. It excludes prefill, request queueing, HTTP, and code grading. It is not serving throughput.

| Captured capacity | 512 tokens, one active | 512 tokens, all active | 8,192 tokens, one active | 8,192 tokens, all active |
|---|---:|---:|---:|---:|
| 1 | 55.42 | 55.42 | 51.82 | 51.82 |
| 2 | 54.44 | 106.97 | 51.91 | 100.33 |
| 4 | 53.94 | 215.44 | 51.37 | 185.35 |
| 8 | 54.49 | 433.31 | 52.02 | 324.72 |

At captured capacity eight, the full synchronized active-count curves are 54.49, 106.63, 161.47, 212.83, 269.74, 318.76, 367.27, and 433.31 tok/s at 512 tokens; at 8,192 they are 52.02, 96.89, 142.31, 185.38, 219.70, 254.25, 291.56, and 324.72. This supports shared-execution efficiency and exposes longer-context attention cost. It does not eliminate inactive FFN rows.

Eight active lanes take median CUDA-event spans of 18.46 ms at 512 and 24.38 ms at 8,192, versus 18.00 and 19.35 ms for B1. One batched projection reuses the same weights across multiple output rows; K/V reads still grow with active sequences. The one-unique-parameter-pass normalization is approximately 337 GB/s at short full B8 and 253 GB/s at long full B8. These are logical byte normalizations, not measured DRAM bandwidth, cache traffic, Tensor Core utilization, or hardware instruction counters.

Host `advance()` spans were about 0.24–0.33 ms. Copying the already synchronized token vector cost about 0.03 ms; copying after live replay also includes waiting for GPU work. The synchronized loop occupied about one logical CPU core at all capacities. Multiple outputs therefore share one host replay and synchronization loop. These observations do not isolate all contributors to Phase IX's multithreaded HTTP CPU cost.

Queued-replay microcontrols produced 435.17 tok/s for short full B8 and 330.60 for long full B8, compared with synchronized 433.31 and 324.72. Some smaller configurations reverse that ordering in two samples. There is no demonstrated large gain from dropping per-token host synchronization. Queued replay ignores online EOS/cancellation and is not a serving claim. Event spans include host gaps between enqueues; Windows CUPTI counters are not used. [Profiling source](../rift/phase10_profile.py), [every raw step and memory sample](../experiments/sonion-phase10-profile.json)

### Scheduling decisions

The ordinary fixed-capacity prototype already supports FIFO slot refill, and its numerical controls verify reuse while other slots remain active. It does not provide the production cancellation/error/backpressure semantics requested for a qualified new engine. Those were not integrated after the quality gate failed.

The scaling matrix gives little evidence for independent capacity-specialized caches: one active lane in captured B8 is close to B1, two are close to B2, and four are close to B4. The long-context two-lane difference is about 3.4% in this one-process study. Holding independent caches for capacities 1+2+4+8 would use 4.746 GiB of K/V at 9,216 positions, versus 2.531 GiB for fixed B8, before extra graph pools and scratch. Safe live state transfer would require separate verification. No such dispatch policy or cache migration was implemented.

Sequential prefill remains a limitation: admissions pause decode, and the isolated decoder rate is much higher than the fresh mixed-request prototype rate. Chunked/interleaved or compatible batched prefill could change that tradeoff and would need its own causal/numerical qualification. The quality stop occurred first, so this phase does not claim that prefill scheduling was optimized.

## Allocation and setup accounting

The loaded model has 6,171,877,376 unique parameter bytes and 6,285,648,896 measured Torch-allocated bytes before graph setup. Explicit static K/V, scratch, token/position/output storage, private graph-pool reservations, and overall allocator peaks are recorded separately. Private-pool figures come from the allocator snapshot for `graph.pool()`; live output blocks do not represent all reserved replay storage.

| Capacity | Static K/V GiB | Scratch MiB | Private-pool reserved MiB | Measured peak allocated GiB | Peak reserved GiB | Largest sampled total-device MiB |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.316 | 0.286 | 2 | 6.797 | 7.020 | 9,568 |
| 2 | 0.633 | 0.571 | 2 | 7.123 | 7.367 | 9,933 |
| 4 | 1.266 | 1.143 | 22 | 7.766 | 7.994 | 10,576 |
| 8 | 2.531 | 2.285 | 22 | 9.043 | 9.281 | 11,806 |

These are the 9,216-position isolated-profile allocations, not a measured production-serving memory peak or a peak for every longer quality document. Total-device samples include Windows/display allocations and are not continuously sampled maxima. All profiling configurations completed without OOM.

Scoped model loading took 9,099.6 ms, excluding interpreter startup and later provenance hashing. Constructor wall times were 1,387.8, 215.5, 219.6, and 215.1 ms in capacity order. They ran in one process with shared library/JIT warmup; the later values cannot be presented as independent cold-start advantages over B1. Preparation, valid-prefix copying, warmup, CUDA-event creation, active/inactive work, and per-trial allocation are retained in the raw records. Static weights stay shared and read-only; only one decoder is resident in this study.

## Deployment decision and unrun gated work

No arm passes development and validation together. The immutable decision therefore selects no finalist and authorizes no held-out candidate execution. All 192 reserved final cases remain unexecuted. Running them after every candidate has failed would consume the untouched test set without qualifying a system. The strict and practical gates, answer parsers, and caps remain unchanged. [Frozen abstention](../experiments/sonion-phase10-finalists.json)

The brief's quality-feasibility stop condition applies. No new production shared scheduler, capacity-switching service, chunked-prefill optimizer, or `graph-batched` deployment configuration was integrated. There are no new shared-service cancellation/OOM-fallback claims. The original native, batch-one graph, isolated-workspace, and experimental prototype paths remain available as before.

Consequently the later competitive four-/eight-slot llama.cpp HTTP study, serving-interface final task comparison, three-pair process benchmark, paired serving confidence intervals, and final held-out run were not executed. No new serving speedup or quality-matched superiority over llama.cpp is claimed. The earlier plan to include an eight-slot upstream control remains conditional on a quality-feasible Rift backend. The 153.4 tok/s prototype reproduction and 433/325 tok/s decode microbenchmarks are explicitly unqualified internal results.

This phase reuses standard batching, CUDA Graph replay, the existing Rift split-K attention operator, and its established uniform attention compensation control. It makes no new-algorithm claim. The contribution is a functioning batched evaluator, exhaustive controlled isolation evidence, measured scaling/resource costs, and a negative task-quality qualification that simpler distribution summaries would have missed. Native repeat variability also makes reference reproducibility a prerequisite for stronger conclusions about which rounding changes cause a task regression.

## Deliverable status

| Requested output | Evidence or gate decision |
|---|---|
| Source audit and numerical divergence analysis | Decoder audit and [full-model trace](../experiments/sonion-phase10-diagnosis-512.json) |
| Batched forced-likelihood evaluator | [Working evaluator](../rift/phase10_quality.py), per-token full-vocabulary metrics |
| Independent quality evaluation | Fresh development and validation completed; final 192 preserved after failure |
| Per-slot causal/cache tests | [GPU tests](../tests/test_phase10_quality.py), 194 full-model companion controls |
| Dynamic scheduling, EOS, caps | Prototype FIFO/refill verified; natural/fixed EOS tested; production scheduler deferred |
| Shared cancellation, errors, OOM fallback | Not integrated after quality failure; existing Phase IX paths preserved |
| Graph ownership and memory | One resident captured workspace per study; allocator/private-pool accounting above |
| Optional prefill optimization | Not attempted after the feasibility stop |
| CPU/GPU bottleneck and capacity matrix | 120 isolated trials, all active counts, raw event/host/copy spans |
| Multi-client HTTP and matched upstream study | Gated work not run; no serving victory claimed |
| Serving-interface final quality comparison | Gated work not run; no cross-interface quality transfer |
| Frozen final reservation and policy | 192 reserved cases, [no-finalist decision](../experiments/sonion-phase10-finalists.json) |
| Raw numerical/task results | [18 complete pre-final reports](../experiments/sonion-phase10-quality) and native repeats |
| Raw timing/queue measurements | Prototype per-request rows and isolated decoder traces; no production queue SLO claim |
| Paired multi-process speedup intervals | Not produced for an unqualified backend; profile repetitions are not substituted |
| Regression tests and deployment decision | 161 tests + 78 subtests; native default, no promoted shared backend |
| Reproduction and focused commits | Commands below; all source and raw outputs retained |

## Reproduction

The final audit verified all 18 pre-final reports, 54 canonical reference matrix headers, original BF16 shard hashes, all 102 frozen package-source fingerprints, and the absence of held-out model outputs. It also exported a fresh checkout and regenerated the exact 18/18/18/192 split reservation and 256 token records. Thirty legacy Python files require explicit CRLF attributes to preserve their recorded byte hashes; new Python files retain LF. This is a packaging correction with no source-math or model-input changes. The final checkout includes that attributes fix in addition to the numerical source commit recorded by the decision. All temporary research tasks have completed and been removed. [Final audit](../experiments/sonion-phase10-final-audit.json), [checkout attributes](../.gitattributes)

Use the pinned Phase IX Sonion environment, original weights, and local licensed/pinned sources. The public grader needs the same WSL/bwrap sandbox. Set `$d` to an empty output directory for a new run. The committed reservation and final decision are immutable. The commands regenerate token hashes; they do not change the checkpoint. Original Phase IX source and artifacts remain available. [Environment preparation](phase9-results.md#reproduction)

```powershell
$lab = 'C:/Users/Eric Qin/rift-lab'
$d = "$lab/phase10-reproduce"
$py = "$lab/.cross-layer-env/Scripts/python.exe"
$model = "$lab/models/qwen25-3b-instruct"
$env:PYTHONPATH = "$lab/phase7-llama/git-source/gguf-py;$lab/phase8/test-deps"
New-Item -ItemType Directory -Force $d,"$d/quality","$d/references" | Out-Null
$base = @('--model',$model,'--archive',"$lab/longbench-f72191f.zip",'--gsm8k',"$lab/phase9/gsm8k-test.jsonl",'--humaneval',"$lab/phase9/humaneval.jsonl.gz")
& $py -m rift.phase10_data @base --token-output "$d/tokens.json.gz"

# The reproduction uses the prior protocol/data solely to repeat Phase IX.
& $py -m rift.phase9_batch_probe @base --slots 2 4 8 --repeats 1 --output "$d/prototype-reproduction.json"
& $py -m rift.phase10_diagnosis --model $model --lengths 512 --batches 2 4 8 --steps 4 --greedy-cap 8 --oracle-layers 0 --oracle-projections q attention_out down --output "$d/diagnosis.json"

$quality = @('--directory',"$d/quality",'--references',"$d/references")
& $py -m rift.phase10_quality @base @quality --backend torch --label torch --splits analysis development validation
foreach ($batch in 1,2,4,8) {
    & $py -m rift.phase10_quality @base @quality --backend batch --batch $batch --attention ordinary --label "batch-$batch" --splits analysis development validation --poison
}
# The bounded existing precision control was run after ordinary qualification failed.
& $py -m rift.phase10_quality @base @quality --backend batch --batch 8 --attention compensated --label compensated-8 --splits analysis development validation --poison
& $py -m rift.phase10_companions @base --references "$d/references" --output "$d/companions.json"
& $py -m rift.phase10_profile --model $model --context 9216 --lengths 512 8192 --batches 1 2 4 8 --steps 20 --repeats 2 --output "$d/profile.json"
& $py -m rift.phase10_native_repeat @base @quality --cases gsm8k/test/1115 HumanEval/100 --repeats 2 --output "$d/native-repeat.json"
& $py -m rift.phase10_frontier --quality "$d/quality" --output "$d/no-finalist.json"
& $py -m pytest -q
```

Fresh numerical runs can vary, as the native-repeat study demonstrates. The frontier command refuses to freeze an abstention if a new run actually yields a practical-quality-eligible arm. The committed stop decision describes the recorded run; it is not a hard-coded failure prediction. No final held-out command is provided for a policy with zero authorized arms.
