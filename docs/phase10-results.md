# Phase X — Numerically qualified shared batching

This report records the Phase X investigation on Sonion. Qualification and serving experiments are in progress; the diagnostic results below do not promote a backend. Original native BF16 remains the default, and the previously qualified batch-one graph remains available explicitly.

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

Five focused GPU tests passed for capacities 2/4/8, short/long companions, reversed placements, cache poisoning, varying forced lengths, slot refill, future-label independence, invalid IDs, context boundaries, natural EOS, and fixed-output length. Five new reservation tests also passed. The complete inherited suite will be rerun after integration.

The expanded companion control plans cover every active count at capacities 1/2/4/8, first/last/cyclic target placements, identical and unrelated short companions, one genuine long-document companion, repeats, and more jobs than slots. Short artificial reference cycles are explicitly marked and serve as isolation controls, not task-quality evidence. A separate small full-prefill control repeats one 512-token prompt through native batches 1/2/4/8 and records last-token layer states. Seven CPU tests validate plan coverage, causal position schedules, and full-vocabulary comparison math. [Companion controls](../rift/phase10_companions.py), [plan and metric tests](../tests/test_phase10_companions.py)

## Execution interruption

Sonion rebooted at 17:19 on November 7 while canonical validation was unfinished. The reboot trigger is unknown. Completed analysis and development reports were retained; twelve partial validation NPY files and the original log were archived. Validation was restarted against the unchanged reservation and weights. A temporary current-user worker resumes unfinished selection runs after logon, preserving completed artifacts; it removes its scheduled task after selection completes. This does not mix timing windows into a paired performance claim. No final held-out cases had been evaluated at the interruption. [Recovery record](../experiments/sonion-phase10-recovery.json)
