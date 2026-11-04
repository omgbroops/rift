# Phase II results on Sonion

Qwen2.5-3B-Instruct ran in BF16 on the RTX 5060 Ti with PyTorch 2.10.0+cu128, Transformers 5.22.1 and native Windows Triton 3.6.0.post26. The checkpoint matches Phase I. The longest timed prompt has 4,983 tokens. Six timed prompts cover registry and prose retrieval plus policy/specification questions, with three shuffled repeats per arm. The separate quality pass adds six reasoning, coding and long-form cases.

## First compact path

Relative speed is the median of per-prompt wall-time ratios against fused cuDNN. Peak is additional allocated memory above the start of the prefill, as tracked by PyTorch.

| Variant | Relative prefill speed | Peak prefill allocation | Exact answers |
| --- | ---: | ---: | ---: |
| Fused cuDNN | 1.0000× | 571 MiB | 4/10 |
| Split dense control | 0.9784× | 934 MiB | 4/10 |
| Phase I structural | 0.9869× | 780 MiB | 4/10 |
| Compact, all donor tiles | 0.9982× | 586 MiB | 4/10 |
| Compact, 16 tiles per query tile | 0.9987× | 586 MiB | 4/10 |
| Compact, expanded coverage | 0.9964× | 586 MiB | 5/10 |

On the 4,983-token prompt, fused cuDNN, Phase I structural reuse and bounded compact replay took 802.5, 815.9 and 803.5 ms respectively. Compact replay removed about 194 MiB of peak prefill allocation relative to Phase I, with about 15 MiB still above fused dense.

### Where the time went

On the longest prompt, the Phase I source stages spent 3.03 ms on explicit QK, 6.20 ms on masking and softmax, and 2.27 ms on source PV, summed over the two donor layers. Compact replay restores native donor attention and eliminates these explicit source stages. In the initial bounded replay the two target routing stages took 0.62 ms, the fused consumers took 0.55 ms, and complement gathers and scatters took 0.73 ms. The all-tile consumer took 1.61 ms with only 0.03 ms of routing. These are instrumented CUDA event spans, distinct from model-level latency.

The longest-prompt ATen profile recorded 36 cuDNN attention calls in both dense and compact arms. Phase I structural reuse made 35 `index_select` calls, eight `index_copy_` calls and two explicit `baddbmm` score calls. The first compact arm recorded 11 selects, two copies and zero explicit full-map score calls. Triton device launches are outside these ATen counts. Windows CUPTI initialization failed, so hardware-level HBM bytes and GPU kernel counts are unavailable.

The isolated kernel probe selected 64-token query tiles. At 4,983 tokens the median router event time fell from about 426 µs with Torch to 56 µs with Triton. Packed 64-token replay took 257 µs for the four-head fixture. The 32-token split-query version took 296 µs.

### Coverage and assignment

The same calibration matrices and six-pair limit gave the following offline policies. A replay stream corresponds to one donor head and one receiving V group. Only the last policy was used for expanded GPU evaluation.

| Maximum layer distance | Assignment | Receiver heads | Replay streams | Calibration head NMSE |
| ---: | --- | ---: | ---: | ---: |
| 1 | One-to-one | 12 | 12 | 0.131 |
| 1 | Many-to-one | 12 | 8 | 0.128 |
| 3 | One-to-one | 13 | 13 | 0.140 |
| 3 | Many-to-one | 15 | 11 | 0.156 |

The chosen policy retains at most one donor snapshot at a time and uses three nonadjacent pairs. It trades greater coverage for higher calibration error than the adjacent-only policies. With aliases enabled, the last pair writes six receiving heads from two replay streams.

## Tuned routing and replay

| Variant | Relative prefill speed | Relative first-token speed | Exact answers | Median / worst forced-continuation KL |
| --- | ---: | ---: | ---: | ---: |
| Fused cuDNN | 1.0000× | 1.0000× | 4/10 | 0 / 0 |
| Phase I structural | 0.9880× | 0.9880× | 4/10 | 0.00161 / 0.00948 |
| Tuned compact, eight heads | 0.9996× | 0.9996× | 4/10 | 0.00207 / 0.01049 |
| Tuned expanded, 15 heads | 0.9984× | 0.9983× | 5/10 | 0.02645 / 0.21326 |

On 4,983 tokens, dense took 802.3 ms, Phase I took 815.7 ms, tuned eight-head replay took 802.6 ms, and tuned expanded replay took 803.4 ms. The eight-head routing stages fell from 0.582 ms to 0.058 ms, while dense-complement gathers and scatters still took 0.71 ms. In the expanded arm, tuning reduced routing from 1.71 ms to 0.21 ms and the consumers from 1.13 ms to 0.83 ms. Expansion also increased the number of complements gathered and scattered, which together took 1.97 ms in the tuned arm.

On that prompt, the tuned expanded arm omits 23.84 billion logical full-width causal QK MACs and has an upper bound of 6.51 billion padded replay MACs. The same mapping without identical-output sharing has a replay bound of 8.87 billion. These numbers describe tile arithmetic. The kernel timings and prefill timings are the measured performance evidence. Both tuned variants retain about 15 MiB of additional prefill allocation over cuDNN.

The short reasoning and coding prompts expose baseline errors and some truncated answers. Expanded coverage corrected one failed retrieval, while the larger forced-logit shifts expose a quality cost that the aggregate exact-match score misses. Long-form lexical coverage was 1.0 and 0.8 for dense and the tuned eight-head arm, and 1.0 on both cases for the tuned expanded arm. Greedy decode rates are preserved in the raw output. Generation length and fixed variant order make them unsuitable for attributing a decode speedup.

[Raw tuned run and per-head diagnostics](../experiments/sonion-qwen25-phase2-tuned.json)

## Longer-context check

Two separate, previously unused retrieval prompts used the frozen policy with five shuffled repeats per arm. Both used the same checkpoint and fused cuDNN baseline.

| Tokens | Fused cuDNN | Phase I structural | Tuned eight-head replay | Tuned 15-head replay |
| ---: | ---: | ---: | ---: | ---: |
| 7,380 | 1,241.43 ms | 1,263.55 ms | 1,241.69 ms | 1,241.40 ms |
| 7,371 | 1,246.13 ms | 1,273.11 ms | 1,245.44 ms | 1,245.55 ms |

Tuned replay cut about 513 MiB of peak prefill allocation versus Phase I at this length and used about 22 MiB more than cuDNN. The sub-millisecond differences between compact and cuDNN fell within overlapping timing ranges. Both prompts failed exact retrieval in every arm, and expanded reuse changed the generated answer on one. These runs establish latency parity at this scale and provide limited evidence about long-context task quality. [Raw longer-context run](../experiments/sonion-qwen25-phase2-long.json)

The measured gain is in the reuse implementation. The largest explicit donor-map stages disappeared and the router became cheaper. Complement layout work remains, and the expanded policy modifies only 15 of the model's 576 query heads. The other attention heads, full-width Q/K/V projections and feed-forward layers still determine most of the whole-model time.

## Layer-specific correction diagnostic

This offline comparison fits short calibration prefixes and measures mean head-output NMSE on separate 192-token prefixes. The donor-free control fits the same rank-eight target projections with donor gain fixed at zero.

| Correction | 24 → 25 NMSE | 34 → 35 NMSE |
| --- | ---: | ---: |
| Direct probability reuse | **0.215** | 0.198 |
| Donor plus rank one | 0.355 | 0.194 |
| Donor plus rank four | 0.415 | 0.160 |
| Donor plus rank eight | 0.324 | **0.158** |
| Donor-free rank eight | 0.480 | 0.205 |

Direct reuse had the lowest error on the first pair. Rank four nearly matched rank eight on the second, and the donor-free control lost that gain. These are offline quality measurements. The serving experiment uses direct compact replay, since this study establishes no timing benefit for a correction. [Raw correction comparison](../experiments/sonion-qwen25-phase2-corrections.json)

[Raw first run](../experiments/sonion-qwen25-phase2.json) · [Frozen mapping](../experiments/sonion-qwen25-phase2-policy.json) · [Kernel probe](../experiments/sonion-qwen25-phase2-kernel-probe.json) · [Dataflow and cost model](phase2-replay.md)
