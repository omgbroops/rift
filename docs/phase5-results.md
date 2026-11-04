# Phase V stable-core adaptive FFN

Phase V tests whether a causal adaptive remainder improves on static packing at the same retained width. The model is the pinned BF16 Qwen2.5-3B-Instruct checkpoint on Sonion's RTX 5060 Ti. The performance reference is Phase IV's full-width fused SwiGLU with cuDNN attention. All Phase V arms use dense attention so the FFN effects can be attributed separately.

Static packing had the best matched-width prefill time. Adaptive routing recovered a small amount of the teacher's weighted salience, but the gains did not translate into a better speed–quality tradeoff. Fused dense passed the deployment gate. The sparse paths remain opt-in.

## Data and stability

The dense teacher captured 20 calibration and 12 independent validation prompts, from short factual questions to technical documents over 7,000 tokens. The held-out set contains 40 cases, including 13 Qasper and 11 MultiFieldQA questions plus 16 procedurally distinct synthetic cases. All 24 held-out document questions are new relative to Phase IV. Each archive subset is selected by deterministic hash order with one question per distinct document, then partitioned before model output is collected. Synthetic cases cover code tracing, reasoning, constraints, distant retrieval, technical policy questions, factual QA, summarization and operator handoffs. The writing scores check required phrases and word counts. They provide a narrow quality signal. [Pinned LongBench archive](https://huggingface.co/datasets/zai-org/LongBench/tree/f72191f71cd6fcd0da8a54f0915078efda579449)

The analyzer records activation mean square, prompt-level weighted contribution mean, maximum and variance, and the fraction of 256-token groups in which each channel ranks in the top quartile. Weighting uses squared down-projection column norms. The same-state reconstruction probe measures the actual selected output and computes the signed cross term between the retained output and the residual. A negative term indicates cancellation and a positive term indicates reinforcement. The score used to rank individual channels omits those interactions.

| Comparison | Median top-quartile overlap | Median rank correlation | Median salience cosine |
| --- | ---: | ---: | ---: |
| Across calibration domains | 0.627 | 0.669 | 0.676 |
| Shorter versus longer half of calibration | 0.776 | 0.840 | 0.864 |
| First versus last group | 0.712 | 0.778 | 0.784 |
| First versus last, excluding single-group prompts | 0.678 | 0.718 | 0.649 |

These medians span all 36 layers and, for domains, all domain pairs. The median layer had 1,068 channels in the top quartile for at least 75% of observed groups. It had 2,800 channels with top-quartile frequency at most 5% and maximum prompt share below the uniform channel share. The remaining channels were conditional or unclassified by these criteria. The runtime core is wider than the high-frequency class and uses a weighted blend of mean prompt contribution and median group contribution. On layers 1, 2, 3 and 5, the static 87.5%-width masks fit in each individual calibration domain retained nearly all weighted energy in the validation domains. That near-saturation concerns the salience proxy. It does not set a bound on downstream KL or NLL.

The manifest lists the five NumPy archives and the channel fields. Each array key has the form `layer_07_channel_mean_mass`. The arrays preserve the original float32 values. [Channel and domain statistics manifest](../experiments/sonion-phase5-channel-stability/manifest.json)

## Execution and controls

- The allocator measured local output NMSE at four core-to-residual ratios on every layer. It screened eight candidate layers and timed single-layer static packs at three retained widths. It measured calibration KL and reference NLL on those same isolated arms. The joint schedule assigns up to four layers, reserving half of the per-case numerical budget during isolated selection. Unassigned layers run dense. The raw output records layer scores and the frozen channel IDs.
- Each selected layer has a packed core and two equal-width residual alternatives, fitted on calibration group contribution. The first profile uses the highest average residual after excluding the core. The second favors groups where the first profile leaves the most weight behind and is refined on groups it serves better. Each alternative is disjoint from the core. The alternatives can overlap each other because only one executes per group.
- The grouped hybrid runs the core with two cuBLAS GEMMs and fused SwiGLU. Two Triton launches compute the residual from a packed bank using the profile ID directly. The down kernel adds its contribution to the core buffer. The fixed bank arm uses profile zero everywhere, while target and cross-layer arms use learned predictors. The matched static control retains the same number of channels and packs a calibration-mean ranking into one FFN.
- The packed profiles arm shares a fixed first 256-token prefix policy and chooses the suffix profile using that suffix's first available hidden state. The confidence arm always computes the prefix dense and uses the same causal suffix feature to choose a small profile, a wider static pack or dense. The full fallback computes every channel in both prefix and suffix. The confidence rule uses calibration feature-distance quantiles and a predicted margin. The host profile index read is part of the timed request. The grouped predictors keep their decisions on the GPU.
- The static-bias arm uses the matched pack and a BF16 down-projection bias fitted from mean omitted calibration contribution. The wider static control computes 512 additional genuine channels per selected layer. Both comparisons charge the online inference cost. The Phase IV packed and indexed controls refit the Phase IV calibration procedure with its original seed and layer set.

All online paths preserve the original weights, K/V cache format and native cached continuation. Experimental FFN policies require explicit request-local opt-in. The decoder sees the original native FFN for unsupported calls. The group predictor uses the first token of each group and, for the cross-layer arm, the same position in the previous FFN input. Routing never pools later tokens into a decision that affects an earlier position.

## Selection and reconstruction

The calibration allocator chose layers 7, 1 and 35, with zero-based indices. Layer 7 uses a 65% core plus a 20% remainder. Layers 1 and 35 use 80% plus 10%. Widths are rounded down to multiples of 64. The isolated calibration screen did not assign a layer at the 75% plus 12% budget under its half-budget risk limits. The 85% plus 5% ratio shares the 90% retained width and was evaluated as an offline alternative and in the isolated kernel probe.

| Core + remainder | Static retained mass | Target | Cross-layer | Two-profile oracle | Individual-channel oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| 65% + 20% | 0.99580 | 0.99591 | 0.99585 | 0.99610 | 0.99791 |
| 75% + 12% | 0.99635 | 0.99644 | 0.99637 | 0.99663 | 0.99812 |
| 80% + 10% | 0.99730 | 0.99737 | 0.99735 | 0.99754 | 0.99861 |
| 85% + 5% | 0.99730 | 0.99735 | 0.99731 | 0.99748 | 0.99848 |

The table averages held-out validation group masses over the eight screened layers. Target and cross-layer predictors vary little from static. Even the oracle choosing the better fitted profile improves mass by only 0.018–0.030 percentage points over static. The unconstrained remainder oracle has more room to improve, but it uses the dense intermediate activation and has no inference timing claim.

| Layer | Core-only mean NMSE | Static mean / worst NMSE | Profile zero mean / worst NMSE | Mean static cross term |
| --- | ---: | ---: | ---: | ---: |
| 7 | 0.02783 | 0.00227 / 0.00308 | 0.00227 / 0.00309 | −0.00098 |
| 1 | 0.0000095 | 0.0000091 / 0.0000129 | 0.0000084 / 0.0000125 | +0.00056 |
| 35 | 0.00252 | 0.00105 / 0.00277 | 0.00107 / 0.00259 | +0.00662 |

The reconstruction probe samples one activation in eight on six independent validation prompts. The signed term changes sign across layers, and profile zero can slightly improve the worst case while raising the mean. The core-only path drops a materially larger part of the real down projection in layer 7.

## Performance and quality protocol

The model runner warms each arm, randomizes the trial order, synchronizes CUDA and starts with fresh cache state. Every fixed-work trial runs eight identical native decode steps following prefill. Raw measurements contain TTFT, native decode and total request timing, peak and incremental PyTorch allocation, projected channel work and request-level fallback decisions. The profile records instrumented GPU spans for core, residual, predictor and packed execution. Predictor spans around a host decision can include waiting for previously queued work. Windows CUPTI limitations from the earlier Sonion runs preclude hardware counters here.

Phase IV's gate requires at least 1.01× median paired prefill speed, at most 0.015 mean forced-continuation KL and no more than 0.05 reference NLL increase on every calibration and validation gate prompt. It also preserves dense-correct exact answers and retrieval phrase matches. The held-out analysis reports these thresholds independently alongside exact-match and F1 regressions and greedy output changes. Short factual prompts run the fallback. The open generation checks use a 72-token ceiling for handoffs and a 32-token ceiling for the other study prompts.

## Calibration and validation decision

The gate evaluated six calibration and six validation cases across code, reasoning, constraints, retrieval and both document QA datasets. Each case used three randomized rounds. The table gives the worst result across those twelve cases for each criterion.

| Arm | Minimum paired prefill speed | Maximum KL | Maximum NLL increase |
| --- | ---: | ---: | ---: |
| Phase IV packed 75% | 1.0367 | 0.25315 | 0.98535 |
| Phase IV indexed | 1.0084 | 1.84476 | 2.02451 |
| Matched static | 1.0064 | 0.00856 | 0.03762 |
| Core only | 1.0138 | 0.06730 | 0.08102 |
| Hybrid fixed bank | 1.0061 | 0.01003 | 0.13241 |
| Hybrid target | 1.0066 | 0.02256 | 0.09113 |
| Hybrid cross-layer | 1.0046 | 0.02256 | 0.09113 |
| Packed profiles | 1.0018 | 0.01436 | 0.14874 |
| Confidence fallback | 0.9872 | 0.01120 | 0.01509 |
| Larger static | 1.0035 | 0.00798 | 0.06642 |
| Matched static with bias | 1.0066 | 0.02222 | 0.40409 |

The gate selected dense. Matched static and confidence met the numerical and answer-quality checks and missed the speed floor. Core-only met the speed floor and failed both numerical checks. A wider pack and a static bias each increased worst NLL on this split, despite using more genuine channels or adding the mean omitted contribution. All held-out arms remain diagnostics. The experiment uses dense attention throughout because no sparse FFN policy passed the independent FFN gate.

## Whole-model held-out results

Eight cases from 765 to 7,794 tokens ran four randomized timing rounds. All 40 cases ran forced and greedy quality evaluation. The over-budget count flags either a reference NLL increase above 0.05 or continuation KL above 0.015 on any one case.

| Arm | Prefill speed | Fixed-request speed (95% interval) | Qasper / MultiFieldQA F1 | Worst NLL increase | Over budget |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fused dense | 1.0000 | 1.0000 | 0.3506 / 0.3871 | 0 | 0/40 |
| Native dense | 0.9783 | 0.9838 (0.9769–0.9954) | 0.3504 / 0.3871 | 0 | 0/40 |
| Phase IV packed 75% | 1.0389 | 1.0253 (1.0097–1.0331) | 0.3381 / 0.3749 | 2.400 | 18/40 |
| Phase IV indexed | 1.0387 | 1.0151 (1.0032–1.0278) | 0.2944 / 0.3880 | 4.165 | 33/40 |
| Matched static | 1.0068 | 1.0026 (1.0003–1.0098) | 0.3484 / 0.3871 | 0.704 | 14/40 |
| Core only | 1.0150 | 1.0092 (1.0021–1.0139) | 0.3512 / 0.4237 | 0.995 | 16/40 |
| Hybrid fixed bank | 1.0062 | 1.0045 (0.9998–1.0097) | 0.3480 / 0.3871 | 0.912 | 15/40 |
| Hybrid target | 1.0059 | 1.0050 (0.9992–1.0100) | 0.3536 / 0.3923 | 0.832 | 13/40 |
| Hybrid cross-layer | 1.0065 | 1.0023 (0.9968–1.0076) | 0.3484 / 0.3923 | 0.786 | 13/40 |
| Packed profiles | 1.0041 | 1.0052 (0.9980–1.0099) | 0.3484 / 0.3871 | 0.812 | 14/40 |
| Confidence fallback | 0.9970 | 0.9969 (0.9918–1.0045) | 0.3519 / 0.3871 | 0.372 | 10/40 |
| Larger static | 1.0041 | 1.0020 (0.9978–1.0095) | 0.3519 / 0.3871 | 0.448 | 12/40 |
| Matched static with bias | 1.0069 | 1.0031 (0.9983–1.0094) | 0.3524 / 0.3679 | 0.490 | 13/40 |

All arms preserved the six strict answers that dense got right, including two constraint prompts, two distant retrieval prompts and the two short factual questions that used fallback. Dense missed exact answers on all coding, reasoning and policy cases and all 24 document questions, so document quality is primarily measured by partial F1 and likelihood. The target and cross-layer hybrids matched the dense summary phrase coverage of one out of three on both summaries and three out of three on both handoffs. These domain samples are too small to establish general task equivalence. The Phase IV packed control lost a dense-correct answer during gating even though it preserved the six held-out strict answers.

On the most affected Qasper case, static packing increased NLL by 0.704 nats with identical greedy text. Target and cross-layer hybrids increased NLL by 0.832 and 0.786 respectively on the same MultiFieldQA case, also with unchanged greedy text. The confidence arm changed greedy text on two cases and still breached the numerical budget on ten. The largest legacy packed regression was a 2.400-nat increase on a reasoning prompt. The raw output identifies every case and contains the forced KL, reference NLL, answers and scores.

TTFT ratios tracked the prefill ratios within about 0.0004 across arms. Median time for the eight native decode steps stayed around 209–211 ms. The 7,794-token case took 1,293.4 ms in dense and 1,284.8 ms with matched static. Static and the target hybrid both skipped 30.9 million token-channel positions and 190.0 billion logical gate, up and down MACs on that case. Confidence skipped 13.5 million positions and 83.0 billion MACs after using two wider routes and one full dense route. These are counts of the reduced projection shapes, before implementation padding.

The grouped target predictor took about 0.064 ms across the three layers on the longest profiled prompt. The previous-layer feature capture and cross predictor together took about 0.070 ms. The core and residual stages of the target arm took about 62.5 ms versus about 60.7 ms for the same-width static pack stages. Host-based profile and confidence routing took about 0.62 and 0.92 ms respectively. Across the eight timing cases, confidence chose the wider path 13 times and full dense 11 times. It chose the small profiles zero times. Plain packed dispatch chose profile one on just three of 24 layer requests. Final hidden NMSE on the longest profile was 0.00172 for static, 0.00194 for target, 0.00235 for cross-layer and 0.00072 for confidence.

The matched static pack used 340.5 MiB of extra resident tensors. The grouped hybrid used 392.3 MiB, the packed profiles 681.0 MiB and the confidence arm 1,039.5 MiB. All benchmark layouts shared storage where possible and used 2,546.4 MiB together. Preparation took 141 ms for those layouts and 9.4 s for the separate bias fit. Peak PyTorch allocation in the co-resident comparison was 9,538 MiB for fused dense and 9,531 MiB for matched static, of which about 930 and 922 MiB respectively were incremental prefill allocation. The total is for the benchmark process with all arms staged.

[Raw whole-model trials, frozen masks, layer screening and per-case quality](../experiments/sonion-qwen25-phase5.json)

## Isolated packing and residual execution

The layout probe uses actual BF16 layer 7 weights and randomized activations. The single pack and the fixed residual bank use identical channel IDs. The alternating bank switches its residual at each 256-token group. The table gives median CUDA time over seven randomized trials at 4,983 tokens.

| Core + remainder | Fused dense | Single pack | Fixed bank | Alternating bank | Repack on request |
| --- | ---: | ---: | ---: | ---: | ---: |
| 65% + 20% | 14.632 ms | 12.457 ms | 12.518 ms | 12.502 ms | 13.480 ms |
| 75% + 12% | 14.655 ms | 12.743 ms | 12.765 ms | 12.740 ms | 13.783 ms |
| 80% + 10% | 14.657 ms | 13.125 ms | 13.193 ms | 13.188 ms | 14.197 ms |
| 85% + 5% | 14.659 ms | 13.125 ms | 13.152 ms | 13.175 ms | 14.194 ms |

The residual bank came close to single-pack speed at this length. At 7,936 tokens the 65% plus 20% alternating bank took 21.215 ms versus 19.622 ms for the single pack. Smaller residuals narrowed that gap. Runtime repacking added about 1 ms to a single layer at 4,983 tokens and could exceed the fused dense time at 1,024 tokens. The probe charges one weight packing per request. Per-group repacking would repeat that work. The implementation keeps all runtime profiles prepacked.

[Raw isolated layout trials, projection stages and same-mask output NMSE](../experiments/sonion-phase5-hybrid-probe.json)

## Attribution

Phase V inherits Phase IV's packed cuBLAS projections, Triton SwiGLU and causal regression features. Hot/cold neuron locality and blockwise FFN prediction are established ideas. The experiment here compares a shared contiguous core, bounded residual alternatives and causal dispatch at matched width on this checkpoint. The profile training, bank layout and confidence gates are Rift implementations. [PowerInfer](https://github.com/Tiiny-AI/PowerInfer) · [FastForward](https://arxiv.org/html/2602.00397v1)

## Reproduce

```powershell
$lab = Join-Path $env:USERPROFILE 'rift-lab'
$py = Join-Path $lab '.cross-layer-env/Scripts/python.exe'
$model = Join-Path $lab 'models/qwen25-3b-instruct'
$archive = Join-Path $lab 'longbench-f72191f.zip'
$teacher = Join-Path $lab 'phase5-teacher.pt'
& $py -m rift.phase5_analysis --model $model --archive $archive --teacher $teacher --output channel-stability
& $py -m rift.phase5_experiment --model $model --archive $archive --teacher $teacher --output phase5.json
& $py -m rift.phase5_probe --model $model --teacher $teacher --results phase5.json --output hybrid-probe.json
& $py -m unittest discover -s tests -q
```
