# Phase IV on Sonion

Phase IV targets the three BF16 projections in Qwen2.5-3B-Instruct's SwiGLU FFN. The pinned checkpoint has 36 layers, a 2,048-wide residual stream, and 11,008 intermediate channels. Transformers runs three bias-free linear layers with SiLU and multiplication between the first two projections and the third. Sonion uses the same RTX 5060 Ti, checkpoint revision and fused cuDNN attention preference as Phase III.

## Implemented paths

- **Native dense** uses the checkpoint's original PyTorch FFN. **Fused dense** keeps the three cuBLAS projections and uses one Triton launch for SiLU and multiplication. It is the whole-model performance and quality reference for the sparse arms. The isolated probe also measures a concatenated full-width gate/up GEMM to check whether a stronger dense reference changes the conclusion.
- **Packed static** ranks individual channels using calibration data, packs the gate and up rows and corresponding down columns once, and invokes two narrower cuBLAS GEMMs around fused SwiGLU. **Static indexed** uses contiguous channel blocks from the original matrices and the same runtime as the dynamic arms. This separates the effects of a fixed mask, the channel layout and the kernel.
- **Target prediction** uses 32 sampled coordinates from the first token's receiving-layer FFN input to predict block energy for the token group. **Cross-layer prediction** fits a separate linear map from the preceding layer's corresponding input coordinates to the receiver's salience. Each group uses a single mask. The online path uses a small GPU matrix multiply, top-k and sort, with no CPU readback. It uses the first token because a group-wide reduction that includes later tokens would leak future information into earlier positions.
- **Indexed execution** passes the selected IDs into two Triton kernels. A fused gate/up SwiGLU producer writes only the selected intermediate activations. The down kernel uses the matching weight columns. Each token tile executes the selected blocks directly from BF16 model weights. The original tensors remain intact and indexed variants require no duplicate FFN weights.
- **Corrected packed** estimates the omitted output with an independently fitted rank-64 affine correction. The training target is the exact omitted-channel output on a stride-eight sample of calibration tokens. It shares its packed weights with the corresponding uncorrected arm. The added GEMMs are charged separately from omitted full-width work.

Dispatch is request-scoped. An FFN policy can be paired with dense, target sparse, donor-guided or donor-score attention through the existing attention plan. The benchmark exercises the conservative eight-head target and donor-guided variants. Training, padded or batched calls, short inputs and cached continuation follow the native FFN. It preserves the original model parameters and K/V cache format.

## Calibration and measurement

The dense teacher collects per-channel SwiGLU energy and down-column-weighted energy. The weighted score is the sum of individual squared contributions before cross-channel cancellation or reinforcement. The offline selected-output diagnostic projects the actual retained activations to measure NMSE on identical hidden states. The oracle chooses blocks using the full activation and is evaluated only in offline diagnostics. Target and cross-layer ridge regressions predict the normalized block energies, with independent matrices per layer.

Eight generated archive prompts fit the teacher-based rankings and predictor. The packed schedules select eight layers with the lowest worst single-layer reconstruction error on two calibration prompts. The 75% indexed arms use those same layers, block budget and kernel. Four separate validation prompts measure salience and stability. Two calibration and two validation prompts then gate the candidate configurations. Every gated prompt must show at least 1.01× paired prefill speed, continuation KL at most 0.015 nats, an NLL increase at most 0.05, and preservation of dense-correct strict answers. The held-out prompts and corpus answers do not choose the gate winner.

The runner warms every arm, shuffles trial order, synchronizes CUDA and uses a fresh K/V cache. Fixed-work requests include prefill and eight identical one-token native decode calls. Quality records include first-token and continuation KL, reference NLL and greedy task answers. Reported 95% intervals resample prompts and corresponding trial rounds. Separate instrumented passes record stage-level CUDA events and last-token final hidden-state NMSE. The profiler reports framework and Triton stage boundaries. CUDA hardware counters remain unavailable under the Sonion Windows CUPTI setup. Host submission measurements in the isolated probe include Python, allocation and launch overhead.

## Isolated FFN economics

The probe uses the pinned geometry and BF16 randomized tensors. Medians use seven shuffled rounds. The indexed comparisons use 256-token groups except for the 128-channel paths, which test both 128 and 512 tokens.

| Isolated arm | 1,024 tokens | 4,983 tokens |
| --- | ---: | ---: |
| Native cuBLAS and eager SwiGLU | 3.22 ms | 15.28 ms |
| Native cuBLAS and fused SwiGLU | 3.13 ms | 14.67 ms |
| Concatenated dense gate/up and fused SwiGLU | 3.13 ms | 14.67 ms |
| Packed 64-channel groups, 75% width | 2.35 ms | 11.05 ms |
| Indexed 64-channel groups, 75% width | 2.32 ms | 13.24 ms |
| Indexed 128-channel groups, about 75% width | 2.41–2.43 ms | 13.30 ms |
| Indexed 256-channel groups, about 75% width | 2.53 ms | 13.28 ms |
| Indexed 64-channel groups, about 87% width | 2.69 ms | 16.00 ms |

On the 4,983-token fixture the two dense fusion choices tied. Keeping separate gate/up projections avoids copying about 3 GiB of full gate/up weights to make a second dense layout for all 36 layers. At the same 75% width, the indexed down phase took 6.16 ms versus 3.44 ms for packed cuBLAS, including the indexed loads. The 87% indexed path exceeded dense latency despite omitting rows and columns. Host submission medians were 0.19 ms for fused dense, 0.17 ms for packed 75% and 0.15 ms for indexed 75%. The launch and allocation envelope is small next to the indexed down penalty. The probe does not count internal cuBLAS launches or attribute the indexed penalty to HBM separately from kernel tiling and utilization.

[Raw isolated FFN timings and stage probes](../experiments/sonion-phase4-ffn-probe.json)

## Salience and cross-layer evidence

At equal 75% contiguous-block width, the validation averages over all 36 layers were 85.71% of weighted mass for static selection, 85.29% for the target predictor, 85.35% for the cross-layer predictor and 86.43% for the oracle. On the eight selected layers the respective values were 91.62%, 90.58%, 90.97% and 92.37%. Average prompt-level salience cosine against the layer mean was 0.997. Adjacent same-index salience correlation was near zero, so the experiment trains a map into receiver block IDs.

Individual-channel packing had a stronger signal. On the selected layers it preserved 99.77% of weighted energy at 75% width. Magnitude-only hindsight retained 99.76% on the same validation cases. Actual same-state output NMSE averaged 0.00230 for packed 75%, 0.00054 for packed 87%, and 0.04576 for the 75%-width contiguous-block oracle on the selected layers. The contiguous blocks contain a mixture of important and unimportant channels. The oracle optimizes the weighted energy proxy within that constraint. It can have more error than a path allowed to pick individual channels.

## Whole-model primary run

Seven prompts from 1,539 to 5,696 tokens ran five randomized timing rounds. The held-out quality set includes 12 Qasper cases, four distant passphrase prompts and six short tasks. The short tasks exercise the native fallback. The four long passphrase prompts and all Qasper prompts exercise FFN sparsity. The model's four gate answers contained the correct passphrase but used a full sentence, so the primary gate's strict exact-answer check was vacuous. KL and NLL still rejected all sparse arms. The supplementary run also checks whether the expected phrase is present.

| FFN and attention arm | Prefill speed vs. fused dense | Fixed-work speed (95% interval) | Qasper F1 | Worst continuation KL |
| --- | ---: | ---: | ---: | ---: |
| Fused dense | 1.0000 | 1.0000 | 0.5083 | 0 |
| Native dense | 0.9764 | 0.9842 (0.9793–0.9910) | 0.5170 | <0.0001 |
| Packed 75% | 1.0408 | 1.0295 (1.0251–1.0337) | 0.5022 | 0.2448 |
| Packed 87% | 1.0211 | 1.0157 (1.0102–1.0188) | 0.5191 | 0.0510 |
| Static indexed 75% | 1.0424 | 1.0218 (1.0111–1.0309) | 0.3748 | 0.9120 |
| Target predictor 75% | 1.0424 | 1.0219 (1.0096–1.0300) | 0.3795 | 0.8015 |
| Cross-layer predictor 75% | 1.0425 | 1.0173 (1.0117–1.0345) | 0.4040 | 0.7128 |
| Target sparse attention, fused dense FFN | 0.9990 | 0.9980 (0.9927–1.0061) | 0.5090 | 0.0331 |
| Target sparse attention and packed 87% | 1.0203 | 1.0132 (1.0086–1.0174) | 0.5366 | 0.0838 |
| Donor-guided attention and packed 87% | 1.0206 | 1.0126 (1.0068–1.0161) | 0.5332 | 0.0517 |

Fusing just SiLU and multiply improved full-model prefill by about 2.4% versus native, while keeping the full-width projections. It had negligible forced-logit divergence and the same 7/21 strict result, but the greedy Qasper answers still shifted on some cases. Packed 87% added a 2.1% prefill gain versus fused dense, kept every dense-correct strict answer and recorded zero Qasper F1 losses in this slice. Its validation reference NLL increased by 0.062 on one prompt, exceeding the 0.05 gate. Packed 75% exceeded the NLL budget by more, and the indexed arms lost a dense-correct answer. The selected policy was dense.

The cross-layer predictor slightly improved retained mass and reduced the worst observed KL relative to the target predictor. Its Qasper F1 increased from 0.380 to 0.404, while fixed-work speed was lower and its salience score trailed the static block ranking. Both dynamic arms incurred about 0.6–0.7 ms of prediction on the separately profiled 6,329-token prompt. Indexed down projection took roughly 68 ms across eight layers, compared with 36.5 ms for packed 75% at the same width. That layout cost was much larger than mask inference. The attention combinations were explicit ablations. They added no request speed over packed 87% alone and increased worst continuation KL in this slice.

On the longest profiled prompt the fused dense FFN stage spans totaled about 675 ms, with 422 ms in gate and up, 37 ms in SwiGLU and 215 ms in down. The isolated projection and layout results, along with the speed change under narrower cuBLAS GEMMs, point to projection throughput as the largest prefill lever. The instrumentation cannot separate hardware memory stalls and compute utilization. The dense activation fusion raised peak prefill allocation from about 655 to 677 MiB. Packed 75% and 87% used about 671 MiB of incremental prefill allocation and required 774 MiB and 900 MiB of resident packed weights respectively. The two packs were prepared in 31.6 ms total and co-resident in the comparison. Training, teacher inspection and scheduling took about 9.5 s before inference.

At 5,696 tokens the 75% path skipped 125.4 million token-channel positions across eight layers, for 770.5 billion logical MACs across gate, up and down. Packed 87% skipped 64.2 million positions and 394.2 billion MACs. The packed path executes narrower GEMMs and the indexed path executes fewer Tensor Core tiles. These work counts exclude hardware padding and dispatch costs, which remain in the wall timings.

[Primary raw measurements, policy diagnostics and answers](../experiments/sonion-qwen25-phase4.json)

## Conservative coverage and residual correction

The supplementary study adds an independent four-document MultiFieldQA slice with inputs from 3,372 to 7,983 tokens. It times three shuffled rounds and evaluates two long coding and reasoning cases. The four-layer packed policy retains 9,600 of 11,008 channels in layers 1, 2, 3 and 5, using zero-based indices. It passed the speed, KL, NLL and answer-content gates on calibration and validation. The gate audit checked the expected phrase inside the generated answer and confirmed the primary and supplementary decisions.

| Arm | Prefill speed vs. fused dense | Fixed-work speed (95% interval) | MultiFieldQA F1 | Worst continuation KL |
| --- | ---: | ---: | ---: | ---: |
| Fused dense | 1.0000 | 1.0000 | 0.3356 | 0 |
| Packed 87%, four layers | 1.0097 | 1.0081 (1.0011–1.0148) | 0.3356 | 0.0056 |
| Packed 87%, eight layers | 1.0196 | 1.0196 (1.0137–1.0246) | 0.3356 | 0.5207 |
| Packed 87%, eight layers with correction | 1.0164 | 1.0124 (1.0073–1.0186) | 0.3356 | 0.4887 |
| Static indexed 75% | 1.0135 | 1.0159 (1.0052–1.0251) | 0.5401 | 0.8410 |
| Target predictor 75% | 1.0127 | 1.0157 (0.9879–1.0325) | 0.5401 | 0.5458 |
| Cross-layer predictor 75% | 1.0128 | 1.0157 (0.9873–1.0276) | 0.3356 | 0.3191 |
| Target attention and packed 87%, four layers | 1.0096 | 1.0091 (1.0029–1.0154) | 0.3356 | 0.0845 |
| Donor-guided attention and packed 87%, four layers | 1.0097 | 1.0098 (1.0030–1.0152) | 0.3356 | 0.1776 |

The four-layer policy generated the same text as fused dense on all six supplementary cases. Both missed the coding and reasoning answers, limiting evidence for those tasks. One document's NLL rose by 0.086 nats and the coding case rose by 0.071, exceeding the calibration gate's 0.05 allowance if applied independently to held-out results. The policy used 450 MiB of resident packed weights and reached the same 949 MiB peak additional prefill allocation as fused dense. At 7,983 tokens, prefill was 1,331 ms versus 1,344 ms for fused dense.

The rank-64 correction took about 1.39 s to fit, added 4.0 MiB to the shared eight-layer pack and cost 3.42 ms on the longest profiled prompt. It slightly lowered worst held-out KL while raising median KL and exceeding the NLL allowance on a calibration case. It also reduced the fixed-work speed gain. The attention combinations had overlapping request-time intervals with FFN-only and much larger worst KL.

The correctness and kernel gates passed. The larger sparse paths also produced whole-model gains, with quality failures on independent cases. The four-layer path is the most conservative measured configuration, with a small request gain and an independent likelihood regression. The runtime keeps sparse paths opt-in and defaults to dense. The cross-layer experiment showed some improvement over the target predictor on Qasper, but the static block mask retained more salience and cross-layer prediction lost that task advantage on MultiFieldQA.

[Supplementary raw timings, answers and correction data](../experiments/sonion-qwen25-phase4-multifield.json)

## Research sources

- Deja Vu motivates cheap input-dependent prediction and earlier-layer features. Its released OPT implementation uses gather-GEMV and schedules predictions around tensor-parallel communication. Rift independently implements a blockwise BF16 prefill path for Qwen SwiGLU. The inspected Deja Vu subtree has an Apache-2.0 license. [Paper](https://proceedings.mlr.press/v202/liu23am.html) · [OPT model implementation](https://github.com/FMInference/DejaVu/blob/master/Dejavu/src/models/gpt_mlp_sparse.py) · [License](https://github.com/FMInference/DejaVu/blob/master/Dejavu/LICENSE)
- FastForward motivates shared token-block plans, layer-sensitive budgets and a small output correction. The authors train a nonlinear compensator. Rift uses causal first-token features, ridge regression and an optional affine residual fit. The paper and author publication page did not expose a reference implementation during inspection. [Paper](https://arxiv.org/html/2602.00397v1) · [Author publications](https://mgagrani.github.io/publications/)
- Prox separates inexpensive mask prediction from exact selected gate, up and down projections. Its INT4 proxy kernels target batch-one decode. The prefill measurements here use BF16 projections and a low-dimensional regression rather than computing proxy SwiGLU scores for the full intermediate width. [Paper](https://arxiv.org/html/2607.27591v1)
- PowerInfer's hot/cold locality motivates measuring cross-prompt stability. Its CUDA sparse operators and hybrid scheduling are designed around activation-sparse models. Rift uses its own kernels and keeps all FFN work on the GPU. The inspected PowerInfer repository is MIT-licensed. No upstream implementation code was imported into Rift from any of these projects. [PowerInfer](https://github.com/Tiiny-AI/PowerInfer) · [CUDA operators](https://github.com/Tiiny-AI/PowerInfer/blob/main/ggml-cuda.cu) · [License](https://github.com/Tiiny-AI/PowerInfer/blob/main/LICENSE)

## Reproduce

The following commands use the pinned Sonion environment and the LongBench archive from Phase III. The archive SHA-256 and checkpoint weight hashes are in the run outputs. [LongBench dataset](https://huggingface.co/datasets/zai-org/LongBench/tree/f72191f71cd6fcd0da8a54f0915078efda579449)

```powershell
$lab = Join-Path $env:USERPROFILE 'rift-lab'
$py = Join-Path $lab '.cross-layer-env/Scripts/python.exe'
$model = Join-Path $lab 'models/qwen25-3b-instruct'
$archive = Join-Path $lab 'longbench-f72191f.zip'
& $py -m unittest discover -s tests -q
& $py -m rift.ffn_probe --output ffn-probe.json
& $py -m rift.phase4_experiment --model $model --qasper $archive --multifield-count 0 --repetitions 5 --output phase4.json
& $py -m rift.phase4_experiment --model $model --qasper $archive --multifield-only --multifield-count 4 --repetitions 3 --output phase4-multifield.json
```
