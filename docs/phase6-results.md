# Phase VI on Sonion

## Checkpoint and experimental separation

Phase VI started at `0a98281`. All experiments used Qwen2.5-3B-Instruct BF16 at revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, the original weight shards, Windows, the RTX 5060 Ti, PyTorch `2.10.0+cu128`, Transformers `5.22.1`, and `triton-windows==3.6.0.post26`. The JSON artifacts record the weight hashes. Model-level profiles recorded 36 cuDNN SDPA calls per prefill. The dense candidates execute all 11,008 FFN channels in every layer and use the original native K/V format and decode path. The sparse policies were frozen and evaluated separately.

The reservation in [`sonion-phase6-splits.json`](../experiments/sonion-phase6-splits.json) preceded any Phase VI model output. It assigns 14 cases each to analysis, calibration, and validation and 80 to held-out. The held-out set contains 24 Qasper and 24 MultiFieldQA questions from distinct contexts plus 32 generated tasks spanning code tracing, arithmetic, constraints, distant retrieval, policy reasoning, summarization, handoffs, and factual QA. The archive hash and revision are pinned. A document hash excludes every question on each of 53 contexts observed in the available Phase III–V QA records. Synthetic seeds are split-specific. MultiFieldQA uses a 1,600-token minimum to supply enough new documents. Qasper retains the 3,200-token minimum, and both have an 8,192-token ceiling. The longest held-out prompt is 8,188 tokens. [Pinned LongBench archive](https://huggingface.co/datasets/zai-org/LongBench/tree/f72191f71cd6fcd0da8a54f0915078efda579449)

## Track A full-width execution

The new Triton kernel adapts Phase IV's indexed producer to compute all channels with direct addressing and a larger token tile. It loads each input tile once for two Tensor Core dot products. It rounds both projection accumulators to BF16 and rounds SiLU before multiplication, as in the original operator sequence. The kernel writes the combined activation, then calls the dense down projection. It retains the original gate, up, and down layouts and has zero persistent weight allocation. The runtime uses this tile at 768 tokens and above. Shorter eligible requests use the Phase IV fused activation, and unsupported inputs use native execution. The separately tested fused RMSNorm performs FP32 reduction and rounds the normalized input to BF16 before weight multiplication. Its reduction and reciprocal square root can round differently from ATen's. [Triton tiled matrix multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)

The projection epilogue removes the two standalone projection output allocations and their reads by activation. At 4,983 tokens the gate and up tensors together are 209.2 MiB, and avoiding their write and subsequent read removes 418.5 MiB of logical tensor traffic. These byte counts come from tensor shapes. The down projection reduces over all 11,008 activations. Eliminating that materialization in a tile-local kernel would require recomputing activations across output tiles or coordinating their reuse and reduction across thread blocks. The experiments retained the cuBLAS down projection.

### Isolated FFN audit

Thirteen randomized CUDA event trials per shape used the actual layer 7 checkpoint weights and synthetic BF16 inputs. The table reports median milliseconds. The selected epilogue uses a 64-by-64 output tile and a reduction tile of 32. The audit also compared three alternate tiles. The 256-token shape favored a different tile, so the tested model policy uses the selected epilogue from 768 tokens onward.

| Arm | 256 tokens | 1,024 tokens | 4,983 tokens |
| --- | ---: | ---: | ---: |
| Native | 0.945 | 3.282 | 16.285 |
| Phase IV fused activation | 0.940 | 3.179 | 15.687 |
| Concatenated gate/up GEMM | 0.914 | 3.190 | 15.688 |
| cuBLASLt preference request | 0.950 | 3.195 | 15.731 |
| Inductor FFN | 1.053 | 3.346 | 15.832 |
| Selected projection epilogue | 0.988 | 3.012 | 14.731 |

At 4,983 tokens the FFN performs 674.0 GFLOPs of projection work. The effective projection FLOPs divided by total FFN time rose from 43.0 to 45.8 TFLOP/s versus Phase IV. The event spans were 4.68 ms gate, 4.57 ms up, 0.79 ms activation, and 4.60 ms down for Phase IV. The epilogue measured 9.09 ms for the combined projection and activation and 4.76 ms for down in its separately instrumented pass. Median host submission spans were 0.350 and 0.297 ms. The epilogue lowered median incremental allocation from 333.3 to 124.1 MiB and matched the native isolated output on the three tested sizes.

Concatenation tied Phase IV at the largest size while adding 86 MiB per packed layer. The cuBLASLt preference emitted PyTorch's unsupported-on-Windows warning, so that arm verifies a preference request only. Dynamic full-graph Inductor compiled the isolated FFN with graph replay disabled. First invocation with a new Inductor cache directory took 5.26 seconds and steady-state time trailed Phase IV. Its 4,983-token output NMSE was 0.0000121. The audit retained the faster measured dense path for whole-model comparisons. [Isolated timings, preparation, and memory](../experiments/sonion-phase6-audit.json)

CUPTI returned `CUPTI_ERROR_INVALID_DEVICE`. The device trace contains zero usable kernel events. Effective FLOP rates, CUDA event spans, logical tensor traffic, and ATen dispatch counts are available, while Tensor Core occupancy, DRAM counters, and library-internal launch counts are unavailable on this setup. [CUPTI trace result](../experiments/sonion-phase6-trace.json)

### Dense validation

Fresh prefill and fixed-work request timing used six validation prompts with five shuffled rounds after warmup. Fixed requests append the same eight native decode tokens for each arm. Ratios below are baseline wall time divided by candidate wall time. Intervals bootstrap matched rounds and prompts.

| Arm | Prefill vs Phase IV fused | Fixed request vs Phase IV fused | Worst forced KL vs native | Max absolute reference NLL change vs native |
| --- | ---: | ---: | ---: | ---: |
| Native PyTorch | 0.9823× [0.9760, 0.9909] | 0.9883× [0.9758, 1.0016] | 0 | 0 |
| Phase IV fused | 1.0000× | 1.0000× | 0.00000457 | 0.000075 |
| Fused RMSNorm | 1.0494× [1.0400, 1.0820] | 1.0365× [1.0147, 1.0662] | 0.02894 | 0.2190 |
| Projection epilogue | 1.0594× [1.0316, 1.0792] | 1.0331× [1.0163, 1.0504] | 0 | 0 |
| Projection epilogue and fused RMSNorm | 1.1343× [1.0766, 1.1433] | 1.0649× [1.0306, 1.1060] | 0.02894 | 0.2190 |

The tight dense thresholds were forced KL ≤0.0002, absolute reference NLL change ≤0.02, final prompt-token hidden NMSE ≤0.0001, and preservation of designated dense-correct answers. The projection epilogue passed and was frozen before sparse analysis and final evaluation. The norm variants failed. The projection epilogue changed two validation greedy outputs, despite agreement on the reference continuations. The raw output records sampled layerwise FFN divergence, first-token KL, individual reference-token losses, and every trial. [Dense validation](../experiments/sonion-phase6-dense.json)

Against native PyTorch the epilogue reached 1.0756× prefill [1.0440, 1.0984] and 1.0525× fixed requests [1.0203, 1.0607]. Versus Phase IV fused, TTFT was 1.0598× [1.0314, 1.0796], and the native decode interval included parity. Across the validation timing runs, peak prefill allocation fell from 6,822.4 MiB to 6,541.5 MiB, a reduction of 280.8 MiB. The model has 5,886.0 MiB of resident parameters and the epilogue uses those allocations directly.

The 6,688-token instrumented run attributed 712.8 ms to the Phase IV FFN stages and 660.6 ms to the projection epilogue path. The fused projection plus activation span was 438.2 ms and the dense down span was 222.5 ms. There were 144 ATen `mm` calls in Phase IV and 72 with the epilogue. The latter replaces two ATen projection calls and one activation dispatch per FFN with one Triton launch. ATen counts describe framework dispatch and CUDA event spans include any gaps on the measured stream.

The two validation greedy differences were not reproduced in the paired epilogue replay. Fresh native and epilogue K/V tensors were bitwise equal on both prompts, and two independent native runs diverged at decode steps 15 and 29, respectively, where a top-two margin was zero in one run. This establishes that cached decode on the measured stack can vary even with identical prefill caches. On the largest RMSNorm validation regression, 24 of 73 norm calls differed locally from ATen on the same hidden states. The maximum same-state RMSNorm NMSE was $1.71\times10^{-9}$, despite the much larger final hidden and logit shifts. [Retrospective validation parity traces](../experiments/sonion-phase6-parity.json)

### CUDA Graph replay

Windows supported capture of the complete fresh prefill with cuDNN attention. The graph owns a shape-specific input slot and prefill buffers. Each lease copies new IDs and forks native cache metadata around the replay buffers. Native decode appends into the lease's cache. The caller consumes borrowed outputs on the capturing request stream, and the slot serializes use. A mismatched shape uses the eager callback. This API is suited to repeating exact shapes and charges the persistent buffers and capture separately. [PyTorch CUDA Graph semantics](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs)

| Tokens | Eager / graph median prefill | Paired prefill speedup [95% interval] | Paired fixed request speedup [95% interval] | Capture | Persistent allocation |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 | 47.52 / 41.93 ms | 1.1369× [1.1273, 1.1427] | 1.0225× [0.8611, 1.1118] | 1.785 s | 18.4 MiB |
| 1,024 | 146.00 / 141.39 ms | 1.0310× [1.0271, 1.0366] | 0.9768× [0.9627, 1.0233] | 0.664 s | 45.4 MiB |
| 4,983 | 780.48 / 772.11 ms | 1.0083× [0.9978, 1.0212] | 1.0110× [1.0019, 1.0211] | 1.919 s | 185.7 MiB |

The eager reference is the frozen Phase VI policy. Capture includes two warmup forwards, tracing and synchronization. TTFT improved 1.1307×, 1.0305×, and 1.0087× at the three shapes, respectively. All nine repeated prefill checks matched eager logits and cache lengths. One 256-token check had native cached-decode logit NMSE of 0.000100 and the other eight had zero. Capture cost, shape-specific storage, and variable fixed-work results favor explicit graph use for fixed-shape experiments. [Graph replay trials and cache checks](../experiments/sonion-phase6-graph.json)

## Track B intervention design

All 36 layers were tested singly at 9,728 of 11,008 channels on three analysis prompts. Width and training data are shared across these interventions. Phase V's robust down-weighted salience ranks the channels. Layer outputs are sampled along the sequence for same-state FFN NMSE and propagated residual-stream NMSE. The cumulative arms combine layers 1 and 7 and then 1, 7, 30, and 35. An additive control sums single-layer changes in log probabilities and normalizes the result. It measures where independent output shifts fail to predict the joint shift. Separately, each direction control derives an omitted-channel residual from the same input, preserves its pre-rounding norm, and uses its original sign, its negation, or one of three fixed coordinate sign patterns. The intervened tensor is rounded back to BF16 before later layers run.

On layers 1, 7, 30, and 35, ten disjoint 256-channel groups partition the 2,560 lowest-ranked channels. The group study measures output changes when each group is subtracted and when the first two groups are jointly subtracted. It correlates a ranking learned on three analysis prompts with measured risk on three separate calibration prompts. The sensitivity ranking uses maximum analysis-case risk, defined as forced KL divided by 0.015 plus positive NLL increase divided by 0.05. Selection uses offline forward interventions and needs neither gradients nor online prediction. The serving control actually packs and skips gate and up rows and down columns. Activation magnitude, robust salience, same-state group NMSE, downstream sensitivity, a wider salience pack, two-layer schedules, and the frozen Phase V static mask are evaluated against the selected dense backend. The actual speed gate remains 1.01× on every timed gate case, alongside per-case KL ≤0.015, NLL increase ≤0.05, and preservation of designated dense-correct answers.

### Error propagation and direction

Across 108 single-layer interventions, the Spearman correlation of same-state FFN NMSE with last hidden NMSE was 0.573. It was 0.295 for forced KL and −0.074 for signed reference NLL change. On the 3,955-token Qasper analysis case, layer 30 had same-state NMSE 0.000151 and reference NLL increase 0.133. Layer 35 had a larger NMSE of 0.001025 and an NLL increase of 0.024 on that same case. The largest observed single-layer NLL increase was 0.502 at layer 16 on Qasper. Local reconstruction captures residual energy, while downstream layers and the reference-token probabilities respond differently to where and in which direction the residual changes.

For a reference token $y$, the gradient of NLL with respect to logits is $p-e_y$. To first order, a layer perturbation $\Delta_l$ changes NLL through its projection onto $J_l^{\mathsf T}(p-e_y)$, where $J_l$ is the downstream Jacobian from the layer to the logits. Squared FFN error assigns the same score to equally large perturbations along different directions. The sign controls test that distinction directly, while the joint interventions show where first-order additivity breaks down.

The equal-norm layer 1 direction controls on the 1,042-token code task produced NLL changes from −0.031 to +0.247 at pre-rounding norm 0.06515. Across the five directions, KL ranged from 0.00046 to 0.00658. The controls subtract the omitted contribution from a separately rounded dense output. Actual packed GEMMs round the selected sum, so the directional results are diagnostic interventions and use a different rounding path from serving.

Single-layer effects also failed to compose reliably. On the code task the four-layer additive log-probability control predicted −0.165 NLL and the joint pack measured +0.028. On Qasper the two-layer intervention measured −0.0024 where the additive control predicted +0.0809. In the layer 7 group study on the code task, jointly subtracting two disjoint groups produced +0.0758 NLL where the sum of the two individual effects was −0.1179. These experiments measure downstream interactions after the receiving layer as well as BF16 rounding. The direction evidence concerns the sampled sign patterns.

| Layer | Activation mass | Weighted salience | Same-state NMSE | Downstream risk |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.164 | 0.164 | 0.164 | −0.091 |
| 7 | 0.139 | 0.139 | 0.188 | 0.418 |
| 30 | 0.697 | 0.697 | 0.697 | 0.176 |
| 35 | −0.285 | −0.285 | −0.285 | −0.115 |
| Mean across four layers | 0.179 | 0.179 | 0.191 | 0.097 |

The table reports Spearman correlation with risk on the separate calibration cases, across ten groups per layer. Sensitivity improved transfer on layer 7 and had weak or negative transfer on the others. The analysis and intervention run took 269 seconds including model load, with 12.9 seconds in teacher capture. The serving kernel uses a frozen packed weight layout. Given the limited transfer across layers, the sweep stopped at static selection. [Layer and channel interventions and frozen masks](../experiments/sonion-phase6-sensitivity.json)

### Calibration and validation gate

The gate used all 14 calibration and 14 validation cases for quality and four length-spaced cases in each split for timing, with three shuffled rounds after warmup. Every sparse candidate failed both the quality and speed requirements. The local-NMSE control reproduced the salience quality results. The sensitivity pack reduced some individual errors and increased the worst NLL regression relative to salience at exactly the same width. Two-layer schedules reduced the aggregate exposure and also produced less speedup.

| Sparse control | Layers | Prefill vs epilogue | Fixed request vs epilogue | KL/NLL violations | Worst forced KL | Worst NLL increase |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Salience | 4 | 1.0034× | 0.9985× | 8/28 | 0.0867 | 0.602 |
| Activation magnitude | 4 | 1.0035× | 0.9980× | 10/28 | 0.0723 | 0.654 |
| Local output NMSE | 4 | 1.0035× | 1.0023× | 8/28 | 0.0867 | 0.602 |
| Downstream sensitivity | 4 | 1.0041× | 0.9990× | 8/28 | 0.1273 | 0.994 |
| Wider salience | 4 | 0.9995× | 0.9991× | 5/28 | 0.0430 | 0.660 |
| Conservative sensitivity | 2 | 1.0010× | 1.0000× | 5/28 | 0.0226 | 0.208 |
| Conservative salience | 2 | 1.0014× | 1.0005× | 7/28 | 0.0688 | 0.307 |
| Frozen Phase V static | 3 | 1.0018× | 1.0024× | 8/28 | 0.0672 | 0.855 |

The gate selected the projection epilogue. The held-out comparison was specified to include sensitivity, matched salience, wider salience and the frozen Phase V mask as controls even when they missed the deployment gate. [Gate decisions and per-case observations](../experiments/sonion-phase6-gate.json)

The four-layer matched policies remove 1,280 channels per layer, or 1.29% of model-wide FFN projection MACs for an eligible prefill. The two-layer schedules remove 0.65%, the wider four-layer pack removes 0.78%, and the Phase V mask removes 1.00%. The optimized dense epilogue gives a more demanding reference for this small amount of skipped work. A four-layer matched pack allocates 456 MiB of additional resident BF16 weights. Timing in the sparse sweep includes all staged control allocations in the reported PyTorch peak. The isolated dense validation run provides the peak without sparse control weights resident.

## Independent held-out results

Quality covers all 80 frozen cases. Timing covers ten prompts from 764 to 8,188 tokens and three randomized paired rounds after warmup. TTFT starts with token IDs on the GPU and ends after the first greedy token reaches the host. Fixed work appends eight native cached decode tokens. Generation scores cover up to 32 generated tokens, bounded further by each task's cap. Coding and reasoning cases are synthetic, and the open-response checks score specified phrases. Qasper and MultiFieldQA use normalized exact match and token F1 against their reference sets.

| Reference for the projection epilogue | Fresh prefill | TTFT | Fixed request | Native decode |
| --- | ---: | ---: | ---: | ---: |
| Phase IV fused | 1.0498× [1.0235, 1.0610] | 1.0497× [1.0229, 1.0610] | 1.0394× [0.9929, 1.0595] | 0.9946× [0.9217, 1.0802] |
| Native PyTorch | 1.0740× [1.0417, 1.0905] | 1.0738× [1.0418, 1.0903] | 1.0308× [1.0019, 1.0636] | 0.9790× [0.9163, 1.0269] |

At 4,922 tokens, median prefill was 744.6 ms with the epilogue, 783.0 ms with Phase IV fused and 803.2 ms with native PyTorch. The largest prompt had slower epilogue prefill than Phase IV in this run, 1,481.6 versus 1,446.9 ms. Overall native decode throughput was 32.9–33.3 tokens per second across the dense arms. With 1,732.5 MiB of sparse controls staged, the epilogue peaked at 8,365.3 MiB allocated and 624.1 MiB above its start. Phase IV peaked at 8,709.1 MiB allocated and 967.9 MiB above its start.

The epilogue had mean forced KL 0.00000772, worst 0.000618, maximum absolute reference NLL change 0.0121 and zero measured last-prompt-token hidden NMSE versus native. All 15 strict exact matches from native were retained and three greedy outputs differed. One code-tracing case exceeded the strict KL budget. Both full-width fused paths had the same continuation KL and NLL against native on this case. First-token KL was zero and the difference appeared on the second forced token. The epilogue and Phase IV were within the dense budget relative to each other on all 80 cases, with a maximum forced KL of 0.000000734. The holdout supports a repeatable prefill improvement over Phase IV and a tighter claim about fixed-request latency.

The code-tracing outlier repeated with identical epilogue and native prefill K/V tensors and a second-token KL difference in both fused arms. Reference NLL changed by −0.0121 nats per token in the held-out run and +0.0121 in the retrospective run. These observations place the visible divergence after prefill and leave its specific decode kernel unresolved. [Retrospective held-out parity trace](../experiments/sonion-phase6-heldout-parity.json)

| Policy | Prefill vs epilogue [95% interval] | Fixed request vs epilogue [95% interval] | Mean / worst forced KL | Mean / worst NLL increase | KL/NLL violations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Projection epilogue | 1.0000× | 1.0000× | 0 / 0 | 0 / 0 | 0/80 |
| Matched salience | 1.0041× [0.9985, 1.0125] | 0.9928× [0.9693, 1.0322] | 0.01105 / 0.11295 | 0.03467 / 0.77323 | 20/80 |
| Matched sensitivity | 1.0043× [0.9911, 1.0117] | 1.0066× [0.9726, 1.0362] | 0.00975 / 0.15785 | 0.04061 / 0.71538 | 26/80 |
| Wider salience | 1.0011× [0.9973, 1.0040] | 0.9901× [0.9645, 1.0083] | 0.00758 / 0.10700 | 0.04777 / 0.63363 | 23/80 |
| Frozen Phase V static | 1.0054× [1.0022, 1.0167] | 1.0107× [0.9730, 1.0362] | 0.00787 / 0.07801 | 0.04971 / 0.87332 | 26/80 |

The speed–quality comparison favors the epilogue at the tested budgets. Matching the salience width, sensitivity lowered mean KL and raised worst KL and the violation count. The wider control lost one answer that dense matched exactly. Qasper F1 was 0.253 for the epilogue, 0.266 for matched salience and 0.244 for matched sensitivity. MultiFieldQA F1 was 0.444, 0.442 and 0.443 respectively. These averages conceal case regressions. The same policy-reasoning prompt had the worst reference NLL in all four sparse arms and produced the same greedy answer as dense in all four. [Held-out per-case metrics, raw trials, and packing costs](../experiments/sonion-phase6-heldout.json)

## Deployment decision

Use native dense inference when the strict native numerical budget is required. The epilogue is the preferred opt-in fresh-prefill performance path on the tested stack. In a Qwen2 request using `install_ffn`, select `prefill_ffn(FFNPolicy(fused_dense=True, fused_projection=True))`. Sparse packs and fused RMSNorm remain research controls. The results support improving the full-width execution path and show that the measured channel sensitivity ranking failed to improve the sparsity frontier.

All 112 tests passed on Sonion, including the previous 106 and six new tests covering ragged projection tiles, RMSNorm rounding, causal dispatch and fallback, fresh replay leases, per-case gate thresholds, and document exclusion.

## Reproduce

Use the existing Sonion Python environment and the original local checkpoint. All Python entry points accept `--help`. Execute one GPU job at a time.

```powershell
$py = 'C:/Users/Eric Qin/rift-lab/.cross-layer-env/Scripts/python.exe'
$model = 'C:/Users/Eric Qin/rift-lab/models/qwen25-3b-instruct'
$archive = 'C:/Users/Eric Qin/rift-lab/longbench-f72191f.zip'
$out = 'experiments/sonion-phase6'
& $py -m rift.phase6_workloads --model $model --archive $archive --output "$out-splits.json"
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $env:TEMP ('rift-phase6-inductor-' + [Guid]::NewGuid().ToString('N'))
& $py -m rift.phase6_audit --model $model --output "$out-audit.json"
& $py -m rift.phase6_dense --model $model --archive $archive --output "$out-dense.json"
& $py -m rift.phase6_parity --model $model --archive $archive --dense "$out-dense.json" --output "$out-parity.json"
& $py -m rift.phase6_audit --model $model --dense "$out-dense.json" --output "$out-graph.json"
& $py -m rift.phase6_trace --model $model --output "$out-trace.json"
& $py -m rift.phase6_sensitivity --model $model --archive $archive --dense "$out-dense.json" --output "$out-sensitivity.json"
& $py -m rift.phase6_eval --stage gate --model $model --archive $archive --sensitivity "$out-sensitivity.json" --output "$out-gate.json"
& $py -m rift.phase6_eval --stage heldout --model $model --archive $archive --sensitivity "$out-sensitivity.json" --gate "$out-gate.json" --output "$out-heldout.json"
& $py -m rift.phase6_parity --model $model --archive $archive --dense "$out-dense.json" --heldout "$out-heldout.json" --output "$out-heldout-parity.json"
& $py -m unittest discover -s tests
```
