# Phase III on Sonion

Donor guidance recovered two distant retrieval answers at the matched sparse budget. It did not accelerate inference over fused cuDNN. Expanding target-only sparsity produced measurable request speedups on Qasper, with the largest gains accompanied by substantial quality loss. The conservative 12-layer, 32-tile variant kept all four passphrases and had similar average Qasper F1 to dense, while individual answers and continuation distributions still changed.

Rift compares target sparse attention, donor-guided target sparse attention and donor-score replay using one Triton router and one attention consumer. The first comparison uses the same eight receiving heads, a budget of 16 key tiles per query tile, 64-token tiles, two local tiles and BF16 inputs with FP32 accumulation. Each arm writes to the same output layout and preserves the native K/V cache. The all-tile control evaluates the same target heads with their own Q/K and every visible tile.

Sonion ran the same Qwen2.5-3B-Instruct checkpoint and both weight shard hashes matched Phase II. The GPU was an RTX 5060 Ti. The software was PyTorch 2.10.0+cu128, Transformers 5.22.1 and Triton 3.6.0.post26 on Windows. Every timed prefill used a fresh cache and warm kernels. The runner randomized arm order within each round and synchronized CUDA. Reported intervals resample prompts and paired rounds. They describe this host and workload.

## Matched eight-head pilot

Six fresh prompts from the prior evaluation suite were timed in seven rounds. The score column includes the earlier short reasoning and coding cases as well as the timed retrieval and policy cases. Head NMSE averages the eight selected heads on the 4,983-token case using the same dense-model hidden states for each arm.

| Arm | 4,983 tokens | Paired speed vs. cuDNN (95% interval) | Head NMSE | Median / worst continuation KL | Exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense cuDNN | 808.68 ms | 1.000 | — | 0 / 0 | 4/10 |
| Target sparse | 812.24 ms | 0.998 (0.988–1.007) | 0.0555 | 0.00043 / 0.00735 | 4/10 |
| Donor-guided target | 813.61 ms | 0.998 (0.988–1.003) | 0.0519 | 0.00034 / 0.00198 | 4/10 |
| Donor replay | 814.14 ms | 0.999 (0.995–1.001) | 0.1983 | 0.00207 / 0.01049 | 4/10 |
| Target all tiles | 806.09 ms | 0.998 (0.987–1.003) | <0.00001 | 0.00030 / 0.00074 | 4/10 |
| Phase II tuned | 804.44 ms | 0.998 (0.993–1.005) | 0.1983 | 0.00207 / 0.01049 | 4/10 |

Keeping target scores preserved head outputs more accurately than substituting donor scores. Donor guidance slightly improved mean head error on this prompt at the same tile budget, while the six timing prompts and ten scored answers showed no established advantage. Target sparse and target all tiles matched the dense peak prefill allocation of 572 MiB. The donor arms reached 587 MiB. The old answer suite still has a low baseline score.

[Raw matched pilot](../experiments/sonion-qwen25-phase3-matched.json)

The pilot's selected-head Triton consumer took about 0.51 ms with either target or donor scores, and routing took about 0.06 ms. Dense complement gathers and scatters took about 0.72 ms. These sums cover the two receiving layers on the longest prompt. Each matched arm still issued 36 cuDNN attention calls, including two smaller calls for the dense complement.

## Calibration policy

The selector compares the combined arms and isolated donor pairs on two separate distant retrieval prompts, using three shuffled timing rounds per prompt. A candidate must reach at least 1.01× median paired prefill speed, at most 0.01 mean forced-continuation KL divergence, and at most a 0.05 increase in reference NLL on each calibration prompt. The fastest candidate passing all gates is frozen for evaluation, with dense as the fallback. The selector chose dense on Sonion. The later evaluation ran the experimental arms independently of this decision.

## Selective projection and evaluation

The full run timed ten prompts from 1,982 to 4,983 tokens with seven rounds. It added four distant passphrases and separate short factual, summarization, reasoning, coding and format cases. Every arm got the four passphrases and scored 9/19 on exact labels, with zero losses and zero recoveries relative to dense. The dense model's exact failures include both wrong answers and formatting differences, such as wrapping a valid JSON object in a code fence. The three open responses use lexical coverage and fixed generation limits. This suite is synthetic and supports a limited quality comparison.

| Arm | Paired prefill speed (95% interval) | Peak prefill allocation | Worst continuation KL |
| --- | ---: | ---: | ---: |
| Dense cuDNN | 1.00000 | 574 MiB | 0 |
| Target sparse | 0.99936 (0.99904–0.99969) | 574 MiB | 0.00735 |
| Donor-guided target | 0.99917 (0.99865–0.99952) | 588 MiB | 0.00367 |
| Donor replay | 0.99928 (0.99896–0.99952) | 588 MiB | 0.09275 |
| Target all tiles | 0.99835 (0.99809–0.99863) | 574 MiB | 0.00367 |
| Phase II tuned | 0.99937 (0.99917–0.99966) | 588 MiB | 0.09275 |
| Selective Q | 1.00057 (1.00014–1.00103) | 588 MiB | 0.09275 |
| Selective Q with grouped complement | 1.00068 (1.00032–1.00097) | 588 MiB | 0.09275 |

The grouped selective result was below the 1% calibration gate, despite a small positive paired shift in this run. Its first-token ratio was 1.00070. The native eight-token decode diagnostics ranged from roughly 206 to 219 ms across arms on the longest case, with 212 ms for dense. These separately instrumented decode samples use the same token sequence and report no throughput gain.

The mean fraction of dense target attention mass retained over the last 32 queries of the 4,983-token prompt was 0.714 for target routing and 0.584 for donor routing. Donor-guided target scoring had slightly lower full-prompt head NMSE on the same case. The mass diagnostic covers only the last 32 queries, and head NMSE also reflects the weighted V vectors. The two metrics provide different evidence about routing. Direct donor-score substitution produced the largest held-out KL shifts.

Packing two selective projections took 48.8 ms once and occupied 12.0 MiB of resident weights shared by the two selective arms. Reported prefill peaks measure additional allocation above the start of the forward. On the profiled prompt, the original Q projections for the two receiving layers took 1.79 ms combined and the packed projections took about 1.34 ms. Complement gather and scatter fell from 0.72 ms in Phase II to 0.37 ms with selective Q and 0.17 ms with grouped selective Q. Grouping also raised complement SDPA from 3.42 to 3.64 ms and kept the output scatter.

[Raw selective projection and expanded quality run](../experiments/sonion-qwen25-phase3.json)

## Whole-model speed ceiling

The following CUDA event spans are from a separately instrumented cuDNN prefill of 4,983 tokens. The full-model span was 805.7 ms. Module hooks add dispatch overhead. Fractions are approximate, and the residual includes unassigned work and gaps.

| Component | CUDA event span | Share |
| --- | ---: | ---: |
| Feed-forward networks | 547.1 ms | 67.9% |
| Attention including RoPE and cache | 106.2 ms | 13.2% |
| Normalization | 66.1 ms | 8.2% |
| Q projections | 32.2 ms | 4.0% |
| K/V projections | 11.4 ms | 1.4% |
| Attention output projections | 32.1 ms | 4.0% |
| Embedding, rotary tables and language head | 1.9 ms | 0.2% |
| Residual, dispatch and unassigned | 8.8 ms | 1.1% |

Removing the entire measured attention region in all 36 layers would cap the speedup at about 1.15× at this length, even before charging replacement work. Under a uniform head-cost approximation, eight heads have about 1.47 ms of that region and 0.45 ms of Q projection, for a generous ceiling of about 1.0024×. Some of the attention region is still required, so the attainable gain is smaller. This explains why saving part of those spans cannot materially move whole-model latency at the Phase II coverage.

## Wider coverage at up to 7,056 tokens

Four new distant retrieval prompts used the frozen 15-head Phase II mapping for the matched controls. The target-only sweep also replaced every head in either the last 12 layers or the last 35 layers. The wider arms have no donor snapshots and no dense complement to gather or scatter. Each policy ran seven shuffled rounds.

| Arm | 7,056 tokens | Paired speed across four prompts (95% interval) | Exact | Worst continuation KL |
| --- | ---: | ---: | ---: | ---: |
| Dense cuDNN | 1,201.4 ms | 1.0000 | 4/4 | 0 |
| Target sparse, 15 heads | 1,201.9 ms | 0.9985 (0.9974–0.9997) | 2/4 | 0.312 |
| Donor-guided target, 15 heads | 1,201.9 ms | 0.9988 (0.9974–0.9998) | 4/4 | 0.057 |
| Donor replay, 15 heads | 1,201.8 ms | 0.9989 (0.9975–0.9998) | 4/4 | 0.085 |
| Target sparse, last 12 layers, 16 tiles | 1,166.5 ms | 1.0201 (1.0099–1.0306) | 2/4 | 1.574 |
| Target sparse, last 12 layers, 32 tiles | 1,180.8 ms | 1.0090 (1.0003–1.0179) | 4/4 | 0.229 |
| Target sparse, last 35 layers, 16 tiles | 1,099.5 ms | 1.0611 (1.0293–1.0943) | 0/4 | 21.182 |
| Target sparse, last 35 layers, 32 tiles | 1,142.0 ms | 1.0267 (1.0011–1.0550) | 1/4 | 10.998 |

The broader target-only path produced a real prefill gain at the cost of output quality. The 32-tile, 12-layer arm retained exact retrieval on these four prompts, with a larger worst-case distribution shift than any donor arm. At identical coverage and budget, donor-guided target scoring recovered both long answers that target-only routing lost. On the longest prompt it retained 0.847 of target attention mass in the final 32 queries compared with 0.778 for target-only routing, reversing the ordering in the eight-head experiment. This is evidence of a routing benefit on these prompts. Both narrow sparse arms remained slightly slower than dense.

At 7,056 tokens the dense attention region including RoPE and cache took 196.2 ms out of 1,201.2 ms. FFNs took 783.5 ms. Broad sparse timing gains come from replacing many more attention calls. The 35-layer arm with 16 tiles spent 50.9 ms in the consumers and 1.7 ms in routing. All target-only arms had the same 826 MiB peak prefill allocation as dense, while the donor arms peaked at 847 MiB.

[Raw coverage and long retrieval run](../experiments/sonion-qwen25-phase3-coverage.json)

## Qasper on real documents

The external check uses six questions from the pinned LongBench Qasper archive. Cases are ordered by a seeded hash of the dataset ID and filtered to 3,200–8,192 rendered tokens, without truncating the documents or using model answers to select examples. Rift uses a concise question-answering prompt, Qwen's chat template, normalized exact match and the maximum token F1 over reference answers. This is a length-bounded slice with a custom prompt. [LongBench archive and dataset card](https://huggingface.co/datasets/zai-org/LongBench/tree/f72191f71cd6fcd0da8a54f0915078efda579449) · [LongBench evaluation](https://github.com/THUDM/LongBench/blob/main/LongBench/eval.py)

The runner times three shuffled rounds. Each trial measures fresh prefill, first-token latency and a fixed-work request consisting of that prefill plus eight native one-token decode calls. Every arm receives the same continuation tokens from the first reference answer. The separate greedy quality run uses a fixed limit of 48 output tokens per question. Forced-continuation NLL also uses the first reference.

| Arm | Paired prefill speed | Paired fixed-request speed (95% interval) | Mean answer F1 | Worst continuation KL |
| --- | ---: | ---: | ---: | ---: |
| Dense cuDNN | 1.0000 | 1.0000 | 0.3924 | 0 |
| Target sparse, 15 heads | 0.9985 | 0.9989 (0.9938–1.0040) | 0.3689 | 0.0157 |
| Donor-guided target, 15 heads | 0.9987 | 1.0004 (0.9941–1.0065) | 0.3721 | 0.0301 |
| Donor replay, 15 heads | 0.9983 | 0.9979 (0.9937–1.0032) | 0.4067 | 0.2028 |
| Target all tiles, 15 heads | 0.9961 | 0.9976 (0.9932–1.0047) | 0.3721 | 0.0018 |
| Phase II tuned, 15 heads | 0.9992 | 1.0009 (0.9967–1.0065) | 0.4067 | 0.2028 |
| Target sparse, last 12 layers, 16 tiles | 1.0171 | 1.0139 (1.0091–1.0291) | 0.3922 | 4.0311 |
| Target sparse, last 12 layers, 32 tiles | 1.0067 | 1.0081 (1.0002–1.0193) | 0.3970 | 1.5866 |
| Target sparse, last 35 layers, 16 tiles | 1.0523 | 1.0401 (1.0300–1.0893) | 0.1007 | 11.2290 |
| Target sparse, last 35 layers, 32 tiles | 1.0181 | 1.0143 (1.0047–1.0565) | 0.1047 | 7.4533 |

All arms scored zero exact normalized matches, so partial F1 carries the answer comparison. The last-12-layer, 32-tile arm went from 1,606 ms to 1,580 ms on the 8,084-token fixed-work request. It raised mean F1 slightly, with one answer falling from 0.15 to 0.05 and another rising from 0.27 to 0.44. The 16-tile counterpart reached a larger request gain and near-identical mean F1, but lost two of the four synthetic passphrases and had a larger KL shift. The 35-layer arms cut request time further at a clear quality cost. All target-only arms matched the dense peak prefill allocation of 930 MiB. Donor arms peaked at 953 MiB.

The paired results support the narrow conclusion that structural guidance can help retain distant evidence at the same tile count. Its quality effect depended on coverage and workload. The Qasper slice provides no established speed or accuracy advantage for donor guidance over a matched target-only arm. Direct donor-score replay had larger distribution shifts even where its average F1 was higher. The wider target-only path remains experimental given the small external sample and the per-case regressions.

[Raw Qasper timings, answers and dataset hash](../experiments/sonion-qwen25-phase3-qasper.json)

## Implementation and cost accounting

- Target sparse uses the receiving Q/K for routing and scoring. Donor-guided target sparse keeps a request-local donor Q/K snapshot for routing and uses receiving Q/K to score the selected tiles. Donor replay uses donor Q/K for both. The primary matched arms disable output aliasing. The Phase II arm enables it where the donor query and receiving V group both match. Expanded donor guidance may reuse one route for multiple target heads. Raw CUDA event regions account for this and for route indexing.
- Selective Q packs the retained rows of Qwen2's projection weight and bias in active-head order. The prefill GEMM produces only those rows and applies RoPE to those Q heads and the full target K. It still computes full K/V and writes them into the native cache. Dense complement queries arrive in packed order, so the path skips the Q gather. The grouped variant slices K/V groups directly at imbalanced layers, trading duplicated K/V copies for an additional fused attention call and output scatter. Decode and unsupported calls use the native forward.
- The expanded Phase II mapping has 15 receiving heads, 11 distinct replay streams after identical-output aliasing, and 8 distinct donor queries across six pairs. Sharing scores across distinct receiver V groups would remove at most three of the 11 replay QK streams, while still requiring both value accumulations. It would expand the fused kernel's live state for a small fraction of the full forward. The tested representation remains donor Q/K plus causal tile IDs. The receiver normalizes over retained keys, and each aliased output uses the same V.
- For CUDA accounting, model-level prefill spans include projections, cache writes and the transformer stack. Attention internals under fused cuDNN are opaque at the available granularity. The module breakdown isolates the projections, FFN, normalization and output head. Its remaining attention span also includes RoPE, cache handling and dispatch. ATen event counts report framework operators. CUPTI initialization again failed on Windows, so the runs lack hardware counters for HBM traffic and kernel counts.

## Reproduce

From the Rift checkout on Sonion, use the existing CUDA environment and local model snapshot.

```powershell
$lab = Join-Path $env:USERPROFILE 'rift-lab'
$py = Join-Path $lab '.cross-layer-env/Scripts/python.exe'
$model = Join-Path $lab 'models/qwen25-3b-instruct'
$common = @('--model', $model, '--local-files-only',
    '--frozen-policy', 'experiments/sonion-qwen25-phase2-policy.json',
    '--query-tile', '64', '--repetitions', '7')
& $py -m unittest discover -s tests -v
& $py -m rift.phase3_experiment @common --controls-only --original-workloads --generation-limit 128 --continuation-tokens 48 --output matched.json
& $py -m rift.phase3_experiment @common --calibrate --output phase3.json
& $py -m rift.phase3_experiment @common --expanded-coverage --controls-only --broad-sparse --distant-only --sections 125 --max-tokens 8192 --seed 2026 --output coverage.json
$archive = Join-Path $lab 'longbench-f72191f.zip'
curl.exe -fLsS -o $archive 'https://huggingface.co/datasets/zai-org/LongBench/resolve/f72191f71cd6fcd0da8a54f0915078efda579449/data.zip'
& $py -m rift.phase3_experiment --model $model --local-files-only --frozen-policy experiments/sonion-qwen25-phase2-policy.json --query-tile 64 --repetitions 3 --expanded-coverage --controls-only --broad-sparse --qasper-archive $archive --max-tokens 8192 --seed 31871 --output qasper.json
```
