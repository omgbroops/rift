# Phase II compact cross-layer replay

## Execution

The donor layer runs stock fused SDPA. Rift retains references to its post-RoPE Q and K until the receiver reaches its attention callback. Receiver projections and its native K/V cache update occur before the callback.

The receiver's V depends on the donor layer's output, residual path and feed-forward network. It is unavailable when donor attention runs. Writing exact probabilities at the donor would therefore require retaining a quadratic intermediate. Retaining Q/K makes exact tiled replay possible with linear state, but the receiver pays for donor score work again. The bounded policy exchanges some attention mass for less replay.

1. Rank older donor key tiles by dot products between a query tile's first query and mean-pooled keys. Retain the current tile and the configured local window. A later query cannot change an earlier tile's plan.
2. On GPU, load one selected donor Q tile and the routed donor K tiles. The Triton consumer reconstructs only those logits, applies the token-level causal mask, and accumulates the online softmax and target V in FP32. It normalizes over the retained causal keys.
3. Write selected target heads directly in the output layout expected by the model. The complement uses PyTorch SDPA under the same cuDNN preference as dense. With balanced remaining GQA groups it retains native K/V layout. Otherwise it gathers the matching K/V groups. A scatter places the complement into the shared output.
4. Drop the donor references. Native attention serves continuation and decode with the receiving layer's ordinary K/V cache.

The packed consumer can split query tiles for occupancy and write one result to several receiver heads when both the donor Q head and the receiver V group match. It computes separate results when V differs. The Torch router is a reference and the Triton router is optional. Both keep the attention hot path on the device. Kernel selection is explicit and opt-in. CPU, unsupported widths or dtypes, padding, cached suffixes, and batches larger than one use native attention. A plan can also use native attention below a configured minimum context length.

## Work and storage model

Let `N` be prompt length, `d` head width, `B` tile width, `b = ceil(N/B)`, and `s` the maximum number of key tiles per query tile. Use receiving-head counts for dense work and distinct replay computations for compact work.

| Path | Score work | Extra traffic and dispatch |
| --- | --- | --- |
| Fused dense | Native causal target QK and PV | Fused normalization. No full logits or probabilities cross the operator boundary. |
| Phase I direct | Explicit full-square donor QK for the selected heads. The target QK is skipped. | A BF16 map per pair is `2 × H × N²` bytes for `H` donor heads. The path writes logits, masks them, writes probabilities, and reads probabilities for donor and receiver PV. It also gathers heads and reassembles both outputs. These are tensor accesses. Actual HBM traffic depends on caches. |
| Compact all tiles | Native donor QK plus a replay of the donor QK at the target in place of target QK. | Donor Q/K references and a tile plan. No full token map. This control tests the cost of reconstructing donor probabilities when every tile is used. |
| Compact bounded replay | Native donor QK plus at most `[s(s+1)/2 + (b−s)s] × B² × d` replay QK MACs per distinct replay stream, for `s ≤ b`. | The consumer keeps tile scores and online softmax state inside the kernel. The Torch router can allocate a block-resolution score grid. The Triton router pools K and emits only tile IDs. |

At 4,983 tokens a four-head BF16 donor map is about 189 MiB. A full 16-head Q tensor and two-head K tensor together are about 22 MiB at the same length. The compact path retains those tensors by reference, and K can already be live as part of the native cache. For one four-head pair, 64-token tiles and a cap of 16, the compact routing indices occupy less than 20 KiB.

The original direct implementation computes selected donor attention once through its explicit path, and computes the complement through SDPA. It does not run fused full attention and then recompute the same donor heads. Compact replay explicitly pays for donor QK twice on retained tiles. Its savings are the receiver's omitted dense QK and PV work minus the routed replay, head handling and routing. Full-width model Q/K/V projections are still present.

Approximation quality is scored separately from speed. The selector calibrates output error and structural overlap over adjacent and nearby nonadjacent pairs, subtracts bounded replay and donor lifetime costs, and freezes the mapping before running evaluation. The weights in the utility are tile-work proxies. They do not predict GPU latency. A many-to-one mapping can share routing, and the tuned kernel also shares the output computation where V is identical. Learned corrections from Phase I remain separate because their quality effect depended on the layer pair and the logit mixer needs a different representation.

## Reproduction

The Windows run uses the same Qwen2.5 revision, BF16, PyTorch 2.10.0+cu128 and Transformers 5.22.1 as Phase I. The native Triton build is `triton-windows==3.6.0.post26`, which includes a CUDA 12.8 toolchain. [Windows Triton compatibility](https://github.com/woct0rdho/triton-windows)

```powershell
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==5.22.1 triton-windows==3.6.0.post26
python -m rift.kernels.probe --output kernel-probe.json
python -m rift.phase2_experiment --output phase2.json --save-policy phase2-policy.json
python -m rift.phase2_experiment --frozen-policy phase2-policy.json --fast-variants --query-tile 64 --output phase2-tuned.json
python -m rift.phase2_experiment --correction-study-only --output phase2-corrections.json
python -m rift.phase2_experiment --frozen-policy phase2-policy.json --fast-variants --query-tile 64 --rows 192 --sections 125 --max-tokens 8192 --longest-cases 2 --seed 2026 --repetitions 5 --output phase2-long.json
```

The benchmark uses warm kernels and an empty cache for every timed request. It measures whole-model prefill wall time and CUDA event time, host-visible first-token time after a synchronized prefill, PyTorch peak allocation, and native greedy decode rate. Separate runs measure CUDA event regions and ATen dispatch counts. The synthetic retrieval, policy, reasoning, coding and long-form cases use fixed references. Long-form lexical coverage and forced-continuation divergence are diagnostics.
