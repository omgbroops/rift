"""Consume a compact causal block plan without materializing donor logits."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError as error:
    triton = None
    _TRITON_IMPORT_ERROR = error


if triton is not None:
    @triton.jit
    def _consume_reuse_blocks(
        DONOR_Q, DONOR_K, TARGET_V, PLAN, HEADS, ALIASES, OUT,
        tokens, source_query_heads, source_key_heads, target_value_heads, target_query_heads,
        slots, scale_log2,
        qh_stride, qt_stride, qd_stride,
        kh_stride, kt_stride, kd_stride,
        vh_stride, vt_stride, vd_stride,
        ph_stride, pq_stride, ps_stride,
        mh_stride, mc_stride,
        ah_stride, ac_stride,
        ot_stride, oh_stride, od_stride,
        KEY_TILE: tl.constexpr, QUERY_TILE: tl.constexpr, HEAD_DIM: tl.constexpr,
        PACKED_PLAN: tl.constexpr, ALIAS_SLOTS: tl.constexpr,
    ):
        q_start = tl.program_id(0) * QUERY_TILE
        q_block = q_start // KEY_TILE
        head = tl.program_id(1)
        map_row = HEADS + head * mh_stride
        out_head = tl.load(map_row)
        query_head = tl.load(map_row + mc_stride)
        key_head = tl.load(map_row + 2 * mc_stride)
        value_head = tl.load(map_row + 3 * mc_stride)
        valid_heads = (
            (out_head >= 0) & (out_head < target_query_heads)
            & (query_head >= 0) & (query_head < source_query_heads)
            & (key_head >= 0) & (key_head < source_key_heads)
            & (value_head >= 0) & (value_head < target_value_heads)
        )
        if valid_heads:
            features = tl.arange(0, HEAD_DIM)
            q_positions = q_start + tl.arange(0, QUERY_TILE)
            k_offsets = tl.arange(0, KEY_TILE)
            valid_q = q_positions < tokens
            q_ptrs = (
                DONOR_Q + query_head * qh_stride
                + q_positions[:, None] * qt_stride + features[None, :] * qd_stride
            )
            query = tl.load(q_ptrs, valid_q[:, None], other=0)

            maximum = tl.full((QUERY_TILE,), -float("inf"), tl.float32)
            mass = tl.full((QUERY_TILE,), 0.0, tl.float32)
            weighted = tl.full((QUERY_TILE, HEAD_DIM), 0.0, tl.float32)
            plan_row = PLAN + head * ph_stride + q_block * pq_stride
            key_base = DONOR_K + key_head * kh_stride
            value_base = TARGET_V + value_head * vh_stride
            active_slots = slots
            if PACKED_PLAN:
                active_slots = tl.minimum(slots, q_block + 1)
            for slot in range(active_slots):
                key_block = tl.load(plan_row + slot * ps_stride)
                use_tile = True
                if not PACKED_PLAN:
                    use_tile = (key_block >= 0) & (key_block <= q_block)
                if use_tile:
                    k_positions = key_block * KEY_TILE + k_offsets
                    valid_k = k_positions < tokens
                    if PACKED_PLAN:
                        # Keep bad plans memory-safe without branching per slot.
                        valid_k &= k_positions >= 0
                    key_ptrs = key_base + features[:, None] * kd_stride + k_positions[None, :] * kt_stride
                    value_ptrs = value_base + k_positions[:, None] * vt_stride + features[None, :] * vd_stride
                    keys = tl.load(key_ptrs, valid_k[None, :], other=0)
                    values = tl.load(value_ptrs, valid_k[:, None], other=0)
                    score = tl.dot(query, keys, out_dtype=tl.float32) * scale_log2
                    allowed = valid_q[:, None] & valid_k[None, :] & (q_positions[:, None] >= k_positions[None, :])
                    score = tl.where(allowed, score, -float("inf"))

                    next_maximum = tl.maximum(maximum, tl.max(score, axis=1))
                    # Rows outside the tail may have no visible key in any tile.
                    finite_maximum = tl.where(next_maximum == -float("inf"), 0.0, next_maximum)
                    previous_scale = tl.exp2(maximum - finite_maximum)
                    unnormalized = tl.exp2(score - finite_maximum[:, None])
                    mass = previous_scale * mass + tl.sum(unnormalized, axis=1)
                    weighted = tl.dot(unnormalized.to(values.dtype), values, weighted * previous_scale[:, None])
                    maximum = next_maximum

            denominator = tl.where(mass > 0.0, mass, 1.0)
            result = weighted / denominator[:, None]
            out_base = OUT + q_positions[:, None] * ot_stride + features[None, :] * od_stride
            tl.store(out_base + out_head * oh_stride, result, valid_q[:, None])
            for alias_slot in range(ALIAS_SLOTS):
                alias_head = tl.load(ALIASES + head * ah_stride + alias_slot * ac_stride)
                valid_alias = (alias_head >= 0) & (alias_head < target_query_heads)
                tl.store(out_base + alias_head * oh_stride, result, valid_q[:, None] & valid_alias)


def fused_reuse(
    donor_q: Tensor,
    donor_k: Tensor,
    target_v: Tensor,
    plan: Tensor,
    mapping: Tensor,
    output: Tensor,
    *,
    block_size: int,
    scale: float | None = None,
    packed_plan: bool = False,
    query_tile: int | None = None,
    output_aliases: Tensor | None = None,
) -> Tensor:
    """Apply selected donor QK blocks to target values in one CUDA launch.

    Q/K/V are post-position-encoding donor Q/K and target V, shaped
    [heads, tokens, head_dim] for one unpadded sequence. Mapping is int32
    [selected_heads, 4] with columns (output Q head, donor Q head, donor K
    head, target V head). Plan is int32 [selected_heads, query_blocks, slots].
    Its rows contain distinct key block IDs and -1 padding in any order.
    Include each query block's own key block for a complete causal prefix.
    With packed_plan=True, each row b starts with exactly min(slots, b+1)
    valid causal IDs followed by padding. A query_tile of 32 can split a
    64-token logical plan block across two query programs.

    The caller guarantees unique output heads, an in-range head mapping,
    and non-overlapping output storage. The kernel writes those heads in
    caller-owned [tokens, target_query_heads, head_dim] output and returns it.
    Optional int32 output_aliases [selected_heads, slots] writes each result
    to more target heads with the same donor, selected tiles, and target V.
    Use -1 padding and keep all primary and alias writes disjoint.
    All tensors are on one CUDA device. This inference-only function does
    not register an autograd backward.
    """
    import torch

    if type(block_size) is not int or block_size not in (32, 64):
        raise ValueError("block_size must be 32 or 64")
    query_tile = block_size if query_tile is None else query_tile
    if type(query_tile) is not int or query_tile not in (32, block_size):
        raise ValueError("query_tile must be 32 or equal to block_size")
    if type(packed_plan) is not bool:
        raise ValueError("packed_plan must be a boolean")
    tensors = (donor_q, donor_k, target_v, plan, mapping, output)
    if output_aliases is not None:
        tensors += (output_aliases,)
    if not donor_q.is_cuda or any(t.device != donor_q.device for t in tensors):
        raise ValueError("all fused reuse tensors must share one CUDA device")
    if any(t.layout != torch.strided or any(stride <= 0 for stride in t.stride()) for t in tensors):
        raise ValueError("fused reuse expects strided tensors with positive strides")
    qkv_output = (donor_q, donor_k, target_v, output)
    if any(t.ndim != 3 or 0 in t.shape for t in qkv_output):
        raise ValueError("Q/K/V and output must be nonempty rank-three tensors")
    if donor_q.dtype not in (torch.bfloat16, torch.float16) or any(
        t.dtype != donor_q.dtype for t in qkv_output
    ):
        raise ValueError("Q/K/V and output must share a bfloat16 or float16 dtype")
    source_query_heads, tokens, width = donor_q.shape
    if width not in (16, 32, 64, 128, 256):
        raise ValueError("fused reuse head width must be 16, 32, 64, 128, or 256")
    if donor_k.shape[1:] != (tokens, width) or target_v.shape[1:] != (tokens, width) or (
        output.size(0), output.size(2)
    ) != (tokens, width):
        raise ValueError("Q/K/V and output must share the token length and head width")
    query_blocks = (tokens + block_size - 1) // block_size
    if plan.dtype != torch.int32 or plan.ndim != 3 or plan.size(1) != query_blocks or plan.size(2) < 1:
        raise ValueError("plan must be int32 [selected_heads, query_blocks, slots]")
    selected_heads, _, slots = plan.shape
    if mapping.dtype != torch.int32 or mapping.shape != (selected_heads, 4):
        raise ValueError("mapping must be int32 [selected_heads, 4]")
    if output_aliases is not None and (
        output_aliases.dtype != torch.int32
        or output_aliases.ndim != 2
        or output_aliases.size(0) != selected_heads
    ):
        raise ValueError("output_aliases must be int32 [selected_heads, alias_slots]")
    if selected_heads > output.size(1):
        raise ValueError("selected heads cannot exceed target query heads")
    scale = width**-0.5 if scale is None else scale
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("attention scale must be finite and positive")
    if not selected_heads:
        return output
    if triton is None:
        raise RuntimeError("Triton is required for the fused reuse CUDA backend") from _TRITON_IMPORT_ERROR

    aliases = mapping if output_aliases is None else output_aliases
    alias_slots = 0 if output_aliases is None else output_aliases.size(1)
    query_programs = (tokens + query_tile - 1) // query_tile
    with torch.cuda.device(donor_q.device):
        _consume_reuse_blocks[(query_programs, selected_heads)](
            donor_q, donor_k, target_v, plan, mapping, aliases, output,
            tokens, source_query_heads, donor_k.size(0), target_v.size(0), output.size(1),
            slots, scale * math.log2(math.e),
            *donor_q.stride(), *donor_k.stride(), *target_v.stride(),
            *plan.stride(), *mapping.stride(), *aliases.stride(), *output.stride(),
            KEY_TILE=block_size, QUERY_TILE=query_tile, HEAD_DIM=width, PACKED_PLAN=packed_plan,
            ALIAS_SLOTS=alias_slots,
            num_warps=8 if query_tile * width > 8192 else 4,
            num_stages=1,
        )
    return output
