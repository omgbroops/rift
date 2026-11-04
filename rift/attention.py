"""Causal grouped-query attention for contiguous, unpadded text sequences."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class SparseAttentionResult:
    """Attention output and per-head tile IDs, with unused entries set to -1."""

    output: Tensor
    block_indices: Tensor  # [batch, query_heads, query_blocks, budget]


def _validate_tensors(query: Tensor, key: Tensor, value: Tensor, scale: float | None) -> None:
    if any(t.ndim != 4 or 0 in t.shape for t in (query, key, value)):
        raise ValueError("Q, K, and V must have nonempty [batch, heads, tokens, width] shapes")
    if (
        query.size(0) != key.size(0)
        or key.shape[:3] != value.shape[:3]
        or query.size(-1) != key.size(-1)
        or query.size(1) % key.size(1)
        or query.size(-2) > key.size(-2)
    ):
        raise ValueError("Q, K, and V have incompatible batch, GQA, or sequence dimensions")
    if not query.is_floating_point() or any(
        (t.dtype, t.device) != (query.dtype, query.device) for t in (key, value)
    ):
        raise ValueError("Q, K, and V must have the same floating-point dtype and device")
    if scale is not None and (not math.isfinite(scale) or scale <= 0):
        raise ValueError("Attention scale must be finite and positive")


def dense_attention(query: Tensor, key: Tensor, value: Tensor, *, scale: float | None = None) -> Tensor:
    """Use PyTorch SDPA on post-RoPE Q/K with Q at the end of the K/V sequence."""
    _validate_tensors(query, key, value, scale)
    query_length, key_length = query.size(-2), key.size(-2)
    mask = None
    if 1 < query_length < key_length:
        query_positions = torch.arange(key_length - query_length, key_length, device=query.device)
        key_positions = torch.arange(key_length, device=query.device)
        mask = key_positions[None, :] <= query_positions[:, None]
    return F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=mask,
        is_causal=query_length == key_length,
        enable_gqa=query.size(1) != key.size(1),
        scale=scale,
    )


def _mean_blocks(tensor: Tensor, block_size: int) -> Tensor:
    full_blocks, tail = divmod(tensor.size(-2), block_size)
    full_length = full_blocks * block_size
    blocks = tensor[..., :full_length, :].unflatten(-2, (full_blocks, block_size))
    means = blocks.mean(dim=-2, dtype=torch.float32)
    if tail:
        tail_mean = tensor[..., full_length:, :].mean(dim=-2, keepdim=True, dtype=torch.float32)
        means = torch.cat((means, tail_mean), dim=-2)
    return means


def sparse_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    block_size: int = 64,
    max_blocks: int = 16,
    local_blocks: int = 2,
    scale: float | None = None,
) -> SparseAttentionResult:
    """Approximate a full prefill by selecting causal K/V blocks for each Q block.

    Rank non-local blocks using the first query in each block against pooled K.
    Using the first query keeps later queries from changing earlier selection.
    Retain the current
    block and the most recent preceding blocks regardless of score. Within
    a selected tile the operation uses token-level SDPA and a causal mask.
    This reference path gathers one Q block's K/V at a time. It has no
    fused sparse kernel or established speed advantage over dense SDPA.
    """
    _validate_tensors(query, key, value, scale)
    if any(type(n) is not int or n < 1 for n in (block_size, max_blocks, local_blocks)):
        raise ValueError("Block size and block counts must be positive integers")
    if local_blocks > max_blocks:
        raise ValueError("The local block count must fit the total block budget")
    batch, query_heads, length, width = query.shape
    if length != key.size(-2):
        raise ValueError("Sparse attention supports full prefills with equal Q and K lengths")

    block_count = (length + block_size - 1) // block_size
    block_ids = torch.arange(block_count, device=query.device)
    if block_count <= max_blocks:
        causal_plan = block_ids.expand(block_count, -1).masked_fill(
            block_ids[None, :] > block_ids[:, None], -1
        )
        return SparseAttentionResult(
            dense_attention(query, key, value, scale=scale),
            causal_plan.expand(batch, query_heads, -1, -1),
        )

    kv_heads = key.size(1)
    group_size = query_heads // kv_heads
    leading_query = query[..., ::block_size, :].float().reshape(
        batch, kv_heads, group_size, block_count, width
    )
    pooled_key = _mean_blocks(key, block_size)
    batch_ids = torch.arange(batch, device=query.device)[:, None, None]
    kv_ids = (torch.arange(query_heads, device=query.device) // group_size)[None, :, None]
    offsets = torch.arange(block_size, device=query.device)
    outputs, plans = [], []

    for block in range(block_count):
        first_local = max(0, block - local_blocks + 1)
        local = block_ids[first_local : block + 1].expand(batch, query_heads, -1)
        remote_count = min(first_local, max_blocks - local.size(-1))
        selected = local
        if remote_count:
            if remote_count == first_local:
                remote = block_ids[:first_local].expand(batch, query_heads, -1)
            else:
                scores = torch.einsum(
                    "bhgd,bhkd->bhgk", leading_query[..., block, :], pooled_key[..., :first_local, :]
                )
                remote = scores.topk(remote_count, dim=-1).indices.reshape(batch, query_heads, -1)
                remote = remote.sort(dim=-1).values
            selected = torch.cat((remote, local), dim=-1)

        key_positions = (selected[..., None] * block_size + offsets).flatten(-2)
        gather_positions = key_positions.clamp(max=length - 1)
        start, end = block * block_size, min((block + 1) * block_size, length)
        query_positions = start + offsets[: end - start]
        mask = key_positions[..., None, :] <= query_positions[:, None]
        outputs.append(
            F.scaled_dot_product_attention(
                query[..., start:end, :],
                key[batch_ids, kv_ids, gather_positions],
                value[batch_ids, kv_ids, gather_positions],
                attn_mask=mask,
                scale=scale,
            )
        )
        plans.append(F.pad(selected, (0, max_blocks - selected.size(-1)), value=-1))

    return SparseAttentionResult(torch.cat(outputs, dim=-2), torch.stack(plans, dim=-2))
