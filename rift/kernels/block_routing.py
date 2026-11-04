"""Device-resident block plans for routed causal prefill attention."""

import torch
from torch import Tensor

from ..attention import _mean_blocks


@torch.no_grad()
def route_donor_blocks(
    query: Tensor,
    key: Tensor,
    donor_heads: Tensor,
    *,
    block_size: int = 64,
    max_blocks: int | None = 16,
    local_blocks: int = 2,
) -> Tensor:
    """Select key blocks for mapped post-RoPE donor heads on the input device.

    Q and K use unbatched [heads, tokens, width] layouts and the same unpadded
    causal prefill. The caller supplies validated Q-head indices on that device.
    Results use the same order as those indices, including repeated heads.

    Return contiguous int32 [mapped heads, query blocks, slots] with unique
    ascending block IDs and trailing -1 padding. The current block counts
    toward the local budget. Pass max_blocks=None to retain every causal block.
    The attention kernel must enforce token causality within the current block.
    """
    if type(block_size) is not int or block_size < 2:
        raise ValueError("block_size must be an integer of at least two tokens")
    if type(local_blocks) is not int or local_blocks < 1:
        raise ValueError("local_blocks must be a positive integer")
    if max_blocks is not None and (
        type(max_blocks) is not int or max_blocks < local_blocks
    ):
        raise ValueError("max_blocks must be None or at least local_blocks")
    if any(
        not isinstance(tensor, Tensor)
        or tensor.layout != torch.strided
        or tensor.ndim != 3
        or 0 in tensor.shape
        for tensor in (query, key)
    ):
        raise ValueError("query and key must have nonempty [heads, tokens, width] shapes")
    if query.shape[1:] != key.shape[1:] or query.size(0) % key.size(0):
        raise ValueError("query and key must share token/width dimensions and use grouped-query heads")
    if (
        not query.is_floating_point()
        or (key.dtype, key.device) != (query.dtype, query.device)
        or query.device.type not in {"cpu", "cuda"}
    ):
        raise ValueError("query and key must share a floating-point dtype and CPU or CUDA device")
    if (
        not isinstance(donor_heads, Tensor)
        or donor_heads.layout != torch.strided
        or donor_heads.ndim != 1
        or donor_heads.dtype not in {torch.int32, torch.int64}
        or donor_heads.device != query.device
    ):
        raise ValueError("donor_heads must be a one-dimensional int32 or int64 tensor on the query device")

    block_count = (query.size(1) + block_size - 1) // block_size
    slots = block_count if max_blocks is None else min(block_count, max_blocks)
    mapped_heads = donor_heads.numel()
    if not mapped_heads:
        return torch.empty((0, block_count, slots), dtype=torch.int32, device=query.device)

    blocks = torch.arange(block_count, dtype=torch.int32, device=query.device)
    if slots == block_count:
        plan = blocks[None, :].expand(block_count, -1).masked_fill(
            blocks[None, :] > blocks[:, None], -1
        )
        return plan.expand(mapped_heads, -1, -1).contiguous()

    first_local = (blocks - local_blocks + 1).clamp_min_(0)
    local = first_local[:, None] + blocks[:local_blocks]
    local.masked_fill_(local > blocks[:, None], block_count)
    local = local.expand(mapped_heads, -1, -1)
    remote_slots = slots - local_blocks
    if not remote_slots:
        return local.masked_fill(local == block_count, -1).contiguous()

    group_size = query.size(0) // key.size(0)
    kv_heads = donor_heads // group_size
    with torch.autocast(device_type=query.device.type, enabled=False):
        # A block's first query ranks only fully past, non-local key blocks.
        leading_query = query[:, ::block_size, :].index_select(0, donor_heads).float()
        pooled_key = _mean_blocks(key, block_size).index_select(0, kv_heads)
        scores = torch.bmm(leading_query, pooled_key.transpose(1, 2))
    scores.masked_fill_(blocks[None, :] >= first_local[:, None], -torch.inf)
    remote = scores.topk(remote_slots, dim=-1, sorted=False).indices.to(torch.int32)
    remote.masked_fill_(remote >= first_local[:, None], block_count)
    plan = torch.cat((remote, local), dim=-1).sort(dim=-1).values
    return plan.masked_fill_(plan == block_count, -1).contiguous()
