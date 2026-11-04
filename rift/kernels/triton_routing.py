"""Two-launch CUDA block routing for grouped-query causal prefill."""

import torch
from torch import Tensor

from .block_routing import route_donor_blocks

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _pool_keys(
        KEY, POOLED, tokens, kh_stride, kt_stride, kd_stride,
        BLOCKS: tl.constexpr, BLOCK: tl.constexpr, WIDTH: tl.constexpr,
    ):
        block = tl.program_id(0)
        head = tl.program_id(1)
        positions = block * BLOCK + tl.arange(0, BLOCK)
        features = tl.arange(0, WIDTH)
        pointers = KEY + head * kh_stride + positions[:, None] * kt_stride + features[None, :] * kd_stride
        keys = tl.load(pointers, positions[:, None] < tokens, other=0).to(tl.float32)
        length = tl.minimum(tokens - block * BLOCK, BLOCK)
        means = tl.sum(keys, axis=0) / length
        tl.store(POOLED + (head * BLOCKS + block) * WIDTH + features, means)


    @triton.jit
    def _direct_plan(
        PLAN, BLOCKS: tl.constexpr, SLOTS: tl.constexpr, SLOT_VEC: tl.constexpr,
        ALL_BLOCKS: tl.constexpr,
    ):
        query_block = tl.program_id(0)
        head = tl.program_id(1)
        slots = tl.arange(0, SLOT_VEC)
        first = 0 if ALL_BLOCKS else tl.maximum(0, query_block - SLOTS + 1)
        selected = first + slots
        row = PLAN + (head * BLOCKS + query_block) * SLOTS
        tl.store(row + slots, tl.where(selected <= query_block, selected, -1), slots < SLOTS)


    @triton.jit
    def _rank_blocks(
        QUERY, POOLED, HEADS, PLAN, qh_stride, qt_stride, qd_stride, head_stride,
        BLOCKS: tl.constexpr, BLOCK: tl.constexpr, WIDTH: tl.constexpr,
        QUERY_HEADS: tl.constexpr, GROUP_SIZE: tl.constexpr, QUERY_VEC: tl.constexpr,
        KEY_VEC: tl.constexpr, KEY_BITS: tl.constexpr, KEY_CHUNK: tl.constexpr,
        LOCAL: tl.constexpr, SLOTS: tl.constexpr, SLOT_VEC: tl.constexpr, REMOTE_VEC: tl.constexpr,
    ):
        first_query_block = tl.program_id(0) * QUERY_VEC
        mapped_head = tl.program_id(1)
        query_blocks = first_query_block + tl.arange(0, QUERY_VEC)
        valid_queries = query_blocks < BLOCKS
        slots = tl.arange(0, SLOT_VEC)
        rows = PLAN + (mapped_head * BLOCKS + query_blocks) * SLOTS

        if first_query_block + QUERY_VEC <= SLOTS:
            block_ids = tl.where(slots[None, :] <= query_blocks[:, None], slots[None, :], -1)
            tl.store(rows[:, None] + slots[None, :], block_ids, valid_queries[:, None] & (slots[None, :] < SLOTS))
        else:
            head = tl.load(HEADS + mapped_head * head_stride)
            valid_head = (head >= 0) & (head < QUERY_HEADS)
            query_head = head.to(tl.int32)
            key_head = query_head // GROUP_SIZE
            features = tl.arange(0, WIDTH)
            first_local = tl.maximum(0, query_blocks - LOCAL + 1)

            queries = tl.load(
                QUERY + query_head * qh_stride
                + (query_blocks * BLOCK)[:, None] * qt_stride + features[None, :] * qd_stride,
                valid_queries[:, None] & valid_head, other=0,
            ).to(tl.float32)
            last_key = tl.minimum(BLOCKS, first_query_block + QUERY_VEC - LOCAL)
            winners = tl.full((QUERY_VEC, REMOTE_VEC), -1, tl.int64)
            for start in range(0, last_key, KEY_CHUNK):
                key_blocks = start + tl.arange(0, KEY_CHUNK)
                keys = tl.load(
                    POOLED + (key_head * BLOCKS + key_blocks[None, :]) * WIDTH + features[:, None],
                    (key_blocks[None, :] < last_key) & valid_head, other=0,
                )
                scores = tl.dot(queries, keys, input_precision="tf32x3", out_dtype=tl.float32)

                # The upper bits retain fp32 order, including negative scores.
                # The lower bits make equal scores prefer smaller block IDs.
                score_bits = tl.where(scores == 0.0, 0.0, scores).to(tl.uint32, bitcast=True)
                ordered = tl.where((score_bits >> 31) != 0, ~score_bits, score_bits ^ 0x80000000)
                tie_breaker = (KEY_VEC - 1 - key_blocks[None, :]).to(tl.int64)
                packed = (ordered.to(tl.int64) << KEY_BITS) | tie_breaker
                eligible = (key_blocks[None, :] < first_local[:, None]) & valid_queries[:, None]
                chunk_winners = tl.topk(tl.where(eligible, packed, -1), REMOTE_VEC)
                if KEY_CHUNK == KEY_VEC:
                    winners = chunk_winners
                else:
                    # Preserve only the winning candidates across shared-memory tiles.
                    combined = tl.join(winners, chunk_winners).reshape(QUERY_VEC, 2 * REMOTE_VEC)
                    winners = tl.topk(combined, REMOTE_VEC)

            remote_slots = SLOTS - LOCAL
            remote_positions = tl.arange(0, REMOTE_VEC)
            remote_blocks = (KEY_VEC - 1) - (winners & (KEY_VEC - 1)).to(tl.int32)
            remote_blocks = tl.where((remote_positions[None, :] < remote_slots) & (winners >= 0), remote_blocks, BLOCKS)
            remote_blocks = tl.sort(remote_blocks, descending=False)
            remote_count = tl.minimum(first_local, remote_slots)
            tl.store(
                rows[:, None] + remote_positions[None, :], remote_blocks,
                valid_queries[:, None] & (remote_positions[None, :] < remote_count[:, None]),
            )

            local_blocks = first_local[:, None] + slots[None, :] - remote_count[:, None]
            tl.store(
                rows[:, None] + slots[None, :], tl.where(local_blocks <= query_blocks[:, None], local_blocks, -1),
                valid_queries[:, None] & (slots[None, :] >= remote_count[:, None]) & (slots[None, :] < SLOTS),
            )


def route_donor_blocks_triton(
    query: Tensor,
    key: Tensor,
    donor_heads: Tensor,
    *,
    block_size: int = 64,
    max_blocks: int | None = 16,
    local_blocks: int = 2,
) -> Tensor:
    """Route donor heads using the same plan contract as the Torch router.

    The optimized path supports CUDA FP16/BF16, tile sizes 16/32/64, head
    widths 16/32/64/128, and up to 512 tiles. Large remote budgets and other
    inputs use the Torch implementation. Donor IDs are prevalidated by the
    caller and may repeat.
    Exact score ties prefer earlier blocks on the optimized path.
    """
    supported = (
        triton is not None
        and hasattr(tl, "topk")
        and type(block_size) is int
        and block_size in (16, 32, 64)
        and type(local_blocks) is int
        and local_blocks >= 1
        and (max_blocks is None or (type(max_blocks) is int and max_blocks >= local_blocks))
        and all(isinstance(tensor, Tensor) and tensor.layout == torch.strided for tensor in (query, key, donor_heads))
        and query.ndim == key.ndim == 3
        and 0 not in query.shape
        and 0 not in key.shape
        and query.shape[1:] == key.shape[1:]
        and query.size(0) % key.size(0) == 0
        and query.size(2) in (16, 32, 64, 128)
        and query.is_cuda
        and query.device == key.device == donor_heads.device
        and query.dtype == key.dtype
        and query.dtype in (torch.float16, torch.bfloat16)
        and donor_heads.ndim == 1
        and donor_heads.dtype in (torch.int32, torch.int64)
        and query.size(1) <= 512 * block_size
        and torch.cuda.get_device_capability(query.device)[0] >= 8
    )
    if not supported:
        return route_donor_blocks(
            query, key, donor_heads, block_size=block_size, max_blocks=max_blocks, local_blocks=local_blocks,
        )

    query_heads, tokens, width = query.shape
    block_count = triton.cdiv(tokens, block_size)
    slots = block_count if max_blocks is None else min(block_count, max_blocks)
    direct = slots == block_count or slots == local_blocks
    if not direct:
        key_vec = max(16, triton.next_power_of_2(block_count))
        # Bound shared key operands and the size of each partial sort.
        key_chunk = min(key_vec, 128, 8192 // width)
        remote_vec = triton.next_power_of_2(slots - local_blocks)
        if remote_vec > key_chunk:
            return route_donor_blocks(
                query, key, donor_heads, block_size=block_size, max_blocks=max_blocks, local_blocks=local_blocks,
            )

    mapped_heads = donor_heads.numel()
    plan = torch.empty((mapped_heads, block_count, slots), dtype=torch.int32, device=query.device)
    if not mapped_heads:
        return plan

    with torch.cuda.device(query.device):
        slot_vec = triton.next_power_of_2(slots)
        if direct:
            _direct_plan[(block_count, mapped_heads)](
                plan, block_count, slots, slot_vec, slots == block_count, num_warps=4,
            )
        else:
            pooled = torch.empty((key.size(0), block_count, width), dtype=torch.float32, device=query.device)
            _pool_keys[(block_count, key.size(0))](
                key, pooled, tokens, *key.stride(), block_count, block_size, width, num_warps=4,
            )
            query_vec = 16
            _rank_blocks[(triton.cdiv(block_count, query_vec), mapped_heads)](
                query, pooled, donor_heads, plan, *query.stride(), donor_heads.stride(0),
                block_count, block_size, width, query_heads, query_heads // key.size(0), query_vec,
                key_vec, key_vec.bit_length() - 1, key_chunk, local_blocks, slots, slot_vec,
                remote_vec, num_warps=4, num_stages=1,
            )
    return plan
