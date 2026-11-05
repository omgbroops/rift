"""Two-pass dense GQA over a graph-addressable BF16 cache."""

import triton
import triton.language as tl


@triton.jit
def _partial(Q, K, V, POSITION, VALUES, MAXIMA, MASSES,
             CAPACITY: tl.constexpr, GROUP: tl.constexpr, DIM: tl.constexpr,
             SPLITS: tl.constexpr, TILE: tl.constexpr, SCALE: tl.constexpr, COMPENSATE: tl.constexpr,
             HEADS: tl.constexpr, KV_HEADS: tl.constexpr, BATCH: tl.constexpr):
    split, kv_head = tl.program_id(0), tl.program_id(1)
    batch = tl.program_id(2) if BATCH > 1 else 0
    position = tl.load(POSITION + batch).to(tl.int32)
    if split * TILE <= position:
        heads = tl.arange(0, 16)
        dim = tl.arange(0, DIM)
        tokens = split * TILE + tl.arange(0, TILE)
        q = tl.load(Q + (batch * HEADS + kv_head * GROUP + heads[:, None]) * DIM + dim[None, :],
                    heads[:, None] < GROUP, 0)
        offsets = ((batch * KV_HEADS + kv_head) * CAPACITY + tokens[:, None]) * DIM + dim[None, :]
        k = tl.load(K + offsets, tokens[:, None] <= position, 0)
        v = tl.load(V + offsets, tokens[:, None] <= position, 0)
        scores = tl.dot(q, tl.trans(k)) * SCALE
        scores = tl.where(tokens[None, :] <= position, scores, -float("inf"))
        maximum = tl.max(scores, axis=1)
        probability = tl.exp2(scores - maximum[:, None])
        high = probability.to(tl.bfloat16)
        value = tl.dot(high, v)
        if COMPENSATE:
            low = (probability - high.to(tl.float32)).to(tl.bfloat16)
            value += tl.dot(low, v)
        row = (batch * HEADS + kv_head * GROUP + heads) * SPLITS + split
        tl.store(MAXIMA + row, maximum, heads < GROUP)
        tl.store(MASSES + row, tl.sum(probability, axis=1), heads < GROUP)
        tl.store(VALUES + row[:, None] * DIM + dim[None, :], value, heads[:, None] < GROUP)


@triton.jit
def _merge(POSITION, VALUES, MAXIMA, MASSES, OUT, SPLITS: tl.constexpr,
           DIM: tl.constexpr, TILE: tl.constexpr, PAD: tl.constexpr,
           HEADS: tl.constexpr, BATCH: tl.constexpr):
    batch = tl.program_id(1) if BATCH > 1 else 0
    head = batch * HEADS + tl.program_id(0)
    splits = tl.arange(0, PAD)
    dim = tl.arange(0, DIM)
    valid = splits * TILE <= tl.load(POSITION + batch)
    row = head * SPLITS + splits
    maximum = tl.load(MAXIMA + row, valid, -float("inf"))
    mass = tl.load(MASSES + row, valid, 0)
    value = tl.load(VALUES + row[:, None] * DIM + dim[None, :], valid[:, None], 0)
    correction = tl.exp2(maximum - tl.max(maximum, axis=0))
    result = tl.sum(value * correction[:, None], axis=0) / tl.sum(mass * correction, axis=0)
    tl.store(OUT + head * DIM + dim, result)


def decode_attention(query, keys, values, position, scratch, scale, *, compensate=False):
    batch, heads, _, dim = query.shape
    kv_heads, capacity, _ = keys.shape[1:]
    tile = 256
    splits = capacity // tile
    output = query.new_empty((batch, 1, heads * dim))
    partials, maxima, masses = scratch
    _partial[(splits, kv_heads, batch)](query, keys, values, position, partials, maxima, masses,
                                 capacity, heads // kv_heads, dim, splits, tile, scale * 1.4426950408889634,
                                 compensate, heads, kv_heads, batch)
    _merge[(heads, batch)](position, partials, maxima, masses, output, splits, dim, tile,
                     triton.next_power_of_2(splits), heads, batch)
    return output
