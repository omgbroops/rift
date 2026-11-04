"""BF16 selected-block SwiGLU. Plans stay on device for the full forward."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_up(X, G, U, IDS, A, tokens, hidden: tl.constexpr, kept: tl.constexpr,
             GROUP: tl.constexpr, BLOCK: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
             PACKED_PROFILES: tl.constexpr, DENSE: tl.constexpr = False):
    rows = tl.program_id(0) * M + tl.arange(0, M)
    column = tl.program_id(1) * N
    group = tl.program_id(0) * M // GROUP
    if DENSE:
        block = column // BLOCK
    elif PACKED_PROFILES:
        block = tl.load(IDS + group) * kept + column // BLOCK
    else:
        block = tl.load(IDS + group * kept + column // BLOCK)
    channels = block * BLOCK + column % BLOCK + tl.arange(0, N)
    reduce = tl.arange(0, K)
    gate = tl.full((M, N), 0, tl.float32)
    up = tl.full((M, N), 0, tl.float32)
    for offset in range(hidden // K):
        features = offset * K + reduce
        x = tl.load(X + rows[:, None] * hidden + features[None, :], rows[:, None] < tokens, 0)
        weights = channels[None, :] * hidden + features[:, None]
        gate = tl.dot(x, tl.load(G + weights), gate)
        up = tl.dot(x, tl.load(U + weights), up)
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    silu = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    tl.store(A + rows[:, None] * (kept * BLOCK) + column + tl.arange(0, N)[None, :],
             silu * up, rows[:, None] < tokens)


@triton.jit
def _down(A, D, IDS, Y, tokens, hidden: tl.constexpr, intermediate: tl.constexpr, kept: tl.constexpr,
          GROUP: tl.constexpr, BLOCK: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          PACKED_PROFILES: tl.constexpr, ADD_TO_CORE: tl.constexpr):
    rows = tl.program_id(0) * M + tl.arange(0, M)
    columns = tl.program_id(1) * N + tl.arange(0, N)
    reduce = tl.arange(0, K)
    group = tl.program_id(0) * M // GROUP
    if PACKED_PROFILES:
        profile_start = tl.load(IDS + group) * kept
    output = tl.full((M, N), 0, tl.float32)
    for slot in range(kept):
        if PACKED_PROFILES:
            block = profile_start + slot
        else:
            block = tl.load(IDS + group * kept + slot)
        for step in tl.static_range(BLOCK // K):
            channel = step * K + reduce
            act = tl.load(A + rows[:, None] * (kept * BLOCK) + slot * BLOCK + channel[None, :],
                          rows[:, None] < tokens, 0)
            weight = tl.load(D + columns[None, :] * intermediate + block * BLOCK + channel[:, None])
            output = tl.dot(act, weight, output)
    ptr = Y + rows[:, None] * hidden + columns[None, :]
    if ADD_TO_CORE:
        core = tl.load(ptr, rows[:, None] < tokens, 0).to(tl.float32)
        output = core + output.to(tl.bfloat16).to(tl.float32)
    tl.store(ptr, output, rows[:, None] < tokens)


@triton.jit
def _swiglu(GATE, UP, OUT, WIDTH: tl.constexpr, ELEMENTS: tl.constexpr, TILE: tl.constexpr,
            PACKED: tl.constexpr):
    offsets = tl.program_id(0) * TILE + tl.arange(0, TILE)
    base = offsets
    up_base = offsets
    if PACKED:
        base += offsets // WIDTH * WIDTH
        up_base = base + WIDTH
    gate = tl.load(GATE + base, offsets < ELEMENTS, 0).to(tl.float32)
    up = tl.load(UP + up_base, offsets < ELEMENTS, 0).to(tl.float32)
    silu = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + offsets, silu * up, offsets < ELEMENTS)


def swiglu(gate, up=None):
    width = gate.shape[-1] // 2 if up is None else gate.shape[-1]
    output = gate.new_empty((*gate.shape[:-1], width))
    _swiglu[(triton.cdiv(output.numel(), 1024),)](
        gate, gate if up is None else up, output, width, output.numel(), 1024, up is None,
    )
    return output


def selected_ffn(x, gate, up, down, ids, block, group, stage, *, profile_width=None, core=None):
    """Use contiguous original weights and a trusted, in-range int32 GPU plan."""
    tokens, hidden = x.shape[-2:]
    intermediate = gate.shape[0]
    packed_profiles = profile_width is not None
    kept = profile_width // block if packed_profiles else ids.shape[1]
    if (block not in (64, 128, 256) or group <= 0 or group % 32 or hidden % 64 or intermediate % block
            or ids.shape[0] != triton.cdiv(tokens, group) or not 0 < kept <= intermediate // block):
        raise ValueError("unsupported selected FFN layout")
    if packed_profiles and (ids.ndim != 1 or profile_width % block or intermediate % profile_width):
        raise ValueError("unsupported packed profile layout")
    if any(not t.is_contiguous() or t.device != x.device or t.dtype != torch.bfloat16
           for t in (x, gate, up, down)) or not x.is_cuda or ids.dtype != torch.int32 or (
               ids.device != x.device or not ids.is_contiguous()
               or gate.shape != (intermediate, hidden) or up.shape != gate.shape
               or down.shape != (hidden, intermediate)
           ):
        raise ValueError("selected FFN expects contiguous CUDA BF16 and int32 block IDs")
    if core is not None and (core.shape != x.shape or core.dtype != x.dtype
                             or core.device != x.device or not core.is_contiguous()):
        raise ValueError("core output must match the FFN output layout")
    with stage("allocation"):
        act = x.new_empty((tokens, kept * block))
        output = torch.empty_like(x) if core is None else core
    with stage("gate_up_activation"):
        _gate_up[(triton.cdiv(tokens, 32), kept * block // 64)](
            x, gate, up, ids, act, tokens, hidden, kept, group, block, 32, 64, 32,
            packed_profiles, num_warps=4, num_stages=3,
        )
    with stage("down"):
        _down[(triton.cdiv(tokens, 32), hidden // 64)](
            act, down, ids, output, tokens, hidden, intermediate, kept, group, block, 32, 64, 32,
            packed_profiles, core is not None, num_warps=4, num_stages=3,
        )
    return output
