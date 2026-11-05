"""Triton activation conversions for cuBLASLt native low-precision GEMMs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fp8(X, F, Y, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < size, 0).to(tl.float32)
    tl.store(Y + i, tl.clamp(x / tl.load(F), -448., 448.), i < size)


@triton.jit
def _scale_offset(row, group, groups: tl.constexpr):
    return (((row // 128 * (groups // 4) + group // 4) * 32 + row % 32) * 4 + row % 128 // 32) * 4 + group % 4


@triton.jit
def _fp4(X, F, Y, S, rows, GROUPS: tl.constexpr, GROUP_TILE: tl.constexpr):
    block = tl.program_id(0) * GROUP_TILE + tl.arange(0, GROUP_TILE)
    row, group = block // GROUPS, block % GROUPS
    lane = tl.arange(0, 16)
    x = tl.load(X + block[:, None] * 16 + lane[None, :], row[:, None] < rows, 0).to(tl.float32)
    x = x / tl.load(F)
    scale = tl.clamp(tl.max(tl.abs(x), 1) / 6., 0.001953125, 448.).to(tl.float8e4nv)
    # cuBLASLt arranges each 128-row by four-scale tile as [32, 4, 4].
    tl.store(S + _scale_offset(row, group, GROUPS), scale)
    a = tl.abs(x / scale.to(tl.float32)[:, None])
    code = ((a > .25).to(tl.int32) + (a >= .75).to(tl.int32) + (a > 1.25).to(tl.int32)
            + (a >= 1.75).to(tl.int32) + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32)
            + (a > 5.).to(tl.int32) + 8 * (x < 0).to(tl.int32))
    low, high = tl.split(tl.reshape(code, (GROUP_TILE, 8, 2)))
    tl.store(Y + block[:, None] * 8 + tl.arange(0, 8)[None, :], low | (high << 4), row[:, None] < rows)


@triton.jit
def _mxfp8(X, Y, S, rows, GROUPS: tl.constexpr, PAD_GROUPS: tl.constexpr, TILE: tl.constexpr):
    block = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row, group = block // PAD_GROUPS, block % PAD_GROUPS
    offsets = (row[:, None] * GROUPS + group[:, None]) * 32 + tl.arange(0, 32)[None, :]
    valid = (row[:, None] < rows) & (group[:, None] < GROUPS)
    values = tl.load(X + offsets, valid, 0).to(tl.float32)
    peak = tl.max(tl.abs(values), 1)
    exponent = tl.ceil(tl.log2(tl.maximum(peak / 448., 2. ** -120)))
    tl.store(Y + offsets, tl.clamp(values * tl.exp2(-exponent[:, None]), -448., 448.), valid)
    tl.store(S + _scale_offset(row, group, PAD_GROUPS), exponent.to(tl.int32) + 127)


def quantize_fp8(x, factor):
    output = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    _fp8[(triton.cdiv(x.numel(), 2048),)](x, factor, output, x.numel(), 2048)
    return output


def quantize_fp4(x, factor):
    rows, width = x.shape
    if width % 64:
        raise ValueError("NVFP4 expects groups of 64 contiguous input channels")
    groups = width // 16
    padded = triton.cdiv(rows, 128) * 128
    packed = torch.empty((rows, width // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty((padded * groups,), dtype=torch.float8_e4m3fn, device=x.device)
    _fp4[(padded * groups // 128,)](x, factor, packed, scales, rows, groups, 128)
    return packed.view(torch.float4_e2m1fn_x2), scales


def quantize_mxfp8(x):
    rows, width = x.shape
    groups = width // 32
    padded_groups = triton.cdiv(groups, 4) * 4
    padded_rows = triton.cdiv(rows, 128) * 128
    output = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((padded_rows * padded_groups,), device=x.device, dtype=torch.uint8)
    _mxfp8[(scales.numel() // 128,)](x, output, scales, rows, groups, padded_groups, 128)
    return output, scales.view(torch.float8_e8m0fnu)
