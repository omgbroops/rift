"""Qwen2 BF16 RMSNorm with the native cast before multiplying by weight."""

import triton
import triton.language as tl


@triton.jit
def _rms(X, W, Y, ROWS, WIDTH: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
         GROUP: tl.constexpr):
    rows = tl.program_id(0) * GROUP + tl.arange(0, GROUP)
    channels = tl.arange(0, BLOCK)
    offsets = rows[:, None] * WIDTH + channels[None, :]
    valid = (rows[:, None] < ROWS) & (channels[None, :] < WIDTH)
    x = tl.load(X + offsets, valid, 0).to(tl.float32)
    w = tl.load(W + channels, channels < WIDTH, 0).to(tl.float32)
    variance = tl.sum(x * x, axis=1) / WIDTH
    normal = (x * tl.rsqrt(variance + EPS)[:, None]).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + offsets, normal * w[None, :], valid)


def rms_norm(x, weight, eps):
    width = x.shape[-1]
    rows = x.numel() // width
    output = x.new_empty(x.shape)
    _rms[(triton.cdiv(rows, 4),)](x, weight, output, rows, width, eps, triton.next_power_of_2(width), 4,
                                enable_fp_fusion=False)
    return output
