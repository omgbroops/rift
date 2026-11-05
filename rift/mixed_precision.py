"""Opt-in native FP8 and NVFP4 linear execution on the Sonion CUDA stack."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from threading import Lock

import torch


@dataclass(frozen=True)
class PackedLinear:
    data: torch.Tensor
    scale: torch.Tensor
    factor: torch.Tensor | None
    precision: str

    @property
    def nbytes(self):
        return self.data.nbytes + self.scale.nbytes + (self.factor.nbytes if self.factor is not None
                                                       and self.factor is not self.scale else 0)


def factor_for(peak, precision):
    # Powers of two keep BF16 restoration exact in the normal range.
    divisor = 448 if precision == "fp8" else 6 * 448
    return (peak.float() / divisor).clamp_min(2 ** -24).log2().ceil().exp2().reshape(1)


def quantize(x, factor, precision):
    from .kernels.low_precision import quantize_fp4, quantize_fp8, quantize_mxfp8

    if precision == "fp8":
        return PackedLinear(quantize_fp8(x, factor), factor, factor, precision)
    if precision == "mxfp8":
        return PackedLinear(*quantize_mxfp8(x), None, precision)
    if precision != "nvfp4":
        raise ValueError(f"unsupported precision {precision}")
    data, scale = quantize_fp4(x, factor)
    return PackedLinear(data, scale, factor, precision)


def gemm(x, weight, bias=None, restore=None):
    if x.precision == "fp8":
        return torch._scaled_mm(x.data, weight.data.T, x.scale, weight.scale,
                                bias=bias, out_dtype=torch.bfloat16)
    raw = torch._scaled_mm(x.data, weight.data.T, x.scale, weight.scale, out_dtype=torch.bfloat16)
    if x.precision == "nvfp4":
        raw = raw * ((x.factor * weight.factor).to(raw.dtype) if restore is None else restore)
    return raw if bias is None else raw + bias


class MixedLinear(torch.nn.Module):
    def __init__(self, original, packed, activation_scale, stage=nullcontext, *, minimum_rows=1,
                 shared=None, group=None):
        super().__init__()
        self.original = original
        self.packed = packed
        self.activation_scale = activation_scale
        self.stage = stage
        self.minimum_rows = minimum_rows
        self.shared = shared
        self.group = group
        self.restore = ((activation_scale * packed.factor).to(torch.bfloat16)
                        if packed.precision == "nvfp4" and activation_scale is not None else None)

    @property
    def weight(self):
        return self.original.weight

    @property
    def bias(self):
        return self.original.bias

    def forward(self, x):
        if (self.original.training or torch.is_grad_enabled() or x.dtype != torch.bfloat16
                or x.device != self.weight.device or not x.is_cuda or not x.is_contiguous()
                or x.numel() // x.size(-1) < self.minimum_rows):
            return self.original(x)
        if self.shared and self.shared[0] is x and self.shared[1] == self.group:
            data = self.shared[2]
        else:
            with self.stage(f"{self.packed.precision}_activation"):
                rows = x.reshape(-1, x.size(-1))
                factor = self.activation_scale
                if factor is None and self.packed.precision != "mxfp8":
                    lower, upper = torch.aminmax(rows)
                    factor = factor_for(torch.maximum(-lower, upper), self.packed.precision)
                data = quantize(rows, factor, self.packed.precision)
            if self.shared is not None:
                self.shared[:] = [x, self.group, data]
        with self.stage(f"{self.packed.precision}_gemm"):
            result = gemm(data, self.packed, self.bias, self.restore)
        return result.view(*x.shape[:-1], self.weight.size(0))


def eligible_linears(model):
    for name, module in model.model.named_modules():
        if type(module) is torch.nn.Linear and module.weight.shape[0] % 16 == 0 and module.weight.shape[1] % 64 == 0:
            parent, leaf = name.rsplit(".", 1)
            yield name, model.model.get_submodule(parent), leaf, module
    if type(model.lm_head) is torch.nn.Linear and all(size % 64 == 0 for size in model.lm_head.weight.shape):
        yield "lm_head", model, "lm_head", model.lm_head


class MixedPlan:
    def __init__(self, model, selector, peaks, *, minimum_rows=1):
        self.modules = []
        self.shared = []
        self.lease = Lock()
        scales = {}
        for name, parent, leaf, original in eligible_linears(model):
            precision = selector(name)
            if precision is None:
                continue
            if (not original.weight.is_cuda or original.weight.dtype != torch.bfloat16
                    or not original.weight.is_contiguous() or original._forward_pre_hooks or original._forward_hooks):
                raise ValueError(f"mixed precision needs an unhooked contiguous CUDA BF16 linear: {name}")
            factor = None if precision == "mxfp8" else factor_for(original.weight.abs().amax(), precision)
            packed = quantize(original.weight, factor, precision)
            source = name
            if leaf in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
                source = name.rsplit(".", 1)[0] + (".q_proj" if leaf[0] in "qkv" else ".gate_proj")
            group = (source, precision)
            if group not in scales:
                scales[group] = None if peaks is None or precision == "mxfp8" else factor_for(peaks[source], precision)
            replacement = MixedLinear(original, packed, scales[group], minimum_rows=minimum_rows,
                                      shared=self.shared, group=group)
            self.modules.append((parent, leaf, replacement))

    @property
    def nbytes(self):
        scales = {id(t): t.nbytes for _, _, m in self.modules for t in (m.activation_scale, m.restore) if t is not None}
        return sum(m.packed.nbytes for _, _, m in self.modules) + sum(scales.values())

    @contextmanager
    def activate(self, stage=nullcontext):
        if not self.lease.acquire(blocking=False):
            raise RuntimeError("the mixed precision plan is already leased")
        installed = []
        try:
            for parent, leaf, module in self.modules:
                if getattr(parent, leaf) is not module.original:
                    raise RuntimeError("a mixed precision plan is already active on this module")
                module.stage = stage
                setattr(parent, leaf, module)
                installed.append((parent, leaf, module.original))
            yield
        finally:
            self.shared.clear()
            for parent, leaf, original in installed:
                setattr(parent, leaf, original)
            self.lease.release()
