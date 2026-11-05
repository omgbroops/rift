"""Measure native Blackwell precision primitives at Qwen FFN shapes."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from .dense_ffn import fused_projections
from .ffn_probe import EventStages
from .kernels.sparse_ffn import swiglu
from .mixed_precision import factor_for, gemm, quantize
from .phase5_analysis import load_model, provenance
from .phase6_audit import nmse, samples
from .phase6_dense import save


def prepared(x, precision):
    factor = None if precision == "mxfp8" else factor_for(x.abs().amax(), precision)
    return quantize(x, factor, precision)


def support(x, weight):
    results = {}
    for mode in ("fp8", "mxfp8", "nvfp4", "rowwise_fp8"):
        try:
            if mode == "rowwise_fp8":
                a, b = (z.abs().float().amax(1, keepdim=True).clamp_min(1e-8) / 448 for z in (x, weight))
                value = torch._scaled_mm((x / a).to(torch.float8_e4m3fn), (weight / b).to(torch.float8_e4m3fn).T,
                                         a, b.T, out_dtype=torch.bfloat16)
            else:
                value = gemm(prepared(x, mode), prepared(weight, mode))
            results[mode] = {"supported": True, "nmse": nmse(value, F.linear(x, weight))}
        except RuntimeError as exc:
            results[mode] = {"supported": False, "error": str(exc)}
    return results


def bandwidth():
    x = torch.ones(128 * 1024 * 1024, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x)
    out.copy_(x)
    trials = samples({"copy": lambda: out.copy_(x)}, 15, 72167)
    return {"read_plus_write_bytes": 2 * x.nbytes, "trials": trials,
            "effective_gb_per_s": 2 * x.nbytes / (median(row["copy"]["cuda_ms"] for row in trials) * 1e6)}


@torch.inference_mode()
def run(args):
    model = load_model(args.model)
    mlp = model.model.layers[7].mlp
    weights = tuple(m.weight for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
    device = torch.cuda.get_device_properties(0)
    report = {"provenance": provenance(args.model), "capability": [device.major, device.minor],
              "sms": device.multi_processor_count, "cuda": torch.version.cuda, "vram_bytes": device.total_memory,
              "copy": bandwidth(), "sizes": {}}
    supported = support(torch.randn((17, 2048), device="cuda", dtype=torch.bfloat16), weights[0])
    report["support"] = supported
    formats = [p for p in ("fp8", "mxfp8", "nvfp4") if supported[p]["supported"]]
    start = perf_counter()
    packs = {p: tuple(prepared(w, p) for w in weights) for p in formats}
    torch.cuda.synchronize()
    report["pack_preparation_ms"] = (perf_counter() - start) * 1000
    report["pack_bytes"] = {p: sum(w.nbytes for w in pack) for p, pack in packs.items()}
    for size in args.lengths:
        torch.manual_seed(72167 + size)
        x = torch.randn((size, 2048), device="cuda", dtype=torch.bfloat16)
        dense = lambda _: F.linear(swiglu(F.linear(x, weights[0]), F.linear(x, weights[1])), weights[2])
        epilogue = lambda _: F.linear(fused_projections(x, *weights[:2], tile=(64, 64, 32)), weights[2])
        expected = dense(nullcontext)
        methods = {"bf16": dense, "phase6": epilogue if size >= 768 else dense}
        for precision, (gate, up, down) in packs.items():
            factor = None if precision == "mxfp8" else factor_for(x.abs().amax(), precision)
            act_factor = None if precision == "mxfp8" else factor_for(
                swiglu(F.linear(x, weights[0]), F.linear(x, weights[1])).abs().amax(), precision,
            )

            def path(stage, p=precision, g=gate, u=up, d=down, xf=factor, af=act_factor):
                with stage("input_quantize"):
                    a = quantize(x, xf, p)
                with stage("gate_up"):
                    pair = gemm(a, g), gemm(a, u)
                with stage("activation_and_quantize"):
                    result = quantize(swiglu(*pair), af, p)
                with stage("down"):
                    return gemm(result, d)

            methods[precision] = path
        diagnostic = {}
        for name, method in methods.items():
            method(nullcontext)
            events = EventStages()
            result = method(events)
            diagnostic[name] = {"stages_ms": events.elapsed(), "nmse": nmse(result, expected)}
        rows = samples({name: lambda method=method: method(nullcontext) for name, method in methods.items()},
                       args.repeats, 72167 + size)
        report["sizes"][size] = {"diagnostics": diagnostic, "trials": rows, "gemm_flops": 6 * size * weights[0].numel()}
        print(size, {name: round(median(row[name]["cuda_ms"] for row in rows), 4) for name in methods}, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, default=[1, 4, 8, 512, 4096, 8192])
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    save(args.output, run(args))
