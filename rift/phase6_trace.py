"""Attempt a CUPTI trace for the isolated full-width FFN comparisons."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from .dense_ffn import fused_projections
from .ffn_probe import dense_ffn
from .phase5_analysis import load_model
from .phase6_dense import save


@torch.inference_mode()
def run(args):
    model = load_model(args.model)
    mlp = model.model.layers[7].mlp
    gate, up, down = (layer.weight for layer in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
    x = torch.randn((1, args.tokens, gate.size(1)), device=gate.device, dtype=gate.dtype)
    arms = {"native": lambda: dense_ffn(x, gate, up, down, nullcontext),
            "phase4_fused": lambda: dense_ffn(x, gate, up, down, nullcontext, fused_activation=True),
            "projection_epilogue": lambda: F.linear(fused_projections(x, gate, up, tile=(64, 64, 32)), down)}
    report = {"tokens": args.tokens, "arms": {}}
    for name, forward in arms.items():
        forward()
        torch.cuda.synchronize()
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as profile:
                forward()
                torch.cuda.synchronize()
            with TemporaryDirectory() as folder:
                path = Path(folder) / "trace.json"
                profile.export_chrome_trace(str(path))
                events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
            kernels = [{"name": e["name"], "duration_us": e["dur"],
                        **{k: e["args"][k] for k in ("grid", "block", "registers per thread",
                                                     "shared memory", "est. achieved occupancy %") if k in e["args"]}}
                       for e in events if e.get("cat") == "kernel"]
            launches = [e["name"] for e in events if e.get("cat") == "cuda_runtime" and "Launch" in e["name"]]
            report["arms"][name] = {"kernels": kernels, "runtime_launch_calls": launches,
                                    "device_events_available": bool(kernels)}
        except (RuntimeError, AssertionError) as exc:
            report["arms"][name] = {"error": str(exc)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=4983)
    args = parser.parse_args()
    save(args.output, run(args))
