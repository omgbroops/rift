"""Measure dense, packed and indexed SwiGLU on the pinned FFN dimensions."""

import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from .kernels.sparse_ffn import selected_ffn, swiglu


class EventStages:
    def __init__(self):
        self.events = []

    @contextmanager
    def __call__(self, label):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self.events.append((label, start, end))

    def elapsed(self):
        torch.cuda.synchronize()
        totals = {}
        for name, start, end in self.events:
            totals[name] = totals.get(name, 0.0) + start.elapsed_time(end)
        return totals


def dense_ffn(x, gate, up, down, stage, *, fused_activation=False):
    with stage("gate"):
        g = F.linear(x, gate)
    with stage("up"):
        u = F.linear(x, up)
    with stage("activation"):
        a = swiglu(g, u) if fused_activation else F.silu(g) * u
    with stage("down"):
        return F.linear(a, down)


def packed_ffn(x, pair, down, stage):
    with stage("gate_up"):
        gu = F.linear(x, pair)
    with stage("activation"):
        a = swiglu(gu)
    with stage("down"):
        return F.linear(a, down)


@torch.inference_mode()
def run(lengths, repeats):
    torch.manual_seed(301)
    shape = (11008, 2048)
    gate = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.02
    up = torch.randn_like(gate) * 0.02
    down = torch.randn((shape[1], shape[0]), device="cuda", dtype=gate.dtype) * 0.02
    rng = random.Random(301)
    rows = {}
    for tokens in lengths:
        x = torch.randn((1, tokens, shape[1]), device="cuda", dtype=gate.dtype)
        pair = torch.cat((gate, up))
        methods = {
            "native": lambda stage: dense_ffn(x, gate, up, down, stage),
            "fused_activation_dense": lambda stage: dense_ffn(x, gate, up, down, stage, fused_activation=True),
            "fused_dense": lambda stage: packed_ffn(x, pair, down, stage),
        }
        for block in (64, 128, 256):
            for fraction in (0.5, 0.75, 0.875):
                count = int(shape[0] // block * fraction)
                ids = torch.randperm(shape[0] // block, device="cuda")[:count].sort().values
                channels = (ids[:, None] * block + torch.arange(block, device="cuda")).flatten()
                packed = torch.cat((gate[channels], up[channels]))
                compact_down = down.index_select(1, channels)
                methods[f"packed_b{block}_k{count}"] = (
                    lambda stage, p=packed, d=compact_down: packed_ffn(x, p, d, stage)
                )
                for group in ((128, 512) if block == 128 else (256,)):
                    plan = ids.to(torch.int32).expand((tokens + group - 1) // group, -1).contiguous()
                    methods[f"indexed_b{block}_k{count}_g{group}"] = (
                        lambda stage, p=plan, b=block, g=group: selected_ffn(x, gate, up, down, p, b, g, stage)
                    )
        report = {}
        for name, run_one in methods.items():
            run_one(nullcontext)
            stages = EventStages()
            run_one(stages)
            report[name] = {"stages_ms": stages.elapsed(), "samples_ms": [], "host_submit_ms": []}
        names = list(methods)
        for _ in range(repeats):
            rng.shuffle(names)
            for name in names:
                stages = EventStages()
                with stages("total"):
                    begin = perf_counter()
                    methods[name](nullcontext)
                    host_ms = 1000 * (perf_counter() - begin)
                report[name]["samples_ms"].append(stages.elapsed()["total"])
                report[name]["host_submit_ms"].append(host_ms)
        rows[tokens] = report
        print(f"Finished isolated FFNs at {tokens} tokens", flush=True)
    return {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "shape": shape, "timings": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 4983])
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.lengths, args.repeats), indent=2) + "\n", encoding="utf-8")
