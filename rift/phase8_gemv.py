"""Measure one-token BF16 projection alternatives with rotating checkpoint weights."""

from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch
import triton
import triton.language as tl

from .phase5_analysis import load_model
from .phase6_dense import save
from .phase8_data import SEED, arguments


@triton.jit
def _vector(X, W, OUT, INPUT: tl.constexpr, OUTPUT: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, K)
    x = tl.load(X + columns, columns < INPUT, 0).to(tl.float32)
    w = tl.load(W + rows[:, None] * INPUT + columns[None, :],
                (rows[:, None] < OUTPUT) & (columns[None, :] < INPUT), 0).to(tl.float32)
    result = tl.sum(w * x[None, :], axis=1)
    tl.store(OUT + rows, result, rows < OUTPUT)


@triton.jit
def _gate_up(X, GATE, UP, OUT, INPUT: tl.constexpr, OUTPUT: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, K)
    x = tl.load(X + columns, columns < INPUT, 0).to(tl.float32)
    offsets = rows[:, None] * INPUT + columns[None, :]
    valid = (rows[:, None] < OUTPUT) & (columns[None, :] < INPUT)
    gate = tl.sum(tl.load(GATE + offsets, valid, 0).to(tl.float32) * x[None, :], 1)
    up = tl.sum(tl.load(UP + offsets, valid, 0).to(tl.float32) * x[None, :], 1)
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    activated = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + rows, activated * up, rows < OUTPUT)


def vector(x, weight):
    rows, columns = weight.shape
    result = x.new_empty(rows)
    _vector[(triton.cdiv(rows, 4),)](x, weight, result, columns, rows, triton.next_power_of_2(columns), 4)
    return result


def gate_up(x, mlp):
    rows, columns = mlp.gate_proj.weight.shape
    result = x.new_empty(rows)
    _gate_up[(triton.cdiv(rows, 4),)](x, mlp.gate_proj.weight, mlp.up_proj.weight, result,
                                    columns, rows, triton.next_power_of_2(columns), 4, enable_fp_fusion=False)
    return result


def capture(group, call):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            for layer, hidden in group:
                call(layer, hidden)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = [call(layer, hidden) for layer, hidden in group]
    return graph, outputs


def timed(graph, count=8):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin = perf_counter()
    start.record()
    for _ in range(count):
        graph.replay()
    end.record()
    end.synchronize()
    return {"cuda_ms": start.elapsed_time(end) / count, "wall_ms": (perf_counter() - begin) * 1000 / count}


@torch.inference_mode()
def run(args):
    model = load_model(args.model)
    torch.manual_seed(SEED)
    group = [(layer.mlp, torch.randn(2048, device="cuda", dtype=torch.bfloat16))
             for layer in model.model.layers[::3]]
    arms = {"pytorch_linear": lambda m, x: m.gate_proj(x[None])[0],
            "pytorch_mv": lambda m, x: torch.mv(m.gate_proj.weight, x),
            "triton_gemv": lambda m, x: vector(x, m.gate_proj.weight),
            "pytorch_swiglu": lambda m, x: m.act_fn(m.gate_proj(x[None]))[0] * m.up_proj(x[None])[0],
            "triton_fused_swiglu": lambda m, x: gate_up(x, m),
            "pytorch_ffn": lambda m, x: m(x[None])[0],
            "triton_fused_ffn": lambda m, x: m.down_proj(gate_up(x, m)[None])[0],
            "pytorch_down": lambda m, x: m.down_proj(m.gate_proj(x[None]))[0],
            "triton_down": lambda m, x: vector(m.gate_proj(x[None])[0], m.down_proj.weight)}
    graphs = {name: capture(group, call) for name, call in arms.items()}
    rows = {name: [] for name in arms}
    rng = random.Random(SEED)
    order = list(arms)
    for i in range(6):
        rng.shuffle(order)
        for name in order:
            result = timed(graphs[name][0])
            if i:
                rows[name].append(result)
    modules = {"pytorch_linear": ("gate_proj",), "pytorch_mv": ("gate_proj",), "triton_gemv": ("gate_proj",),
               "pytorch_swiglu": ("gate_proj", "up_proj"), "triton_fused_swiglu": ("gate_proj", "up_proj"),
               "pytorch_ffn": ("gate_proj", "up_proj", "down_proj"),
               "triton_fused_ffn": ("gate_proj", "up_proj", "down_proj"),
               "pytorch_down": ("gate_proj", "down_proj"), "triton_down": ("gate_proj", "down_proj")}
    summary = {}
    for name, stages in modules.items():
        bandwidth = sum(getattr(mlp, stage).weight.nbytes for mlp, _ in group for stage in stages)
        summary[name] = {"logical_weight_bytes": bandwidth,
                         "effective_weight_gb_s": bandwidth / median(t["cuda_ms"] for t in rows[name]) / 1e6}
    for trial, baseline in (("pytorch_mv", "pytorch_linear"), ("triton_gemv", "pytorch_linear"),
                            ("triton_fused_swiglu", "pytorch_swiglu"), ("triton_fused_ffn", "pytorch_ffn"),
                            ("triton_down", "pytorch_down")):
        summary[trial]["max_abs_delta"] = max((a.float() - b.float()).abs().max().item()
                                               for a, b in zip(graphs[trial][1], graphs[baseline][1], strict=True))
    return {"rotating_layers": len(group), "trials": rows, "summary": summary}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, run(args))
