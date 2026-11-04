"""Isolate core/residual layout cost on real checkpoint weights."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch

from .ffn_probe import EventStages, dense_ffn
from .ffn_runtime import pack_layer, run_packed
from .hybrid_ffn import make_masks, packed_residual
from .kernels.sparse_ffn import selected_ffn
from .phase5_analysis import GROUP, load_model, provenance
from .phase5_experiment import RATIOS, rounded


@torch.inference_mode()
def run(args):
    teacher = torch.load(args.teacher, map_location="cpu", weights_only=True)
    experiment = json.loads(args.results.read_text(encoding="utf-8"))
    info = provenance(args.model)
    if (info != experiment["provenance"] or info != teacher["provenance"]
            or teacher["seed"] != experiment["seed"] or teacher["group"] != GROUP):
        raise ValueError("probe model or teacher differs from the whole-model experiment")
    layer = int(next(iter(experiment["schedule"])))
    model = load_model(args.model)
    mlp = model.model.layers[layer].mlp
    weights = (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)
    rng = random.Random(51371)
    torch.manual_seed(51371)
    result = {"layer": layer, "provenance": experiment["provenance"], "observations": []}
    for core_percent, adaptive_percent in RATIOS:
        core_width = rounded(core_percent)
        width = rounded(core_percent + adaptive_percent)
        masks = make_masks(teacher["calibration"][layer], core_width, width - core_width)
        retained = masks.full(0).cuda()
        core = pack_layer(mlp, masks.core.cuda())
        fused = pack_layer(mlp, retained)
        bank = packed_residual(mlp, masks, torch.device("cuda"))
        for tokens in (1024, 4983, 7936):
            x = torch.randn((1, tokens, mlp.hidden_size), dtype=torch.bfloat16, device="cuda")
            choices = torch.arange((tokens + GROUP - 1) // GROUP, dtype=torch.int32, device="cuda") % 2
            zeros = torch.zeros_like(choices)

            def split(ids, stage):
                base = run_packed(x, core, stage, "core")
                return selected_ffn(x, *bank, ids, 64, GROUP, stage, profile_width=width - core_width,
                                    core=base)

            def repack(stage):
                with stage("request_weight_pack"):
                    current = pack_layer(mlp, retained)
                return run_packed(x, current, stage)

            arms = {
                "fused_dense": lambda stage: dense_ffn(x, *weights, stage, fused_activation=True),
                "matched_single_pack": lambda stage: run_packed(x, fused, stage),
                "core_only": lambda stage: run_packed(x, core, stage, "core"),
                "fixed_bank": lambda stage: split(zeros, stage),
                "alternating_bank": lambda stage: split(choices, stage),
                "repack_full_each_request": repack,
            }
            rows = {}
            for name, function in arms.items():
                function(nullcontext)
                trace = EventStages()
                function(trace)
                rows[name] = {"stage_ms": trace.elapsed(), "cuda_ms": [], "wall_ms": []}
            order = list(arms)
            for _ in range(7):
                rng.shuffle(order)
                for name in order:
                    trace = EventStages()
                    start = perf_counter()
                    with trace("total"):
                        arms[name](nullcontext)
                    rows[name]["cuda_ms"].append(trace.elapsed()["total"])
                    rows[name]["wall_ms"].append(1000 * (perf_counter() - start))
            actual = split(zeros, nullcontext).float()
            expected = run_packed(x, fused, nullcontext).float()
            nmse = ((actual - expected).square().sum() / expected.square().sum().clamp_min(1e-20)).item()
            result["observations"].append({
                "tokens": tokens, "ratio": (core_percent, adaptive_percent), "core_width": core_width,
                "matched_width": width, "same_mask_output_nmse": nmse, "arms": rows,
            })
            print(f"{core_percent}+{adaptive_percent} {tokens} tokens " + ", ".join(
                f"{name}={median(row['cuda_ms']):.3f}ms" for name, row in rows.items()
            ), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf-8")
