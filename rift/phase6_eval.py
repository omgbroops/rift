"""Gate frozen FFN policies, then evaluate them on an independent reservation."""

import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from .ffn_runtime import install_ffn, packed_bytes
from .phase5_analysis import domain, load_model, provenance
from .phase6_dense import (DENSE, DENSE_LIMITS, arguments, choose_timed, measure, prepare, quality,
                           quality_summary, reference_for, save, timing_summary)
from .phase6_sensitivity import SPARSE_LIMITS, SPEED_GATE, packed_policy
from .phase6_workloads import SEED, digest
from .reuse_experiment import _dispatch, _tokenize


def gate(rows):
    summaries = quality_summary(rows, "dense", SPARSE_LIMITS)
    evaluation = {}
    for name, summary in summaries.items():
        if name == "dense":
            continue
        ratios = [median(base["wall_ms"] / other["wall_ms"] for base, other in zip(
            row["trials"]["dense"], row["trials"][name], strict=True
        )) for row in rows if "trials" in row]
        quality_pass = not summary["over_budget"] and not summary["lost_dense_correct"]
        evaluation[name] = {"quality_pass": quality_pass, "speed_pass": min(ratios) >= SPEED_GATE,
                            "minimum_case_speedup": min(ratios), "median_case_speedup": median(ratios)}
    eligible = [name for name, info in evaluation.items() if info["quality_pass"] and info["speed_pass"]]
    return max(eligible, key=lambda name: evaluation[name]["median_case_speedup"], default="dense"), evaluation


def frozen_arms(stage, masks, decisions):
    if stage == "gate":
        return list(masks)
    names = ["salience", "sensitivity", "wider", "phase5_static"]
    if decisions["selected"] not in ("dense", *names):
        names.append(decisions["selected"])
    return names


@torch.inference_mode()
def run(args):
    if args.stage == "heldout" and args.gate is None:
        raise ValueError("held-out execution requires a frozen gate result")
    tokenizer, splits = prepare(args)
    sensitivity = json.loads(args.sensitivity.read_text(encoding="utf-8"))
    dense_name = sensitivity["dense"]
    masks = sensitivity["omitted_by_policy"]
    decisions = json.loads(args.gate.read_text(encoding="utf-8")) if args.gate else None
    policy_hash = digest(json.dumps(masks, sort_keys=True))
    if decisions and (decisions["mask_sha256"] != policy_hash or decisions["dense"] != dense_name):
        raise ValueError("sparse or dense policy changed after gating")
    names = frozen_arms(args.stage, masks, decisions)
    model = load_model(args.model)
    dense = DENSE[dense_name]
    arms, packing = {"dense": dense}, {}
    if args.stage == "heldout":
        arms.update({"native": DENSE["native"], "phase4_fused": DENSE["phase4_fused"]})
    for name in names:
        torch.cuda.synchronize()
        start = perf_counter()
        arms[name] = packed_policy(model, dense, {int(i): omitted for i, omitted in masks[name].items()})
        torch.cuda.synchronize()
        packing[name] = {"packing_ms": 1000 * (perf_counter() - start), "packed_bytes": packed_bytes(arms[name])}
    rng = random.Random(SEED)
    rows = []
    split_names = ("calibration", "validation") if args.stage == "gate" else ("heldout",)
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        for split in split_names:
            group = [(case, _tokenize(tokenizer, case.prompt, "cuda")) for case in splits[split]]
            timed = choose_timed(group, 4 if args.stage == "gate" else 10)
            for index, (case, ids) in enumerate(group):
                ref = reference_for(tokenizer, case, ids.device)
                row = {"id": case.case_id, "domain": domain(case), "split": split, "tokens": ids.size(1),
                       "quality": quality(model, tokenizer, case, ids, ref, arms,
                                          layers=case.case_id in timed, native_parity=args.stage == "heldout")}
                if case.case_id in timed:
                    row["trials"], row["orders"] = measure(model, ids, ref, arms, args.repeats, rng)
                rows.append(row)
                print(f"{split} {index + 1}/{len(group)} {case.case_id} {ids.size(1)} tokens", flush=True)
    summary = quality_summary(rows, "dense", SPARSE_LIMITS)
    report = {"provenance": provenance(args.model), "dense": dense_name, "mask_sha256": policy_hash,
              "quality_limits": SPARSE_LIMITS, "minimum_case_prefill_speedup": SPEED_GATE,
              "rows": rows, "quality": summary, "timing_vs_dense": timing_summary(rows, "dense"),
              "packing": packing, "all_staged_packed_bytes": sum(row["packed_bytes"] for row in packing.values())}
    if args.stage == "gate":
        report["selected"], report["decisions"] = gate(rows)
        report["quality_by_split"] = {split: quality_summary([r for r in rows if r["split"] == split],
                                                            "dense", SPARSE_LIMITS) for split in split_names}
    else:
        report["timing_vs_phase4"] = timing_summary(rows, "phase4_fused")
        report["timing_vs_native"] = timing_summary(rows, "native")
        native_rows = [{**row, "quality": {name: {**value, **value["vs_native"]}
                                         for name, value in row["quality"].items() if "vs_native" in value}}
                       for row in rows]
        report["dense_parity_vs_native"] = quality_summary(native_rows, "native", DENSE_LIMITS)
        selected = decisions["selected"]
        report["selected_before_heldout"] = selected
        report["final_sparse_decision"] = selected if not (summary[selected]["over_budget"] or
                                                          summary[selected]["lost_dense_correct"]) else "dense"
    return report


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--sensitivity", type=Path, required=True)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--stage", choices=("gate", "heldout"), required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    save(args.output, run(args))
