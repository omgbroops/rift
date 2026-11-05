"""Build and verify size-matched heterogeneous precision schedules."""

import argparse
import json
from pathlib import Path
import random
import re
from statistics import mean

from .phase6_dense import save
from .phase8_data import SEED
from .phase8_quantize import SOURCE_SHA, hash_file, quantize


def layer_estimate(layer, measured):
    if layer in measured:
        return measured[layer]
    left = max(i for i in measured if i < layer)
    right = min(i for i in measured if i > layer)
    fraction = (layer - left) / (right - left)
    return (1 - fraction) * measured[left] + fraction * measured[right]


def sensitivity_scales(tensors):
    result = {}
    for row in tensors.values():
        if "interventions" in row:
            observed = mean(v["forced_kl"] + 0.1 * abs(v["nll_delta"])
                            for v in row["interventions"]["analysis"].values())
            result.setdefault(row["family"], {})[row["layer"]] = (
                observed / max(row["relative_weight_mse"]["q4_k_m"], 1e-12))
    return result


def allocate(tensors, base, budget, *, random_seed=None):
    scales = sensitivity_scales(tensors)
    rng = random.Random(random_seed)
    opportunities = []
    for name, row in tensors.items():
        scale = layer_estimate(row["layer"], scales[row["family"]])
        error = row["relative_weight_mse"]
        for dest in ("q6_k", "q8_0"):
            cost = row["bytes"][dest] - row["bytes"][base]
            gain = scale * (error[base] - error[dest])
            if cost > 0 and gain > 0:
                priority = gain / cost if random_seed is None else rng.random()
                opportunities.append((priority, cost, name, dest, gain))
    selected = {}
    for _, cost, name, dest, gain in sorted(opportunities, reverse=True):
        if cost <= budget and name not in selected:
            selected[name] = {"label": dest, "type": tensors[name]["formats"][dest],
                              "added_bytes": cost, "predicted_gain": gain}
            budget -= cost
    return selected, budget


def verify_inventory(baseline, actual, selected):
    if baseline.keys() != actual.keys():
        raise ValueError("heterogeneous output changed the checkpoint tensor inventory")
    for name, row in actual.items():
        base = baseline[name]
        expected = selected.get(name, base)
        if row["type"] != expected["type"] or row["elements"] != base["elements"]:
            raise ValueError(f"unexpected conversion for {name}")
        if row["bytes"] != base["bytes"] + selected.get(name, {}).get("added_bytes", 0):
            raise ValueError(f"unexpected packed size for {name}")


def run(args):
    if hash_file(args.source) != SOURCE_SHA:
        raise ValueError("expected the pinned BF16 GGUF")
    sensitivity = json.loads(args.sensitivity.read_text(encoding="utf-8"))
    controls = json.loads(args.controls.read_text(encoding="utf-8"))["models"]
    schedules = (("mixed-q4", "q4_k_m", "q5_k_m", None), ("mixed-q5", "q5_k_m", "q6_k", None),
                 ("mixed-q4-random", "q4_k_m", "q5_k_m", SEED))
    report = {"source_sha256": SOURCE_SHA, "sensitivity_sha256": hash_file(args.sensitivity), "models": {}}
    for name, base, comparator, seed in schedules:
        baseline = controls[base]
        budget = controls[comparator]["tensor_bytes"] - baseline["tensor_bytes"]
        selected, remaining = allocate(sensitivity["tensors"], base, budget, random_seed=seed)
        path = args.directory / f"{name}.txt"
        # Explicit types also freeze untouched preset choices. Upstream layer counters can
        # otherwise shift when a manual override bypasses the preset's type selector.
        layout = {tensor: selected.get(tensor, row)["type"] for tensor, row in baseline["tensors"].items()
                  if row["type"].startswith("Q")}
        path.write_text("".join(f"^{re.escape(tensor)}$={kind.lower()}\n"
                                for tensor, kind in sorted(layout.items())), encoding="ascii")
        output = args.directory / f"{name}.gguf"
        result = quantize(args.binary, args.source, output, baseline["format"], overrides=path)
        verify_inventory(baseline["tensors"], result["tensors"], selected)
        report["models"][name] = {"base": base, "matched_size_comparator": comparator,
                                  "budget_bytes": budget, "unused_bytes": remaining, "random_seed": seed,
                                  "selected": selected, "override_sha256": hash_file(path), **result}
        print(name, len(selected), result["bits_per_weight"], flush=True)
        save(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--sensitivity", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
