"""Produce verified, matched-size BF16 restoration controls from pinned weights."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import re
from statistics import mean

import numpy as np

from .phase6_dense import save
from .phase8_eval_suite import read_gzip
from .phase8_quantize import SOURCE_SHA, hash_file, inventory, quantize
from .phase8_schedule import verify_inventory
from .phase8_sensitivity import tensor_mapping
from .phase9_data import SEED


def objective(row):
    return row["forced_kl"] + .1 * abs(row["nll_delta"])


def designs(tensors, original, diagnosis, budget):
    cost = {name: original[name]["bytes"] - row["bytes"] for name, row in tensors.items()
            if row["type"] == "Q8_0" and tensor_mapping(name)}
    prior = diagnosis["development"]
    gains = {name: mean(objective(prior[case]["torch_dequant_bf16"]) - objective(row) for case, row in values.items())
             for name, values in diagnosis["restorations_in_q8"].items()}
    order = sorted(gains, key=lambda key: (gains[key] / cost[key], key), reverse=True)

    def fill(keys, cap):
        selected = []
        for key in keys:
            if cost[key] <= cap:
                selected.append(key)
                cap -= cost[key]
        return selected

    ranked = fill([name for name in order if gains[name] > 0], budget)
    if not ranked:
        ranked = fill(order[:1], budget)
    if not ranked:
        raise ValueError("no eligible restoration fits the preset byte budget")
    random_control = []
    rng = random.Random(SEED)
    for name in ranked:
        candidates = sorted(t for t, size in cost.items() if size == cost[name] and t not in random_control)
        alternatives = [t for t in candidates if t not in ranked]
        random_control.append(rng.choice(alternatives or candidates))
    family = tensor_mapping(next((name for name in order if tensor_mapping(name)[1] is not None), order[0]))[0]
    family_names = [name for name in cost if tensor_mapping(name)[0] == family]
    family_names.sort(key=lambda name: (gains.get(name, 0.0), name), reverse=True)
    layers = {i: mean([gain for name, gain in gains.items() if tensor_mapping(name)[1] == i] or [0.0]) for i in range(36)}
    layer_names = []
    remaining = budget
    for i in sorted(layers, key=layers.get, reverse=True):
        group = [name for name in cost if tensor_mapping(name)[1] == i]
        total = sum(cost[name] for name in group)
        if total <= remaining:
            layer_names.extend(group)
            remaining -= total
    return {"ranked": ranked, "random": random_control, "family": fill(family_names, budget),
            "layers": layer_names, "tied-head": ["token_embd.weight"]}, gains


def verify_payloads(output, bf16, q8, selected):
    from gguf import GGUFReader
    tables = [{t.name: t for t in GGUFReader(path).tensors} for path in (output, bf16, q8)]
    for name, tensor in tables[0].items():
        source = tables[1 if name in selected else 2][name]
        if not np.array_equal(tensor.data, source.data):
            raise ValueError(f"unexpected tensor payload for {name}")


def verify_dequantized(bf16, q8, dequant):
    from gguf import GGUFReader, dequantize
    baseline, quantized, actual = [{t.name: t for t in GGUFReader(path).tensors} for path in (bf16, q8, dequant)]
    if baseline.keys() != quantized.keys() or baseline.keys() != actual.keys():
        raise ValueError("dequantized control changed tensor inventory")
    count = 0
    for name, source in quantized.items():
        output = actual[name]
        if output.tensor_type != baseline[name].tensor_type:
            raise ValueError(f"dequantized control changed original precision for {name}")
        if source.tensor_type.name != "Q8_0":
            if not np.array_equal(output.data, source.data):
                raise ValueError(f"unquantized tensor changed: {name}")
            continue
        for start in range(0, len(source.data), 2048):
            section = slice(start, start+2048)
            weight = dequantize(source.data[section], source.tensor_type)
            bits = weight.view(np.uint32)
            rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)
            if not np.array_equal(rounded, dequantize(output.data[section], output.tensor_type)):
                raise ValueError(f"dequantization differs from nearest BF16 at {name}")
        count += 1
    return count


def verify_source_mapping(bf16, model):
    from gguf import GGUFReader, dequantize
    from safetensors import safe_open
    import torch

    index = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    checked = {}
    with ExitStack() as stack:
        shards = {name: stack.enter_context(safe_open(model / name, framework="pt", device="cpu"))
                  for name in sorted(set(index.values()))}
        for tensor in GGUFReader(bf16).tensors:
            mapping = tensor_mapping(tensor.name)
            if mapping is None:
                continue
            name = mapping[2] + ".weight"
            view = shards[index[name]].get_slice(name)
            for start in range(0, len(tensor.data), 2048):
                region = slice(start, start+2048)
                original = view[region]
                restored = dequantize(tensor.data[region], tensor.tensor_type)
                if original.dtype != torch.bfloat16 or not np.array_equal(original.float().numpy(), restored):
                    raise ValueError(f"GGUF and original BF16 checkpoint differ at {tensor.name}")
            checked[tensor.name] = {"parameter": name, "shape": view.get_shape(), "fully_equal": True}
    return {"gguf_sha256": hash_file(bf16), "verified_matrices": len(checked), "tensors": checked,
            "original_shard_sha256": {name: hash_file(model / name) for name in shards}}


def run(args):
    baseline = inventory(args.bf16)
    q8 = inventory(args.q8)
    if baseline["sha256"] != SOURCE_SHA:
        raise ValueError("source is not the original pinned BF16 conversion")
    if args.verify_source:
        save(args.output, verify_source_mapping(args.bf16, args.verify_source))
        return
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.dequant_only:
        path = args.directory / "q8-dequant-bf16.gguf"
        built = quantize(args.binary, args.q8, path, "BF16", extra_flags=("--allow-requantize",))
        checked = verify_dequantized(args.bf16, args.q8, path)
        save(args.output, {"source_sha256": q8["sha256"], "verified_dequantized_tensors": checked, "model": built})
        return
    diagnosis = read_gzip(args.diagnosis)
    if diagnosis["q8_sha256"] != q8["sha256"]:
        raise ValueError("diagnosis references different Q8 weights")
    plans, gains = designs(q8["tensors"], baseline["tensors"], diagnosis, args.budget_mib * 1024**2)
    result = {"source_sha256": SOURCE_SHA, "q8_sha256": q8["sha256"],
              "diagnosis_sha256": hash_file(args.diagnosis), "budget_mib": args.budget_mib,
              "development_weight_only_gains": gains, "models": {}}
    for label, selected in plans.items():
        if not selected:
            continue
        types = {key: "BF16" if key in selected else row["type"]
                 for key, row in q8["tensors"].items() if row["type"] == "Q8_0"}
        overrides = args.directory / f"q8-{label}.types.txt"
        overrides.write_text("".join(f"^{re.escape(name)}$={kind.lower()}\n" for name, kind in sorted(types.items())),
                             encoding="ascii")
        path = args.directory / f"q8-{label}.gguf"
        built = quantize(args.binary, args.bf16, path, "Q8_0", overrides=overrides)
        expected = {name: {"type": "BF16", "added_bytes": baseline["tensors"][name]["bytes"] - q8["tensors"][name]["bytes"]}
                    for name in selected}
        verify_inventory(q8["tensors"], built["tensors"], expected)
        verify_payloads(path, args.bf16, args.q8, selected)
        result["models"][f"q8-{label}"] = {"selected": expected, "override_sha256": hash_file(overrides), **built}
        save(args.output, result)
        print(label, len(selected), built["bits_per_weight"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "bf16", "q8", "directory", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--diagnosis", type=Path)
    parser.add_argument("--dequant-only", action="store_true")
    parser.add_argument("--verify-source", type=Path)
    parser.add_argument("--budget-mib", type=int, default=320)
    args = parser.parse_args()
    if not (args.diagnosis or args.dequant_only or args.verify_source):
        parser.error("provide --diagnosis, --dequant-only, or --verify-source")
    run(args)
