"""Rank GGUF weight perturbations and measure stratified single-tensor interventions."""

from contextlib import contextmanager
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace
import re

import numpy as np
import torch

from .ffn_runtime import install_ffn
from .phase2_experiment import _forced
from .phase5_analysis import load_model
from .phase6_dense import save
from .phase7_quant import prefill
from .phase8_data import arguments, frozen
from .phase8_quality import likelihood
from .phase8_quantize import SOURCE_SHA, hash_file
from .reuse_experiment import _dispatch


MODULES = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
           "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
           "ffn_down": "mlp.down_proj"}


def tensor_mapping(name):
    if name == "token_embd.weight":
        return "embedding_head", None, "model.embed_tokens"
    match = re.fullmatch(r"blk\.(\d+)\.([a-z_]+)\.weight", name)
    if match and match[2] in MODULES:
        return match[2], int(match[1]), f"model.layers.{match[1]}.{MODULES[match[2]]}"
    return None


def reconstruction(source, variants, chunk=2048):
    from gguf import dequantize
    energy = 0.0
    errors = dict.fromkeys(variants, 0.0)
    for start in range(0, len(source.data), chunk):
        region = slice(start, start + chunk)
        original = dequantize(source.data[region], source.tensor_type)
        energy += np.square(original).sum(dtype=np.float64)
        for name, tensor in variants.items():
            candidate = dequantize(tensor.data[region], tensor.tensor_type)
            errors[name] += np.square(candidate - original).sum(dtype=np.float64)
    return {name: error / max(energy, 1e-30) for name, error in errors.items()}


@contextmanager
def substitute(model, module_name, source, candidate):
    from gguf import dequantize
    parameter = model.get_submodule(module_name).weight
    check_rows = min(2, len(source.data))
    if not np.array_equal(parameter[:check_rows].float().cpu().numpy(),
                          dequantize(source.data[:check_rows], source.tensor_type)):
        raise ValueError(f"GGUF tensor order differs from checkpoint for {module_name}")
    if module_name == "model.embed_tokens" and parameter is not model.lm_head.weight:
        raise ValueError("the pinned checkpoint must share embedding and output weights")
    saved = parameter.detach().clone()
    try:
        for start in range(0, len(candidate.data), 2048):
            region = slice(start, start + 2048)
            dense = dequantize(candidate.data[region], candidate.tensor_type)
            parameter[region].copy_(torch.from_numpy(dense))
        yield
    finally:
        parameter.copy_(saved)


def probes(cases, tokens):
    kinds = ("factual", "coding", "reasoning", "qasper")
    return [case for kind in kinds for case in cases if case.kind == kind or case.case_id.startswith(kind + "/")][:4]


def inputs(cases, tokens):
    return [(case.case_id, torch.tensor([tokens[case.case_id]["prompt"]], device="cuda"),
             torch.tensor([tokens[case.case_id]["reference"]], device="cuda")) for case in cases]


def outputs(model, group):
    return {name: _forced(model, ids, None, ref, prefilled=prefill(model, ids))[0].cpu().numpy()
            for name, ids, ref in group}


def transfer(rows, metric):
    names = [name for name, row in rows.items() if "interventions" in row]
    ranks, top = [], []
    for split in ("analysis", "development"):
        values = np.array([mean(v[metric] for v in rows[name]["interventions"][split].values()) for name in names])
        ordered = np.argsort(values, kind="stable")
        _, groups, counts = np.unique(values, return_inverse=True, return_counts=True)
        ranks.append((np.cumsum(counts) - (counts + 1) / 2)[groups])
        top.append({names[i] for i in ordered[-10:]})
    return {"spearman": float(np.corrcoef(*ranks)[0, 1]), "top_10_overlap": len(top[0] & top[1])}


@torch.inference_mode()
def run(args):
    from gguf import GGUFReader
    started = perf_counter()
    if hash_file(args.source) != SOURCE_SHA:
        raise ValueError("expected the pinned BF16 GGUF")
    readers = {"bf16": GGUFReader(args.source)}
    formats = ("q4_k_m",) if args.inventory else ("q4_k_m", "q5_k_m", "q6_k", "q8_0")
    for name in formats:
        readers[name] = GGUFReader(args.directory / f"{name}.gguf")
    tables = {name: {tensor.name: tensor for tensor in reader.tensors} for name, reader in readers.items()}
    if args.inventory:
        inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
        if inventory["source_sha256"] != SOURCE_SHA:
            raise ValueError("sensitivity inventory uses a different GGUF source")
        rows = inventory["tensors"]
    else:
        rows = {}
        for name, tensor in tables["bf16"].items():
            mapping = tensor_mapping(name)
            if mapping is not None:
                family, layer, _ = mapping
                controls = {label: table[name] for label, table in tables.items() if label != "bf16"}
                rows[name] = {"family": family, "layer": layer,
                              "relative_weight_mse": reconstruction(tensor, controls),
                              "formats": {key: t.tensor_type.name for key, t in controls.items()},
                              "bytes": {key: t.n_bytes for key, t in controls.items()},
                              "linear_macs_per_token": tensor.n_elements}
                if len(rows) % 32 == 0:
                    print(f"Measured {len(rows)} matrices", flush=True)
    if args.inventory_only:
        return {"source_sha256": SOURCE_SHA, "seconds": perf_counter() - started, "tensors": rows}
    for name, row in rows.items():
        row["linear_macs_per_token"] = tables["bf16"][name].n_elements
        row["weight_stream_us_at_448gb_s"] = {fmt: size / 448_000 for fmt, size in row["bytes"].items()}
    _, cases, tokens = frozen(args)
    selected = [name for name, row in rows.items() if row["layer"] in (None, 0, 7, 14, 21, 28, 35)]
    groups = {split: inputs(probes(cases[split], tokens), tokens) for split in ("analysis", "development")}
    model = load_model(args.model)
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        reference = {key: outputs(model, group) for key, group in groups.items()}
        for name in selected:
            with substitute(model, tensor_mapping(name)[2], tables["bf16"][name], tables["q4_k_m"][name]):
                rows[name]["interventions"] = {}
                for split, group in groups.items():
                    changed = outputs(model, group)
                    rows[name]["interventions"][split] = {
                        case_id: likelihood(changed[case_id], reference[split][case_id], ref[0].tolist())
                        for case_id, _, ref in group}
            print(name, flush=True)
    return {"source_sha256": SOURCE_SHA, "seconds": perf_counter() - started, "tensors": rows,
            "q4_intervention_rank_transfer": {metric: transfer(rows, metric) for metric in ("forced_kl", "nll_delta")}}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    save(args.output, run(args))
