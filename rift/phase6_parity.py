"""Locate native-cache and greedy differences observed in dense validation."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

from .dense_ffn import fork_full_attention_cache
from .ffn_runtime import install_ffn, prefill_ffn
from .phase2_experiment import _forced
from .phase5_analysis import load_model
from .phase6_dense import DENSE, arguments, capture_hooks, compare_logits, nmse, prepare, reference_for, save
from .reuse_experiment import _dispatch, _tokenize


def cache_difference(a, b):
    return [{field: {"nmse": nmse(x, y), "changed": int(torch.count_nonzero(x != y).item())}
             for field, x, y in (("key", ax.keys, bx.keys), ("value", ax.values, bx.values))}
            for ax, bx in zip(a.layers, b.layers, strict=True)]


def fork_output(prefill):
    return CausalLMOutputWithPast(logits=prefill.logits,
                                  past_key_values=fork_full_attention_cache(prefill.past_key_values))


def first_greedy_divergence(model, pairs, limit):
    results = list(pairs)
    stops = model.generation_config.eos_token_id
    stops = {stops} if isinstance(stops, int) else set(stops or ())
    for index in range(limit):
        left, right = [row.logits[:, -1].float() for row in results]
        values = [x.topk(2, dim=-1).values for x in (left, right)]
        choices = [x.argmax(dim=-1, keepdim=True) for x in (left, right)]
        a, b = (ids.item() for ids in choices)
        if a != b:
            return {"step": index, "tokens": [a, b], "logit_nmse": nmse(right, left),
                    "native_logits_at_candidates": left[0, [a, b]].tolist(),
                    "trial_logits_at_candidates": right[0, [a, b]].tolist(),
                    "top2_margins": [float(v[0, 0] - v[0, 1]) for v in values]}
        if a in stops:
            break
        results = [model(input_ids=choices[0][:, :1], past_key_values=row.past_key_values,
                         use_cache=True, logits_to_keep=1) for row in results]
    return None


def norm_probe(model, ids):
    records = {}

    def register(key):
        def hook(module, args, y):
            x = args[0].float()
            normalized = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + module.variance_epsilon))
            expected = normalized.to(y.dtype) * module.weight
            records[key] = {"same_state_nmse": nmse(y, expected),
                            "changed_fraction": (y != expected).float().mean().item(),
                            "max_abs_error": (y.float() - expected.float()).abs().max().item()}
        return hook

    hooks = [(model.model.norm, register("final"))]
    for i, layer in enumerate(model.model.layers):
        hooks.extend((module, register(f"{i}/{label}")) for label, module in
                     (("input", layer.input_layernorm), ("post_attention", layer.post_attention_layernorm)))
    with prefill_ffn(DENSE["fused_norm"]), capture_hooks(hooks):
        model(input_ids=ids, use_cache=True, logits_to_keep=1)
    return records


@torch.inference_mode()
def run(args):
    tokenizer, splits = prepare(args)
    model = load_model(args.model)
    report = json.loads(args.dense.read_text(encoding="utf-8"))
    chosen = report["frozen_dense"]
    split = "validation"
    worst_norm = max(report["rows"], key=lambda r: r["quality"]["fused_norm"]["forced_kl"])["id"]
    changed = set(report["parity_vs_native"][chosen]["changed_greedy"]) | {worst_norm}
    if args.heldout is not None:
        split = "heldout"
        heldout = json.loads(args.heldout.read_text(encoding="utf-8"))
        changed = set(heldout["dense_parity_vs_native"]["dense"]["over_budget"])
    results = {}
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        for case in splits[split]:
            if case.case_id not in changed:
                continue
            ids = _tokenize(tokenizer, case.prompt, "cuda")
            values = []
            for name in ("native", "native", chosen):
                with prefill_ffn(DENSE[name]):
                    values.append(model(input_ids=ids, use_cache=True, logits_to_keep=1))
            native, repeated, trial = values
            row = {"selected_vs_native_cache": cache_difference(trial.past_key_values, native.past_key_values),
                   "native_repeat_cache": cache_difference(repeated.past_key_values, native.past_key_values)}
            if split == "heldout":
                ref = reference_for(tokenizer, case, ids.device)
                with prefill_ffn(DENSE["phase4_fused"]):
                    phase4 = model(input_ids=ids, use_cache=True, logits_to_keep=1)
                logits = [_forced(model, ids, None, ref, prefilled=fork_output(value)).log_softmax(-1)
                          for value in (native, repeated, trial, phase4)]
                row["reference_vs_native"] = {name: compare_logits(value, logits[0], ref) for name, value in
                                              zip(("native_repeat", chosen, "phase4_fused"), logits[1:], strict=True)}
            row["native_repeat_divergence"] = first_greedy_divergence(model, (fork_output(native), repeated), 32)
            row["selected_greedy_divergence"] = first_greedy_divergence(model, (native, trial), 32)
            if case.case_id == worst_norm:
                row["fused_norm_same_state"] = norm_probe(model, ids)
            results[case.case_id] = row
    return {"dense": chosen, f"retrospective_{split}_cases": results}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--dense", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, help="trace the frozen evaluation's native parity outliers")
    args = parser.parse_args()
    save(args.output, run(args))
