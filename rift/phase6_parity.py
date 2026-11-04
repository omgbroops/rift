"""Locate native-cache and greedy differences observed in dense validation."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

from .dense_ffn import fork_full_attention_cache
from .ffn_runtime import install_ffn, prefill_ffn
from .phase5_analysis import load_model
from .phase6_dense import DENSE, arguments, capture_hooks, nmse, prepare, save
from .reuse_experiment import _dispatch, _tokenize


def cache_difference(a, b):
    return [{field: {"nmse": nmse(x, y), "changed": int(torch.count_nonzero(x != y).item())}
             for field, x, y in (("key", ax.keys, bx.keys), ("value", ax.values, bx.values))}
            for ax, bx in zip(a.layers, b.layers, strict=True)]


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
    changed = set(report["parity_vs_native"][chosen]["changed_greedy"])
    worst_norm = max(report["rows"], key=lambda r: r["quality"]["fused_norm"]["forced_kl"])["id"]
    results = {}
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        for case in splits["validation"]:
            if case.case_id not in changed | {worst_norm}:
                continue
            ids = _tokenize(tokenizer, case.prompt, "cuda")
            values = []
            for name in ("native", "native", chosen):
                with prefill_ffn(DENSE[name]):
                    values.append(model(input_ids=ids, use_cache=True, logits_to_keep=1))
            native, repeated, trial = values
            row = {"selected_vs_native_cache": cache_difference(trial.past_key_values, native.past_key_values),
                   "native_repeat_cache": cache_difference(repeated.past_key_values, native.past_key_values)}
            fork = CausalLMOutputWithPast(logits=native.logits, past_key_values=fork_full_attention_cache(
                native.past_key_values))
            row["native_repeat_divergence"] = first_greedy_divergence(model, (fork, repeated), 32)
            row["selected_greedy_divergence"] = first_greedy_divergence(model, (native, trial), 32)
            if case.case_id == worst_norm:
                row["fused_norm_same_state"] = norm_probe(model, ids)
            results[case.case_id] = row
    return {"dense": chosen, "retrospective_validation_cases": results}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--dense", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, run(args))
