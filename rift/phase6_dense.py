"""Compare full-width dense backends and freeze the strongest validated policy."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import random
from statistics import mean, median
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

from .dense_ffn import fork_full_attention_cache
from .ffn_probe import EventStages
from .ffn_runtime import FFNPolicy, install_ffn, prefill_ffn
from .phase2_experiment import _forced, _generate, _paired_estimate
from .phase5_analysis import load_model, provenance
from .phase6_audit import nmse
from .phase6_workloads import SEED, build
from .reuse_experiment import _dispatch, _timed_prefill, _tokenize


DENSE = {"native": FFNPolicy(), "phase4_fused": FFNPolicy(fused_dense=True),
         "fused_norm": FFNPolicy(fused_dense=True, fused_norm=True),
         "projection_epilogue": FFNPolicy(fused_dense=True, fused_projection=True),
         "epilogue_norm": FFNPolicy(fused_dense=True, fused_projection=True, fused_norm=True)}
DENSE_LIMITS = {"forced_kl": 0.0002, "absolute_nll_delta": 0.02, "last_hidden_nmse": 0.0001}


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare(args):
    tokenizer, splits, manifest = build(args.model, args.archive, args.manifest.parent)
    if manifest != json.loads(args.manifest.read_text(encoding="utf-8")):
        raise ValueError("regenerated workloads differ from the frozen split")
    return tokenizer, splits


def reference_for(tokenizer, case, device):
    return tokenizer.encode(case.continuation, add_special_tokens=False, return_tensors="pt")[:, :32].to(device)


def compare_logits(logits, base, ref):
    kl = F.kl_div(logits, base, log_target=True, reduction="none").sum(-1).clamp_min(0)
    nll = -logits.gather(-1, ref.unsqueeze(-1)).flatten()
    base_nll = -base.gather(-1, ref.unsqueeze(-1)).flatten()
    return {"forced_kl": kl.mean().item(), "first_kl": kl[0, 0].item(),
            "nll": nll.mean().item(), "nll_delta": (nll - base_nll).mean().item(),
            "token_nll_delta": (nll - base_nll).tolist(), "token_kl": kl[0].tolist()}


@contextmanager
def capture_hooks(hooks):
    handles = [module.register_forward_hook(hook) for module, hook in hooks]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def quality(model, tokenizer, case, ids, ref, arms, *, layers=False, native_parity=False):
    results = {}
    outputs = {}
    base = base_hidden = base_layers = None
    for name, policy in arms.items():
        hidden, ffns = [], []
        hooks = [(model.model.norm, lambda _m, _x, y: hidden.append(y[:, -1].float()))]
        if layers:
            def layer_hook(_m, _x, y):
                take = max(1, y.size(1) // 32)
                ffns.append(y[:, ::take].float())
            hooks.extend((layer.mlp, layer_hook) for layer in model.model.layers)
        with prefill_ffn(policy), capture_hooks(hooks):
            fresh = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        branch = CausalLMOutputWithPast(logits=fresh.logits,
                                        past_key_values=fork_full_attention_cache(fresh.past_key_values))
        logits = _forced(model, ids, None, ref, prefilled=branch).log_softmax(-1)
        del branch
        if base is None:
            base, base_hidden, base_layers = logits, hidden[0], ffns[:len(model.model.layers)]
        answer, generation = _generate(model, tokenizer, ids, None, min(32, case.max_new_tokens), prefilled=fresh)
        score = case.score(answer)
        if case.kind == "retrieval" and case.case_id.startswith("phase6/"):
            score["contains_reference"] = case.expected.casefold() in answer.casefold()
        results[name] = {**compare_logits(logits, base, ref), "last_hidden_nmse": nmse(hidden[0], base_hidden),
                         "answer": answer, "score": score, "generated_tokens": generation["generated_tokens"]}
        if layers:
            results[name]["propagated_ffn_nmse"] = [nmse(a, b) for a, b in zip(ffns, base_layers)]
        if native_parity and name in {"dense", "native", "phase4_fused"}:
            outputs[name] = logits, hidden[0]
    if outputs:
        native_logits, native_hidden = outputs["native"]
        for name, (logits, hidden) in outputs.items():
            results[name]["vs_native"] = {**compare_logits(logits, native_logits, ref),
                                           "last_hidden_nmse": nmse(hidden, native_hidden)}
    return results


def measure(model, ids, ref, arms, repeats, rng):
    results = {name: [] for name in arms}
    fixed = ref.repeat(1, 8)[:, :8].contiguous().split(1, dim=1)
    order = list(arms)
    orders = []
    for step in range(-1, repeats):
        rng.shuffle(order)
        if step >= 0:
            orders.append(list(order))
        for name in order:
            with prefill_ffn(arms[name]) as state:
                row = _timed_prefill(model, ids, None, measure_first_token=True, fixed_continuation=fixed)
            if step >= 0:
                results[name].append({**row, "ffn_macs_omitted": state.omitted_macs})
    return results, orders


def timing_summary(rows, baseline):
    result = {}
    for name in next(row for row in rows if "trials" in row)["trials"]:
        pairs = [(r["trials"][baseline], r["trials"][name]) for r in rows if "trials" in r]
        result[name] = {
            metric: _paired_estimate(pairs, field) for metric, field in (
                ("prefill", "wall_ms"), ("ttft", "first_token_wall_ms"),
                ("fixed_request", "prefill_plus_decode_wall_ms"), ("decode", "fixed_decode_wall_ms"),
            )
        }
        result[name].update({
            "decode_tokens_per_second": 8000 / median(t["fixed_decode_wall_ms"] for _, ts in pairs for t in ts),
            "peak_allocated_bytes": max(t["peak_allocated_bytes"] for _, ts in pairs for t in ts),
            "peak_extra_bytes": max(t["peak_above_start_bytes"] for _, ts in pairs for t in ts),
        })
    return result


def quality_summary(rows, baseline, limits):
    result = {}
    for name in rows[0]["quality"]:
        cases = [(r["id"], r["quality"][baseline], r["quality"][name]) for r in rows]
        lost = [key for key, base, value in cases if any(
            base["score"].get(k) is True and value["score"].get(k) is not True
            for k in ("exact_match", "contains_reference")
        )]
        over = [key for key, _, v in cases if any(
            (abs(v["nll_delta"]) if k == "absolute_nll_delta" else v[k]) > bound for k, bound in limits.items()
        )]
        result[name] = {
            "mean_kl": mean(v["forced_kl"] for _, _, v in cases),
            "worst_kl": max(v["forced_kl"] for _, _, v in cases),
            "mean_nll_delta": mean(v["nll_delta"] for _, _, v in cases),
            "worst_nll_delta": max(v["nll_delta"] for _, _, v in cases),
            "maximum_absolute_nll_delta": max(abs(v["nll_delta"]) for _, _, v in cases),
            "worst_hidden_nmse": max((v["last_hidden_nmse"] for _, _, v in cases if "last_hidden_nmse" in v),
                                     default=None),
            "changed_greedy": [key for key, base, value in cases if base["answer"] != value["answer"]],
            "lost_dense_correct": lost, "over_budget": over,
        }
        domains = {}
        for row, (_, _, value) in zip(rows, cases, strict=True):
            domains.setdefault(row.get("domain", row["id"].split("/")[0]), []).append(value["score"])
        result[name]["task_scores_by_domain"] = {
            domain: {"cases": len(scores),
                     "metrics": {key: mean(values) for key in scores[0] if (values := [
                         s[key] for s in scores if isinstance(s.get(key), (bool, float))])}}
            for domain, scores in domains.items()
        }
    return result


def choose_timed(group, count):
    ordered = sorted((row for row in group if row[1].size(1) >= 256), key=lambda row: row[1].size(1))
    return {ordered[round(i * (len(ordered) - 1) / max(1, count - 1))][0].case_id for i in range(count)}


def profile(model, ids, arms):
    output = {}
    for name, policy in arms.items():
        stages = EventStages()
        with prefill_ffn(policy, stages):
            model(input_ids=ids, use_cache=True, logits_to_keep=1)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as tracer:
            with prefill_ffn(policy):
                model(input_ids=ids, use_cache=True, logits_to_keep=1)
                torch.cuda.synchronize()
        output[name] = {"stage_ms": stages.elapsed(), "stage_counts": Counter(label for label, *_ in stages.events),
                        "framework_calls": {e.key: e.count for e in tracer.key_averages()
                                            if e.key.startswith(("aten::", "cuda"))}}
    return output


@torch.inference_mode()
def run(args):
    tokenizer, splits = prepare(args)
    model = load_model(args.model)
    rng = random.Random(SEED)
    rows = []
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        group = [(case, _tokenize(tokenizer, case.prompt, "cuda")) for case in splits["validation"]]
        timed = choose_timed(group, 6)
        for case, ids in group:
            ref = reference_for(tokenizer, case, ids.device)
            row = {"id": case.case_id, "tokens": ids.size(1),
                   "quality": quality(model, tokenizer, case, ids, ref, DENSE, layers=True)}
            if case.case_id in timed:
                row["trials"], row["orders"] = measure(model, ids, ref, DENSE, args.repeats, rng)
            rows.append(row)
            print(f"Dense validation {case.case_id} {ids.size(1)} tokens", flush=True)
        stages = profile(model, max(group, key=lambda row: row[1].size(1))[1], DENSE)
    comparison = timing_summary(rows, "phase4_fused")
    parity = quality_summary(rows, "native", DENSE_LIMITS)
    eligible = [name for name in DENSE if not parity[name]["over_budget"] and not parity[name]["lost_dense_correct"]
                and comparison[name]["prefill"]["bootstrap_95pct"][0] > 1]
    winner = max(eligible, key=lambda k: comparison[k]["prefill"]["median"], default="phase4_fused")
    return {"provenance": provenance(args.model), "limits_vs_native": DENSE_LIMITS, "rows": rows,
            "timing_vs_phase4": comparison, "timing_vs_native": timing_summary(rows, "native"),
            "parity_vs_native": parity, "profile": stages, "frozen_dense": winner,
            "model_parameter_bytes": sum(p.nbytes for p in model.parameters())}


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/sonion-phase6-splits.json"))
    parser.add_argument("--output", type=Path, required=True)
    return parser


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    save(args.output, run(args))
