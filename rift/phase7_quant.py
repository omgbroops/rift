"""Evaluate FP8 and NVFP4 policies against the full-width BF16 model."""

from contextlib import nullcontext
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

from .dense_ffn import fork_full_attention_cache
from .ffn_probe import EventStages
from .ffn_runtime import install_ffn, prefill_ffn
from .mixed_precision import MixedPlan, eligible_linears
from .phase2_experiment import _forced, _generate, _paired_estimate
from .phase5_analysis import domain, load_model, provenance
from .phase6_dense import DENSE, capture_hooks, compare_logits, nmse, quality_summary, reference_for, save
from .phase7_workloads import SEED, arguments, frozen_workloads, request_ids
from .reuse_experiment import _dispatch, _timed_prefill, _tokenize


BASE = DENSE["projection_epilogue"]
LIMITS = {"forced_kl": .015, "nll_delta": .05}
POLICIES = ("fp8_ffn", "mxfp8_full", "mxfp8_guarded", "nvfp4_full", "nvfp4_ffn", "fp4_down_mxfp8")
FLOOR = 1.15


def precision_for(policy, name):
    ffn = ".mlp." in name
    if policy == "fp8_ffn":
        return "fp8" if ffn else None
    if policy == "mxfp8_full":
        return "mxfp8"
    if policy == "mxfp8_guarded":
        return "mxfp8" if name.startswith("layers.") and 2 <= int(name.split(".")[1]) < 34 else None
    if policy == "nvfp4_full":
        return "nvfp4"
    if policy == "nvfp4_ffn":
        return "nvfp4" if ffn else None
    if policy == "fp4_down_mxfp8":
        return "nvfp4" if name.endswith(".down_proj") else "mxfp8"
    raise ValueError(policy)


def prefill(model, ids):
    with prefill_ffn(BASE):
        return model(input_ids=ids, use_cache=True, logits_to_keep=1)


def calibrate(model, tokenizer, cases):
    started = perf_counter()
    rows = {}
    for case in cases:
        per_case = {}
        handles = []
        for name, _, _, module in eligible_linears(model):
            def collect(_module, args, key=name):
                lo, hi = torch.aminmax(args[0])
                per_case[key] = torch.maximum(-lo, hi).float()
            handles.append(module.register_forward_pre_hook(collect))
        try:
            ids = _tokenize(tokenizer, case.prompt, "cuda")
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
        finally:
            for handle in handles:
                handle.remove()
        names = list(per_case)
        rows[case.case_id] = dict(zip(names, torch.stack(list(per_case.values())).tolist(), strict=True))
    peaks = {name: max(row[name] for row in rows.values()) for name in names}
    return {"peaks": peaks, "by_case": rows, "wall_ms": (perf_counter() - started) * 1000}


def evaluate(model, tokenizer, case, ids, baseline=None):
    layers = []
    hooks = [(module, lambda _, _args, value: layers.append(value[0, -1].float()))
             for module in (*model.model.layers, model.model.norm)]
    ref = reference_for(tokenizer, case, ids.device)
    with capture_hooks(hooks):
        fresh = prefill(model, ids)
    fork = CausalLMOutputWithPast(logits=fresh.logits, past_key_values=fork_full_attention_cache(fresh.past_key_values))
    logits = _forced(model, ids, None, ref, prefilled=fork).log_softmax(-1)
    del fork
    answer, _ = _generate(model, tokenizer, ids, None, min(28, case.max_new_tokens), prefilled=fresh)
    score = case.score(answer)
    if case.kind == "retrieval" and case.case_id.startswith("phase7/"):
        score["contains_reference"] = case.expected.casefold() in answer.casefold()
    base_lp, base_layers = (logits, layers) if baseline is None else (
        baseline[0].cuda(), [x.cuda() for x in baseline[1]],
    )
    values = {**compare_logits(logits, base_lp, ref), "answer": answer, "score": score,
              "last_hidden_nmse": nmse(layers[-1], base_layers[-1]),
              "layer_last_token_nmse": [nmse(a, b) for a, b in zip(layers, base_layers, strict=True)],
              "max_abs_logprob_delta": (logits - base_lp).abs().max().item()}
    return values, (logits.cpu(), [x.cpu() for x in layers]) if baseline is None else None


def paired_prefill(model, tokenizer, plan, repeats, lengths):
    rows = []
    rng = random.Random(SEED)
    for length in lengths:
        ids = request_ids(tokenizer, length).cuda()
        order = ["bf16", "mixed"]
        data = {name: [] for name in order}
        for step in range(-1, repeats):
            rng.shuffle(order)
            for name in order:
                context = plan.activate() if name == "mixed" else nullcontext()
                with context, prefill_ffn(BASE):
                    trial = _timed_prefill(model, ids, None, measure_first_token=True)
                if step >= 0:
                    data[name].append(trial)
        rows.append({"tokens": length, "samples": data})
    return rows


@torch.inference_mode()
def run(args):
    tokenizer, splits = frozen_workloads(args)
    model = load_model(args.model)
    prior = json.loads(args.development.read_text(encoding="utf-8")) if args.development else None
    group = splits["heldout" if prior else "development"]
    arms = prior["heldout_policies"] if prior else POLICIES
    requests = [(case, _tokenize(tokenizer, case.prompt, "cuda")) for case in group]
    info = provenance(args.model)
    report = {"provenance": info, "limits": LIMITS, "prefill_floor": FLOOR,
              "parameter_bytes": sum(p.nbytes for p in model.parameters()), "arms": {}, "rows": []}
    with _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        report["calibration"] = prior["calibration"] if prior else calibrate(model, tokenizer, splits["calibration"])
        if prior and info != prior["provenance"]:
            raise ValueError("model provenance differs from development")
        peaks = {name: torch.tensor(value, device="cuda") for name, value in report["calibration"]["peaks"].items()}
        teachers = []
        with install_ffn(model):
            for case, ids in requests:
                value, teacher = evaluate(model, tokenizer, case, ids)
                teachers.append(teacher)
                report["rows"].append({"id": case.case_id, "domain": domain(case), "tokens": ids.size(1),
                                       "quality": {"dense": value}})
            for name in arms:
                started = perf_counter()
                plan = MixedPlan(model, lambda key: precision_for(name, key), peaks)
                torch.cuda.synchronize()
                packing_ms = (perf_counter() - started) * 1000
                print(f"{name}: {len(plan.modules)} packed linears, {plan.nbytes / 2**20:.1f} MiB", flush=True)
                timing = paired_prefill(model, tokenizer, plan, args.repeats, (4096, 8192) if not prior else (512, 2048, 4096, 8192))
                stage = EventStages()
                with plan.activate(stage):
                    prefill(model, request_ids(tokenizer, 4096).cuda())
                durations = stage.elapsed()
                with plan.activate():
                    for row, (case, ids), teacher in zip(report["rows"], requests, teachers, strict=True):
                        row["quality"][name], _ = evaluate(model, tokenizer, case, ids, teacher)
                matched = [(x["samples"]["bf16"], x["samples"]["mixed"]) for x in timing]
                quality = quality_summary(report["rows"], "dense", LIMITS)[name]
                speed = _paired_estimate(matched, "wall_ms")
                report["arms"][name] = {"packed_bytes": plan.nbytes, "packing_ms": packing_ms,
                                        "quantized_linears": len(plan.modules), "stage_4096_ms": durations,
                                        "timing": timing, "prefill_speedup": speed, "quality": quality}
                print(name, speed, "budget failures", len(quality["over_budget"]), flush=True)
                del plan
                torch.cuda.empty_cache()
                save(args.output.with_suffix(".partial.json"), report)
    eligible = [name for name, arm in report["arms"].items() if not arm["quality"]["over_budget"]
                and not arm["quality"]["lost_dense_correct"] and arm["prefill_speedup"]["bootstrap_95pct"][0] >= FLOOR]
    report["selected"] = max(eligible, key=lambda name: report["arms"][name]["prefill_speedup"]["median"], default="dense")
    if not prior:
        def rank(name):
            arm = report["arms"][name]
            q = arm["quality"]
            return (len(q["lost_dense_correct"]), len(q["over_budget"]), q["worst_kl"], -arm["prefill_speedup"]["median"])
        report["heldout_policies"] = list(dict.fromkeys((min(POLICIES[:3], key=rank),
                                                        min(POLICIES[3:], key=rank), "nvfp4_full",
                                                        *eligible)))
    else:
        report["selected_before_heldout"] = prior["selected"]
        report["selected"] = prior["selected"] if prior["selected"] in eligible else "dense"
    return report


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    save(args.output, run(args))
    args.output.with_suffix(".partial.json").unlink(missing_ok=True)
