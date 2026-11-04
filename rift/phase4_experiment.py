"""Calibrate and benchmark Qwen2.5 FFN execution on Sonion."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import file_digest
import json
from pathlib import Path
import random
import re
from statistics import mean, median
from time import perf_counter

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers

from .cross_layer import CompactReuse, ReusePlan, install_attention
from .ffn_probe import EventStages
from .ffn_runtime import FFNPolicy, LayerFFN, install_ffn, pack_layer, packed_bytes, prefill_ffn
from .ffn_salience import compare, fit_layers, fit_residuals, inspect, local_errors
from .phase2_experiment import PHASE_ONE, _forced, _generate, _paired_estimate
from .phase2_workloads import Phase2Workload, _document
from .phase3_qasper import ARCHIVE_REVISION, build_qasper_workloads
from .phase3_workloads import build_phase3_workloads
from .reuse_experiment import MODEL, REVISION, _dispatch, _forward, _local_weight_hashes, _timed_prefill, _tokenize


def _synthetic(split, count, sections, seed):
    rng = random.Random(f"{split}:{seed}")
    for i in range(count):
        label = f"{split}-{rng.randrange(10000, 99999)}"
        answer = rng.choice(("blue", "silver", "orange", "red")) + " " + rng.choice(
            ("lantern", "harbor", "bridge", "compass"))
        document = _document(
            f"Archive {label}", sections + 3 * (i % 3), rng.randrange(2**32),
            f"The archive passphrase for {label} is {answer}.",
            "The account custodian records quarterly sign-offs.",
        )
        prompt = f"{document}\n\nGive only the archive passphrase for {label}."
        yield Phase2Workload(f"{split}/{i}", "retrieval", prompt, answer, answer, 16)


def _long_tasks(seed):
    code = _document(
        "Code review notes", 28, seed,
        "The production helper filters the input integers and halves the ones it retains.",
        "The test fixture treats the program's stdout as the result.",
    )
    stock = _document(
        "Warehouse handoff", 36, seed + 1,
        "At the start of the morning the warehouse has 23 sealed crates of valves.",
        "The afternoon truck adds seven crates of valves to inventory.",
    )
    return [
        Phase2Workload(
            "long-coding/filter", "coding",
            f"{code}\n\nWhat integer does this code print? Give only the integer.\n"
            "values = [2, 5, 8, 11]\nprint(sum(v // 2 for v in values if v % 2 == 0))",
            "5", "5", 12,
        ),
        Phase2Workload(
            "long-reasoning/inventory", "reasoning",
            f"{stock}\n\nDuring the morning, four sealed crates were shipped. "
            "The afternoon delivery recorded in the handoff then arrived. "
            "How many sealed crates remain? Give only the integer.",
            "26", "26", 12,
        ),
    ]


def _plans(model, fitted, sensitivity, group, block):
    policies = {"native": FFNPolicy(), "dense": FFNPolicy(fused_dense=True)}
    blocks = model.config.intermediate_size // block
    schedule = {}
    for mode, fraction, limit in (("packed75", 0.75, 8), ("packed87", 0.875, 8)):
        key = f"packed_{fraction}"
        ranked = sorted(range(len(fitted)), key=lambda index: max(sensitivity[index][key]))
        counts = {i: int(blocks * fraction) for i in ranked[:limit]}
        schedule[mode] = counts
        policies[mode] = FFNPolicy({
            i: pack_layer(model.model.layers[i].mlp, fitted[i]["channel_rank"][:count * block].sort().values)
            for i, count in counts.items()
        }, group=group, fused_dense=True)
    counts = schedule["packed75"]
    for mode in ("static", "target", "cross"):
        layers = {}
        for i, count in counts.items():
            fit = fitted[i]
            layers[i] = LayerFFN(
                mode, block, count,
                ids=fit["block_rank"][:count].sort().values.to(torch.int32) if mode == "static" else None,
                predictor=fit.get(mode),
            )
        policies[mode] = FFNPolicy(layers, group=group, fused_dense=True)
        schedule[mode] = counts
    return policies, schedule


def _select(rows):
    limits = {"minimum_speedup": 1.01, "maximum_kl": 0.015, "maximum_nll_increase": 0.05}
    winners = []
    for name in rows[0]["variants"]:
        if name in ("dense", "native"):
            continue
        paired = []
        eligible = True
        for row in rows:
            base, arm = (row["variants"][key] for key in ("dense", name))
            paired.append(median(a["wall_ms"] / b["wall_ms"]
                                 for a, b in zip(base["prefill"], arm["prefill"], strict=True)))
            eligible &= (
                arm["continuation_kl"] <= limits["maximum_kl"]
                and arm["nll"] - base["nll"] <= limits["maximum_nll_increase"]
                and (not base.get("quality", {}).get("exact_match") or arm["quality"]["exact_match"])
                and (not base["quality"].get("contains_reference") or arm["quality"].get("contains_reference"))
            )
        if eligible and min(paired) >= limits["minimum_speedup"]:
            winners.append((median(paired), name))
    return max(winners, default=(1.0, "dense"))[1], limits


def _summary(rows):
    result = {}
    for name in rows[0]["variants"]:
        paired = [(row["variants"]["dense"], row["variants"][name]) for row in rows]
        timing = [(base["prefill"], trial["prefill"]) for base, trial in paired if trial["prefill"]]
        quality = [trial["quality"] for _, trial in paired]
        answer_f1 = {}
        for row, score in zip(rows, quality, strict=True):
            if "answer_f1" in score:
                answer_f1.setdefault(row["id"].split("/", 1)[0], []).append(score["answer_f1"])
        result[name] = {
            "prefill": _paired_estimate(timing, "wall_ms"),
            "first_token": _paired_estimate(timing, "first_token_wall_ms"),
            "fixed_request": _paired_estimate(timing, "prefill_plus_decode_wall_ms"),
            "peak_prefill_bytes": max(t["peak_above_start_bytes"] for _, trial in timing for t in trial),
            "median_kl": median(trial["continuation_kl"] for _, trial in paired),
            "maximum_kl": max(trial["continuation_kl"] for _, trial in paired),
            "mean_nll_delta": mean(trial["nll"] - base["nll"] for base, trial in paired),
            "strict_correct": sum(q["exact_match"] is True for q in quality),
            "strict_total": sum(q["exact_match"] is not None for q in quality),
            "lost_dense_correct": [row["id"] for row, (base, trial) in zip(rows, paired, strict=True)
                                   if base["quality"]["exact_match"] is True
                                   and trial["quality"]["exact_match"] is False],
            "mean_qasper_f1": mean(answer_f1["qasper"]) if "qasper" in answer_f1 else None,
            "answer_f1_by_dataset": {name: mean(values) for name, values in answer_f1.items()},
            "f1_losses": [row["id"] for row, (base, trial) in zip(rows, paired, strict=True)
                          if trial["quality"].get("answer_f1", 0) < base["quality"].get("answer_f1", 0)],
        }
    return result


def _benchmark(args, model, tokenizer, requests, variants, hook, *, repeats, timed_cases=None, profile=False):
    observations = []
    profiles = {}
    rng = random.Random(args.seed)
    longest = max(requests, key=lambda pair: pair[1].size(1))[0].case_id
    for case, ids in requests:
        reference = tokenizer.encode(case.continuation, add_special_tokens=False, return_tensors="pt")[:, :32]
        reference = reference.to(ids.device)
        fixed = reference.repeat(1, 8)[:, :8].contiguous().split(1, dim=1)
        records = {name: {"prefill": []} for name in variants}
        if ids.size(1) >= 256 and (timed_cases is None or case.case_id in timed_cases):
            order = list(variants)
            for run in range(-1, repeats):
                rng.shuffle(order)
                for name in order:
                    ffn, attention = variants[name]
                    model.set_attn_implementation("sdpa" if attention is None else hook)
                    with prefill_ffn(ffn) as state:
                        measured = _timed_prefill(model, ids, attention, measure_first_token=True,
                                                  fixed_continuation=fixed)
                    if run >= 0:
                        records[name]["prefill"].append({
                            **measured, "ffn_token_channels_skipped": state.skipped,
                            "ffn_macs_omitted": state.omitted_macs, "ffn_layers_executed": state.executed_layers,
                            "ffn_correction_macs": state.correction_macs,
                            **({"ffn_routes": state.routes} if state.routes else {}),
                        })
        dense = dense_hidden = None
        for name, (ffn, attention) in variants.items():
            model.set_attn_implementation("sdpa" if attention is None else hook)
            with prefill_ffn(ffn):
                lp = _forced(model, ids, attention, reference).log_softmax(-1)
            if name == "dense":
                dense = lp
            kl = F.kl_div(lp, dense, log_target=True, reduction="none").sum(-1).clamp_min(0)
            with prefill_ffn(ffn):
                limit = getattr(args, "quality_limit", 48)
                if case.kind == "long_form":
                    limit = getattr(args, "long_form_limit", limit)
                answer, _ = _generate(model, tokenizer, ids, attention,
                                      min(case.max_new_tokens, limit))
            quality = case.score(answer)
            if (case.kind == "retrieval" and case.expected is not None
                    and case.case_id.startswith(("calibration/", "validation/", "distant/", "heldout/"))):
                quality["contains_reference"] = re.search(
                    r"\b" + re.escape(case.expected.casefold()) + r"\b", answer.casefold(),
                ) is not None
            records[name].update({
                "continuation_kl": kl.mean().item(), "first_token_kl": kl[0, 0].item(),
                "nll": -lp.gather(-1, reference.unsqueeze(-1)).mean().item(),
                "answer": answer, "quality": quality,
            })
            if profile and case.case_id == longest:
                stages = EventStages()
                hidden = []
                layer_hook = model.model.norm.register_forward_hook(
                    lambda _m, _a, y: hidden.append(y[:, -1].float()),
                )
                try:
                    with prefill_ffn(ffn, stages):
                        _forward(model, ids, attention)
                finally:
                    layer_hook.remove()
                if name == "dense":
                    dense_hidden = hidden[0]
                profiles[name] = {
                    "ffn_cuda_stage_ms": stages.elapsed(),
                    "ffn_stage_invocations": dict(Counter(stage for stage, _, _ in stages.events)),
                    "last_hidden_nmse": ((hidden[0] - dense_hidden).square().sum()
                                         / dense_hidden.square().sum().clamp_min(1e-12)).item(),
                }
        observations.append({"id": case.case_id, "kind": case.kind, "tokens": ids.size(1),
                             "expected": case.expected, "variants": records})
        print(f"{case.case_id} {ids.size(1)} tokens " + ", ".join(
            f"{name}={median(x['wall_ms'] for x in record['prefill']):.1f}ms"
            for name, record in records.items() if record["prefill"]
        ), flush=True)
    return observations, profiles


@torch.inference_mode()
def run(args):
    import triton

    hook = install_attention()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=REVISION, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True,
    ).to("cuda").eval()
    cfg = model.config
    if (cfg.model_type, cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers) != ("qwen2", 2048, 11008, 36):
        raise ValueError("Phase IV requires the pinned Qwen2.5-3B geometry")

    def prepare(cases):
        return [(case, _tokenize(tokenizer, case.prompt, "cuda")) for case in cases]

    calibration = prepare(_synthetic("calibration", 8, 16, args.seed))
    validation = prepare(_synthetic("validation", 4, 23, args.seed))
    with _dispatch("dense", args):
        start = perf_counter()
        training, training_ms = inspect(model, [ids for _, ids in calibration], group=args.group, block=args.block)
        fitted = fit_layers(training)
        validation_teacher, validation_ms = inspect(
            model, [ids for _, ids in validation], group=args.group, block=args.block,
        )
        comparison = compare(validation_teacher, fitted, 0.75)
        sensitivity = local_errors(model, [ids for _, ids in calibration[:2]], fitted, group=args.group,
                                   block=args.block, fractions=(0.75, 0.875))
        validation_local = local_errors(model, [ids for _, ids in validation[:2]], fitted, group=args.group,
                                        block=args.block, fractions=(0.75, 0.875))
        prepare_start = perf_counter()
        policies, schedule = _plans(model, fitted, sensitivity, args.group, args.block)
        correction_ms = None
        if args.multifield_only:
            schedule["packed87_four"] = dict(list(schedule["packed87"].items())[:4])
            policies["packed87_four"] = replace(policies["packed87"], layers={
                i: policies["packed87"].layers[i] for i in schedule["packed87_four"]
            })
            correction_begin = perf_counter()
            torch.manual_seed(args.seed)
            channels = {i: fitted[i]["channel_rank"][:count * args.block].sort().values
                        for i, count in schedule["packed87"].items()}
            corrections = fit_residuals(model, [ids for _, ids in calibration], channels)
            policies["packed87_corrected"] = replace(policies["packed87"], layers={
                i: replace(layer, correction=corrections[i]) for i, layer in policies["packed87"].layers.items()
            })
            schedule["packed87_corrected"] = schedule["packed87"]
            torch.cuda.synchronize()
            correction_ms = 1000 * (perf_counter() - correction_begin)
        torch.cuda.synchronize()
        preparation_ms = 1000 * (perf_counter() - prepare_start)
        offline_ms = 1000 * (perf_counter() - start)
        packing = {name: packed_bytes(policy) for name, policy in policies.items()}
        unique_packing = {id(t): t for policy in policies.values() for layer in policy.layers.values()
                          for t in (layer.pair, layer.down, *layer.correction) if t is not None}
        baseline = {name: (policy, None) for name, policy in
                    [(name, policies[name]) for name in ("dense", "native", "packed75", "packed87",
                                                         "static", "target", "cross")]}
        for name in ("packed87_four", "packed87_corrected"):
            if name in policies:
                baseline[name] = (policies[name], None)
        with install_ffn(model):
            gates, _ = _benchmark(args, model, tokenizer, calibration[:2] + validation[:2], baseline, hook, repeats=3)
            selected, limits = _select(gates)
            print(f"Phase IV gate selected {selected}", flush=True)
            if args.validation_only:
                evaluation, profile = gates, {}
            else:
                heldout = (_long_tasks(args.seed) if args.multifield_only
                           else list(build_phase3_workloads(sections=56, seed=args.seed)))
                if args.qasper:
                    def token_count(prompt):
                        return _tokenize(tokenizer, prompt, "cpu").size(1)

                    if not args.multifield_only:
                        heldout.extend(build_qasper_workloads(args.qasper, token_count, 8192, args.seed,
                                                              count=args.qasper_count))
                    if args.multifield_count:
                        heldout.extend(build_qasper_workloads(args.qasper, token_count, 8192, args.seed,
                                                              count=args.multifield_count,
                                                              dataset="multifieldqa_en"))
                cases = prepare(heldout)
                timed = {case.case_id for case, _ in cases if not case.case_id.startswith("qasper/")}
                if args.multifield_only:
                    timed = {case.case_id for case, _ in cases if case.case_id.startswith("multifieldqa_en/")}
                qasper_ids = [case.case_id for case, _ in cases if case.case_id.startswith("qasper/")]
                timed.update(qasper_ids[:3])
                study = selected if selected != "dense" else "packed87"
                layout = (cfg.num_attention_heads, cfg.num_key_value_heads, torch.device("cuda"))
                for name, score, route in (("target_attention", "target", "target"),
                                           ("guided_attention", "target", "donor")):
                    attention = ReusePlan(PHASE_ONE, *layout, compact=CompactReuse(
                        min_tokens=256, routing="triton", packed_plan=True, query_tile=64,
                        scores=score, tile_source=route,
                    ))
                    baseline[f"{name}_plus_ffn"] = (policies[study], attention)
                    if name == "target_attention":
                        baseline[name] = (policies["dense"], attention)
                evaluation, profile = _benchmark(
                    args, model, tokenizer, cases, baseline, hook, repeats=args.repetitions,
                    timed_cases=timed, profile=True,
                )
    dataset = None
    if args.qasper:
        with args.qasper.open("rb") as archive:
            dataset = {"revision": ARCHIVE_REVISION, "sha256": file_digest(archive, "sha256").hexdigest()}
    return {
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "transformers": transformers.__version__,
        "triton": triton.__version__, "model": MODEL, "revision": REVISION,
        "weights": _local_weight_hashes(args.model), "block": args.block, "group": args.group,
        "dataset": dataset, "seed": args.seed, "calibration_ms": training_ms, "validation_teacher_ms": validation_ms,
        "total_offline_ms": offline_ms, "packing_ms": preparation_ms, "packed_bytes": packing,
        "resident_packed_bytes": sum(t.numel() * t.element_size() for t in unique_packing.values()),
        "correction_preparation_ms": correction_ms,
        "schedule": schedule, "selection": selected, "gates": limits, "predictor_validation": comparison,
        "calibration_local_nmse": sensitivity, "validation_local_nmse": validation_local,
        "gate_observations": gates, "observations": evaluation, "profile": profile, "summary": _summary(evaluation),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qasper", type=Path)
    parser.add_argument("--qasper-count", type=int, default=12)
    parser.add_argument("--multifield-count", type=int, default=4)
    parser.add_argument("--multifield-only", action="store_true",
                        help="run the supplementary MultiFieldQA and long coding/reasoning evaluation")
    parser.add_argument("--seed", type=int, default=9607)
    parser.add_argument("--block", type=int, choices=(64, 128, 256), default=64)
    parser.add_argument("--group", type=int, choices=(128, 256, 512), default=256)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--validation-only", action="store_true")
    parser.set_defaults(sdpa_mode="cudnn")
    args = parser.parse_args()
    if args.multifield_only and (not args.qasper or args.multifield_count < 1):
        parser.error("--multifield-only needs the LongBench archive and at least one example")
    result = run(args)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.output)
