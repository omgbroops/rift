"""Evaluate stable-core FFNs on the original Sonion checkpoint."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
from torch.nn import functional as F

from .ffn_runtime import FFNPolicy, LayerFFN, install_ffn, pack_layer, prefill_ffn
from .ffn_salience import fit_layers
from .ffn_stability import fit_output_bias, reconstruct
from .hybrid_ffn import AdaptiveFFN, fit_profiles, make_masks, packed_residual
from .phase4_experiment import _benchmark, _select, _summary, _synthetic
from .phase5_analysis import GROUP, SEED, domain, load_model, prepare, provenance
from .phase2_experiment import _forced
from .reuse_experiment import _dispatch, _timed_prefill, _tokenize


RATIOS = ((65, 20), (75, 12), (80, 10), (85, 5))
WIDTH = 11008


def rounded(percent):
    return 64 * (WIDTH * percent // 6400)


def gate_inputs(split):
    domains = {"coding", "reasoning", "constraints", "retrieval", "qasper", "multifieldqa_en"}
    chosen = []
    for case, ids in split:
        name = domain(case)
        if name in domains:
            chosen.append((case, ids))
            domains.remove(name)
    return chosen


def _predict(predictor, inputs):
    return torch.addmm(predictor.bias, inputs, predictor.weight)


def profile_quality(target, previous, masks, predictors):
    full = [masks.full(i) for i in range(2)]
    output = []
    for row, earlier in zip(target, previous, strict=True):
        mass = row["mass"]
        options = torch.stack([mass[:, ids].sum(1) for ids in full], dim=1)
        remaining = mass.clone()
        remaining[:, masks.core] = 0
        core = mass[:, masks.core].sum(1)
        choice_target = _predict(predictors["target"][0], row["features"]).argmax(1)
        choice_cross = _predict(predictors["cross"][0], earlier["features"]).argmax(1)
        choice_suffix = 0
        if mass.size(0) > 1:
            choice_suffix = int(_predict(predictors["profile"][0], row["features"][1:2]).argmax())
        suffix = torch.cat((options[:1, 0], options[1:, choice_suffix]))
        output.append({
            "core": core.tolist(), "static": mass[:, masks.static].sum(1).tolist(),
            "fixed_split": options[:, 0].tolist(), "target": options.gather(1, choice_target[:, None]).flatten().tolist(),
            "cross": options.gather(1, choice_cross[:, None]).flatten().tolist(),
            "suffix": suffix.tolist(), "profile_oracle": options.amax(1).tolist(),
            "channel_oracle": (core + remaining.topk(len(masks.residual[0]), dim=1).values.sum(1)).tolist(),
            "target_choice": choice_target.tolist(), "cross_choice": choice_cross.tolist(),
            "suffix_choice": choice_suffix,
        })
    return output


def _layer_schedule(model, tokenizer, prompts, variants, candidate_layers):
    """Use actual single-layer logit sensitivity and prefill savings on calibration."""
    rows = []
    dense = FFNPolicy(fused_dense=True)
    baseline = []
    for case, ids in prompts:
        ref = tokenizer.encode(case.continuation, add_special_tokens=False, return_tensors="pt").to(ids.device)
        with prefill_ffn(dense):
            lp = _forced(model, ids, None, ref).log_softmax(-1)
            _timed_prefill(model, ids, None)
            latency = [_timed_prefill(model, ids, None)["wall_ms"] for _ in range(3)]
        baseline.append((ref, lp, latency))
    for layer in candidate_layers:
        mlp = model.model.layers[layer].mlp
        for ratio in (0, 1, 2):
            masks = variants[layer][ratio]
            packed = pack_layer(mlp, masks.static.to("cuda"))
            plan = FFNPolicy({layer: packed}, fused_dense=True)
            values = []
            for (case, ids), (ref, base, base_times) in zip(prompts, baseline, strict=True):
                with prefill_ffn(plan):
                    out = _forced(model, ids, None, ref).log_softmax(-1)
                    _timed_prefill(model, ids, None)
                    timings = [_timed_prefill(model, ids, None)["wall_ms"] for _ in range(3)]
                kl = F.kl_div(out, base, log_target=True, reduction="none").sum(-1).mean().clamp_min(0).item()
                delta = (base - out).gather(-1, ref.unsqueeze(-1)).mean().item()
                values.append({"id": case.case_id, "kl": kl, "nll_delta": delta,
                               "dense_ms": base_times, "sparse_ms": timings})
            rows.append({"layer": layer, "ratio": ratio, "width": packed.count, "rows": values,
                         "packed_bytes": (packed.pair.numel() + packed.down.numel()) * 2})
            del plan, packed
        print(f"Measured isolated layer {layer}", flush=True)
    # Reserve half the established budget for interactions in the joint plan.
    def risk(row):
        return max(x["kl"] for x in row["rows"]), max(x["nll_delta"] for x in row["rows"])

    def benefit(row):
        return median(median(x["dense_ms"]) - median(x["sparse_ms"]) for x in row["rows"])

    schedule = {}
    for budget in (0, 1, 2, 2):
        candidates = [row for row in rows if row["ratio"] == budget and row["layer"] not in schedule]
        eligible = [row for row in candidates if risk(row)[0] <= 0.0075 and risk(row)[1] <= 0.025]
        winner = max(eligible, key=lambda row: (benefit(row), -risk(row)[0]), default=None)
        if winner is not None:
            schedule[winner["layer"]] = budget
    return schedule, rows


def _online_predictor(fit):
    predictor, center, scale, limits = fit
    return replace(predictor, weight=predictor.weight.cuda(), bias=predictor.bias.cuda()), (
        center.cuda(), scale.cuda(), limits.cuda(),
    )


def build_arms(model, calibration, validation, variants, schedule, legacy):
    arms = {name: FFNPolicy(fused_dense=name != "native") for name in (
        "dense", "native", "phase4_packed", "phase4_indexed", "matched_static", "core_only", "hybrid_fixed",
        "hybrid_target", "hybrid_cross", "packed_profiles", "confidence", "larger_static",
    )}
    for i in (2, 3, 1, 4, 35, 5, 30, 7):
        mlp = model.model.layers[i].mlp
        arms["phase4_packed"].layers[i] = pack_layer(mlp, legacy[i]["channel_rank"][:8256].sort().values)
        arms["phase4_indexed"].layers[i] = LayerFFN("target", 64, 129, predictor=legacy[i]["target"])
    diagnostics = {}
    for i, ratio in schedule.items():
        masks = variants[i][ratio]
        mlp = model.model.layers[i].mlp
        core = pack_layer(mlp, masks.core.cuda())
        bank = packed_residual(mlp, masks, torch.device("cuda"))
        profile0 = pack_layer(mlp, masks.full(0).cuda())
        profile1 = pack_layer(mlp, masks.full(1).cuda())
        profiles = (profile0, profile1)
        width = profile0.count
        rank = torch.stack([r["prompt_mass"] for r in calibration[i]]).mean(0)
        larger = pack_layer(mlp, rank.topk(min(WIDTH, width + 512)).indices.sort().values.cuda())
        arms["larger_static"].layers[i] = larger
        arms["matched_static"].layers[i] = (
            profile0 if torch.equal(masks.static, masks.full(0)) else pack_layer(mlp, masks.static.cuda())
        )
        arms["core_only"].layers[i] = core
        fit = {
            "target": fit_profiles(calibration[i], calibration[i], masks),
            "cross": fit_profiles(calibration[i], calibration[max(i - 1, 0)], masks),
            "profile": fit_profiles(calibration[i], calibration[i], masks, suffix=True),
        }
        diagnostics[i] = profile_quality(validation[i], validation[max(i - 1, 0)], masks, fit)
        for mode in ("fixed", "target", "cross"):
            predictor = _online_predictor(fit[mode])[0] if mode != "fixed" else None
            arms[f"hybrid_{mode}"].layers[i] = LayerFFN(
                f"hybrid_{mode}", adaptive=AdaptiveFFN(mode, width, core=core, bank=bank, predictor=predictor),
            )
        predictor, (center, scale, limits) = _online_predictor(fit["profile"])
        arms["packed_profiles"].layers[i] = LayerFFN("profile", adaptive=AdaptiveFFN(
            "profile", width, profiles=profiles, predictor=predictor,
        ))
        arms["confidence"].layers[i] = LayerFFN("confidence", adaptive=AdaptiveFFN(
            "confidence", width, profiles=profiles, larger=larger, predictor=predictor,
            center=center, scale=scale, limits=limits,
        ))
    return arms, diagnostics


def weights_by_arm(arms):
    tensors = {}
    for name, policy in arms.items():
        values = []
        for plan in policy.layers.values():
            values.extend((plan.pair, plan.down, plan.bias, *plan.correction))
            if plan.adaptive is not None:
                values.extend(plan.adaptive.tensors())
            elif plan.predictor is not None:
                values.extend((plan.predictor.weight, plan.predictor.bias))
        tensors[name] = {id(t): t.numel() * t.element_size() for t in values if t is not None}
    unique = {key: size for mapping in tensors.values() for key, size in mapping.items()}
    return {name: sum(mapping.values()) for name, mapping in tensors.items()}, sum(unique.values())


def _budget_report(rows):
    result = {}
    for name in rows[0]["variants"]:
        details = []
        for row in rows:
            base, trial = (row["variants"][arm] for arm in ("dense", name))
            delta = trial["nll"] - base["nll"]
            details.append({"id": row["id"], "nll_delta": delta, "kl": trial["continuation_kl"],
                            "greedy_changed": trial["answer"] != base["answer"],
                            "over_budget": delta > 0.05 or trial["continuation_kl"] > 0.015})
        result[name] = details
    return result


def _write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    temp.replace(path)


@torch.inference_mode()
def run(args):
    tokenizer, prompts = prepare(args.model, args.archive, args.seed)
    teacher = torch.load(args.teacher, map_location="cpu", weights_only=True)
    info = provenance(args.model)
    ids = {split: [case.case_id for case, _ in cases] for split, cases in prompts.items()}
    if (teacher["provenance"] != info or teacher["ids"] != ids or teacher["group"] != GROUP
            or teacher["seed"] != args.seed):
        raise ValueError("teacher provenance or workload split differs from the experiment")
    model = load_model(args.model)
    calibration, validation = (teacher[split] for split in ("calibration", "validation"))
    variants = [[make_masks(rows, rounded(core), rounded(core + adaptive) - rounded(core))
                 for core, adaptive in RATIOS] for rows in calibration]
    statics = {i: {f"ratio_{j}": masks.static.cuda() for j, masks in enumerate(layer)}
               for i, layer in enumerate(variants)}
    args.quality_limit = 32
    args.long_form_limit = 72
    with _dispatch("dense", args):
        local_cases = gate_inputs(prompts["calibration"])
        local = reconstruct(model, local_cases[:4], statics)
        candidate_layers = sorted(local, key=lambda i: max(row["ratio_0"]["nmse"] for row in local[i]))[:8]
        with install_ffn(model):
            schedule, layer_scores = _layer_schedule(model, tokenizer, local_cases[:3], variants, candidate_layers)
        if not schedule:
            # Preserve matched ablations even if the allocator rejects every configuration.
            schedule = {i: 2 for i in candidate_layers[:2]}
        actual_masks = {i: {"core": variants[i][j].core.cuda(),
                            "static": variants[i][j].static.cuda(),
                            "profile_0": variants[i][j].full(0).cuda(),
                            "profile_1": variants[i][j].full(1).cuda()} for i, j in schedule.items()}
        independent_nmse = reconstruct(model, gate_inputs(prompts["validation"]), actual_masks)
        legacy_cases = [(case, _tokenize(tokenizer, case.prompt, "cuda"))
                        for case in _synthetic("calibration", 8, 16, 9607)]
        from .ffn_salience import inspect

        legacy_rows, legacy_ms = inspect(model, [ids for _, ids in legacy_cases], group=GROUP, block=64)
        legacy = fit_layers(legacy_rows)
        start = perf_counter()
        arms, diagnostics = build_arms(model, calibration, validation, variants, schedule, legacy)
        torch.cuda.synchronize()
        packing_ms = 1000 * (perf_counter() - start)
        bias_start = perf_counter()
        biases = fit_output_bias(model, prompts["calibration"], {i: m["static"] for i, m in actual_masks.items()})
        arms["static_bias"] = FFNPolicy({i: replace(layer, bias=biases[i])
                                        for i, layer in arms["matched_static"].layers.items()}, fused_dense=True)
        torch.cuda.synchronize()
        bias_ms = 1000 * (perf_counter() - bias_start)
        packing, resident = weights_by_arm(arms)
        selected_masks = {i: {"ratio": j, "core": variants[i][j].core.tolist(),
                              "residual": [m.tolist() for m in variants[i][j].residual],
                              "static": variants[i][j].static.tolist()} for i, j in schedule.items()}
        sweep = {}
        for i in candidate_layers:
            sweep[i] = []
            for masks in variants[i]:
                fit = {"target": fit_profiles(calibration[i], calibration[i], masks),
                       "cross": fit_profiles(calibration[i], calibration[max(i - 1, 0)], masks),
                       "profile": fit_profiles(calibration[i], calibration[i], masks, suffix=True)}
                values = profile_quality(validation[i], validation[max(i - 1, 0)], masks, fit)
                sweep[i].append({key: mean(mean(row[key]) for row in values)
                                 for key in ("core", "static", "fixed_split", "target", "cross",
                                             "suffix", "profile_oracle", "channel_oracle")})
        variants_online = {name: (policy, None) for name, policy in arms.items()}
        progress = {
            "provenance": info, "ids": ids, "seed": args.seed, "group": GROUP, "ratios": RATIOS,
            "schedule": schedule, "masks": selected_masks, "sweep": sweep, "layer_sensitivity": layer_scores,
            "calibration_nmse": local, "validation_nmse": independent_nmse,
            "profile_validation": diagnostics, "packing_ms": packing_ms,
            "packed_bytes": packing, "resident_bytes": resident, "phase4_refit_ms": legacy_ms,
            "bias_fit_ms": bias_ms,
        }
        _write(args.output.with_suffix(".checkpoint.json"), progress)
        with install_ffn(model):
            gated, _ = _benchmark(args, model, tokenizer,
                                  gate_inputs(prompts["calibration"]) + gate_inputs(prompts["validation"]),
                                  variants_online, "sdpa", repeats=3)
            winner, limits = _select(gated)
            print(f"Phase V gate selected {winner}", flush=True)
            progress.update({"gates": limits, "selected": winner, "gate_observations": gated})
            _write(args.output.with_suffix(".checkpoint.json"), progress)
            if args.validation_only:
                return progress
            heldout = prompts["heldout"]
            timed = {case.case_id for case, _ in heldout if case.kind in ("coding", "retrieval")
                     and case.case_id.startswith("heldout/")}
            real = [case.case_id for case, _ in heldout if not case.case_id.startswith("heldout/")]
            timed.update(real[:2])
            timed.update(real[-2:])
            evaluation, profile = _benchmark(args, model, tokenizer, heldout, variants_online, "sdpa",
                                              repeats=args.repetitions, timed_cases=timed, profile=True)
    return {**progress, "observations": evaluation, "profile": profile,
            "summary": _summary(evaluation), "per_case_budget": _budget_report(evaluation)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repetitions", type=int, default=4)
    parser.add_argument("--validation-only", action="store_true")
    parser.set_defaults(sdpa_mode="cudnn")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("at least one timing repetition is required")
    _write(args.output, run(args))
    args.output.with_suffix(".checkpoint.json").unlink(missing_ok=True)
