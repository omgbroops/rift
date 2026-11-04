"""Sonion's fused donor-replay experiment on fresh Qwen2.5 prompts."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .cross_layer import CompactReuse, HeadPair, Prefill, ReusePlan, _compact_target, fresh_prefill, install_attention
from .phase2_workloads import Phase2Workload, build_phase2_workloads
from .reuse_calibration import fit_corrections, inspect_model, validate_corrections
from .reuse_experiment import (
    MODEL, REVISION, _dispatch, _forward, _local_weight_hashes, _progress, _timed_prefill, _tokenize,
)
from .reuse_selection import FrozenReusePolicy, SelectionConfig, select_reuse
from .reuse_workloads import build_reuse_workloads


PHASE_ONE = (
    HeadPair(24, 25, (1, 14, 13, 3), (15, 12, 10, 9)),
    HeadPair(34, 35, (5, 7, 15, 14), (10, 8, 13, 15)),
)


def _freeze(args, model, tokenizer, device):
    if args.frozen_policy:
        policy = FrozenReusePolicy.load(args.frozen_policy)
        if (policy.model, policy.revision) != (MODEL, REVISION):
            raise ValueError("frozen policy does not match the pinned model revision")
        return policy, {}
    calibration = build_reuse_workloads(split="calibration", rows=16, count=args.calibration_cases, seed=42)
    ids = [_tokenize(tokenizer, case.prompt, device)[:, :args.inspection_tokens].contiguous()
           for case in calibration]
    report = inspect_model(model, ids, max_layer_distance=args.max_layer_distance)
    candidates = report.get("pairs_by_layer") or {
        (layer - 1, layer): row for layer, row in report["pairs_by_target_layer"].items()
    }
    config = SelectionConfig(
        (3072, 6144), block_size=args.block_size, first_source=4, max_layer_distance=args.max_layer_distance,
        max_pairs=args.pairs, heads_per_pair=args.heads, max_live_donors=args.live_donors,
        nmse_gate=args.nmse, assignment=args.assignment, error_cost=0.4, donor_cost=0.025,
        retention_cost=0.01, replay_block_budget=args.budget,
    )
    selected = select_reuse(candidates, config)
    if not selected.pairs:
        raise RuntimeError("no expanded mapping passed the offline error and cost gates")
    policy = FrozenReusePolicy(MODEL, REVISION, f"phase2-prefix-{args.calibration_cases}-{args.inspection_tokens}",
                               selected.pairs)
    return policy, {
        "selection": [dict(asdict(option), net_block_equivalents=option.net_block_equivalents)
                      for option in selected.estimates],
        "config": asdict(config),
        "peak_live_donors": selected.peak_live_donors,
        "peak_live_donor_heads": selected.peak_live_donor_heads,
        "calibration_prefix_tokens": report["input_lengths"],
        "candidate_pairs": {
            f"{source}:{target}": {
                "output_nmse": row["output_nmse"], "weighted_edge_jaccard": row["weighted_edge_jaccard"],
            } for (source, target), row in candidates.items()
        },
    }


def _stages(model, tokens, plan):
    if plan is None:
        return {}
    with fresh_prefill(plan, trace=True) as state:
        model(input_ids=tokens, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    grouped = {}
    for name, begin, end in state.events:
        grouped.setdefault(name, []).append(begin.elapsed_time(end))
    return grouped


def _dispatch_counts(model, tokens, plan):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        _forward(model, tokens, plan)
        torch.cuda.synchronize()
    prefixes = ("aten::_scaled_dot_product", "aten::index_", "aten::topk")
    wanted = {"aten::baddbmm", "aten::bmm", "aten::_softmax", "aten::masked_fill_", "aten::empty"}
    return {row.key: row.count for row in profile.key_averages()
            if row.key.startswith(prefixes) or row.key in wanted}


def _compact_head_error(model, tokens, plan, *, tile_mass=None):
    """Compare receiver outputs on the same native hidden states and full prompt."""
    state = Prefill(plan, None, False)
    errors = []

    def observe(layer, q, k, v, scale):
        if layer in plan.sources and plan.compact.tile_source == "donor":
            source = plan.sources[layer]
            state.snapshots[source.pair.target_layer] = (q, k, scale)
        if layer not in plan.targets:
            return
        pair = plan.targets[layer]
        if tile_mass is not None:
            donor = state.snapshots.get(layer)
            tile_mass[layer] = _retained_mass(plan, pair, q, k, scale, donor)
        output = _compact_target(state, plan, pair, q, k, v, scale)
        selected = pair.target
        kv = plan.kv_lookup.index_select(0, selected)
        expected = F.scaled_dot_product_attention(
            q.index_select(0, selected).unsqueeze(0), k.index_select(0, kv).unsqueeze(0),
            v.index_select(0, kv).unsqueeze(0), is_causal=True, scale=scale,
        )[0].float()
        actual = output[0].index_select(1, selected).transpose(0, 1).float()
        errors.append((layer, (expected - actual).square().sum((1, 2)) /
                       expected.square().sum((1, 2)).clamp_min(1e-12)))

    with fresh_prefill(observer=observe):
        model(input_ids=tokens, use_cache=False, logits_to_keep=1)
    if state.snapshots or len(errors) != len(plan.targets):
        raise RuntimeError("compact output probe failed to observe all pairs")
    return {layer: values.tolist() for layer, values in errors}


def _retained_mass(plan, pair, q, k, scale, donor):
    from .kernels.triton_routing import route_donor_blocks_triton

    config = plan.compact
    route_q, route_k, heads = (q, k, pair.target) if donor is None else (*donor[:2], pair.source)
    routes = route_donor_blocks_triton(
        route_q, route_k, heads, block_size=config.block_size,
        max_blocks=config.max_blocks, local_blocks=config.local_blocks,
    )
    if donor is not None:
        order = tuple(dict.fromkeys(pair.pair.source_heads))
        indices = torch.tensor([order.index(head) for head in pair.pair.source_heads], device=q.device)
        routes = routes.index_select(0, indices)
    positions = torch.arange(q.size(1), device=q.device)
    samples = positions[-min(32, q.size(1)):]
    target_q = q.index_select(0, pair.target).index_select(1, samples).float()
    target_k = k.index_select(0, plan.kv_lookup.index_select(0, pair.target)).float()
    logits = torch.bmm(target_q, target_k.transpose(1, 2)) * scale
    logits.masked_fill_(positions[None, :] > samples[:, None], -torch.inf)
    chosen = routes.index_select(1, samples // config.block_size)
    selected = (chosen.unsqueeze(-1) == positions[None, None, None, :] // config.block_size).any(2)
    return (logits.softmax(-1) * selected).sum(-1).mean(-1).tolist()


def _forced(model, tokens, plan, continuation, *, prefilled=None):
    result = _forward(model, tokens, plan)[0] if prefilled is None else prefilled
    first = result.logits.float()
    if continuation.shape[-1] == 1:
        return first
    tail = model(
        input_ids=continuation[:, :-1], use_cache=True,
        past_key_values=result.past_key_values, logits_to_keep=0,
    )
    if tail.past_key_values.get_seq_length() != tokens.shape[-1] + continuation.shape[-1] - 1:
        raise RuntimeError("native continuation cache failed to advance")
    return torch.cat((first, tail.logits.float()), dim=1)


def _generate(model, tokenizer, tokens, plan, limit, *, prefilled=None):
    result = _forward(model, tokens, plan)[0] if prefilled is None else prefilled
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos or [])
    generated = []
    begin = None
    for step in range(limit):
        token = result.logits[:, -1].argmax(-1, keepdim=True)
        token_id = int(token.item())
        if begin is None:
            begin = perf_counter()
        if token_id in stops:
            break
        generated.append(token_id)
        if step + 1 < limit:
            result = model(
                input_ids=token, use_cache=True, past_key_values=result.past_key_values, logits_to_keep=1,
            )
    duration = perf_counter() - begin
    return (
        tokenizer.decode(generated, skip_special_tokens=True).strip(),
        {"generated_tokens": len(generated), "decode_wall_seconds_after_first": duration,
         "decode_tokens_per_second": (len(generated) - 1) / duration if len(generated) > 1 else None},
    )


def _fixed_decode(model, tokens, plan, continuation):
    torch.cuda.synchronize()
    request_begin = perf_counter()
    result, _ = _forward(model, tokens, plan)
    cache = result.past_key_values
    steps = continuation.split(1, dim=1)
    torch.cuda.synchronize()
    begin = perf_counter()
    for step in steps:
        model(input_ids=step, use_cache=True, past_key_values=cache, logits_to_keep=1)
    torch.cuda.synchronize()
    end = perf_counter()
    if cache.get_seq_length() != tokens.shape[-1] + len(steps):
        raise RuntimeError("single-token continuation did not advance the native cache")
    return {
        "tokens": len(steps),
        "wall_ms": 1000 * (end - begin),
        "prefill_plus_decode_wall_ms": 1000 * (end - request_begin),
    }


def _benchmark(args, model, tokenizer, device, plans, hook):
    primary = [Phase2Workload(case.case_id, case.kind, case.prompt, case.expected, case.expected, 16)
               for case in build_reuse_workloads(split="evaluation", rows=args.rows, count=4, seed=args.seed)]
    realistic = build_phase2_workloads(sections=args.sections, seed=args.seed)
    primary.extend(case for case in realistic if case.kind == "policy")
    workloads = primary + [case for case in realistic if case.kind != "policy"]
    if getattr(args, "phase3", False) and not args.original_workloads:
        from .phase3_workloads import build_phase3_workloads

        added = build_phase3_workloads(sections=args.sections, seed=args.seed)
        primary.extend(case for case in added if case.kind == "retrieval")
        workloads = primary + [case for case in realistic if case.kind != "policy"]
        workloads.extend(case for case in added if case.kind != "retrieval")
    if getattr(args, "qasper_archive", None):
        from .phase3_qasper import build_qasper_workloads

        primary = build_qasper_workloads(
            args.qasper_archive, lambda prompt: _tokenize(tokenizer, prompt, "cpu").shape[-1],
            args.max_tokens, args.seed,
        )
        workloads = primary
    prepared = [(case, _tokenize(tokenizer, case.prompt, device)) for case in workloads]
    if any(ids.shape[-1] > args.max_tokens for _, ids in prepared):
        raise ValueError("at least one evaluation prompt exceeds the configured sequence limit")
    timed_count = len(primary)
    if getattr(args, "distant_only", False):
        prepared = [item for item in prepared if item[0].case_id.startswith("distant/")]
        timed_count = len(prepared)
    if args.longest_cases:
        prepared = sorted(prepared[:timed_count], key=lambda item: -item[1].shape[-1])[:args.longest_cases]
        timed_count = len(prepared)
    longest = max(prepared[:timed_count], key=lambda item: item[1].shape[-1])[0].case_id
    observations, profiles = [], {}
    rng = random.Random(args.seed)
    for index, (case, ids) in enumerate(prepared):
        timed = index < timed_count
        modes = list(plans)
        samples = {mode: [] for mode in modes}
        continuation = tokenizer.encode(case.continuation, add_special_tokens=False, return_tensors="pt")
        continuation = continuation[:, :args.continuation_tokens].to(device)
        fixed_steps = ()
        if getattr(args, "qasper_archive", None):
            fixed_steps = continuation.repeat(1, 8)[:, :8].contiguous().split(1, dim=1)
        if timed:
            for mode in modes:
                model.set_attn_implementation("sdpa" if plans[mode] is None else hook)
                with _dispatch(mode, args):
                    if fixed_steps:
                        _timed_prefill(model, ids, plans[mode], measure_first_token=True,
                                       fixed_continuation=fixed_steps)
                    else:
                        _forward(model, ids, plans[mode])
                    torch.cuda.synchronize()
            for _ in range(args.repetitions):
                rng.shuffle(modes)
                for mode in modes:
                    model.set_attn_implementation("sdpa" if plans[mode] is None else hook)
                    with _dispatch(mode, args):
                        samples[mode].append(_timed_prefill(
                            model, ids, plans[mode], measure_first_token=True, fixed_continuation=fixed_steps,
                        ))
        if args.timing_only and not timed:
            continue
        variants = {}
        dense = None
        for mode, plan in plans.items():
            model.set_attn_implementation("sdpa" if plan is None else hook)
            record = {"prefill": samples[mode]}
            with _dispatch(mode, args):
                if case.case_id == longest and not args.no_profile:
                    profiles[mode] = {
                        "cuda_event_stage_ms": _stages(model, ids, plan),
                        "aten_dispatch_counts": _dispatch_counts(model, ids, plan),
                    }
                    if plan is not None and plan.compact is not None:
                        tile_mass = {} if getattr(args, "phase3", False) else None
                        profiles[mode]["held_out_full_prompt_head_nmse"] = _compact_head_error(
                            model, ids, plan, tile_mass=tile_mass,
                        )
                        if tile_mass is not None:
                            profiles[mode]["target_attention_mass_retained_last_32_queries"] = tile_mass
                    if getattr(args, "phase3", False) and (mode == "dense" or mode.startswith("selective")):
                        from .phase3_cost import execution_cost

                        profiles[mode]["cuda_event_model_breakdown_ms"] = execution_cost(
                            model, lambda: _forward(model, ids, plan),
                        )
                    if getattr(args, "phase3", False):
                        fixed = continuation.repeat(1, 8)[:, :8].contiguous()
                        profiles[mode]["fixed_decode"] = [_fixed_decode(model, ids, plan, fixed) for _ in range(3)]
                if not args.timing_only:
                    logprob = _forced(model, ids, plan, continuation).log_softmax(dim=-1)
                    if dense is None:
                        dense = logprob
                    kl = F.kl_div(logprob, dense, reduction="none", log_target=True).sum(dim=-1).clamp_min(0)
                    limit = min(case.max_new_tokens, args.generation_limit)
                    answer, decode = _generate(model, tokenizer, ids, plan, limit)
                    record.update({
                        "answer": answer,
                        "quality": case.score(answer),
                        "first_token_kl": kl[0, 0].item(),
                        "forced_continuation_mean_kl": kl.mean().item(),
                        "forced_continuation_mean_nll": -logprob.gather(2, continuation.unsqueeze(-1)).mean().item(),
                        "forced_continuation_tokens": continuation.shape[-1],
                        **(_rank_diagnostics(logprob, dense, continuation)
                           if getattr(args, "phase3", False) else {}),
                        **decode,
                    })
            variants[mode] = record
        observations.append({
            "id": case.case_id, "kind": case.kind, "tokens": ids.shape[-1], "expected": case.expected,
            "prompt_sha256": sha256(case.prompt.encode()).hexdigest(), "variants": variants,
        })
        _progress(f"{case.case_id} ({ids.shape[-1]} tokens) " + ", ".join(
            f"{mode}={median(row['wall_ms'] for row in runs):.1f}ms" for mode, runs in samples.items() if runs
        ))
    return observations, profiles


def _rank_diagnostics(logprob, dense, continuation):
    reference = continuation.unsqueeze(-1)
    rank = 1 + (logprob > logprob.gather(-1, reference)).sum(-1)
    dense_rank = 1 + (dense > dense.gather(-1, reference)).sum(-1)
    return {
        "reference_token_ranks": rank[0].tolist(),
        "dense_reference_token_ranks": dense_rank[0].tolist(),
        "forced_top1_agreement": (logprob.argmax(-1) == dense.argmax(-1)).float().mean().item(),
    }


def _calibrate_phase3(args, model, tokenizer, device, plans, hook):
    from .phase3_selection import choose_calibrated
    from .phase3_workloads import build_phase3_workloads

    cases = build_phase3_workloads(sections=args.sections, seed=30217, calibration=True)
    candidates = {name: plan for name, plan in plans.items() if name != "target_all_tiles"}
    donor = candidates["phase2"]
    for pair in donor.targets.values():
        name = f"donor_pair_{pair.pair.source_layer}_{pair.pair.target_layer}"
        candidates[name] = ReusePlan(
            (pair.pair,), model.config.num_attention_heads, model.config.num_key_value_heads,
            device, compact=donor.compact,
        )
    rng = random.Random(30217)
    records = {name: [] for name in candidates}
    for case in cases:
        ids = _tokenize(tokenizer, case.prompt, device)
        continuation = tokenizer.encode(case.continuation, add_special_tokens=False, return_tensors="pt").to(device)
        times = {name: [] for name in candidates}
        modes = list(candidates)
        with _dispatch("dense", args):
            for mode in modes:
                plan = candidates[mode]
                model.set_attn_implementation("sdpa" if plan is None else hook)
                _forward(model, ids, plan)
            for _ in range(3):
                rng.shuffle(modes)
                for mode in modes:
                    plan = candidates[mode]
                    model.set_attn_implementation("sdpa" if plan is None else hook)
                    times[mode].append(_timed_prefill(model, ids, plan))
            for mode, plan in candidates.items():
                model.set_attn_implementation("sdpa" if plan is None else hook)
                logprob = _forced(model, ids, plan, continuation).log_softmax(-1)
                nll = -logprob.gather(2, continuation.unsqueeze(-1)).mean().item()
                if mode == "dense":
                    dense, baseline_nll = logprob, nll
                kl = F.kl_div(logprob, dense, reduction="none", log_target=True).sum(-1).clamp_min(0)
                paired = zip(times["dense"], times[mode], strict=True)
                records[mode].append({
                    "case": case.case_id, "tokens": ids.shape[-1], "prefill": times[mode],
                    "paired_speedup": median(a["wall_ms"] / b["wall_ms"] for a, b in paired),
                    "continuation_kl": kl.mean().item(), "nll_increase": nll - baseline_nll,
                })
    winner = choose_calibrated(records)
    chosen = candidates[winner]
    _progress(f"Phase III calibration selected {winner}")
    return {
        "selected": winner, "candidates": records,
        "gates": {"maximum_kl": 0.01, "maximum_nll_increase": 0.05, "minimum_speedup": 1.01},
        "selected_pairs": [] if chosen is None else [asdict(pair.pair) for pair in chosen.targets.values()],
    }, chosen


def _paired_estimate(timings, field):
    """Bootstrap prompts and matched trial rounds, with a fixed seed."""
    rng = random.Random(20261104)
    ratios = [
        [left[field] / right[field] for left, right in zip(base, trial, strict=True)]
        for base, trial in timings
    ]
    resampled = sorted(
        median(median(rng.choices(rows, k=len(rows))) for rows in rng.choices(ratios, k=len(ratios)))
        for _ in range(2000)
    )
    return {
        "median": median(median(rows) for rows in ratios),
        "bootstrap_95pct": [resampled[50], resampled[1949]],
    }


def _phase3_plans(args, layout, expanded):
    pairs = expanded if args.expanded_coverage else PHASE_ONE
    matched = CompactReuse(
        args.block_size, args.budget, args.local_blocks,
        routing="triton", packed_plan=True, query_tile=args.query_tile,
    )
    variants = {
        "target_sparse": replace(matched, scores="target", tile_source="target"),
        "donor_guided_target": replace(matched, scores="target"),
        "donor_replay": matched,
        "target_all_tiles": replace(matched, scores="target", tile_source="target", max_blocks=None),
        "phase2": replace(matched, share_identical=True),
    }
    plans = {"dense": None, **{name: ReusePlan(pairs, *layout, compact=config)
                              for name, config in variants.items()}}
    if args.broad_sparse:
        heads = tuple(range(layout[0]))
        for first in (24, 1):
            # The target-only plan uses the receiver; the earlier layer field is unused.
            broad_pairs = tuple(HeadPair(layer - 1, layer, heads, heads) for layer in range(first, 36))
            for budget in (args.budget, 2 * args.budget):
                config = replace(variants["target_sparse"], max_blocks=budget, min_tokens=2048)
                plans[f"target_sparse_from_{first}_budget_{budget}"] = ReusePlan(
                    broad_pairs, *layout, compact=config,
                )
    if not args.controls_only:
        for name in ("selective_q", "selective_grouped"):
            plan = ReusePlan(pairs, *layout, compact=variants["phase2"])
            plan.grouped_complement = name == "selective_grouped"
            plans[name] = plan
    return plans


def _summary(rows, plans):
    result = {}
    for name in plans:
        pairs = [(row["variants"]["dense"], row["variants"][name]) for row in rows]
        quality = [trial["quality"]["exact_match"] for _, trial in pairs
                   if "quality" in trial and trial["quality"]["exact_match"] is not None]
        timings = [(base["prefill"], trial["prefill"]) for base, trial in pairs if trial["prefill"]]
        result[name] = {
            "paired_prefill_speedup": median(median(x["wall_ms"] for x in base) /
                                             median(x["wall_ms"] for x in trial) for base, trial in timings),
            "paired_ttft_speedup": median(median(x["first_token_wall_ms"] for x in base) /
                                          median(x["first_token_wall_ms"] for x in trial) for base, trial in timings),
            "peak_extra_allocated_bytes": max(x["peak_above_start_bytes"] for _, trial in timings for x in trial),
            "labeled_correct": sum(quality),
            "labeled_total": len(quality),
        }
        if "target_sparse" in plans:
            result[name].update({
                "paired_prefill_round_ratio": _paired_estimate(timings, "wall_ms"),
                "paired_ttft_round_ratio": _paired_estimate(timings, "first_token_wall_ms"),
                "lost_dense_correct": sum(base.get("quality", {}).get("exact_match") is True
                                          and trial.get("quality", {}).get("exact_match") is False
                                          for base, trial in pairs),
                "recovered_dense_errors": sum(base.get("quality", {}).get("exact_match") is False
                                              and trial.get("quality", {}).get("exact_match") is True
                                              for base, trial in pairs),
            })
            f1 = [trial["quality"]["answer_f1"] for _, trial in pairs
                  if "answer_f1" in trial.get("quality", {})]
            if f1:
                result[name]["mean_answer_f1"] = sum(f1) / len(f1)
            if "prefill_plus_decode_wall_ms" in timings[0][0][0]:
                result[name]["paired_fixed_request_ratio"] = _paired_estimate(
                    timings, "prefill_plus_decode_wall_ms",
                )
    return result


def _correction_study(args, model, tokenizer, device):
    def prefixes(split, seed):
        return [
            _tokenize(tokenizer, case.prompt, device)[:, :args.inspection_tokens].contiguous()
            for case in build_reuse_workloads(split=split, rows=16, count=args.calibration_cases, seed=seed)
        ]

    training, held_out = prefixes("calibration", 42), prefixes("evaluation", 77)
    variants = {}
    for name, rank, use_donor in (
        ("donor_rank1", 1, True), ("donor_rank4", 4, True),
        ("donor_rank8", 8, True), ("donor_free_rank8", 8, False),
    ):
        fitted = fit_corrections(model, training, PHASE_ONE, rank=rank, steps=80, use_donor=use_donor)
        variants[name] = validate_corrections(model, held_out, PHASE_ONE, fitted)
    return {
        "model": MODEL, "revision": REVISION, "gpu": torch.cuda.get_device_name(),
        "pairs": [asdict(pair) for pair in PHASE_ONE], "prefix_tokens": args.inspection_tokens,
        "training_case_count": len(training), "held_out_case_count": len(held_out), "variants": variants,
    }


def run(args):
    import triton

    if not torch.cuda.is_available():
        raise RuntimeError("phase II measurements require NVIDIA CUDA")
    device = torch.device("cuda", 0)
    hook = install_attention()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=REVISION, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=REVISION, local_files_only=args.local_files_only, dtype=torch.bfloat16,
        attn_implementation=hook, use_safetensors=True,
    ).to(device).eval()
    config = model.config
    if config.model_type != "qwen2" or config.num_hidden_layers != 36 or set(config.layer_types) != {"full_attention"}:
        raise ValueError("phase II expects the pinned 36-layer Qwen2.5 checkpoint")
    if args.correction_study_only:
        return _correction_study(args, model, tokenizer, device)
    policy, calibration = _freeze(args, model, tokenizer, device)
    expanded = tuple(HeadPair(pair.source_layer, pair.target_layer, pair.source_heads, pair.target_heads)
                     for pair in policy.pairs)
    if not expanded or any(pair.target_layer >= config.num_hidden_layers for pair in expanded):
        raise ValueError("frozen policy must cover at least one valid layer pair")
    if args.save_policy:
        policy.save(args.save_policy)
    layout = (config.num_attention_heads, config.num_key_value_heads, device)
    compact = CompactReuse(args.block_size, args.budget, args.local_blocks)
    plans = {
        "dense": None,
        "split_dense": ReusePlan(PHASE_ONE, *layout, recompute_targets=True),
        "structural": ReusePlan(PHASE_ONE, *layout),
        "compact_all_tiles": ReusePlan(PHASE_ONE, *layout, compact=CompactReuse(args.block_size, None)),
        "compact": ReusePlan(PHASE_ONE, *layout, compact=compact),
        "expanded": ReusePlan(expanded, *layout, compact=compact),
    }
    if args.fast_variants:
        fast = CompactReuse(args.block_size, args.budget, args.local_blocks,
                            routing="triton", packed_plan=True, query_tile=args.query_tile,
                            share_identical=True)
        plans = {
            key: plans[key] for key in ("dense", "structural", "compact", "expanded")
        }
        plans.update({
            "compact_tuned": ReusePlan(PHASE_ONE, *layout, compact=fast),
            "expanded_tuned": ReusePlan(expanded, *layout, compact=fast),
        })
    if getattr(args, "phase3", False):
        plans = _phase3_plans(args, layout, expanded)
    if not next(plan for plan in plans.values() if plan is not None and plan.compact is not None).compact_available:
        raise RuntimeError("the compact CUDA kernel is unavailable on this host")
    _progress(f"Selected {len(expanded)} expanded pairs and {sum(len(pair.target_heads) for pair in expanded)} heads")
    from .selective_q import selective_projection

    selective = [plan for name, plan in plans.items() if name.startswith("selective")]
    with torch.inference_mode(), selective_projection(model, selective) as packing:
        if getattr(args, "calibrate", False):
            calibration["phase3"], plans["calibrated"] = _calibrate_phase3(args, model, tokenizer, device, plans, hook)
        observations, profiles = _benchmark(args, model, tokenizer, device, plans, hook)
    dataset = {}
    if getattr(args, "qasper_archive", None):
        from .phase3_qasper import ARCHIVE_REVISION, MEMBER

        with args.qasper_archive.open("rb") as archive:
            dataset = {"source": "zai-org/LongBench", "archive_revision": ARCHIVE_REVISION,
                       "sha256": file_digest(archive, "sha256").hexdigest(), "member": MEMBER}
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(), "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "transformers": transformers.__version__, "triton": triton.__version__,
        "model": MODEL, "revision": REVISION, "weight_shard_hashes": _local_weight_hashes(args.model),
        "dtype": "bfloat16", "expanded_policy": policy.to_dict(), "calibration": calibration,
        "configuration": {key: value for key, value in vars(args).items() if not isinstance(value, Path)},
        "summary": _summary(observations, plans), "observations": observations,
        "profile_longest_prompt": profiles,
        **({"selective_projection_preparation": packing} if getattr(args, "phase3", False) else {}),
        **({"dataset": dataset} if dataset else {}),
    }


def main(*, phase3=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-policy", type=Path)
    parser.add_argument("--save-policy", type=Path)
    parser.add_argument("--calibration-cases", type=int, default=4)
    parser.add_argument("--inspection-tokens", type=int, default=192)
    parser.add_argument("--max-layer-distance", type=int, default=3)
    parser.add_argument("--live-donors", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--nmse", type=float, default=0.24)
    parser.add_argument("--assignment", choices=["one_to_one", "many_to_one"], default="many_to_one")
    parser.add_argument("--block-size", type=int, choices=[32, 64], default=64)
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--local-blocks", type=int, default=2)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--sections", type=int, default=72)
    parser.add_argument("--max-tokens", type=int, default=6144)
    parser.add_argument("--longest-cases", type=int, default=0,
                        help="evaluate only this many of the longest primary prompts (0 evaluates the full suite)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query-tile", type=int, choices=[32, 64])
    parser.add_argument("--fast-variants", action="store_true")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--continuation-tokens", type=int, default=64 if phase3 else 48)
    parser.add_argument("--generation-limit", type=int, default=256 if phase3 else 128)
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--correction-study-only", action="store_true")
    parser.add_argument("--no-profile", action="store_true")
    if phase3:
        parser.add_argument("--expanded-coverage", action="store_true")
        parser.add_argument("--controls-only", action="store_true")
        parser.add_argument("--original-workloads", action="store_true")
        parser.add_argument("--calibrate", action="store_true")
        parser.add_argument("--broad-sparse", action="store_true")
        parser.add_argument("--distant-only", action="store_true")
        parser.add_argument("--qasper-archive", type=Path)
    parser.set_defaults(sdpa_mode="cudnn", phase3=phase3)
    args = parser.parse_args()
    if (min(args.repetitions, args.continuation_tokens, args.generation_limit, args.calibration_cases) < 1
            or args.longest_cases < 0):
        parser.error("repetitions, calibration cases and continuation/generation limits must be positive")
    if phase3 and args.distant_only and args.original_workloads:
        parser.error("--distant-only requires Phase III workloads")
    if phase3 and args.distant_only and args.qasper_archive:
        parser.error("--distant-only and --qasper-archive select different evaluation sets")
    result = run(args)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
