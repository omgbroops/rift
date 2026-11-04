"""Benchmark dense and modified Qwen2 transformer attention on fresh prompts."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
import socket
from statistics import median
import sys
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .cross_layer import HeadPair, ReusePlan, fresh_prefill, install_attention
from .reuse_calibration import choose_pairs, fit_corrections, inspect_model, validate_corrections
from .reuse_workloads import build_reuse_workloads


MODEL = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _local_weight_hashes(model: str) -> dict[str, str]:
    directory = Path(model)
    if not directory.is_dir():
        return {}
    result = {}
    for path in sorted(directory.glob("model*.safetensors")):
        with path.open("rb") as handle:
            result[path.name] = file_digest(handle, "sha256").hexdigest()
    return result


def _tokenize(tokenizer, text: str, device: torch.device) -> torch.Tensor:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
    )
    return tokenizer.encode(rendered, add_special_tokens=False, return_tensors="pt").to(device)


def _forward(model, tokens, plan):
    if plan is None:
        return model(input_ids=tokens, use_cache=True, logits_to_keep=1), None
    with fresh_prefill(plan) as state:
        result = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
    expected = 0 if plan.compact is not None and tokens.shape[-1] < plan.compact.min_tokens else len(plan.targets)
    if state.targets_executed != expected:
        raise RuntimeError("configured reuse targets did not execute")
    return result, state


def _timed_prefill(model, tokens, plan, *, measure_first_token: bool = False, fixed_continuation=()) -> dict:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin = perf_counter()
    start.record()
    result, state = _forward(model, tokens, plan)
    end.record()
    torch.cuda.synchronize()
    wall_ms = 1000 * (perf_counter() - begin)
    peak = torch.cuda.max_memory_allocated()
    first_token = int(result.logits[:, -1].argmax(-1).item()) if measure_first_token else None
    ttft_ms = 1000 * (perf_counter() - begin) if measure_first_token else None
    cache_tokens = int(result.past_key_values.get_seq_length())
    if cache_tokens != tokens.shape[-1]:
        raise RuntimeError("prefill did not populate a full-length decode cache")
    request = {}
    if fixed_continuation:
        cache = result.past_key_values
        decode_begin = perf_counter()
        for token in fixed_continuation:
            model(input_ids=token, use_cache=True, past_key_values=cache, logits_to_keep=1)
        torch.cuda.synchronize()
        decode_end = perf_counter()
        if cache.get_seq_length() != cache_tokens + len(fixed_continuation):
            raise RuntimeError("fixed continuation did not advance the native cache")
        request = {"fixed_decode_tokens": len(fixed_continuation),
                   "fixed_decode_wall_ms": 1000 * (decode_end - decode_begin),
                   "prefill_plus_decode_wall_ms": 1000 * (decode_end - begin)}
    return {
        "wall_ms": wall_ms,
        "cuda_ms": start.elapsed_time(end),
        "peak_allocated_bytes": peak,
        "peak_above_start_bytes": peak - allocated,
        "cache_tokens": cache_tokens,
        "reused_heads": 0 if state is None else state.reused_heads,
        "full_width_causal_qk_macs_omitted": 0 if state is None else state.dense_qk_macs_omitted,
        **request,
        **({
            "first_token": first_token,
            "first_token_wall_ms": ttft_ms,
            "replayed_qk_macs_upper_bound": 0 if state is None else state.replayed_qk_macs_upper_bound,
        } if measure_first_token else {}),
    }


def _quality(model, tokenizer, tokens, plan, max_new_tokens):
    result, _ = _forward(model, tokens, plan)
    first = result.logits[0, -1].float()
    decoded = []
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    for i in range(max_new_tokens):
        token = result.logits[:, -1, :].argmax(-1, keepdim=True)
        token_id = int(token.item())
        if token_id in eos_ids:
            break
        decoded.append(token_id)
        if i + 1 < max_new_tokens:
            result = model(
                input_ids=token, use_cache=True, past_key_values=result.past_key_values,
                logits_to_keep=1,
            )
    return tokenizer.decode(decoded, skip_special_tokens=True).strip(), first


def _profile_dispatch(model, tokens, plan):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        _forward(model, tokens, plan)
        torch.cuda.synchronize()
    return {
        row.key: row.count for row in profile.key_averages()
        if "scaled_dot_product" in row.key or row.key in {
            "aten::baddbmm", "aten::bmm", "aten::_softmax", "aten::addcmul_",
        }
    }


def _dispatch(mode: str, args):
    if mode == "dense_default" or args.sdpa_mode == "default":
        return nullcontext()
    return sdpa_kernel(
        [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
        set_priority=True,
    )


def _evaluate(model, tokenizer, plans, cases, args, hook):
    cases_report = []
    profiles = {}
    rng = random.Random(args.seed)
    for case, tokens in cases:
        modes = list(plans)
        rows = {mode: [] for mode in modes}
        for mode in modes:
            model.set_attn_implementation("sdpa" if plans[mode] is None else hook)
            with _dispatch(mode, args):
                _forward(model, tokens, plans[mode])
                torch.cuda.synchronize()
        for _ in range(args.repetitions):
            rng.shuffle(modes)
            for mode in modes:
                model.set_attn_implementation("sdpa" if plans[mode] is None else hook)
                with _dispatch(mode, args):
                    rows[mode].append(_timed_prefill(model, tokens, plans[mode]))

        variants = {}
        dense_logprob = None
        for mode, plan in plans.items():
            model.set_attn_implementation("sdpa" if plan is None else hook)
            with _dispatch(mode, args):
                answer, logits = _quality(model, tokenizer, tokens, plan, args.max_new_tokens)
                if not cases_report and not args.no_profile:
                    profiles[mode] = _profile_dispatch(model, tokens, plan)
            logprob = logits.log_softmax(dim=-1)
            if dense_logprob is None:
                dense_logprob = logprob
            variants[mode] = {
                "answer": answer,
                "exact_match": answer == case.expected,
                "first_token_matches_dense": bool(logprob.argmax() == dense_logprob.argmax()),
                "first_token_kl_from_dense": float(F.kl_div(
                    logprob, dense_logprob, reduction="sum", log_target=True,
                ).clamp_min(0)),
                "prefill": rows[mode],
            }
        cases_report.append({
            "case_id": case.case_id,
            "kind": case.kind,
            "prompt_sha256": sha256(case.prompt.encode()).hexdigest(),
            "tokens": tokens.shape[-1],
            "expected": case.expected,
            "variants": variants,
        })
        _progress(f"{case.case_id} ({tokens.shape[-1]} tokens): " + ", ".join(
            f"{mode}={median(row['wall_ms'] for row in rows[mode]):.1f} ms"
            for mode in plans
        ))
    return cases_report, profiles


def summarize(cases: list[dict]) -> dict:
    summary = {}
    for mode in cases[0]["variants"]:
        measurements = [(case["variants"]["dense"], case["variants"][mode]) for case in cases]
        summary[mode] = {
            "exact_matches": sum(candidate["exact_match"] for _, candidate in measurements),
            "cases": len(cases),
            "same_answer_as_dense": sum(dense["answer"] == candidate["answer"] for dense, candidate in measurements),
            "first_token_matches_dense": sum(candidate["first_token_matches_dense"] for _, candidate in measurements),
            "median_first_token_kl": median(candidate["first_token_kl_from_dense"] for _, candidate in measurements),
            "median_paired_wall_speedup": median(
                median(row["wall_ms"] for row in dense["prefill"]) /
                median(row["wall_ms"] for row in candidate["prefill"])
                for dense, candidate in measurements
            ),
            "median_paired_cuda_speedup": median(
                median(row["cuda_ms"] for row in dense["prefill"]) /
                median(row["cuda_ms"] for row in candidate["prefill"])
                for dense, candidate in measurements
            ),
            "max_peak_above_start_bytes": max(
                row["peak_above_start_bytes"] for _, candidate in measurements for row in candidate["prefill"]
            ),
        }
    return summary


def run(args) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("this experiment requires a CUDA device")
    device = torch.device("cuda", 0)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=args.local_files_only)
    hook = install_attention()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, local_files_only=args.local_files_only,
        dtype=torch.bfloat16, attn_implementation=hook, use_safetensors=True,
    ).to(device).eval()
    config = model.config
    if config.model_type != "qwen2" or any(kind != "full_attention" for kind in config.layer_types):
        raise ValueError("expected a Qwen2 checkpoint with only full-attention layers")
    _progress(f"Loaded {config.num_hidden_layers} full-attention layers on {torch.cuda.get_device_name(device)}")
    calibration = build_reuse_workloads(split="calibration", rows=16, count=args.calibration_cases, seed=args.seed)
    eval_cases = build_reuse_workloads(split="evaluation", rows=args.rows, count=args.evaluation_cases, seed=args.seed)
    calibration_ids = [_tokenize(tokenizer, case.prompt, device)[:, :args.inspection_tokens].contiguous()
                       for case in calibration]
    eval_ids = [(case, _tokenize(tokenizer, case.prompt, device)) for case in eval_cases]
    if any(tokens.shape[-1] > args.max_prompt_tokens for _, tokens in eval_ids):
        raise ValueError("a held-out prompt exceeds --max-prompt-tokens. Use fewer --rows.")
    validation_ids = [tokens[:, :args.inspection_tokens].contiguous() for _, tokens in eval_ids]
    calibration_stats = inspect_model(model, calibration_ids)
    pairs, rowwise, selection = choose_pairs(
        calibration_stats, max_pairs=args.pairs, heads_per_pair=args.heads_per_pair,
        nmse_gate=args.nmse_gate, first_source=args.first_source,
    )
    _progress(f"Frozen {len(pairs)} layer pairs covering {sum(len(pair.target_heads) for pair in pairs)} target heads")
    corrections = fit_corrections(model, calibration_ids, pairs, rank=args.rank, steps=args.fit_steps)
    validation_stats = inspect_model(model, validation_ids)
    correction_validation = validate_corrections(model, validation_ids, pairs, corrections)
    for row in selection:
        index_pair = {**row["pair"], "source_heads": row["pair"]["target_heads"]}
        for name, pair in (("structural", row["pair"]), ("rowwise", row["rowwise"]), ("index", index_pair)):
            nmse = validation_stats["pairs_by_target_layer"][pair["target_layer"]]["output_nmse"]
            errors = [nmse[s][t] for s, t in zip(pair["source_heads"], pair["target_heads"], strict=True)]
            row[f"{name}_validation_output_nmse"] = errors
            row[f"{name}_validation_gate_passes"] = [error <= args.nmse_gate for error in errors]
        correction = corrections[row["pair"]["target_layer"]]
        row["learned_calibration_centered_logit_nmse"] = correction.calibration_nmse.tolist()
        row["learned_donor_gain"] = correction.donor_gain.tolist()
        row["held_out_correction_comparison"] = correction_validation[row["pair"]["target_layer"]]
    layout = (config.num_attention_heads, config.num_key_value_heads, device)
    index = tuple(
        HeadPair(pair.source_layer, pair.target_layer, pair.target_heads, pair.target_heads)
        for pair in pairs
    )
    dense_modes = {"dense": None}
    if args.sdpa_mode == "cudnn":
        dense_modes["dense_default"] = None
    plans = {
        **dense_modes,
        "split_dense": ReusePlan(pairs, *layout, recompute_targets=True),
        "structural": ReusePlan(pairs, *layout),
        "rowwise": ReusePlan(rowwise, *layout),
        "index": ReusePlan(index, *layout),
        "learned": ReusePlan(pairs, *layout, corrections),
    }
    with torch.inference_mode():
        observations, profiles = _evaluate(model, tokenizer, plans, eval_ids, args, hook)
    return {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(device),
        "capability": torch.cuda.get_device_capability(device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "model": args.model_id,
        "revision": args.revision,
        "checkpoint_commit_reported_by_transformers": getattr(config, "_commit_hash", None),
        "weights": {"format": "safetensors", "local_shard_sha256": _local_weight_hashes(args.model)},
        "dtype": "bfloat16",
        "layers": config.num_hidden_layers,
        "query_heads": config.num_attention_heads,
        "kv_heads": config.num_key_value_heads,
        "config": {key: value for key, value in vars(args).items() if key not in {"output", "model"}},
        "selection": selection,
        "calibration_inspection": calibration_stats,
        "held_out_inspection": validation_stats,
        "first_case_attention_dispatch_counts": profiles,
        "summary": summarize(observations),
        "fresh_prompt_observations": observations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL, help="Hub model or pinned local snapshot directory")
    parser.add_argument("--model-id", default=MODEL, help="checkpoint provenance label for a local snapshot")
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--calibration-cases", type=int, default=6)
    parser.add_argument("--evaluation-cases", type=int, default=6)
    parser.add_argument("--inspection-tokens", type=int, default=192)
    parser.add_argument("--rows", type=int, default=72)
    parser.add_argument("--max-prompt-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--heads-per-pair", type=int, default=4)
    parser.add_argument("--first-source", type=int, default=4)
    parser.add_argument("--nmse-gate", type=float, default=0.35)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--fit-steps", type=int, default=80)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sdpa-mode", choices=("cudnn", "default"), default="cudnn",
                        help="prefer cuDNN in all arms, or leave PyTorch's dispatcher unchanged")
    parser.add_argument("--no-profile", action="store_true")
    args = parser.parse_args()
    positive = (
        args.calibration_cases, args.evaluation_cases, args.max_new_tokens, args.pairs,
        args.heads_per_pair, args.rank, args.fit_steps, args.repetitions, args.max_prompt_tokens,
    )
    if min(positive) < 1 or args.inspection_tokens < 2 or args.first_source < 0 or not 0 < args.nmse_gate <= 1:
        parser.error("invalid calibration, selection, or workload parameters")
    report = run(args)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
