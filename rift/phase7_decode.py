"""Benchmark single-GPU verification economics and matched fixed-work requests."""

from contextlib import nullcontext
from hashlib import file_digest
import json
from pathlib import Path
import random
from statistics import mean, median
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .ffn_runtime import install_ffn, prefill_ffn
from .mixed_precision import MixedPlan
from .phase2_experiment import _paired_estimate
from .phase5_analysis import domain, load_model, provenance
from .phase6_dense import save
from .phase7_quant import BASE, prefill, precision_for
from .phase7_workloads import SEED, SHAPES, arguments, frozen_workloads, request_ids
from .reuse_experiment import _dispatch, _timed_prefill, _tokenize
from .speculative import ModelDraft, PromptLookup, generate, native_generate


DRAFT_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
LOOKAHEAD = (2, 4, 6, 8)


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def tokenizer_compatibility(target, draft, target_model, draft_model):
    target_vocab = target.get_vocab()
    draft_vocab = draft.get_vocab()
    same_ids = target_vocab == draft_vocab and target.all_special_ids == draft.all_special_ids
    same_width = target_model.config.vocab_size == draft_model.config.vocab_size
    if not same_ids or not same_width:
        raise ValueError("model drafting requires identical token IDs and logits width")
    return {"same_token_ids": same_ids, "same_logits_width": same_width, "token_ids": len(target_vocab),
            "logits_width": target_model.config.vocab_size}


def request(model, ids, limit, *, method="dense", draft=None, plan=None, stops=()):
    context = nullcontext() if plan is None else plan.activate()
    with context:
        forward = lambda tokens: prefill(model, tokens)
        if method in ("dense", "mixed") and not stops:
            row = native_generate(model, ids, forward, limit)
        else:
            parts = method.split("_")
            if parts[0] == "lookup":
                proposer = PromptLookup()
            elif parts[0] == "draft":
                proposer = ModelDraft(draft, ids)
            else:
                proposer = None
            row = generate(model, ids, forward, limit, drafter=proposer,
                           proposal_length=int(parts[-1]) if proposer else 0, stops=stops)
    expected = ids.size(1) + len(row["tokens"]) - 1
    if row["cache_tokens"] != expected:
        raise RuntimeError(f"cache rollback failed for {method}: {row['cache_tokens']} != {expected}")
    row["prefill_tok_s"] = ids.size(1) * 1000 / row["prefill_ms"]
    row["request_tok_s"] = len(row["tokens"]) * 1000 / row["request_ms"]
    row["decode_tok_s"] = (len(row["tokens"]) - 1) * 1000 / row["decode_ms"]
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    row["first_eos"] = next((i for i, token in enumerate(row["tokens"]) if token in eos), None)
    if row.get("proposed"):
        row["acceptance"] = row["accepted"] / row["proposed"]
        row["mean_prefix"] = mean(row["prefix_lengths"])
        row["tokens_per_target_forward"] = (len(row["tokens"]) - 1) / row["forwards"]
        row["draft_ms_per_proposed"] = row["draft_ms"] / row["proposed"]
        row["verify_ms_per_forward"] = row["target_verify_ms"] / row["forwards"]
    return row


def counterbalance(model, cases, methods, draft=None, plans=None, *, repeats, warm_full=False):
    rng = random.Random(SEED)
    names = list(methods)
    rows = []
    for name, ids, limit in cases:
        trials = {method: [] for method in names}
        orders = []
        for i in range(-1, repeats):
            rng.shuffle(names)
            if i >= 0:
                orders.append(names.copy())
            for method in names:
                plan = plans.get(method) if plans else None
                if plan is None and plans and method != "dense":
                    raise ValueError(f"missing plan {method}")
                trial = request(model, ids, limit if i >= 0 or warm_full else min(8, limit),
                                method="mixed" if plan else method, draft=draft, plan=plan)
                if i >= 0:
                    trials[method].append(trial)
        for method in names:
            for base, arm in zip(trials["dense"], trials[method], strict=True):
                arm["first_token_difference_vs_paired_dense"] = first_difference(base["tokens"], arm["tokens"])
        rows.append({"name": name, "input_tokens": ids.size(1), "output_tokens": limit,
                     "trials": trials, "orders": orders, "warmup_output_tokens": limit if warm_full else min(8, limit),
                     "native_repeat_first_difference": first_difference(trials["dense"][0]["tokens"],
                                                                         trials["dense"][-1]["tokens"])})
        print(name, {method: round(median(row["decode_tok_s"] for row in t), 1)
                     for method, t in trials.items()}, flush=True)
    return rows


def summarize(rows):
    result = {}
    for method in rows[0]["trials"]:
        pairs = [(r["trials"]["dense"], r["trials"][method]) for r in rows]
        result[method] = {key: _paired_estimate(pairs, key) for key in ("prefill_ms", "ttft_ms", "decode_ms", "request_ms")}
        result[method].update({"median_decode_tok_s": median(t["decode_tok_s"] for _, ts in pairs for t in ts),
                               "changed_sequences": sum(t["first_token_difference_vs_paired_dense"] is not None
                                                        for _, ts in pairs for t in ts)})
    return result


def validation(model, tokenizer, group, methods, draft):
    # One independently reserved case per domain, with a natural stopping rule.
    names = set()
    rows = []
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    for case in group:
        key = domain(case)
        if key in names:
            continue
        names.add(key)
        ids = _tokenize(tokenizer, case.prompt, "cuda")
        cap = min(case.max_new_tokens, 24)
        arms = {}
        for method in ("dense", *methods):
            row = request(model, ids, cap, method=method, draft=draft, stops=eos)
            answer = tokenizer.decode(row["tokens"], skip_special_tokens=True).strip()
            arms[method] = {"tokens": row["tokens"], "answer": answer, "score": case.score(answer),
                            "first_difference": first_difference(arms["dense"]["tokens"], row["tokens"])
                            if method != "dense" else None}
        rows.append({"id": case.case_id, "domain": key, "arms": arms})
    return rows


def native_reference_audit(model, tokenizer):
    """Compare the Phase VI fixed-token loop and the Phase VII device-argmax loop."""
    rows = []
    rng = random.Random(SEED)
    for size in (512, 4096, 8192):
        ids = request_ids(tokenizer, size).cuda()
        forced = ids[:, :8].contiguous().split(1, dim=1)
        order = ["fixed_phase6", "greedy_phase7"]
        trials = []
        for step in range(-1, 3):
            rng.shuffle(order)
            row = {}
            for mode in order:
                if mode == "fixed_phase6":
                    with prefill_ffn(BASE):
                        row[mode] = _timed_prefill(model, ids, None, measure_first_token=True, fixed_continuation=forced)
                else:
                    row[mode] = request(model, ids, 9)
            if step >= 0:
                trials.append(row)
        rows.append({"input_tokens": size, "trials": trials})
    return rows


@torch.inference_mode()
def run(args):
    tokenizer, groups = frozen_workloads(args)
    model = load_model(args.model)
    report = {"provenance": provenance(args.model), "target_bytes": sum(p.nbytes for p in model.parameters())}
    cases = [(f"request-{n}-{k}", request_ids(tokenizer, n).cuda(), k) for n, k in SHAPES]
    cases += [(f"sustained-512-{k}", request_ids(tokenizer, 512).cuda(), k) for k in (32, 256, 512)]
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        if args.reference_audit:
            report["reference_audit"] = native_reference_audit(model, tokenizer)
            return report
        if args.quant_development:
            dev = json.loads(args.quant_development.read_text(encoding="utf-8"))
            heldout = json.loads(args.quant_heldout.read_text(encoding="utf-8"))
            peaks = {name: torch.tensor(v, device="cuda") for name, v in dev["calibration"]["peaks"].items()}
            report["mixed"] = {}
            # Carry forward the fastest prefill control in each format family.
            groups = ([name for name in heldout["arms"] if "fp8" in name],
                      [name for name in heldout["arms"] if name.startswith("nvfp4")])
            names = [max(family, key=lambda n: heldout["arms"][n]["prefill_speedup"]["median"])
                     for family in groups if family]
            if heldout["selected"] != "dense" and heldout["selected"] not in names:
                names.append(heldout["selected"])
            for name in names:
                plan = MixedPlan(model, lambda key: precision_for(name, key), peaks)
                # These are diagnostic controls after the quality gate. Probe the
                # fastest FP4 path on the full request grid and FP8 at both ends.
                selected_cases = cases[:len(SHAPES)] if name.startswith("nvfp4") else [cases[0], cases[len(SHAPES) - 1]]
                rows = counterbalance(model, selected_cases, ("dense", name), plans={name: plan},
                                      repeats=args.repeats, warm_full=True)
                report["mixed"][name] = {"rows": rows, "summary": summarize(rows), "packed_bytes": plan.nbytes}
                del plan
                torch.cuda.empty_cache()
                save(args.output.with_suffix(".partial.json"), report)
            return report
        draft = AutoModelForCausalLM.from_pretrained(args.draft, revision=DRAFT_REVISION, local_files_only=True,
                                                    dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        draft_tok = AutoTokenizer.from_pretrained(args.draft, local_files_only=True)
        report["draft"] = {"revision": DRAFT_REVISION, "bytes": sum(p.nbytes for p in draft.parameters()),
                           **tokenizer_compatibility(tokenizer, draft_tok, model, draft)}
        for key, path in (("target_tokenizer_sha256", Path(args.model) / "tokenizer.json"),
                          ("draft_tokenizer_sha256", Path(args.draft) / "tokenizer.json"),
                          ("draft_weights_sha256", Path(args.draft) / "model.safetensors")):
            with path.open("rb") as stream:
                report["draft"][key] = file_digest(stream, "sha256").hexdigest()
        copy_text = "\n".join(f"Record {i:03d}. North station passed inspection. The courier returns at nine." for i in range(60))
        copy_ids = _tokenize(tokenizer, f"Copy these records verbatim, starting with Record 000.\n\n{copy_text}", "cuda")
        pilot_cases = [("brief", request_ids(tokenizer, 512, variation=7).cuda(), 48), ("copy", copy_ids, 48)]
        arms = ["dense", *(f"{kind}_{k}" for kind in ("lookup", "draft") for k in LOOKAHEAD)]
        report["pilot"] = counterbalance(model, pilot_cases, arms, draft, repeats=2)
        report["pilot_summary"] = summarize(report["pilot"])
        chosen = [max((f"{kind}_{k}" for k in LOOKAHEAD), key=lambda name: report["pilot_summary"][name]["decode_ms"]["median"])
                  for kind in ("lookup", "draft")]
        report["frozen_proposals"] = chosen
        save(args.output.with_suffix(".partial.json"), report)
        report["rows"] = counterbalance(model, cases, ("dense", *chosen), draft, repeats=args.repeats)
        report["summary"] = summarize(report["rows"])
        report["heldout_quality"] = validation(model, tokenizer, groups["heldout"], chosen, draft)
    return report


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--draft")
    parser.add_argument("--quant-development", type=Path)
    parser.add_argument("--quant-heldout", type=Path)
    parser.add_argument("--reference-audit", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not (args.draft or args.reference_audit or (args.quant_development and args.quant_heldout)):
        parser.error("supply the pinned draft, both quantization reports, or --reference-audit")
    save(args.output, run(args))
    args.output.with_suffix(".partial.json").unlink(missing_ok=True)
