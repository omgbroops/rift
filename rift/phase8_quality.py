"""Score full-vocabulary likelihoods and generation against frozen BF16 references."""

import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

from .dense_ffn import fork_full_attention_cache
from .ffn_runtime import install_ffn
from .llama_native import NativeWorker
from .phase2_experiment import _forced, _generate
from .phase5_analysis import domain, load_model, provenance
from .phase6_dense import quality_summary, save
from .phase7_quant import prefill
from .phase8_data import PRACTICAL, SPLITS, STRICT, arguments, frozen
from .phase8_quantize import hash_file
from .reuse_experiment import _dispatch


def log_softmax(logits):
    centered = logits.astype(np.float32, copy=False) - logits.max(axis=-1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=-1, keepdims=True))


def likelihood(candidate, teacher, reference):
    if candidate.shape != teacher.shape or candidate.ndim != 2 or candidate.shape[0] != len(reference):
        raise ValueError("logits must cover the same token positions and full vocabulary")
    trial, base = log_softmax(candidate), log_softmax(teacher)
    token_kl = (np.exp(base) * (base - trial)).sum(axis=-1).clip(min=0)
    rows = np.arange(len(reference))
    nll = -trial[rows, reference]
    delta = nll + base[rows, reference]
    return {"forced_kl": float(token_kl.mean()), "first_kl": float(token_kl[0]),
            "nll": float(nll.mean()), "nll_delta": float(delta.mean()),
            "token_kl": token_kl.tolist(), "token_nll": nll.tolist(), "token_nll_delta": delta.tolist(),
            "max_abs_logit_delta": float(np.abs(candidate - teacher).max())}


def score(case, text):
    result = case.score(text)
    if case.kind == "retrieval" and case.case_id.startswith("phase8/"):
        result["contains_reference"] = case.expected.casefold() in text.casefold()
    return result


def generation_cap(case):
    return min(case.max_new_tokens, 64 if case.kind in ("summary", "long_form") else 40)


def baseline_path(directory, split, index):
    return directory / f"{split}-{index:03d}.npy"


@torch.inference_mode()
def torch_reference(args, tokenizer, cases, tokens):
    model = load_model(args.model)
    started = perf_counter()
    report = {"provenance": provenance(args.model), "split": args.split, "rows": []}
    repeated_domains = set()
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        for index, case in enumerate(cases):
            ids = torch.tensor([tokens[case.case_id]["prompt"]], device="cuda")
            ref = torch.tensor([tokens[case.case_id]["reference"]], device="cuda")
            fresh = prefill(model, ids)
            fork = CausalLMOutputWithPast(logits=fresh.logits,
                                          past_key_values=fork_full_attention_cache(fresh.past_key_values))
            logits = _forced(model, ids, None, ref, prefilled=fork)[0].cpu().numpy()
            np.save(baseline_path(args.references, args.split, index), logits, allow_pickle=False)
            text, _ = _generate(model, tokenizer, ids, None, generation_cap(case), prefilled=fresh)
            row = {"id": case.case_id, "domain": domain(case), "input_tokens": ids.size(1),
                   "quality": {"dense": {**likelihood(logits, logits, ref[0].tolist()),
                                          "answer": text, "score": score(case, text)}}}
            if args.repeat and row["domain"] not in repeated_domains:
                repeated_domains.add(row["domain"])
                fresh_repeat = prefill(model, ids)
                fork_repeat = CausalLMOutputWithPast(logits=fresh_repeat.logits,
                    past_key_values=fork_full_attention_cache(fresh_repeat.past_key_values))
                output = _forced(model, ids, None, ref, prefilled=fork_repeat)[0].cpu().numpy()
                other, _ = _generate(model, tokenizer, ids, None, generation_cap(case), prefilled=fresh_repeat)
                row["native_repeat"] = {**likelihood(output, logits, ref[0].tolist()), "answer": other,
                                        "changed": other != text}
            report["rows"].append(row)
    report["elapsed_seconds"] = perf_counter() - started
    return report


def decision(rows):
    strict = quality_summary(rows, "dense", STRICT)["candidate"]
    practical = quality_summary(rows, "dense", {k: PRACTICAL[k] for k in STRICT})["candidate"]
    domain_f1 = {}
    for item in rows:
        values = item["quality"]
        if "answer_f1" in values["dense"]["score"]:
            domain_f1.setdefault(item["domain"], []).append(
                values["dense"]["score"]["answer_f1"] - values["candidate"]["score"]["answer_f1"])
    drops = {key: sum(values) / len(values) for key, values in domain_f1.items()}
    passed = (not practical["over_budget"] and not practical["lost_dense_correct"]
              and all(x <= PRACTICAL["max_mean_domain_f1_drop"] for x in drops.values()))
    return {"strict": strict, "practical": practical, "mean_f1_drop": drops, "practical_pass": passed}


def gguf_quality(args, tokenizer, cases, tokens, *, engine=None):
    teacher = json.loads(args.teacher.read_text(encoding="utf-8"))
    rows = teacher["rows"]
    if teacher["split"] != args.split or [r["id"] for r in rows] != [c.case_id for c in cases]:
        raise ValueError("reference and candidate must use the same frozen split")
    scope = nullcontext(engine) if engine is not None else NativeWorker(args.binary_dir, args.gguf, cuda_dir=args.cuda_dir)
    with scope as engine:
        for index, (row, case) in enumerate(zip(rows, cases, strict=True)):
            prompt = tokens[case.case_id]["prompt"]
            reference = tokens[case.case_id]["reference"]
            expected = np.load(baseline_path(args.references, args.split, index), allow_pickle=False)
            logits = engine.forced(prompt, reference)
            generated = engine.request(prompt, generation_cap(case), stop=True)["tokens"]
            text = tokenizer.decode(generated, skip_special_tokens=True).strip()
            row["quality"]["candidate"] = {**likelihood(logits, expected, reference), "answer": text,
                                           "score": score(case, text), "generated_ids": generated}
            if args.llama_references:
                path = baseline_path(args.llama_references, args.split, index)
                if args.store_llama_reference:
                    np.save(path, logits, allow_pickle=False)
                else:
                    row["relative_to_llama_bf16"] = likelihood(logits, np.load(path, allow_pickle=False), reference)
        return {"split": args.split, "model_sha256": hash_file(args.gguf), "cache_dtype": "bf16",
                "setup_ms": engine.setup_ms, "rows": rows, **decision(rows)}


@torch.inference_mode()
def graph_quality(args, tokenizer, cases, tokens):
    from .phase8_graph import StaticDecoder

    teacher = json.loads(args.teacher.read_text(encoding="utf-8"))
    rows = teacher["rows"]
    if teacher["split"] != args.split or [r["id"] for r in rows] != [c.case_id for c in cases]:
        raise ValueError("reference and candidate must use the same frozen split")
    model = load_model(args.model)
    capacity = max(len(tokens[case.case_id]["prompt"]) +
                   max(generation_cap(case), len(tokens[case.case_id]["reference"])) for case in cases)
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        decoder = StaticDecoder(model, capacity)
        for index, (row, case) in enumerate(zip(rows, cases, strict=True)):
            prompt = tokens[case.case_id]["prompt"]
            reference = tokens[case.case_id]["reference"]
            ids = torch.tensor([prompt], device="cuda")
            refs = torch.tensor([reference], device="cuda")
            graph_start = prefill(model, ids)
            decoder.initialize(graph_start.past_key_values, len(prompt), refs[:, :1])
            graph_rows = [graph_start.logits[:, -1].float().clone()]
            del graph_start
            native = prefill(model, ids)
            native_rows = [native.logits[:, -1].float()]
            hidden_errors = []
            for step in range(len(reference) - 1):
                current = refs[:, step:step + 1]
                decoder.token.copy_(current)
                graph_logits, graph_hidden = decoder.advance()
                graph_rows.append(graph_logits[:, -1].float().clone())
                result = model(input_ids=current, past_key_values=native.past_key_values, use_cache=True,
                               logits_to_keep=1, output_hidden_states=True)
                native_rows.append(result.logits[:, -1].float())
                expected = result.hidden_states[-1].float()
                hidden_errors.append((graph_hidden.float() - expected).square().mean() /
                                     expected.square().mean().clamp_min(1e-20))
            if decoder.position.item() != native.past_key_values.get_seq_length():
                raise RuntimeError("graph and native decode advanced different cache positions")
            del native
            actual = torch.cat(graph_rows).cpu().numpy()
            sequential = torch.cat(native_rows).cpu().numpy()
            expected = np.load(baseline_path(args.references, args.split, index), allow_pickle=False)
            generated = decoder.request(ids, generation_cap(case), stop=True)["tokens"]
            text = tokenizer.decode(generated, skip_special_tokens=True).strip()
            row["quality"]["candidate"] = {**likelihood(actual, expected, reference), "answer": text,
                                           "score": score(case, text), "generated_ids": generated}
            if hidden_errors:
                row["quality"]["candidate"]["last_hidden_nmse"] = hidden_errors[-1].item()
                row["worst_step_hidden_nmse"] = torch.stack(hidden_errors).max().item()
            row["relative_to_native_sequential"] = likelihood(actual, sequential, reference)
    return {"split": args.split, "cache_dtype": "bf16", "rows": rows, **decision(rows)}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--binary-dir", type=Path)
    parser.add_argument("--cuda-dir", type=Path)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--llama-references", type=Path)
    parser.add_argument("--store-llama-reference", action="store_true")
    args = parser.parse_args()
    tokenizer, cases, tokens = frozen(args)
    args.references.mkdir(parents=True, exist_ok=True)
    if args.gguf and not (args.teacher and args.binary_dir and args.cuda_dir):
        parser.error("GGUF evaluation requires --teacher, --binary-dir and --cuda-dir")
    if args.graph and (not args.teacher or args.gguf):
        parser.error("graph evaluation requires --teacher and uses the original checkpoint")
    if args.store_llama_reference and not (args.llama_references and args.gguf):
        parser.error("--store-llama-reference requires --llama-references and --gguf")
    if args.llama_references:
        args.llama_references.mkdir(parents=True, exist_ok=True)
    run = gguf_quality if args.gguf else graph_quality if args.graph else torch_reference
    save(args.output, run(args, tokenizer, cases[args.split], tokens))
