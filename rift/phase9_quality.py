"""Score frozen Phase IX tasks and full-vocabulary forced continuations."""

from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .ffn_runtime import install_ffn
from .llama_native import NativeWorker
from .phase5_analysis import domain, load_model, provenance
from .phase7_quant import prefill
from .phase8_eval_suite import read_gzip, save_gzip
from .phase8_quality import baseline_path, decision, likelihood
from .phase8_quantize import hash_file
from .phase9_code_grade import verify_sandbox
from .phase9_data import MathCase, SPLITS, arguments, frozen
from .phase9_parity import rows, stock
from .phase9_q8 import torch_greedy
from .reuse_experiment import _dispatch


def task_domain(case):
    source = case.case_id.split("/", 1)[0]
    return source if source in ("gsm8k", "HumanEval") else domain(case)


def answer(tokenizer, case, tokens, stop_ids):
    text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    result = case.score(text)
    if case.kind == "retrieval" and case.case_id.startswith("phase9/"):
        result["contains_reference"] = case.expected.casefold() in text.casefold()
    result.setdefault("completed", bool(text))
    return {"answer": text, "score": result, "generated_ids": tokens,
            "finish_reason": "eos" if tokens and tokens[-1] in stop_ids else "length"}


def first_change(base, actual):
    for step, (x, y) in enumerate(zip(base, actual)):
        if x != y:
            return {"step": step, "reference_token": x, "candidate_token": y}
    return {"step": min(len(base), len(actual)), "different_stop": True} if len(base) != len(actual) else None


def summarize(items):
    summary = decision(items)
    values = [row["quality"]["candidate"] for row in items]
    summary["strict_pass"] = not (summary["strict"]["over_budget"] or summary["strict"]["lost_dense_correct"])
    summary["p95_kl"] = float(np.quantile([v["forced_kl"] for v in values], .95))
    summary["p95_nll_delta"] = float(np.quantile([v["nll_delta"] for v in values], .95))
    summary["completed"] = sum(value["score"]["completed"] for value in values)
    summary["generated_tokens"] = sum(len(value["generated_ids"]) for value in values)
    return summary


def authorize_holdout(args, digest):
    if "heldout" not in args.splits:
        return
    if args.backend == "torch":
        return
    if not args.reservation:
        raise ValueError("candidate held-out evaluation requires a frozen reservation")
    policy = json.loads(args.reservation.read_text(encoding="utf-8"))
    if policy["manifest_sha256"] != hash_file(args.manifest):
        raise ValueError("candidate reservation refers to a different held-out dataset")
    if any(hash_file(Path(name)) != fingerprint for name, fingerprint in policy["evaluation_sources"].items()):
        raise ValueError("evaluation source differs from the frozen protocol")
    entry = policy["heldout_arms"].get(args.label)
    if not entry or entry["backend"] != args.backend or entry.get("sha256") != digest:
        raise ValueError("candidate is absent from the frozen held-out reservation")
    if args.backend != "gguf" and any(hash_file(Path(name)) != fingerprint for name, fingerprint in policy["graph_sources"].items()):
        raise ValueError("graph source differs from the frozen candidate")


@torch.inference_mode()
def run(args):
    tokenizer, cases, inputs = frozen(args)
    verify_sandbox()
    args.directory.mkdir(parents=True, exist_ok=True)
    args.references.mkdir(parents=True, exist_ok=True)
    digest = hash_file(args.gguf) if args.gguf else None
    authorize_holdout(args, digest)
    with ExitStack() as stack:
        decoder = None
        if args.backend == "gguf":
            engine = stack.enter_context(NativeWorker(args.binary_dir, args.gguf, cuda_dir=args.cuda_dir))
            from .llama_native import EOS_IDS
            stop_ids = EOS_IDS
        else:
            model = load_model(args.model)
            stack.enter_context(install_ffn(model))
            stack.enter_context(_dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")))
            if args.backend != "torch":
                from .phase8_graph import StaticDecoder
                capacity = max(len(inputs[c.case_id]["prompt"]) + max(c.max_new_tokens,
                    len(inputs[c.case_id]["reference"])) for split in args.splits for c in cases[split])
                decoder = StaticDecoder(model, capacity, compensate_attention=args.backend == "graph-compensated")
            eos = model.generation_config.eos_token_id
            stop_ids = {eos} if isinstance(eos, int) else set(eos or ())
        for split in args.splits:
            dest = args.directory / f"{args.label}-{split}.json.gz"
            if dest.exists():
                raise FileExistsError(dest)
            started = perf_counter()
            baseline = None if args.backend == "torch" else read_gzip(args.directory / f"torch-{split}.json.gz")
            group = cases[split]
            if baseline and (baseline["manifest_sha256"] != hash_file(args.manifest)
                             or [r["id"] for r in baseline["rows"]] != [c.case_id for c in group]):
                raise ValueError("canonical reference contains different cases")
            if baseline:
                for case, row in zip(group, baseline["rows"], strict=True):
                    if isinstance(case, MathCase):
                        control = row["quality"]["dense"]
                        control["score"] = case.score(control["answer"])
            result = {"backend": args.backend, "label": args.label, "split": split,
                      "sha256": digest, "manifest_sha256": hash_file(args.manifest), "rows": []}
            repeated = set()
            for i, case in enumerate(group):
                data = inputs[case.case_id]
                prompt, refs = data["prompt"], data["reference"]
                path = baseline_path(args.references, split, i)
                row = {"id": case.case_id, "domain": task_domain(case), "input_tokens": len(prompt),
                       "reference_ids": refs, "max_new_tokens": case.max_new_tokens}
                if args.backend == "torch":
                    ids = torch.tensor([prompt], device=model.device)
                    forced = rows(model, ids, refs, start=stock, batched=True)
                    np.save(path, forced, allow_pickle=False)
                    output = torch_greedy(model, prompt, case.max_new_tokens, start=stock)
                    row["quality"] = {"dense": {**likelihood(forced, forced, refs), **answer(tokenizer, case, output, stop_ids)}}
                    if args.repeat and row["domain"] not in repeated:
                        repeated.add(row["domain"])
                        trial = rows(model, ids, refs, start=stock, batched=True)
                        duplicate = torch_greedy(model, prompt, case.max_new_tokens, start=stock)
                        row["native_repeat"] = {**likelihood(trial, forced, refs),
                                                "first_divergence": first_change(output, duplicate)}
                else:
                    expected = np.load(path, allow_pickle=False)
                    if decoder:
                        ids = torch.tensor([prompt], device=model.device)
                        forced = rows(model, ids, refs, start=prefill, decoder=decoder)
                        output = decoder.request(ids, case.max_new_tokens, stop=True)["tokens"]
                    else:
                        forced = engine.forced(prompt, refs)
                        output = engine.request(prompt, case.max_new_tokens, stop=True)["tokens"]
                    control = baseline["rows"][i]["quality"]["dense"]
                    row["quality"] = {"dense": control, "candidate": {**likelihood(forced, expected, refs),
                                                                    **answer(tokenizer, case, output, stop_ids)}}
                    row["first_divergence"] = first_change(control["generated_ids"], output)
                result["rows"].append(row)
                if (i+1) % 10 == 0:
                    print(args.label, split, i+1, flush=True)
            if args.backend == "torch":
                result["provenance"] = provenance(args.model)
            else:
                result.update(summarize(result["rows"]))
            result["elapsed_seconds"] = perf_counter() - started
            save_gzip(dest, result)
            print(args.label, split, "done", result.get("practical_pass"), flush=True)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--backend", choices=("torch", "graph", "graph-compensated", "gguf"), required=True)
    parser.add_argument("--splits", nargs="+", required=True, choices=SPLITS)
    parser.add_argument("--repeat", action="store_true")
    for key in ("directory", "references"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("gguf", "binary-dir", "cuda-dir", "reservation"):
        parser.add_argument(f"--{key}", type=Path)
    args = parser.parse_args()
    if args.backend == "gguf" and not (args.gguf and args.binary_dir and args.cuda_dir):
        parser.error("GGUF backend requires --gguf, --binary-dir, and --cuda-dir")
    run(args)
