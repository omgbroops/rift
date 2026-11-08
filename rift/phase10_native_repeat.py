"""Diagnostic native repeats on pre-final regressions, without changing teachers."""

from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .ffn_runtime import install_ffn
from .phase5_analysis import load_model, provenance
from .phase6_dense import save
from .phase8_eval_suite import read_gzip
from .phase8_quality import baseline_path, likelihood
from .phase8_quantize import hash_file
from .phase9_code_grade import verify_sandbox
from .phase9_parity import rows, stock
from .phase9_q8 import torch_greedy
from .phase9_quality import answer, first_change
from .phase10_data import arguments, frozen
from .reuse_experiment import _dispatch


@torch.inference_mode()
def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer, cases, inputs = frozen(args)
    verify_sandbox()
    chosen = {}
    for split in ("analysis", "development", "validation"):
        teacher = read_gzip(args.directory/f"torch-{split}.json.gz")
        for index, (case, row) in enumerate(zip(cases[split], teacher["rows"], strict=True)):
            if case.case_id in args.cases:
                if case.case_id != row["id"] or teacher["manifest_sha256"] != hash_file(args.manifest):
                    raise ValueError("native repeat source differs from the canonical reference")
                chosen[case.case_id] = (split, index, case, row["quality"]["dense"])
    if set(chosen) != set(args.cases):
        raise ValueError("only reserved pre-final cases may enter this diagnostic")
    model = load_model(args.model)
    result = {"scope": __doc__, "selection": "Two explicitly identified pre-final task regressions; diagnostic, not an unbiased accuracy sample.",
              "manifest_sha256": hash_file(args.manifest), "provenance": provenance(args.model),
              "repeats": args.repeats, "canonical_references_overwritten": False,
              "gates_changed": False, "rows": [], "complete": False}
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    with ExitStack() as scope:
        scope.enter_context(install_ffn(model))
        scope.enter_context(_dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")))
        for name in args.cases:
            split, index, case, canonical = chosen[name]
            prompt, refs = (inputs[name][key] for key in ("prompt", "reference"))
            expected = np.load(baseline_path(args.references, split, index), allow_pickle=False)
            for trial in range(args.repeats):
                started = perf_counter()
                logits = rows(model, torch.tensor([prompt], device=model.device), refs, start=stock, batched=True)
                generated = torch_greedy(model, prompt, case.max_new_tokens, start=stock)
                actual = answer(tokenizer, case, generated, eos)
                result["rows"].append({"id": name, "split": split, "trial": trial,
                    "cap": case.max_new_tokens, "input_tokens": len(prompt),
                    "canonical_score": canonical["score"], "generated": actual,
                    "first_divergence": first_change(canonical["generated_ids"], generated),
                    "likelihood": likelihood(logits, expected, refs),
                    "instrumented_wall_ms": 1000*(perf_counter()-started)})
                save(args.output, result)
                print("native-repeat", name, trial, actual["score"], flush=True)
    result["complete"] = True
    save(args.output, result)


if __name__ == "__main__":
    parser = arguments(__doc__)
    for name in ("directory", "references", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["gsm8k/test/1115", "HumanEval/100"])
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 2 or len(set(args.cases)) != len(args.cases):
        parser.error("repeat at least twice on distinct named pre-final cases")
    run(args)
