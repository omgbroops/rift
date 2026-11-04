"""Capture and report Phase V's dense teacher statistics on Sonion."""

import argparse
import gzip
from hashlib import file_digest
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .ffn_stability import analyze, capture
from .phase5_workloads import workloads
from .reuse_experiment import MODEL, REVISION, _dispatch, _local_weight_hashes, _tokenize


SEED = 51371
GROUP = 256
HELDOUT = {"qasper": 13, "multifieldqa_en": 11}
ARCHIVE_SHA = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"


def load_model(path):
    model = AutoModelForCausalLM.from_pretrained(
        path, revision=REVISION, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True,
    ).to("cuda").eval()
    cfg = model.config
    if (cfg.model_type, cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers) != ("qwen2", 2048, 11008, 36):
        raise ValueError("Phase V requires the pinned Qwen2.5-3B geometry")
    return model


def prepare(path, archive, seed):
    with archive.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("LongBench archive does not match the pinned Phase III/IV release")
    tokenizer = AutoTokenizer.from_pretrained(path, revision=REVISION, local_files_only=True)
    cases = workloads(archive, lambda prompt: _tokenize(tokenizer, prompt, "cpu").size(1), seed, HELDOUT)
    return tokenizer, {split: [(case, _tokenize(tokenizer, case.prompt, "cuda")) for case in group]
                       for split, group in cases.items()}


def domain(case):
    return case.case_id.split("/", 1)[0] if case.case_id.startswith(("qasper/", "multifieldqa_en/")) else case.kind


def provenance(path):
    import triton

    return {
        "model": MODEL, "revision": REVISION, "weight_shard_hashes": _local_weight_hashes(path),
        "dtype": "bfloat16", "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "transformers": transformers.__version__, "triton": triton.__version__, "archive_sha256": ARCHIVE_SHA,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    tokenizer, prompts = prepare(args.model, args.archive, args.seed)
    model = load_model(args.model)
    teacher, times = {}, {}
    with _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        for split in ("calibration", "validation"):
            teacher[split], times[split] = capture(model, prompts[split], GROUP)
    ids = {split: [case.case_id for case, _ in cases] for split, cases in prompts.items()}
    info = provenance(args.model)
    report = analyze(teacher["calibration"], teacher["validation"],
                     [domain(case) for case, _ in prompts["calibration"]],
                     [domain(case) for case, _ in prompts["validation"]])
    with gzip.open(args.output, "wt", encoding="utf-8") as stream:
        json.dump({"provenance": info, "ids": ids, "group": GROUP, "seed": args.seed,
                   "capture_ms": times, "layers": report}, stream, separators=(",", ":"), allow_nan=False)
    torch.save({"provenance": info, "ids": ids, "group": GROUP, "seed": args.seed, **teacher}, args.teacher)


if __name__ == "__main__":
    main()
