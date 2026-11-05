"""Counterbalance matched benchmark arms in fresh processes and pair fixed-work trials."""

import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys

from .phase2_experiment import _paired_estimate
from .phase6_dense import save
from .phase8_data import SEED, arguments


def pairs(baseline, candidate):
    grouped = {}
    for left, right in zip(baseline, candidate, strict=True):
        if left["seed"] != right["seed"]:
            raise ValueError("paired trials use different counterbalance seeds")
        for shape, rows in ((r["id"], r) for r in right["rows"] if not r["natural_eos"]):
            other = next(r for r in left["rows"] if r["id"] == shape)
            if (other["input_tokens"], other["output_cap"]) != (rows["input_tokens"], rows["output_cap"]):
                raise ValueError("paired requests have different work")
            ltrials, rtrials = grouped.setdefault(shape, ([], []))
            ltrials.extend(other["trials"])
            rtrials.extend(rows["trials"])
    return grouped


def summarize(baseline, candidate):
    grouped = pairs(baseline, candidate)
    fields = ("prefill_ms", "decode_ms", "ttft_ms", "request_ms")
    return {"pooled_speedup": {field: _paired_estimate(list(grouped.values()), field) for field in fields},
            "per_shape": {shape: {"speedup": {field: _paired_estimate([(left, right)], field) for field in fields},
                                  "candidate_decode_tok_s": median(row["decode_tok_s"] for row in right),
                                  "baseline_decode_tok_s": median(row["decode_tok_s"] for row in left)}
                          for shape, (left, right) in grouped.items()}}


def run(args):
    args.directory.mkdir(parents=True, exist_ok=True)
    config = ["--model", str(args.model), "--archive", str(args.archive), "--manifest", str(args.manifest),
              "--previous", str(args.previous), "--repeats", str(args.repeats)]
    models = {arm: args.models / f"{arm}.gguf" for arm in args.arms}
    models["llama-bf16"] = args.bf16
    decoders = {"torch": "native", "rift-static": "static", "rift-graph": "graph"}
    order = args.arms.copy()
    random.Random(args.seed).shuffle(order)
    reports = {arm: [] for arm in order}
    matrix = {"runs": [], "comparisons": {}}
    for round_index in range(args.rounds):
        for arm in order if round_index % 2 == 0 else reversed(order):
            seed = args.seed + round_index
            output = args.directory / f"{arm}-{round_index}.json"
            flags = ["--quick"] if args.quick else []
            if arm in decoders:
                flags += ["--decoder", decoders[arm]]
            else:
                flags += ["--gguf", str(models[arm]), "--binary-dir", str(args.binary_dir),
                          "--cuda-dir", str(args.cuda_dir)]
            command = [sys.executable, "-m", "rift.phase8_benchmark", *config, *flags,
                       "--label", arm, "--seed", str(seed), "--output", str(output)]
            print(f"Launch {round_index} {arm}", flush=True)
            subprocess.run(command, check=True)
            reports[arm].append(json.loads(output.read_text(encoding="utf-8")))
            matrix["runs"].append({"round": round_index, "arm": arm, "seed": seed, "report": output.name})
            save(args.output, matrix)
    for baseline in ("torch", "llama-bf16"):
        if baseline in reports:
            matrix["comparisons"][baseline] = {arm: summarize(reports[baseline], trial)
                                                for arm, trial in reports.items() if arm != baseline}
    save(args.output, matrix)


if __name__ == "__main__":
    parser = arguments(__doc__)
    for name in ("binary-dir", "cuda-dir", "bf16", "models", "directory", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or args.repeats < 1 or len(set(args.arms)) != len(args.arms):
        parser.error("provide distinct arms and a positive number of launches and repeats")
    run(args)
