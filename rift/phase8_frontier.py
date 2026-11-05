"""Join held-out numerical and task quality with matched request timings."""

import argparse
import json
from pathlib import Path
import re
from statistics import median

from .phase6_dense import save
from .phase8_eval_suite import read_gzip


def nondominated(rows):
    def dominates(a, b):
        return all(x <= y for x, y in zip(a, b, strict=True)) and any(x < y for x, y in zip(a, b, strict=True))

    return [name for name, metrics in rows.items() if not any(
        dominates(other, metrics) for key, other in rows.items() if key != name)]


def regions(log):
    names = ("model", "KV", "compute")
    matches = re.findall(r"CUDA0\s+(model|KV|compute) buffer size\s*=\s*([\d.]+) MiB", log)
    return {name: max((float(size) for region, size in matches if name == region), default=0.0) for name in names}


def merge_timings(paths):
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(paths)]
    shapes = {}
    for run in runs:
        for row in run["rows"]:
            shapes.setdefault(row["id"], []).extend(row["trials"])
    metrics = ("prefill_ms", "prefill_tok_s", "ttft_ms", "decode_tok_s", "request_ms", "request_tok_s",
               "peak_bytes", "peak_reserved_bytes", "cache_bytes")
    medians = {shape: {metric: median(values) for metric in metrics if
                       (values := [row[metric] for row in trials if row.get(metric) is not None])}
               for shape, trials in shapes.items()}
    main_shapes = ("fixed/512/128", "fixed/2048/256", "fixed/4096/128", "fixed/8192/256")
    return {"shapes": medians, "median_primary_request_ms": median(medians[key]["request_ms"] for key in main_shapes),
            "median_primary_decode_tok_s": median(medians[key]["decode_tok_s"] for key in main_shapes),
            "median_load_ms": median(run["setup_ms"] for run in runs),
            "native_buffer_mib": regions(runs[-1].get("native_log", "")) if runs[-1].get("native_log") else None}


def run(args):
    freeze = json.loads(args.reservation.read_text(encoding="utf-8"))
    rows = {}
    for arm in freeze["fixed_comparison_arms"]:
        result = read_gzip(args.quality / f"{arm}-heldout.json.gz")
        if result["model_sha256"] != freeze["decisions"][arm]["model_sha256"]:
            raise ValueError(f"evaluated weights differ from the frozen policy for {arm}")
        row = result["practical"]
        rows[arm] = {"quality": {**row, "practical_pass": result["practical_pass"],
                                 "strict_breaches": result["strict"]["over_budget"],
                                 "mean_domain_f1_drop": result["mean_f1_drop"]},
                     "timing": merge_timings(args.timing.glob(f"{arm}-[0-9]*.json"))}
    axes = {arm: (row["timing"]["median_primary_request_ms"], row["quality"]["worst_kl"],
                  row["quality"]["worst_nll_delta"], len(row["quality"]["lost_dense_correct"]),
                  max(row["quality"]["mean_domain_f1_drop"].values(), default=0.0))
            for arm, row in rows.items()}
    finalist = freeze["selected_deployment_finalist"]
    selected = finalist if finalist and rows[finalist]["quality"]["practical_pass"] else None
    return {"rows": rows, "nondominated": nondominated(axes),
            "latency_vs_worst_kl": nondominated({name: (v[0], v[1]) for name, v in axes.items()}),
            "latency_vs_worst_nll": nondominated({name: (v[0], v[2]) for name, v in axes.items()}),
            "preheldout_finalist": finalist,
            "passes_independent_gate": selected, "deployment_reference": "pinned original PyTorch BF16"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reservation", "timing", "quality", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, run(args))
