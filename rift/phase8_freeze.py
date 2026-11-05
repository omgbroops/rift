"""Select a deployment finalist from development and validation before held-out scoring."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median

from .phase6_dense import save
from .phase8_data import PRACTICAL, STRICT
from .phase8_eval_suite import read_gzip
from .phase8_quantize import hash_file


def timings(directory, arm, expected_sha256):
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob(f"{arm}-[0-9]*.json"))]
    if not reports:
        raise FileNotFoundError(f"missing fixed-work timing for {arm}")
    if any(report["gguf_sha256"] != expected_sha256 for report in reports):
        raise ValueError(f"timed weights differ from evaluated weights for {arm}")
    return median(median(t["request_ms"] for t in row["trials"])
                  for report in reports for row in report["rows"]
                  if row["id"] in ("fixed/512/128", "fixed/2048/256", "fixed/4096/128", "fixed/8192/256"))


def run(args):
    if args.output.exists():
        raise FileExistsError("a frozen policy must have a new output file")
    decisions = {}
    for arm in args.arms:
        reports = {}
        hashes = set()
        for split in ("development", "validation"):
            path = args.quality / f"{arm}-{split}.json.gz"
            report = read_gzip(path)
            if report["split"] != split:
                raise ValueError("selection may use only development and validation")
            hashes.add(report["model_sha256"])
            reports[split] = {"quality_sha256": hash_file(path), "practical_pass": report["practical_pass"],
                              "strict_breaches": len(report["strict"]["over_budget"]),
                              "practical_breaches": len(report["practical"]["over_budget"]),
                              "lost_designated_correct": report["practical"]["lost_dense_correct"],
                              "mean_f1_drop": report["mean_f1_drop"]}
        if len(hashes) != 1:
            raise ValueError(f"model identity changed between development and validation for {arm}")
        digest = hashes.pop()
        decisions[arm] = {"model_sha256": digest, "splits": reports,
                          "eligible": all(row["practical_pass"] for row in reports.values()),
                          "median_primary_request_ms": timings(args.timing, arm, digest)}
    eligible = [arm for arm, row in decisions.items() if row["eligible"]]
    chosen = min(eligible, key=lambda arm: decisions[arm]["median_primary_request_ms"], default=None)
    result = {"strict": STRICT, "practical": PRACTICAL, "selected_deployment_finalist": chosen,
              "fixed_comparison_arms": list(decisions), "selection_splits": ["development", "validation"],
              "heldout_split": "heldout", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
              "decisions": decisions}
    save(args.output, result)
    print("Deployment finalist", chosen, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("quality", "timing", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    run(parser.parse_args())
