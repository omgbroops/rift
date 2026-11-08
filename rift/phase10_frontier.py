"""Freeze an explicit Phase X abstention when no quality-feasible arm exists."""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess


LABELS = ("batch-1", "batch-2", "batch-4", "batch-8", "compensated-8")
SPLITS = ("analysis", "development", "validation")


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def eligibility(reports):
    """Numerical components alone cannot override the full task-quality gate."""
    return all(reports[split]["practical_pass"]
               and not reports[split]["practical"]["over_budget"]
               and not reports[split]["practical"]["lost_dense_correct"]
               for split in ("development", "validation"))


def domain_scores(rows, role):
    grouped = {}
    for row in rows:
        value = row["quality"][role]
        group = grouped.setdefault(row["domain"], {"cases": 0, "metrics": {}, "reached_cap": 0})
        group["cases"] += 1
        group["reached_cap"] += value.get("finish_reason") == "length"
        for name in ("exact_match", "answer_f1", "phrase_coverage", "completed", "final_line_format"):
            result = value["score"].get(name)
            if isinstance(result, (bool, int, float)):
                group["metrics"].setdefault(name, []).append(float(result))
    for group in grouped.values():
        group["metrics"] = {name: {"sum": sum(values), "count": len(values), "mean": sum(values)/len(values)}
                            for name, values in group["metrics"].items()}
    return grouped


def percentile(values, quantile):
    values = sorted(values)
    position = (len(values)-1)*quantile
    lo = int(position)
    hi = min(lo+1, len(values)-1)
    return values[lo] + (values[hi]-values[lo])*(position-lo)


def evaluate(args):
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    digest = fingerprint(args.manifest)
    expected = {split: [r["id"] for r in manifest["splits"][split]] for split in SPLITS}
    quality, hashes, references = {}, {}, []
    for split in SPLITS:
        path = args.quality/f"torch-{split}.json.gz"
        teacher = read(path)
        if teacher["manifest_sha256"] != digest or [r["id"] for r in teacher["rows"]] != expected[split]:
            raise ValueError("canonical reports differ from the frozen reservation")
        references.extend(teacher["rows"])
        hashes[path.as_posix()] = fingerprint(path)
    for label in LABELS:
        reports = {}
        for split in SPLITS:
            path = args.quality/f"{label}-{split}.json.gz"
            report = read(path)
            if (report["manifest_sha256"] != digest or report["split"] != split
                    or [r["id"] for r in report["rows"]] != expected[split]):
                raise ValueError(f"unmatched quality artifact {path}")
            reports[split] = report
            hashes[path.as_posix()] = fingerprint(path)
        rows = [row for split in SPLITS for row in reports[split]["rows"]]
        values = [row["quality"]["candidate"] for row in rows]
        quality[label] = {"eligible_development_validation": eligibility(reports),
            "split_practical_pass": {split: r["practical_pass"] for split, r in reports.items()},
            "split_strict_kl_nll_breaches": {split: r["strict"]["over_budget"] for split, r in reports.items()},
            "split_practical_kl_nll_breaches": {split: r["practical"]["over_budget"] for split, r in reports.items()},
            "split_lost_correct": {split: r["practical"]["lost_dense_correct"] for split, r in reports.items()},
            "cases": len(rows), "worst_kl": max(x["forced_kl"] for x in values),
            "worst_nll_delta": max(x["nll_delta"] for x in values),
            "p95_nll_delta": percentile([x["nll_delta"] for x in values], .95),
            "max_first_token_kl": max(x["first_kl"] for x in values),
            "changed_greedy": sum(row["first_divergence"] is not None for row in rows),
            "domains": domain_scores(rows, "candidate")}
    eligible = [name for name, row in quality.items() if row["eligible_development_validation"]]
    if eligible:
        raise ValueError(f"abstention is invalid: quality-feasible arms exist {eligible}")
    if list(args.quality.glob("*-heldout.json.gz")):
        raise ValueError("the stop decision must preserve the untouched held-out set")
    return {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "manifest_sha256": digest,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "selected_arm": None, "quality_arms": [], "heldout_arms": {},
        "heldout_evaluation_authorized": False, "heldout_cases_reserved_unexecuted": len(manifest["splits"]["heldout"]),
        "stopped_at": "quality_feasibility", "selection_splits": ["development", "validation"],
        "reason": "Every ordinary captured capacity and the one bounded uniform compensated-attention control lose designated native-correct answers. No arm clears development and validation together.",
        "deployment": {"default_backend": "native", "new_shared_backend_promoted": False,
                       "existing_backends_preserved": True},
        "performance_gates": manifest["performance_gates"], "quality": quality,
        "native_domains": domain_scores(references, "dense"), "selection_artifact_sha256": hashes,
        "sources": {str(p).replace("\\", "/"): fingerprint(p) for p in sorted(Path("rift").rglob("*.py"))},
        "unrun_gated_work": ["production shared scheduler", "chunked/interleaved prefill optimization",
                             "multi-process competitive HTTP trials", "serving-interface final quality comparison",
                             "paired serving speedup intervals", "final held-out candidate evaluation"],
        "performance_claim": "Internal profiling and prototype reproduction only; no quality-qualified serving speedup is claimed."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", type=Path, default=Path("experiments/sonion-phase10-quality"))
    parser.add_argument("--manifest", type=Path, default=Path("experiments/sonion-phase10-splits.json"))
    parser.add_argument("--output", type=Path, default=Path("experiments/sonion-phase10-finalists.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("final decisions are immutable")
    value = evaluate(args)
    args.output.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8", newline="\r\n")
