"""Freeze candidates from development/validation and summarize independent results."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median

from .phase2_experiment import _paired_estimate
from .phase6_dense import save
from .phase8_eval_suite import read_gzip
from .phase8_frontier import nondominated
from .phase8_quantize import hash_file
from .phase9_data import SHAPES


PRIMARY = set(SHAPES[:4])
GRAPH = ("graph", "graph-compensated")
QUANTIZED = ("q8", "q8-ranked", "q8-family", "q8-layers", "q8-random", "q8-tied-head")
CONTROLS = ("llama-bf16", "q6")
GRAPH_SOURCES = (Path("rift/phase8_graph.py"), Path("rift/kernels/decode_attention.py"), Path("rift/serving/engine.py"))
EVALUATION_SOURCES = (Path("rift/phase9_data.py"), Path("rift/phase9_quality.py"), Path("rift/phase9_code_grade.py"))


def timing(directory, label):
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob(f"{label}-?.json"))]


def fixed_metrics(runs):
    rows = [row for report in runs for row in report.get("fixed", ()) if (row["input_tokens"], row["output_tokens"]) in PRIMARY]
    if not rows:
        raise ValueError("primary fixed-work timings are absent")
    return {"primary_request_ms": median(r["wall_ms"] for r in rows),
            "primary_decode_tok_s": median(r["decode_tok_s"] for r in rows)}


def pairs(baseline, candidate):
    grouped = {}
    previous = {report["seed"]: report for report in baseline}
    for trial in candidate:
        if trial["seed"] not in previous:
            continue
        match = {(r["input_tokens"], r["output_tokens"], r["round"]): r
                 for r in previous[trial["seed"]].get("fixed", [])}
        for row in trial.get("fixed", []):
            shape = row["input_tokens"], row["output_tokens"]
            reference = match.get((*shape, row["round"]))
            if reference is None:
                continue
            a, b = grouped.setdefault(shape, ([], []))
            a.append(reference)
            b.append(row)
    if not grouped:
        return None
    metrics = ("wall_ms", "prefill_ms", "decode_ms", "ttft_ms")
    primary = [rows for shape, rows in grouped.items() if shape in PRIMARY]
    return {"primary": {metric: _paired_estimate(primary, metric) for metric in metrics},
            "by_shape": {f"{n}/{cap}": {metric: _paired_estimate([rows], metric) for metric in metrics}
                         for (n, cap), rows in grouped.items()}}


def waves(runs):
    values = {}
    for report in runs:
        for row in report.get("waves", []):
            values.setdefault((row["clients"], row["transport"]), []).append(row)
    summary = {}
    for (clients, transport), group in values.items():
        samples = [row for wave in group for row in wave["rows"]]
        queues = [row["queue_ms"] for row in samples if "queue_ms" in row]
        engine_ttft = [row["ttft_ms"] for row in samples if row.get("ttft_ms") is not None]
        client_ttft = [row["client_ttft_ms"] for row in samples if row.get("client_ttft_ms") is not None]
        cpu = [row["server_cpu_cores"] for row in group if row.get("server_cpu_cores") is not None]
        summary[f"{clients}/{transport}"] = {"samples": len(group),
            "aggregate_tok_s": median(r["aggregate_tok_s"] for r in group),
            "p95_request_ms": median(r["latency_ms"]["p95"] for r in group),
            "max_request_ms": max(r["latency_ms"]["max"] for r in group),
            "p50_request_ms": median(r["latency_ms"]["p50"] for r in group),
            "queue_median_ms": median(queues) if queues else None,
            "engine_ttft_median_ms": median(engine_ttft) if engine_ttft else None,
            "client_ttft_median_ms": median(client_ttft) if client_ttft else None,
            "process_cpu_cores": median(r["client_process_cpu_cores"] for r in group),
            "server_cpu_cores": median(cpu) if cpu else None,
            "peak_allocated_bytes": max((r.get("peak_allocated_bytes", 0) for r in group), default=0)}
    return summary


def wave_pairs(baseline, candidate):
    def matched_rows(runs):
        return {(report["seed"], wave["round"], wave["clients"], wave["transport"]): wave
                for report in runs for wave in report.get("waves", ())}

    reference, trial = matched_rows(baseline), matched_rows(candidate)
    settings = {}
    for key in sorted(reference.keys() & trial.keys()):
        _, _, clients, transport = key
        rows = [source[key] for source in (reference, trial)]
        if [r["input_tokens"] for r in rows[0]["rows"]] != [r["input_tokens"] for r in rows[1]["rows"]]:
            raise ValueError("a paired wave received a different input schedule")
        settings.setdefault(f"{clients}/{transport}", []).append(rows)

    summary = {}
    for key, rows in settings.items():
        before, after = zip(*rows, strict=True)
        summary[key] = {
            "pairs": len(rows),
            "baseline_tokens": [wave["output_tokens"] for wave in before],
            "candidate_tokens": [wave["output_tokens"] for wave in after],
            "throughput_ratio": _paired_estimate([(after, before)], "aggregate_tok_s"),
            "latency_speedup": _paired_estimate([(before, after)], "elapsed_ms"),
        }
    return summary


def serial_agreement(reference, candidates):
    serial = {}
    for report in reference:
        for wave in report.get("waves", []):
            if wave["transport"] == "direct":
                for row in wave["rows"]:
                    serial.setdefault((report["seed"], row["input_tokens"]), row["tokens"])
    matched = total = 0
    for report in candidates:
        for wave in report.get("waves", []):
            for row in wave["rows"]:
                if (ref := serial.get((report["seed"], row["input_tokens"]))) is not None:
                    total += 1
                    matched += row["tokens"] == ref
    return {"matched_serial": matched, "compared": total}


def fixed_prefix_agreement(reference, candidates):
    serial = {(report["seed"], row["input_tokens"]): row["tokens"]
              for report in reference for row in report.get("fixed", ())
              if (row["input_tokens"], row["output_tokens"]) in PRIMARY}
    matched = total = 0
    for report in candidates:
        for wave in report.get("waves", ()):
            for row in wave["rows"]:
                expected = serial.get((report["seed"], row["input_tokens"]))
                if expected is not None and isinstance(row.get("tokens"), list):
                    total += 1
                    matched += row["tokens"] == expected[:len(row["tokens"])]
    return {"matched_serial_prefix": matched, "compared": total}


def fixed_token_agreement(reference, candidates):
    previous = {(report["seed"], row["input_tokens"], row["output_tokens"], row["round"]): row["tokens"]
                for report in reference for row in report.get("fixed", ())}
    matched = total = 0
    changed = []
    for report in candidates:
        for row in report.get("fixed", ()):
            key = report["seed"], row["input_tokens"], row["output_tokens"], row["round"]
            if key not in previous:
                continue
            total += 1
            expected, actual = previous[key], row["tokens"]
            if expected == actual:
                matched += 1
            else:
                first = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b), min(len(expected), len(actual)))
                changed.append({"seed": key[0], "input_tokens": key[1], "output_tokens": key[2], "round": key[3],
                                "first_divergent_token": first})
    return {"matched_tokens": matched, "compared": total, "changed_requests": changed}


def freeze(args):
    if args.output.exists():
        raise FileExistsError("candidate reservations are immutable")
    entries = {}
    quality_hashes = {}
    for label in (*GRAPH, *CONTROLS, *QUANTIZED):
        selection = {split: args.quality / f"{label}-{split}.json.gz" for split in ("development", "validation")}
        quality = {split: read_gzip(path) for split, path in selection.items()}
        dev, validation = (quality[key] for key in ("development", "validation"))
        fingerprint = dev["sha256"]
        if (fingerprint != validation["sha256"] or any(r["split"] != s for s, r in quality.items())
                or any(row["manifest_sha256"] != hash_file(args.manifest) for row in quality.values())):
            raise ValueError(f"unmatched quality artifacts for {label}")
        reports = timing(args.timing, "graph-1" if label == "graph" else "llama-4" if label == "llama-bf16" else label)
        if fingerprint and any(r.get("gguf_sha256") != fingerprint for r in reports):
            raise ValueError(f"timed and evaluated GGUF payloads differ for {label}")
        entries[label] = {"backend": dev["backend"], "sha256": fingerprint, **fixed_metrics(reports),
                          "practical_eligible": all(r["practical_pass"] for r in quality.values()),
                          "strict_eligible": all(r["strict_pass"] for r in quality.values()),
                          "selection": {s: {"practical_pass": r["practical_pass"], "strict_pass": r["strict_pass"],
                                            "worst_kl": r["practical"]["worst_kl"],
                                            "worst_nll_delta": r["practical"]["worst_nll_delta"],
                                            "practical_numerical_breaches": len(r["practical"]["over_budget"]),
                                            "lost_correct": r["practical"]["lost_dense_correct"]} for s, r in quality.items()}}
        quality_hashes[label] = {split: hash_file(path) for split, path in selection.items()}

    def fastest(options):
        practical = [key for key in options if entries[key]["practical_eligible"]]
        strict = [key for key in practical if entries[key]["strict_eligible"]]
        return min(strict or practical, key=lambda key: entries[key]["primary_request_ms"], default=None)

    runs = {n: timing(args.timing, n) for n in ("graph-1", "graph-2", "graph-4")}
    candidates = {key: waves(value) for key, value in runs.items()}
    agreement = {key: serial_agreement(runs["graph-1"], value) for key, value in runs.items()}
    base = candidates["graph-1"]["4/direct"]
    eligible = ["graph-1"]
    for n in ("graph-2", "graph-4"):
        safe = agreement[n]["compared"] > 0 and agreement[n]["matched_serial"] == agreement[n]["compared"]
        if safe and (trial := candidates[n].get("4/direct")) and (
            trial["aggregate_tok_s"] >= 1.05*base["aggregate_tok_s"]
            and trial["p95_request_ms"] <= 1.10*base["p95_request_ms"]
        ):
            eligible.append(n)
    scheduler = max(eligible, key=lambda name: candidates[name]["4/direct"]["aggregate_tok_s"])
    restored = [name for name in QUANTIZED if name != "q8"]
    closest_restoration = min(restored, key=lambda name: (
        sum(len(row["lost_correct"]) for row in entries[name]["selection"].values()),
        sum(row["practical_numerical_breaches"] for row in entries[name]["selection"].values()),
        max(row["worst_nll_delta"] for row in entries[name]["selection"].values())))
    return {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "manifest_sha256": hash_file(args.manifest),
            "graph_sources": {p.as_posix(): hash_file(p) for p in GRAPH_SOURCES},
            "evaluation_sources": {p.as_posix(): hash_file(p) for p in EVALUATION_SOURCES},
            "selection_splits": ["development", "validation"], "quality_hashes": quality_hashes,
            "backend_selection_rule": "prefer strict-eligible arms, then practical-eligible arms, then minimum median primary request latency",
            "heldout_arms": entries, "graph_finalist": fastest(GRAPH), "quantized_finalist": fastest(QUANTIZED),
            "restoration_sustained_control": closest_restoration,
            "workspace_selection": {"label": scheduler, "workspaces": int(scheduler[-1]),
                "rule": "require exact serialized output agreement, then maximize 4-arrival direct throughput with >=5% gain and <=10% p95 increase over serialization",
                "evidence": candidates, "serial_agreement": agreement}}


def evaluate(args):
    policy = json.loads(args.reservation.read_text(encoding="utf-8"))
    if policy["manifest_sha256"] != hash_file(args.manifest):
        raise ValueError("reservation and evaluation use different manifests")
    quality = {}
    for label, entry in policy["heldout_arms"].items():
        row = read_gzip(args.quality / f"{label}-heldout.json.gz")
        if row["sha256"] != entry["sha256"] or row["backend"] != entry["backend"]:
            raise ValueError(f"held-out run differs from frozen configuration for {label}")
        quality[label] = {k: row[k] for k in ("strict", "practical", "strict_pass", "practical_pass", "p95_kl",
                                            "p95_nll_delta", "completed", "generated_tokens", "mean_f1_drop")}
    concurrent = ("q8-serving", f"{policy['restoration_sustained_control']}-serving",
                  "graph-compensated-serving-1", "graph-compensated-serving-2", "graph-compensated-serving-4")
    sustained = ("q8-sustained", f"{policy['restoration_sustained_control']}-sustained")
    labels = ["graph-1", "graph-2", "graph-4", "graph-isolated", "graph-compensated", "native", "llama-4",
              "graph-late", "llama-late", *QUANTIZED, "q6", *concurrent, *sustained]
    reports = {label: timing(args.timing, label) for label in labels}
    request_pairs = {label: pairs(reports["llama-4"], values) for label, values in reports.items() if label != "llama-4"}
    isolation = {label: serial_agreement(reports["graph-1"], reports[label]) for label in ("graph-1", "graph-2", "graph-4")}
    upstream = {"llama-4": fixed_prefix_agreement(reports["llama-4"], reports["llama-4"])}
    for name in ("q8", policy["restoration_sustained_control"]):
        upstream[f"{name}-serving"] = fixed_prefix_agreement(reports[name], reports[f"{name}-serving"])
    recheck = ("native-recheck", "q8-recheck", f"{policy['restoration_sustained_control']}-recheck")
    reports.update({name: timing(args.timing, name) for name in recheck})
    late_fixed = {name: pairs(reports["llama-late"], reports[name])
                  for name in ("graph-late", "graph-isolated", *recheck)}
    late_waves = {name: reports[name] for name in ("q8-serving", f"{policy['restoration_sustained_control']}-serving")}
    for name in ("graph-4",):
        path = args.timing / f"{name}-b.json"
        late_waves[name] = [json.loads(path.read_text(encoding="utf-8"))] if path.exists() else []
    axes = {label: (policy["heldout_arms"][label]["primary_request_ms"], row["practical"]["worst_kl"],
                    row["practical"]["worst_nll_delta"], len(row["practical"]["lost_dense_correct"]))
            for label, row in quality.items()}
    return {"reservation_sha256": hash_file(args.reservation), "quality": quality,
            "deployment": {"default_backend": "native", "graph_candidate": policy["graph_finalist"],
                           "graph_selection_strict_pass": policy["heldout_arms"][policy["graph_finalist"]]["strict_eligible"]
                               if policy["graph_finalist"] else False,
                           "graph_explicit_opt_in": bool(policy["graph_finalist"] and quality[policy["graph_finalist"]]["practical_pass"]),
                           "quantized_candidate": policy["quantized_finalist"]},
            "matched_request_speedups_vs_gguf_bf16": {key: row for key, row in request_pairs.items() if row},
            "late_matched_request_speedups_vs_gguf_bf16": {key: row for key, row in late_fixed.items() if row},
            "late_matched_serving_vs_gguf_bf16": {key: row for key, values in late_waves.items()
                                                 if (row := wave_pairs(reports["llama-late"], values))},
            "late_standalone_vs_queued_graph": {"output_agreement": fixed_token_agreement(reports["graph-isolated"], reports["graph-late"]),
                                               "speedup": pairs(reports["graph-late"], reports["graph-isolated"])},
            "matched_serving_vs_gguf_bf16": {key: value for key in ("graph-1", "graph-2", "graph-4", "native", *concurrent)
                                            if (value := wave_pairs(reports["llama-4"], reports[key]))},
            "matched_serving_vs_serial_graph": {key: wave_pairs(reports["graph-1"], reports[key])
                                                for key in ("graph-2", "graph-4")},
            "serving": {key: value for key, report in reports.items() if (value := waves(report))},
            "full_checkpoint_serial_agreement": isolation,
            "standalone_vs_queued_graph": fixed_token_agreement(reports["graph-isolated"], reports["graph-1"]),
            "upstream_fixed_prefix_agreement": upstream,
            "nondominated": nondominated(axes),
            "latency_vs_worst_kl": nondominated({key: (v[0], v[1]) for key, v in axes.items()}),
            "latency_vs_worst_nll": nondominated({key: (v[0], v[2]) for key, v in axes.items()}),
            "graph_finalist": policy["graph_finalist"], "quantized_finalist": policy["quantized_finalist"],
            "workspace_selection": policy["workspace_selection"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("quality", "timing", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/sonion-phase9-splits-v2.json"))
    parser.add_argument("--reservation", type=Path)
    args = parser.parse_args()
    save(args.output, evaluate(args) if args.reservation else freeze(args))
