"""Analysis-only companion, placement, refill, and native full-prefill controls.

These are numerical diagnostics, not task-quality or serving-speed claims.
Only frozen analysis examples and the reserved 512-token timing prompt are used.
Short companion references may be repeated to create valid forced prefixes;
the resulting artificial continuations are explicitly identified in each row.
"""

from contextlib import ExitStack
import gc
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .ffn_runtime import install_ffn
from .phase5_analysis import load_model, provenance
from .phase6_dense import save
from .phase8_benchmark import device_state
from .phase8_graph import StaticDecoder
from .phase8_quality import baseline_path, likelihood
from .phase8_quantize import hash_file
from .phase9_parity import stock
from .phase10_data import arguments, frozen
from .phase10_quality import forced_batch
from .reuse_experiment import _dispatch


SOURCES = ("rift/phase10_companions.py", "rift/phase10_data.py", "rift/phase10_quality.py",
           "rift/phase8_graph.py", "rift/kernels/decode_attention.py", "rift/phase7_quant.py",
           "rift/ffn_runtime.py", "rift/phase9_parity.py", "rift/phase8_quality.py")


def reference_prefix(reference, length):
    if not reference or not 1 <= length <= 16:
        raise ValueError("diagnostic references require nonempty IDs and at most sixteen tokens")
    return (list(reference) * ((length+len(reference)-1)//len(reference)))[:length]


def sources_for(cases, inputs):
    analysis = cases["analysis"]
    target = next(case for case in analysis if case.case_id.startswith("phase10/analysis/coding/"))
    short = min((case for case in analysis if case.kind == "factual"),
                key=lambda case: len(inputs[case.case_id]["prompt"]))
    long = max((case for case in analysis if case.case_id.startswith("qasper/")),
               key=lambda case: len(inputs[case.case_id]["prompt"]))
    result = {name: {"id": case.case_id, **inputs[case.case_id]}
              for name, case in (("target", target), ("short", short), ("long", long))}
    if len(result["target"]["reference"]) < 8:
        raise ValueError("analysis target must supply eight original reference tokens")
    return result


def placements(batch, count):
    """Deduplicate identical permutations while retaining their intended labels."""
    output = {}
    for label, target in (("first", 0), ("last", batch-1), ("cyclic", count % batch)):
        order = tuple((target+i) % batch for i in range(batch))
        output.setdefault(order, []).append(label)
    return [{"order": list(order), "labels": labels} for order, labels in output.items()]


def scenarios(batch):
    if batch not in (1, 2, 4, 8):
        raise ValueError("unsupported captured capacity")
    output = []
    for count in range(1, batch+1):
        for mode in (("alone",) if count == 1 else ("identical", "unrelated_short", "long_document")):
            for placement in placements(batch, count):
                jobs = [{"source": "target", "length": 8}]
                for i in range(1, count):
                    source = "target" if mode == "identical" else "long" if mode == "long_document" and i == 1 else "short"
                    jobs.append({"source": source, "length": 8 if source == "target" else 8+(i % 9)})
                output.append({"kind": "companions", "initial_active_count": count, "mode": mode,
                               **placement, "jobs": jobs})
    # The first A finishes before the 16-token companions. Two A refills make
    # another A remain live while the original long companions are removed.
    jobs = [{"source": "target", "length": 8}] + [{"source": "short", "length": 16} for _ in range(batch-1)]
    jobs += [{"source": "target", "length": 8}, {"source": "target", "length": 8},
             {"source": "long", "length": 9}, {"source": "short", "length": 8},
             {"source": "target", "length": 8}]
    output.append({"kind": "refill", "initial_active_count": batch, "mode": "heterogeneous_fifo",
                   "order": list(reversed(range(batch))), "labels": ["last", "refill"], "jobs": jobs})
    return output


def materialize(plan, sources):
    jobs, metadata = [], []
    for spec in plan["jobs"]:
        source = sources[spec["source"]]
        refs = reference_prefix(source["reference"], spec["length"])
        jobs.append((source["prompt"], refs))
        metadata.append({"source": spec["source"], "case_id": source["id"],
                         "prompt_tokens": len(source["prompt"]), "reference_ids": refs,
                         "original_reference_tokens": len(source["reference"]),
                         "reference_repeated": len(refs) > len(source["reference"])})
    return jobs, metadata


def expected_states(jobs, batch, order):
    """CPU simulation of causal admission and per-lane next-token positions."""
    pending = iter(enumerate(jobs))
    waiting = next(pending, None)
    active, result = {}, []
    while waiting is not None or active:
        for slot in order:
            while slot not in active and waiting is not None:
                index, (prompt, refs) = waiting
                waiting = next(pending, None)
                if len(refs) > 1:
                    active[slot] = (index, len(prompt), len(refs), 1)
        if not active:
            continue
        result.append({"slots": sorted(active),
                       "positions": [active[slot][1]+active[slot][3]-1 if slot in active else 0
                                     for slot in range(batch)],
                       "jobs": {str(slot): value[0] for slot, value in active.items()}})
        for slot, (index, prompt, length, step) in list(active.items()):
            if step+1 == length:
                del active[slot]
            else:
                active[slot] = index, prompt, length, step+1
    return result


def validate_states(actual, expected):
    if len(actual) != len(expected) or any(
        before["slots"] != after["slots"] or before["positions"] != after["positions"]
        for before, after in zip(actual, expected, strict=True)
    ):
        raise RuntimeError("observed active lanes or cache positions differ from the causal schedule")


def matrix_summary(actual, reference, refs):
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise RuntimeError("nonfinite active full-vocabulary logits")
    different = np.flatnonzero(np.any(actual != reference, axis=1))
    difference = actual.astype(np.float64)-reference.astype(np.float64)
    denominator = max(float(np.square(reference.astype(np.float64)).mean()), 1e-30)
    top = np.partition(actual, -2, axis=1)[:, -2:]
    return {**likelihood(actual, reference, refs), "exact_logits": bool(np.array_equal(actual, reference)),
            "first_different_logit_position": int(different[0]) if len(different) else None,
            "greedy_id_changes": int((actual.argmax(-1) != reference.argmax(-1)).sum()),
            "top_two_margins": (top.max(-1)-top.min(-1)).tolist(),
            "nmse": float(np.square(difference).mean()/denominator),
            "logits_sha256": sha256(np.ascontiguousarray(actual).tobytes()).hexdigest()}


@torch.inference_mode()
def native_full_prefill(model, ids, target, batches, repeats):
    """Original native full prompts at actual Bx512 shape, not repeated caches."""
    reference_hidden = reference_logits = None
    records = []
    for batch in batches:
        for repeat in range(repeats):
            hidden, handles = {}, []
            for index, layer in enumerate(model.model.layers):
                def collect(_module, _args, value, index=index):
                    value = value[0] if isinstance(value, tuple) else value
                    hidden[index] = value[:, -1].detach().clone()
                handles.append(layer.register_forward_hook(collect))
            try:
                started = perf_counter()
                output = stock(model, ids.repeat(batch, 1))
                torch.cuda.synchronize(model.device)
                wall = 1000*(perf_counter()-started)
                logits = output.logits[:, -1].float().cpu().numpy()
                values = {i: value.float().cpu().numpy() for i, value in hidden.items()}
            finally:
                for handle in handles:
                    handle.remove()
            if reference_logits is None:
                reference_logits, reference_hidden = logits[:1].copy(), {i: value[:1].copy() for i, value in values.items()}
            layers = []
            for index, value in values.items():
                baseline = reference_hidden[index]
                difference = value.astype(np.float64)-baseline.astype(np.float64)
                layers.append({"layer": index, "first_slot_nmse": float(np.square(difference[:1]).mean()/max(
                    float(np.square(baseline.astype(np.float64)).mean()), 1e-30)),
                    "first_slot_max_abs": float(np.abs(difference[:1]).max()),
                    "maximum_slot_difference": float(np.abs(value-value[:1]).max())})
            records.append({"batch": batch, "repeat": repeat, "input_tokens_per_slot": ids.shape[1],
                            "original_native_full_prefill": True, "instrumented_wall_ms": wall,
                            "layers_last_hidden": layers,
                            "slots_vs_batch_one": [matrix_summary(row[None], reference_logits, [target]) for row in logits]})
            del output, hidden, values, logits
    return {"scope": "Original native full 512-token prefill with repeated input rows; hooks and synchronization are instrumented diagnostics, not serving timings.",
            "target_token": target, "rows": records}


@torch.inference_mode()
def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer, cases, inputs = frozen(args)
    sources = sources_for(cases, inputs)
    analysis_index = next(i for i, case in enumerate(cases["analysis"]) if case.case_id == sources["target"]["id"])
    native_path = baseline_path(args.references, "analysis", analysis_index)
    native = np.load(native_path, allow_pickle=False, mmap_mode="r")[:8].copy()
    report = {"scope": __doc__, "manifest_sha256": hash_file(args.manifest),
              "sources": {name: hash_file(Path(name)) for name in SOURCES},
              "analysis_sources": {name: {"id": value["id"], "prompt_tokens": len(value["prompt"]),
                    "original_reference_ids": value["reference"]} for name, value in sources.items()},
              "native_analysis_reference_sha256": hash_file(native_path), "repeats": args.repeats,
              "full_vocabulary_scored": True, "candidate_logit_storage": "SHA256 and full-vocabulary per-token metrics; candidate matrices are not persisted",
              "allocation_policy": "One decoder at a time; synchronize, destroy, collect, and empty the unused allocator cache between captured capacities.",
              "task_quality_claim": False, "rows": [], "complete": False, "device_before": device_state()}
    model = load_model(args.model)
    report["provenance"] = provenance(args.model)
    target_refs = sources["target"]["reference"][:8]
    with _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        ids = torch.tensor([inputs["fixed/512/128"]["prompt"]], device=model.device)
        report["native_full_prefill"] = native_full_prefill(model, ids, target_refs[0], (1, 2, 4, 8), args.repeats)
        del ids
    save(args.output, report)
    with ExitStack() as scope:
        scope.enter_context(install_ffn(model))
        scope.enter_context(_dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")))
        for batch in args.batches:
            capacity = max(len(value["prompt"])+16 for value in sources.values())
            torch.cuda.reset_peak_memory_stats(model.device)
            before = torch.cuda.memory_allocated(model.device)
            started = perf_counter()
            decoder = StaticDecoder(model, capacity, batch=batch)
            torch.cuda.synchronize(model.device)
            setup = {"captured_capacity": batch, "context": decoder.capacity, "cache_bytes": decoder.cache_bytes,
                     "allocated_bytes": torch.cuda.memory_allocated(model.device)-before,
                     "preparation_ms": 1000*(perf_counter()-started)}
            baseline, _ = forced_batch(model, decoder, [(sources["target"]["prompt"], target_refs)], poison=True)
            baseline = baseline[0]
            report.setdefault("same_capacity_controls", []).append({**setup,
                "vs_original_native": matrix_summary(baseline, native, target_refs)})
            plans = scenarios(batch)
            for number, plan in enumerate(plans):
                jobs, metadata = materialize(plan, sources)
                expected = expected_states(jobs, batch, plan["order"])
                first = None
                for repeat in range(args.repeats):
                    output, states = forced_batch(model, decoder, jobs, placements=plan["order"], poison=True)
                    validate_states(states, expected)
                    if not all(np.isfinite(value).all() for value in output):
                        raise RuntimeError("a companion request produced nonfinite active logits")
                    details = []
                    for index, meta in enumerate(metadata):
                        if meta["source"] == "target":
                            details.append({"job_index": index,
                                "vs_same_capacity_alone": matrix_summary(output[index], baseline, target_refs),
                                "vs_original_native": matrix_summary(output[index], native, target_refs),
                                "vs_first_repeat": matrix_summary(output[index], (first or output)[index], target_refs)})
                    report["rows"].append({"captured_capacity": batch, "scenario": number, "repeat": repeat,
                        **{key: value for key, value in plan.items() if key != "jobs"}, "requests": metadata,
                        "states": [{**state, "expected_job_by_slot": predicted["jobs"]} for state, predicted in zip(states, expected, strict=True)],
                        "all_request_logits_finite": True, "target_comparisons": details})
                    if first is None:
                        first = output
                del first, output
                if (number+1) % 10 == 0:
                    save(args.output, report)
                    print("companions", batch, number+1, "/", len(plans), flush=True)
            torch.cuda.synchronize(model.device)
            report.setdefault("memory", []).append({"captured_capacity": batch,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(model.device),
                "reserved_bytes": torch.cuda.memory_reserved(model.device), "device_after_capacity": device_state()})
            del decoder, baseline
            gc.collect()
            torch.cuda.empty_cache()
            save(args.output, report)
            print("companions", batch, "complete", flush=True)
    report["device_after"] = device_state()
    report["complete"] = True
    save(args.output, report)
    return report


def main():
    parser = arguments(__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", choices=(1, 2, 4, 8), default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("companion repeatability requires at least two repeats")
    run(args)


if __name__ == "__main__":
    main()
