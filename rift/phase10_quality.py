"""Score per-request forced continuations inside an actual shared decode batch."""

from collections import deque
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

# Capture before importing the GPU stack; later on-disk edits cannot relabel
# an already imported evaluator during an exploratory run.
_IMPORTED_EVALUATOR_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

import numpy as np
import torch

from .ffn_runtime import install_ffn
from .phase5_analysis import load_model, provenance
from .phase6_dense import save
from .phase7_quant import prefill
from .phase8_benchmark import device_state
from .phase8_eval_suite import read_gzip, save_gzip
from .phase8_graph import StaticDecoder
from .phase8_quality import baseline_path, likelihood
from .phase8_quantize import hash_file
from .phase9_code_grade import verify_sandbox
from .phase9_parity import rows, stock
from .phase9_q8 import torch_greedy
from .phase9_quality import answer, first_change, summarize, task_domain
from .reuse_experiment import _dispatch


def validate_jobs(model, decoder, jobs):
    for prompt, reference in jobs:
        if (not prompt or not reference or len(prompt) + len(reference) > decoder.capacity
                or any(type(t) is not int or not 0 <= t < model.config.vocab_size for t in (*prompt, *reference))):
            raise ValueError("forced jobs require valid IDs, nonempty prefixes and in-capacity continuations")


@torch.inference_mode()
def forced_batch(model, decoder, jobs, *, placements=None, poison=False):
    """Prefill causally, then score reference[t] from exactly prefix+reference[:t].

    Finished lanes are removed before the next replay. Pending jobs can enter a
    recycled lane while other jobs continue; all share the captured GEMM shape.
    Logits are copied before replay overwrites graph-owned output storage.
    """
    validate_jobs(model, decoder, jobs)
    order = list(range(decoder.batch)) if placements is None else list(placements)
    if sorted(order) != list(range(decoder.batch)):
        raise ValueError("placements must permute every captured lane")
    if decoder.active is not None:
        for slot in range(decoder.batch):
            decoder.release_slot(slot)
    pending = deque(enumerate(jobs))
    active, scored, states = {}, {}, []
    while pending or active:
        for slot in order:
            while slot not in active and pending:
                index, (prompt, refs) = pending.popleft()
                fresh = prefill(model, torch.tensor([prompt], device=model.device))
                scored[index] = [fresh.logits[0, -1].float().cpu().numpy()]
                if len(refs) == 1:
                    del fresh
                    continue
                if poison:
                    for pair in decoder.kv:
                        for plane in pair:
                            plane[slot, :, len(prompt):].fill_(float("nan"))
                decoder.initialize(fresh.past_key_values, len(prompt),
                                   torch.tensor([[refs[0]]], device=model.device), slot=slot)
                active[slot] = (index, refs, 1)
                del fresh
        if not active:
            continue
        states.append({"slots": sorted(active), "positions": decoder.position.tolist()})
        logits, _ = decoder.advance()
        copied = logits[:, -1].float().cpu().numpy()
        for slot, (index, refs, step) in list(active.items()):
            scored[index].append(copied[slot].copy())
            if step + 1 == len(refs):
                if decoder.active is not None:
                    decoder.release_slot(slot)
                del active[slot]
            else:
                decoder.token[slot, 0].fill_(refs[step])
                active[slot] = (index, refs, step + 1)
    torch.cuda.synchronize(model.device)
    return [np.stack(scored[i]) for i in range(len(jobs))], states


@torch.inference_mode()
def generated_batch(model, decoder, jobs, *, placements=None, poison=False, fixed=False, trace=None):
    """Natural generation through the same batched operator used by forced_batch."""
    order = list(range(decoder.batch)) if placements is None else list(placements)
    if sorted(order) != list(range(decoder.batch)):
        raise ValueError("placements must permute every captured lane")
    validate_jobs(model, decoder, [(ids, [0]*cap) for ids, cap in jobs])
    if decoder.active is not None:
        for slot in range(decoder.batch):
            decoder.release_slot(slot)
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    pending, active, outputs = deque(enumerate(jobs)), {}, {}
    while pending or active:
        for slot in order:
            while slot not in active and pending:
                index, (prompt, cap) = pending.popleft()
                fresh = prefill(model, torch.tensor([prompt], device=model.device))
                token = fresh.logits[:, -1].argmax(-1, keepdim=True)
                current = token.item()
                outputs[index] = [current]
                if cap == 1 or (not fixed and current in eos):
                    del fresh
                    continue
                if poison:
                    for pair in decoder.kv:
                        for plane in pair:
                            plane[slot, :, len(prompt):].fill_(float("nan"))
                decoder.initialize(fresh.past_key_values, len(prompt), token, slot=slot)
                active[slot] = (index, cap)
                del fresh
        if not active:
            continue
        if trace is not None:
            trace.append({"slots": sorted(active), "positions": decoder.position.tolist()})
        decoder.advance()
        values = decoder.token[:, 0].tolist()
        for slot, (index, cap) in list(active.items()):
            outputs[index].append(values[slot])
            if len(outputs[index]) == cap or (not fixed and values[slot] in eos):
                if decoder.active is not None:
                    decoder.release_slot(slot)
                del active[slot]
    torch.cuda.synchronize(model.device)
    return [outputs[i] for i in range(len(jobs))]


FROZEN_SOURCES = ("rift/phase8_graph.py", "rift/kernels/decode_attention.py", "rift/phase10_quality.py",
                  "rift/phase10_data.py", "rift/phase9_code_grade.py", "rift/phase9_quality.py",
                  "rift/phase9_parity.py", "rift/phase9_q8.py")


def authorize(args):
    if args.backend == "torch" or "heldout" not in args.splits:
        return
    if not args.reservation:
        raise ValueError("held-out candidate scoring requires a frozen finalist reservation")
    policy = json.loads(args.reservation.read_text(encoding="utf-8"))
    if policy["manifest_sha256"] != hash_file(args.manifest):
        raise ValueError("held-out reservation has a different manifest")
    if any(hash_file(Path(name)) != value for name, value in policy["sources"].items()):
        raise ValueError("candidate or evaluator source changed after freezing")
    if policy["sources"].get("rift/phase10_quality.py", _IMPORTED_EVALUATOR_SHA256) != _IMPORTED_EVALUATOR_SHA256:
        raise ValueError("loaded evaluator differs from the frozen source")
    if {"backend": args.backend, "batch": args.batch, "graph": not args.eager,
        "attention": args.attention} not in policy["quality_arms"]:
        raise ValueError("execution state is not reserved")


@torch.inference_mode()
def run(args):
    from .phase10_data import frozen
    tokenizer, cases, inputs = frozen(args)
    verify_sandbox()
    authorize(args)
    args.directory.mkdir(parents=True, exist_ok=True)
    args.references.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model)
    with ExitStack() as scope:
        scope.enter_context(install_ffn(model))
        scope.enter_context(_dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")))
        for split in args.splits:
            dest = args.directory/f"{args.label}-{split}.json.gz"
            if dest.exists():
                raise FileExistsError(dest)
            started = perf_counter()
            group = cases[split][:args.limit] if args.limit else cases[split]
            result = {"backend": args.backend, "batch": args.batch, "graph": not args.eager,
                      "attention": args.attention,
                      "loaded_evaluator_sha256": _IMPORTED_EVALUATOR_SHA256,
                      "label": args.label, "split": split, "manifest_sha256": hash_file(args.manifest),
                      "poison": args.poison, "group_size": 2*args.batch+1,
                      "sources": {p: _IMPORTED_EVALUATOR_SHA256 if p == "rift/phase10_quality.py"
                                  else hash_file(Path(p)) for p in FROZEN_SOURCES},
                      "rows": [], "device_before": device_state()}
            decoder = None
            baseline = None
            if args.backend != "torch":
                baseline = read_gzip(args.directory/f"torch-{split}.json.gz")
                if baseline["manifest_sha256"] != result["manifest_sha256"]:
                    raise ValueError("teacher and candidate manifests differ")
                if [r["id"] for r in baseline["rows"]][:len(group)] != [c.case_id for c in group]:
                    raise ValueError("teacher and candidate cases differ")
                capacity = max(len(inputs[c.case_id]["prompt"]) + max(c.max_new_tokens,
                               len(inputs[c.case_id]["reference"])) for c in group)
                before = torch.cuda.memory_allocated()
                setup = perf_counter()
                decoder = StaticDecoder(model, capacity, batch=args.batch, graph=not args.eager,
                                        compensate_attention=args.attention == "compensated")
                torch.cuda.synchronize()
                result["setup"] = {"ms": (perf_counter()-setup)*1000, "capacity": decoder.capacity,
                                   "cache_bytes": decoder.cache_bytes,
                                   "allocated_bytes": torch.cuda.memory_allocated()-before}
            eos = model.generation_config.eos_token_id
            eos = {eos} if isinstance(eos, int) else set(eos or ())
            stride = 2*args.batch+1 if decoder else 1
            for begin in range(0, len(group), stride):
                selected = group[begin:begin+stride]
                if decoder:
                    jobs = [(inputs[c.case_id]["prompt"], inputs[c.case_id]["reference"]) for c in selected]
                    rotation = (begin//stride) % args.batch
                    placements = [(slot+rotation) % args.batch for slot in range(args.batch)]
                    forced, states = forced_batch(model, decoder, jobs, placements=placements, poison=args.poison)
                    generation_states = []
                    generated = generated_batch(model, decoder,
                        [(inputs[c.case_id]["prompt"], c.max_new_tokens) for c in selected],
                        placements=placements, poison=args.poison, trace=generation_states)
                    result.setdefault("active_state_schedules", []).append({"first_case": begin,
                        "placements": placements, "forced_states": states, "generation_states": generation_states})
                for j, case in enumerate(selected):
                    index = begin+j
                    data = inputs[case.case_id]
                    prompt, refs = data["prompt"], data["reference"]
                    row = {"id": case.case_id, "domain": task_domain(case), "input_tokens": len(prompt),
                           "reference_ids": refs, "max_new_tokens": case.max_new_tokens}
                    if not decoder:
                        logits = rows(model, torch.tensor([prompt], device=model.device), refs, start=stock, batched=True)
                        np.save(baseline_path(args.references, split, index), logits, allow_pickle=False)
                        output = torch_greedy(model, prompt, case.max_new_tokens, start=stock)
                        row["quality"] = {"dense": {**likelihood(logits, logits, refs),
                                                   **answer(tokenizer, case, output, eos)}}
                    else:
                        expected = np.load(baseline_path(args.references, split, index), allow_pickle=False)
                        control = baseline["rows"][index]["quality"]["dense"]
                        row["quality"] = {"dense": control, "candidate": {**likelihood(forced[j], expected, refs),
                                                        **answer(tokenizer, case, generated[j], eos)}}
                        row["first_divergence"] = first_change(control["generated_ids"], generated[j])
                    result["rows"].append(row)
                    print(args.label, split, index+1, flush=True)
            if decoder:
                result.update(summarize(result["rows"]))
                del decoder
                torch.cuda.empty_cache()
            else:
                result["provenance"] = provenance(args.model)
            result["elapsed_seconds"] = perf_counter()-started
            result["device_after"] = device_state()
            save_gzip(dest, result)
            print(args.label, split, "done", result.get("practical_pass"), flush=True)


def main():
    from .phase10_data import arguments, SPLITS
    parser = arguments(__doc__)
    parser.add_argument("--backend", choices=("torch", "batch"), required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--attention", choices=("ordinary", "compensated"), default="ordinary")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, required=True)
    for name in ("directory", "references"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reservation", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--poison", action="store_true")
    args = parser.parse_args()
    if args.limit and "heldout" in args.splits:
        parser.error("the final held-out report must cover the full reserved split")
    if args.backend == "torch" and args.batch != 1:
        parser.error("canonical teacher uses original native batch one")
    if args.backend == "torch" and args.attention != "ordinary":
        parser.error("canonical teacher retains its original native attention")
    run(args)


if __name__ == "__main__":
    main()
