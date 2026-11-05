"""Evaluate continuous slot admission through a shared batched BF16 decode graph."""

from collections import deque
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from .ffn_runtime import install_ffn
from .phase5_analysis import load_model
from .phase6_dense import save
from .phase7_quant import prefill
from .phase8_benchmark import device_state
from .phase8_graph import StaticDecoder
from .phase9_benchmark import percentiles
from .phase9_data import SHAPES, arguments, frozen
from .reuse_experiment import _dispatch


def execute(model, decoder, jobs, *, poison=False):
    """Continuously refill free slots from a FIFO, using one owning CUDA stream."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    pending = deque(enumerate(jobs))
    active = {}
    outputs = {}
    stop_ids = model.generation_config.eos_token_id
    stop_ids = {stop_ids} if isinstance(stop_ids, int) else set(stop_ids or ())

    def finish(slot, reason):
        row = active.pop(slot)
        row["finish_reason"] = reason
        row["total_ms"] = (perf_counter() - started)*1000
        outputs[row["index"]] = row
        decoder.release_slot(slot)

    batch_steps = []
    while pending or active:
        for slot in range(decoder.batch):
            while slot not in active and pending:
                index, (prompt, cap) = pending.popleft()
                admit = perf_counter()
                ids = torch.tensor([prompt], device=model.device)
                first = prefill(model, ids)
                token = first.logits[:, -1].argmax(dim=-1, keepdim=True)
                current = token.item()
                active[slot] = {"index": index, "slot": slot, "queue_ms": (admit-started)*1000,
                                "ttft_ms": (perf_counter()-started)*1000, "tokens": [current], "cap": cap,
                                "input_tokens": len(prompt)}
                if current in stop_ids or cap == 1:
                    finish(slot, "eos" if current in stop_ids else "length")
                    continue
                if poison:
                    for pair in decoder.kv:
                        for plane in pair:
                            plane[slot, :, len(prompt):].fill_(float("nan"))
                decoder.initialize(first.past_key_values, len(prompt), token, slot=slot)
        if not active:
            continue
        step = perf_counter()
        decoder.advance()
        generated = decoder.token[:, 0].tolist()
        batch_steps.append({"active": len(active), "milliseconds": (perf_counter()-step)*1000})
        for slot, row in list(active.items()):
            current = generated[slot]
            row["tokens"].append(current)
            if current in stop_ids or len(row["tokens"]) == row["cap"]:
                finish(slot, "eos" if current in stop_ids else "length")
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    rows = [outputs[index] for index in range(len(jobs))]
    return {"clients": len(jobs), "elapsed_ms": elapsed*1000, "rows": rows, "batch_steps": batch_steps,
            "latency_ms": percentiles([row["total_ms"] for row in rows]),
            "aggregate_tok_s": sum(len(row["tokens"]) for row in rows)/elapsed,
            "peak_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


@torch.inference_mode()
def run(args):
    _, _, tokens = frozen(args)
    model = load_model(args.model)
    jobs = [(tokens[f"fixed/{n}/{cap}"]["prompt"], cap) for n, cap in SHAPES[:4]]
    report = {"device_ready": device_state(), "runs": {}}
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        control = StaticDecoder(model, 9216)
        serial = [control.request(torch.tensor([ids], device=model.device), cap, stop=True)["tokens"]
                  for ids, cap in jobs]
        del control
        for slots in args.slots:
            start = perf_counter()
            decoder = StaticDecoder(model, 9216, batch=slots)
            torch.cuda.synchronize()
            setup = (perf_counter() - start)*1000
            references = [execute(model, decoder, [job])["rows"][0]["tokens"] for job in jobs]
            schedule = ((2, (0, 2)), (4, (3, 1, 2, 0)), (8, (0, 2, 1, 3, 3, 0, 2, 1)))
            trials = []
            for count, order in schedule:
                for repeat in range(args.repeats):
                    result = execute(model, decoder, [jobs[index] for index in order], poison=repeat == 0)
                    result["same_batch_reference"] = [r["tokens"] == references[i] for r, i in zip(result["rows"], order)]
                    result["same_batch_one_reference"] = [r["tokens"] == serial[i] for r, i in zip(result["rows"], order)]
                    result["debug_poison"] = repeat == 0
                    trials.append(result)
                    print(slots, count, round(result["aggregate_tok_s"], 1), result["same_batch_reference"], flush=True)
            report["runs"][slots] = {"setup_ms": setup, "cache_bytes": decoder.cache_bytes, "trials": trials}
            del decoder
            torch.cuda.empty_cache()
            save(args.output, report)
    report["device_after"] = device_state()
    return report


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--slots", type=int, nargs="+", choices=(2, 4, 8), default=[2, 4])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, run(args))
