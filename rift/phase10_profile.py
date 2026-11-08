"""Isolated shared-graph decode scaling, not an end-to-end serving benchmark.

All trials ignore EOS and execute an exact number of decode steps. Sync mode
copies candidate IDs after every replay, as a natural-EOS/cancellation loop
would; queued mode copies outputs after all replays and is a microcontrol.
CUDA-event spans include any gaps between launches. CPU spans and logical byte
estimates are not hardware counters or measured DRAM traffic. No CUPTI data is
collected. One graph capacity and one fresh prompt cache are resident at a time.
"""

import argparse
import gc
from pathlib import Path
import random
from statistics import median
from time import perf_counter, process_time
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from .ffn_runtime import install_ffn
from .phase5_analysis import load_model, provenance
from .phase6_dense import save
from .phase7_quant import prefill
from .phase8_benchmark import device_state
from .phase8_graph import StaticDecoder
from .reuse_experiment import _dispatch


SEED = 109713


def memory(model):
    return {"allocated_bytes": torch.cuda.memory_allocated(model.device),
            "reserved_bytes": torch.cuda.memory_reserved(model.device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(model.device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(model.device)}


def graph_memory(decoder):
    scratch = sum(tensor.nbytes for tensor in decoder.scratch)
    metadata = sum(tensor.nbytes for tensor in (decoder.position, decoder.token, decoder.outputs))
    if decoder.active is not None:
        metadata += decoder.active.nbytes
    result = {"kv_bytes": decoder.cache_bytes, "scratch_bytes": scratch,
              "position_token_active_output_bytes": metadata,
              "explicit_static_tensor_bytes": decoder.cache_bytes + scratch + metadata,
              "captured_logits_hidden_bytes": decoder.last_logits.nbytes + decoder.last_hidden.nbytes}
    try:
        pool = decoder.graph.pool()
        segments = torch.cuda.memory_snapshot(mempool_id=pool)
        result["private_pool"] = {"method": "allocator memory_snapshot filtered by graph.pool()",
                                  "pool_id": list(pool), "segments": len(segments),
                                  "reserved_segment_bytes": sum(row["total_size"] for row in segments),
                                  "allocated_block_bytes": sum(row["allocated_size"] for row in segments),
                                  "active_block_bytes": sum(row["active_size"] for row in segments)}
    except (AttributeError, RuntimeError, TypeError, KeyError) as error:
        result["private_pool"] = {"unavailable": str(error),
                                  "note": "No private-pool byte count is inferred from the total allocator delta."}
    return result


def prompt_ids(tokenizer, count):
    text = ("The technical incident ledger records owners, timestamps, evidence, "
            "and explicit follow-up actions. Review the record in order. ")
    unit = tokenizer.encode(text, add_special_tokens=False)
    return (unit*((count+len(unit)-1)//len(unit)))[:count]


def initialize(decoder, fresh, active):
    """Control setup: copy every lane, then release inactive lanes explicitly."""
    length = fresh.past_key_values.get_seq_length()
    token = fresh.logits[:, -1].argmax(-1, keepdim=True)
    started = perf_counter()
    for slot in range(decoder.batch):
        decoder.initialize(fresh.past_key_values, length, token, slot=slot)
    if decoder.batch > 1:
        for slot in range(active, decoder.batch):
            decoder.release_slot(slot)
    torch.cuda.synchronize(decoder.model.device)
    return 1000*(perf_counter()-started)


def copied_outputs(decoder, length, steps, active):
    source = decoder.outputs[length:length+steps].unsqueeze(0) if decoder.batch == 1 else (
        decoder.outputs[:active, length:length+steps])
    result = source.tolist()
    if len(result) != active or any(len(row) != steps for row in result):
        raise RuntimeError("fixed decode output accounting differs from the requested active work")
    return result


def warmup(decoder, fresh, active, steps, mode):
    initialized = initialize(decoder, fresh, active)
    started = perf_counter()
    for _ in range(steps):
        decoder.advance()
        if mode == "sync":
            decoder.token[:, 0].tolist()
    torch.cuda.synchronize(decoder.model.device)
    return {"steps": steps, "mode": mode, "initialization_ms": initialized,
            "wall_ms": 1000*(perf_counter()-started),
            "positions_after": decoder.position.tolist()}


def copy_control(decoder, repeats):
    """Copy-only observation after all GPU work, not a subtraction estimator."""
    torch.cuda.synchronize(decoder.model.device)
    times = []
    for _ in range(repeats):
        before = perf_counter()
        decoder.token[:, 0].tolist()
        times.append(1000*(perf_counter()-before))
    return {"scope": "already-synchronized token D2H plus Python list conversion",
            "raw_ms": times, "median_ms": median(times)}


def measure(decoder, fresh, active, steps, mode, parameter_bytes, projection_elements, copy_repeats):
    initialized = initialize(decoder, fresh, active)
    length = fresh.past_key_values.get_seq_length()
    expected_before = [length if slot < active else 0 for slot in range(decoder.batch)]
    before = decoder.position.tolist()
    if before != expected_before:
        raise RuntimeError("profile initialization left the wrong per-lane positions")
    # Materialize timing events before the window. Re-record overhead remains
    # in the measured wall time and is reported independently of advance().
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(steps)]
    stream = torch.cuda.current_stream(decoder.model.device)
    preparing_events = perf_counter()
    for begin, end in events:
        begin.record(stream)
        end.record(stream)
    stream.synchronize()
    event_preparation_ms = 1000*(perf_counter()-preparing_events)
    empty_event_span_median_ms = median(begin.elapsed_time(end) for begin, end in events)
    records = []
    total_start, cpu_start = perf_counter(), process_time()
    for index, (begin, end) in enumerate(events):
        step_start = perf_counter()
        begin.record(stream)
        launch_start = perf_counter()
        decoder.advance()
        launch_end = perf_counter()
        end.record(stream)
        recorded = perf_counter()
        values = None
        if mode == "sync":
            values = decoder.token[:, 0].tolist()
        finished = perf_counter()
        records.append({"step": index, "active_rows": active, "captured_rows": decoder.batch,
                        "host_advance_ms": 1000*(launch_end-launch_start),
                        "event_record_host_ms": 1000*((launch_start-step_start)+(recorded-launch_end)),
                        "token_d2h_and_wait_ms": 1000*(finished-recorded) if mode == "sync" else None,
                        "step_host_wall_ms": 1000*(finished-step_start),
                        "candidate_ids_all_lanes": values})
    drain_start = perf_counter()
    stream.synchronize()
    drained = perf_counter()
    outputs = copied_outputs(decoder, length, steps, active)
    copied = perf_counter()
    elapsed = copied-total_start
    cpu_seconds = process_time()-cpu_start
    after = decoder.position.tolist()
    expected_after = [length+steps if slot < active else 0 for slot in range(decoder.batch)]
    if after != expected_after:
        raise RuntimeError("inactive positions changed or active decode work was skipped")
    if mode == "sync" and any(row["candidate_ids_all_lanes"][:active] != [values[i] for values in outputs]
                              for i, row in enumerate(records)):
        raise RuntimeError("per-step D2H candidates differ from the indexed device outputs")
    kv_per_lane_position = decoder.cache_bytes // (decoder.batch*decoder.capacity)
    for i, ((start_event, end_event), row) in enumerate(zip(events, records, strict=True)):
        row["cuda_event_span_ms"] = start_event.elapsed_time(end_event)
        row["active_token_ids"] = [values[i] for values in outputs]
        row["logical_kv_read_bytes"] = kv_per_lane_position*(active*(length+i+1)+(decoder.batch-active))
        row["logical_kv_write_bytes"] = kv_per_lane_position*decoder.batch
    span_sum = sum(row["cuda_event_span_ms"] for row in records)
    active_tokens = sum(len(row) for row in outputs)
    return {"mode": mode, "active": active, "captured_capacity": decoder.batch,
            "prompt_tokens": length, "decode_steps": steps, "actual_active_decode_tokens": active_tokens,
            "computed_lane_steps": decoder.batch*steps, "inactive_lane_steps": (decoder.batch-active)*steps,
            "logical_active_fraction": active/decoder.batch,
            "logical_projection_macs": decoder.batch*steps*projection_elements,
            "useful_active_projection_macs": active*steps*projection_elements,
            "inactive_projection_macs": (decoder.batch-active)*steps*projection_elements,
            "projection_work_scope": "Dense linear weight elements times executed rows; excludes attention, biases, normalization, and hardware padding.",
            "positions_before": before, "positions_after": after,
            "control_initialization_ms": initialized,
            "event_preparation_ms": event_preparation_ms,
            "empty_event_span_median_ms": empty_event_span_median_ms,
            "wall_ms": 1000*elapsed, "host_cpu_seconds": cpu_seconds,
            "process_cpu_cores": cpu_seconds/elapsed,
            "final_stream_drain_ms": 1000*(drained-drain_start),
            "final_active_outputs_copy_ms": 1000*(copied-drained),
            "active_decode_tok_s": active_tokens/elapsed,
            "cuda_event_span_sum_ms": span_sum,
            "cuda_event_step_median_ms": median(row["cuda_event_span_ms"] for row in records),
            "one_parameter_pass_normalized_gb_s": parameter_bytes*steps/span_sum/1e6,
            "active_token_parameter_equivalent_gb_s": parameter_bytes*active_tokens/span_sum/1e6,
            "parameter_bandwidth_scope": "Logical parameter-byte normalization, not measured DRAM bandwidth or hardware utilization.",
            "token_copy_control": copy_control(decoder, copy_repeats),
            "active_token_ids": outputs, "raw_steps": records}


@torch.inference_mode()
def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"scope": __doc__, "seed": args.seed, "context": args.context,
              "lengths": args.lengths, "batches": args.batches, "steps": args.steps,
              "warmup_steps": args.warmup_steps, "repeats": args.repeats, "modes": args.modes,
              "eos": "Ignored: exact fixed-step isolated decoder profiling only.",
              "prefill_output_token_counted": False,
              "inactive_policy": "Inactive lanes still execute projections/FFNs, update their own cache row zero and token buffers, and do not advance positions.",
              "device_before_model": device_state(), "capacities": [], "failures": []}
    load_started = perf_counter()
    model = load_model(args.model)
    torch.cuda.synchronize(model.device)
    report["model_load_ms"] = 1000*(perf_counter()-load_started)
    report["provenance"] = provenance(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    report["model"] = {"unique_parameter_bytes": sum(p.nbytes for p in model.parameters()),
                       "buffer_bytes": sum(b.nbytes for b in model.buffers()),
                       "linear_projection_weight_elements": sum(module.weight.numel() for module in model.modules()
                                                                if isinstance(module, torch.nn.Linear)),
                       **memory(model), "device_loaded": device_state()}
    parameter_bytes = report["model"]["unique_parameter_bytes"]
    projection_elements = report["model"]["linear_projection_weight_elements"]
    rng = random.Random(args.seed)
    references = {}
    first_lanes = {}
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        for batch in args.batches:
            decoder = fresh = None
            phase = "graph_setup"
            try:
                torch.cuda.synchronize(model.device)
                torch.cuda.reset_peak_memory_stats(model.device)
                before = memory(model)
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                setup_started = perf_counter()
                decoder = StaticDecoder(model, args.context, batch=batch)
                end.record()
                torch.cuda.synchronize(model.device)
                setup_ms = 1000*(perf_counter()-setup_started)
                after = memory(model)
                owned = graph_memory(decoder)
                row = {"captured_capacity": batch, "cache_positions": decoder.capacity,
                       "setup_wall_ms": setup_ms, "setup_cuda_event_span_ms": begin.elapsed_time(end),
                       "setup_cuda_span_scope": "Event span including setup launch and host/capture gaps, not pure GPU instructions.",
                       "allocator_before_setup": before, "allocator_after_setup": after,
                       "setup_additional_allocated_bytes": after["allocated_bytes"]-before["allocated_bytes"],
                       "setup_additional_reserved_bytes": after["reserved_bytes"]-before["reserved_bytes"],
                       "storage": owned, "device_ready": device_state(), "prefills": [], "trials": []}
                report["capacities"].append(row)
                lengths = args.lengths[:]
                rng.shuffle(lengths)
                row["length_order"] = lengths
                for length in lengths:
                    phase = f"prefill/{length}"
                    torch.cuda.reset_peak_memory_stats(model.device)
                    ids = torch.tensor([prompt_ids(tokenizer, length)], device=model.device)
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                    started = perf_counter()
                    fresh = prefill(model, ids)
                    end.record()
                    torch.cuda.synchronize(model.device)
                    row["prefills"].append({"prompt_tokens": length, "wall_ms": 1000*(perf_counter()-started),
                                            "cuda_event_span_ms": begin.elapsed_time(end),
                                            "source_cache_bytes": sum(t.nbytes for layer in fresh.past_key_values.layers
                                                                      for t in (layer.keys, layer.values)),
                                            "memory": memory(model), "device": device_state()})
                    schedule = [(repeat, active, mode) for repeat in range(args.repeats)
                                for active in range(1, batch+1) for mode in args.modes]
                    rng.shuffle(schedule)
                    for repeat, active, mode in schedule:
                        phase = f"decode/{length}/{active}/{mode}/{repeat}"
                        torch.cuda.reset_peak_memory_stats(model.device)
                        warm = warmup(decoder, fresh, active, args.warmup_steps, mode)
                        result = measure(decoder, fresh, active, args.steps, mode, parameter_bytes,
                                         projection_elements, args.copy_repeats)
                        result.update({"repeat": repeat, "warmup": warm, "memory": memory(model)})
                        key = batch, length, active
                        expected = references.setdefault(key, result["active_token_ids"])
                        result["matches_first_geometry_reference"] = result["active_token_ids"] == expected
                        single = first_lanes.setdefault((batch, length), result["active_token_ids"][0])
                        result["slot_zero_matches_other_active_counts"] = result["active_token_ids"][0] == single
                        row["trials"].append(result)
                        print("profile", batch, length, active, mode, repeat,
                              round(result["active_decode_tok_s"], 2), flush=True)
                        save(args.output, report)
                    fresh = None
                    gc.collect()
                row["device_after_trials"] = device_state()
            except torch.OutOfMemoryError as error:
                report["failures"].append({"batch": batch, "phase": phase, "error": str(error),
                                            "memory": memory(model), "device": device_state()})
                print("profile OOM", batch, phase, flush=True)
                save(args.output, report)
            finally:
                fresh = decoder = None
                gc.collect()
                torch.cuda.synchronize(model.device)
                torch.cuda.empty_cache()
            report["device_after_capacity"] = device_state()
            save(args.output, report)
    report["complete"] = True
    report["matrix_complete"] = not report["failures"]
    report["device_after"] = device_state()
    save(args.output, report)
    return report


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--context", type=int, default=9216)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 8192])
    parser.add_argument("--batches", type=int, nargs="+", choices=(1, 2, 4, 8), default=[1, 2, 4, 8])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--copy-repeats", type=int, default=5)
    parser.add_argument("--modes", nargs="+", choices=("sync", "queued"), default=["sync", "queued"])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (not 2 <= args.context <= 16384 or args.steps < 1 or args.warmup_steps < 1 or args.repeats < 1
            or args.copy_repeats < 1 or len(set(args.batches)) != len(args.batches)
            or len(set(args.modes)) != len(args.modes) or len(set(args.lengths)) != len(args.lengths)
            or any(n < 1 or n+max(args.steps, args.warmup_steps) > args.context for n in args.lengths)):
        parser.error("unique positive settings and all fixed decode positions must fit the configured context")
    return args


if __name__ == "__main__":
    run(arguments())
