"""Measure fixed work, mixed arrivals, and localhost transport on exact token IDs."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import islice
import json
import os
from pathlib import Path
import random
from statistics import median, quantiles
from threading import Barrier, Thread
from time import perf_counter, process_time
from types import SimpleNamespace
from urllib.request import Request, urlopen

import torch

from .llama_native import NativeWorker
from .ffn_runtime import install_ffn
from .phase5_analysis import load_model
from .phase6_dense import save
from .phase7_llama import completion, server as llama_server
from .phase7_serving import read
from .phase8_benchmark import device_state
from .phase8_quantize import hash_file
from .phase9_data import SEED, SHAPES, arguments, frozen
from .serving.engine import BACKENDS, RiftEngine
from .serving.server import LocalServer
from .reuse_experiment import _dispatch


def percentiles(values):
    return {"p50": median(values), "p95": quantiles(values, n=20, method="inclusive")[-1] if len(values) > 1 else values[0],
            "max": max(values)}


def wave(request, jobs, *, server_cpu=None):
    gate = Barrier(len(jobs) + 1)

    def go(job):
        gate.wait()
        return request(*job)

    with ThreadPoolExecutor(len(jobs)) as pool:
        futures = [pool.submit(go, job) for job in jobs]
        begin, cpu = perf_counter(), process_time()
        cpu_server_start = server_cpu() if server_cpu else None
        gate.wait()
        rows = [future.result() for future in futures]
        elapsed = perf_counter() - begin
        cpu_seconds = process_time() - cpu
        server_cores = (server_cpu() - cpu_server_start) / elapsed if server_cpu else None
    tokens = sum(row["output_tokens"] for row in rows)
    return {"clients": len(jobs), "elapsed_ms": elapsed * 1000, "aggregate_tok_s": tokens / elapsed,
            "output_tokens": tokens, "client_process_cpu_cores": cpu_seconds / elapsed, "server_cpu_cores": server_cores,
            "latency_ms": percentiles([r["wall_ms"] for r in rows]), "rows": rows}


def direct(engine, ids, cap, *, fixed=False):
    start = perf_counter()
    request = engine.create_request(input_ids=ids, max_new_tokens=cap)
    result = engine.submit_fixed(request).future.result() if fixed else engine.generate(request)
    latency = (perf_counter() - start) * 1000
    count = len(result.tokens)
    if fixed and count != cap:
        raise RuntimeError("fixed-work request failed to reach its cap")
    return {**asdict(result), "input_tokens": len(ids), "output_tokens": count, "wall_ms": latency,
            "decode_tok_s": 1000 * (count-1) / result.decode_ms if count > 1 else None,
            "prefill_tok_s": 1000 * len(ids) / result.prefill_ms,
            "time_per_output_ms": result.decode_ms / (count-1) if count > 1 else None}


def loopback(base, ids, cap, *, stream):
    payload = json.dumps({"input_ids": ids, "max_new_tokens": cap, "stream": stream}).encode()
    request = Request(base + "/generate", data=payload, headers={"Content-Type": "application/json"})
    start = perf_counter()
    first = None
    with urlopen(request, timeout=300) as response:
        if stream:
            output = []
            for line in response:
                row = json.loads(line)
                if row["event"] == "token":
                    if first is None:
                        first = perf_counter()
                    output.append(row["id"])
                elif row["event"] == "error":
                    raise RuntimeError(row["error"])
                elif row["event"] == "done":
                    result = row
            if result["tokens"] != output:
                raise RuntimeError("stream and response token sequences differ")
        else:
            result = json.load(response)
    wall = (perf_counter() - start) * 1000
    return {**result, "input_tokens": len(ids), "output_tokens": len(result["tokens"]), "wall_ms": wall,
            "client_ttft_ms": (first-start)*1000 if first is not None else None,
            "transport_and_serialization_ms": wall - result["total_ms"]}


def llama_http(base, ids, cap, *, stream):
    start = perf_counter()
    row = completion(base, ids, cap, stop=True, streaming=stream)
    wall = (perf_counter() - start)*1000
    result = row["final"] if stream else row
    timings = result["timings"]
    if timings["prompt_n"] != len(ids):
        raise RuntimeError(f"llama.cpp evaluated {timings['prompt_n']} of {len(ids)} input tokens")
    return {"input_tokens": len(ids), "output_tokens": timings["predicted_n"], "wall_ms": wall,
            "client_ttft_ms": row["ttft_ms"] if stream else None, "prefill_ms": timings["prompt_ms"],
            "decode_ms": timings["predicted_ms"], "decode_tok_s": timings["predicted_per_second"],
            "queue_transport_and_serialization_ms": wall - timings["prompt_ms"] - timings["predicted_ms"],
            "tokens": row.get("tokens"), "timings": timings, "slot": result.get("id_slot"),
            "finish_reason": result.get("stop_type")}


def jobs_for(shapes, count, rng):
    order = list(shapes)
    rng.shuffle(order)
    return [order[i % len(order)] for i in range(count)]


def warm_workspaces(engine, jobs):
    started = perf_counter()
    rows = []
    count = len(engine.setup)
    for ids, _ in jobs:
        unseen = set(range(count))
        for _ in range(8 * count):
            row = direct(engine, ids, 2, fixed=True)
            rows.append({key: row[key] for key in ("workspace", "input_tokens", "wall_ms", "prefill_ms")})
            unseen.discard(row["workspace"])
            if not unseen:
                break
        if unseen:
            raise RuntimeError(f"prefill warmup missed workspaces {sorted(unseen)}")
    return {"method": "sequential fresh-cache two-token requests until every workspace sees every prompt length",
            "elapsed_ms": 1000*(perf_counter()-started), "rows": rows}


def warm_slots(base, jobs, count):
    started = perf_counter()
    rows = []
    for ids, _ in jobs:
        for slot in range(count):
            before = perf_counter()
            row = read(base, "/completion", {"prompt": ids, "n_predict": 2, "ignore_eos": True,
                "stream": False, "temperature": 0, "cache_prompt": False, "return_tokens": True, "id_slot": slot})
            if row.get("id_slot") != slot or row["timings"]["prompt_n"] != len(ids):
                raise RuntimeError("server prefill warmup used the wrong slot or reused a prompt")
            rows.append({"slot": slot, "input_tokens": len(ids), "wall_ms": 1000*(perf_counter()-before),
                         "timings": row["timings"]})
    return {"method": "fresh-cache two-token requests to each explicit server slot at every prompt length",
            "elapsed_ms": 1000*(perf_counter()-started), "rows": rows}


def waves(args, shapes, modes, report, *, torch_memory=False, server_cpu=None):
    rng = random.Random(args.seed)
    schedule = [(count, mode) for count in args.clients for mode in modes]
    report["waves"] = []
    for index in range(args.repeats):
        rng.shuffle(schedule)
        for count, mode in schedule:
            jobs = jobs_for(shapes, count, random.Random(f"{args.seed}:{index}:{count}"))
            if torch_memory:
                torch.cuda.reset_peak_memory_stats()
            row = wave(modes[mode], jobs, server_cpu=server_cpu)
            if torch_memory:
                row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            row.update({"round": index, "transport": mode})
            report["waves"].append(row)
            print(args.label, mode, count, round(row["aggregate_tok_s"], 1), flush=True)
            save(args.output, report)


def fixed_runs(args, request, report, all_shapes):
    rng = random.Random(args.seed)
    shape_keys = list(SHAPES[:4] if args.quick else SHAPES)
    order = list(shape_keys)
    rng.shuffle(order)
    longest = {n: max(cap for size, cap in shape_keys if size == n) for n, _ in shape_keys}
    cold = {}
    for n, _ in order:
        if n not in cold:
            cap = longest[n]
            cold[n] = request(all_shapes[n, cap], cap)
            print(args.label, "warmup", n, cap, flush=True)
    report["cold_by_input_length"] = cold
    report["fixed"] = []
    for trial in range(args.repeats):
        rng.shuffle(order)
        for n, cap in order:
            row = request(all_shapes[n, cap], cap)
            if row["output_tokens"] != cap:
                raise RuntimeError("different fixed-output work")
            report["fixed"].append({"round": trial, **row})
            print(args.label, n, cap, round(row["wall_ms"], 1), flush=True)
            save(args.output, report)


def cancellation(engine, ids):
    measurements = []
    for _ in range(5):
        request = engine.create_request(input_ids=ids, max_new_tokens=128)
        handle = engine.submit(request, stream=True)
        prefix = tuple(islice(handle.tokens(), 4))
        if len(prefix) < 4:
            raise RuntimeError("cancellation diagnostic reached EOS before its control boundary")
        start = perf_counter()
        handle.cancel()
        result = handle.future.result()
        measurements.append({"observed_prefix": list(prefix), "result": asdict(result),
                             "host_cancel_to_result_ms": (perf_counter()-start)*1000})
    return measurements


def run(args):
    tokenizer, cases, inputs = frozen(args)
    all_shapes = {(n, cap): inputs[f"fixed/{n}/{cap}"]["prompt"] for n, cap in SHAPES}
    mixed = [(all_shapes[key], key[1]) for key in SHAPES[:4]]
    report = {"label": args.label, "seed": args.seed, "context": args.context,
              "device_before": device_state(), "cache_dtype": "bf16", "complete_warmup": args.complete_warmup}
    if args.gguf:
        report["gguf_sha256"] = hash_file(args.gguf)
        os.environ["PATH"] = os.pathsep.join((str(args.binary_dir), str(args.cuda_dir), os.environ["PATH"]))
        if not args.waves_only:
            with NativeWorker(args.binary_dir, args.gguf, cuda_dir=args.cuda_dir, context=args.context) as engine:
                report["setup_ms"] = engine.setup_ms
                report["device_ready"] = device_state()

                def fixed(ids, cap):
                    row = engine.request(ids, cap, stop=False)
                    return {**row, "input_tokens": len(ids), "output_tokens": len(row["tokens"]),
                            "wall_ms": row["request_ms"], "decode_tok_s": 1000 * (cap-1) / row["decode_ms"]}

                fixed_runs(args, fixed, report, all_shapes)
                report["device_loaded_after_fixed"] = device_state()
                report["native_device_buffers"] = [line.strip() for line in engine.log if "buffer size" in line]
        if not args.fixed_only:
            flags = ("-t", "8", "-tb", "8", "-c", str(args.context * args.workspaces), "-np", str(args.workspaces))
            with llama_server(args.binary_dir / "llama-server.exe", args.gguf, "bf16", audit=True, extra_flags=flags) as (base, info):
                import psutil

                report["server"] = info
                process = psutil.Process(info["pid"])

                def server_cpu():
                    times = process.cpu_times()
                    return times.user + times.system

                if args.complete_warmup:
                    report["slot_warmup"] = warm_slots(base, mixed, args.workspaces)
                    report["device_after_slot_warmup"] = device_state()
                wave(lambda ids, cap: llama_http(base, ids, cap, stream=True), mixed)
                waves(args, mixed, {"json": lambda ids, cap: llama_http(base, ids, cap, stream=False),
                                    "stream": lambda ids, cap: llama_http(base, ids, cap, stream=True)},
                      report, server_cpu=server_cpu)
                report["device_loaded_after_waves"] = device_state()
        report["device_after"] = device_state()
        return report
    started = perf_counter()
    model = load_model(args.model)
    torch.cuda.synchronize()
    report["load_ms"] = (perf_counter() - started) * 1000
    if args.backend == "graph-isolated":
        from .phase8_graph import StaticDecoder

        with torch.inference_mode(), install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
            started = perf_counter()
            decoder = StaticDecoder(model, args.context)
            torch.cuda.synchronize()
            report["setup_ms"] = (perf_counter()-started)*1000
            report["device_ready"] = device_state()

            def fixed(ids, cap):
                row = decoder.request(torch.tensor([ids], device=model.device), cap, stop=False)
                return {**row, "input_tokens": len(ids), "output_tokens": len(row["tokens"]),
                        "wall_ms": row["request_ms"], "decode_tok_s": 1000*(cap-1)/row["decode_ms"]}

            fixed_runs(args, fixed, report, all_shapes)
            report["device_loaded_after_fixed"] = device_state()
        return report
    with RiftEngine(model, backend=args.backend, workspaces=args.workspaces, context=args.context) as engine:
        report["workspace_setup"] = engine.setup
        report["device_ready"] = device_state()
        if not args.waves_only:
            def fixed(ids, cap):
                torch.cuda.reset_peak_memory_stats()
                row = direct(engine, ids, cap, fixed=True)
                return {**row, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved()}

            fixed_runs(args, fixed, report, all_shapes)
        if not args.fixed_only:
            if args.complete_warmup:
                report["workspace_warmup"] = warm_workspaces(engine, mixed)
                report["device_after_workspace_warmup"] = device_state()
            with LocalServer(0, engine, tokenizer) as server:
                worker = Thread(target=server.serve_forever)
                worker.start()
                try:
                    base = f"http://127.0.0.1:{server.server_port}"
                    wave(lambda ids, cap: direct(engine, ids, cap), mixed)
                    waves(args, mixed, {"direct": lambda ids, cap: direct(engine, ids, cap),
                                        "json": lambda ids, cap: loopback(base, ids, cap, stream=False),
                                        "stream": lambda ids, cap: loopback(base, ids, cap, stream=True)},
                          report, torch_memory=True)
                    report["cancellation"] = cancellation(engine, all_shapes[512, 128])
                    factual = next(case for case in cases["development"] if case.kind == "factual")
                    ids = inputs[factual.case_id]["prompt"]
                    reference = direct(engine, ids, 32)
                    streamed = loopback(base, ids, 32, stream=True)
                    if (reference["finish_reason"] != "eos" or streamed["finish_reason"] != "eos"
                            or reference["tokens"] != tuple(streamed["tokens"])):
                        raise RuntimeError("full-checkpoint direct and HTTP EOS generation disagreed")
                    report["eos_smoke"] = {"case_id": factual.case_id, "direct": reference, "stream": streamed}
                finally:
                    server.shutdown()
                    worker.join()
        report["device_after"] = device_state()
    return report


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--backend", choices=(*BACKENDS, "graph-isolated"), default="graph")
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--binary-dir", type=Path)
    parser.add_argument("--cuda-dir", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--context", type=int, default=9216)
    parser.add_argument("--workspaces", type=int, default=1)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--complete-warmup", action="store_true",
                        help="prime every workspace or server slot on all tested prefill lengths before load waves")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fixed-only", action="store_true")
    mode.add_argument("--waves-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.gguf and not (args.binary_dir and args.cuda_dir):
        parser.error("GGUF evaluation requires --binary-dir and --cuda-dir")
    if args.backend == "graph-isolated" and (not args.fixed_only or args.workspaces != 1 or args.gguf):
        parser.error("the isolated graph control requires --fixed-only and one workspace")
    if args.repeats < 1 or not args.clients or any(not 1 <= n <= 8 for n in args.clients):
        parser.error("provide positive repeats and client counts from 1 to 8")
    save(args.output, run(args))
