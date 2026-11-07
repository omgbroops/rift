"""Separate cache allocation and capture spans in static decoder preparation."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .ffn_runtime import install_ffn
from .phase5_analysis import load_model
from .phase6_dense import save
from .phase8_benchmark import device_state
from .phase8_graph import StaticDecoder
from .phase8_quantize import hash_file
from .reuse_experiment import _dispatch


@torch.inference_mode()
def run(args):
    model = load_model(args.model)
    original_zeros, original_capture = torch.zeros, torch.cuda.graph
    allocations, captures = [], []

    def zeros(size, *positional, **kwargs):
        if not isinstance(size, tuple) or len(size) != 4:
            return original_zeros(size, *positional, **kwargs)
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        before = perf_counter()
        begin.record()
        result = original_zeros(size, *positional, **kwargs)
        end.record()
        allocations.append({"begin": begin, "end": end, "host_ms": 1000*(perf_counter()-before), "bytes": result.nbytes})
        return result

    @contextmanager
    def capture(*positional, **kwargs):
        before = perf_counter()
        with original_capture(*positional, **kwargs):
            yield
        captures.append(1000*(perf_counter()-before))

    torch.cuda.synchronize()
    before_bytes = torch.cuda.memory_allocated()
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        started = perf_counter()
        with patch("torch.zeros", zeros), patch("torch.cuda.graph", capture):
            decoder = StaticDecoder(model, args.context)
            torch.cuda.synchronize()
        total = 1000*(perf_counter()-started)
    if len(allocations) != 2*len(model.model.layers) or len(captures) != 1:
        raise RuntimeError("setup instrumentation missed expected allocation or capture operations")
    rows = [{"host_ms": row["host_ms"], "gpu_event_span_ms": row["begin"].elapsed_time(row["end"]), "bytes": row["bytes"]}
            for row in allocations]
    host = sum(row["host_ms"] for row in rows)
    return {"context": args.context, "instrumented_setup_ms": total, "cache_allocation_host_ms": host,
            "cache_allocation_gpu_event_spans_ms": sum(row["gpu_event_span_ms"] for row in rows),
            "capture_scope_host_ms": captures[0], "other_setup_ms": total-host-captures[0],
            "cache_bytes": decoder.cache_bytes, "allocation_rows": rows,
            "additional_allocated_bytes": torch.cuda.memory_allocated()-before_bytes,
            "device_ready": device_state(),
            "graph_source_sha256": hash_file(Path("rift/phase8_graph.py")),
            "measurement": "Instrumented constructor. GPU event spans include host allocation delays. Timing arms use the ordinary constructor."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--context", type=int, default=9216)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, run(args))
