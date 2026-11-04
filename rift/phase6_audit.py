"""Isolate full-width FFN costs and measure real fresh-prefill graph capture."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .dense_ffn import FreshPrefillGraph, fused_projections, native_ffn
from .ffn_probe import EventStages, dense_ffn, packed_ffn
from .ffn_runtime import FFNPolicy, install_ffn, prefill_ffn
from .kernels.dense_norm import rms_norm
from .phase5_analysis import load_model, provenance
from .reuse_experiment import _dispatch


def nmse(actual, expected):
    expected = expected.float()
    return ((actual.float() - expected).square().sum() / expected.square().sum().clamp_min(1e-20)).item()


def samples(arms, repeats, seed):
    rng = random.Random(seed)
    order = list(arms)
    rows = []
    for _ in range(repeats):
        rng.shuffle(order)
        row = {}
        for name in order:
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated()
            begin = perf_counter()
            start.record()
            value = arms[name]()
            submitted = perf_counter()
            stop.record()
            stop.synchronize()
            row[name] = {"cuda_ms": start.elapsed_time(stop), "wall_ms": (perf_counter() - begin) * 1000,
                         "submit_ms": (submitted - begin) * 1000,
                         "peak_extra_bytes": torch.cuda.max_memory_allocated() - allocated}
            del value
        rows.append(row)
    return rows


def compiled_ffn(x, gate, up, down):
    g, u = F.linear(x, gate), F.linear(x, up)
    # Spell out the native BF16 intermediate rounding for Inductor.
    a = F.silu(g.float()).to(x.dtype).float() * u.float()
    return F.linear(a.to(x.dtype), down)


def audit_mlp(mlp, lengths, repeats, seed):
    gate, up, down = (p.weight for p in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
    pair = torch.cat((gate, up))
    original_blas = torch.backends.cuda.preferred_blas_library()
    compiled = torch.compile(compiled_ffn, fullgraph=True, dynamic=True,
                             options={"triton.cudagraphs": False})
    report = {}
    for size in lengths:
        torch.manual_seed(seed + size)
        x = torch.randn(1, size, gate.size(1), device=gate.device, dtype=gate.dtype)

        def run_lt(stage):
            torch.backends.cuda.preferred_blas_library("cublaslt")
            try:
                return dense_ffn(x, gate, up, down, stage, fused_activation=True)
            finally:
                torch.backends.cuda.preferred_blas_library(original_blas)

        def project(stage, tile):
            with stage("gate_up_activation"):
                act = fused_projections(x, gate, up, tile=tile)
            with stage("down"):
                return F.linear(act, down)

        candidates = {
            "native": lambda stage: dense_ffn(x, gate, up, down, stage),
            "phase4_fused": lambda stage: dense_ffn(x, gate, up, down, stage, fused_activation=True),
            "cuBLASLt_preferred": run_lt,
            "concatenated": lambda stage: packed_ffn(x, pair, down, stage),
            "inductor": lambda stage: compiled(x, gate, up, down),
        }
        for tile in ((32, 64, 32), (64, 64, 32), (64, 128, 32), (64, 64, 64)):
            candidates[f"epilogue_{'x'.join(map(str, tile))}"] = (
                lambda stage, tile=tile: project(stage, tile)
            )
        expected = native_ffn(x, gate, up, down)
        ready, diagnostics = {}, {}
        for name, run in candidates.items():
            started = perf_counter()
            try:
                value = run(nullcontext)
                torch.cuda.synchronize()
                prep = (perf_counter() - started) * 1000
                stage = EventStages()
                run(stage)
                diagnostics[name] = {"preparation_ms": prep, "stages_ms": stage.elapsed(),
                                     "output_nmse": nmse(value, expected),
                                     "max_abs_error": (value.float() - expected.float()).abs().max().item()}
                ready[name] = lambda run=run: run(nullcontext)
            except (RuntimeError, ImportError) as exc:
                diagnostics[name] = {"error": str(exc)[-2500:]}
        rows = samples(ready, repeats, seed + size)
        report[size] = {"diagnostics": diagnostics, "trials": rows, "gate_up_pair_bytes": pair.nbytes,
                        "avoided_pair_write_read_bytes": 4 * size * gate.size(0) * gate.element_size(),
                        "gemm_flops": 6 * size * gate.numel()}
        print(size, {name: round(median(r[name]["cuda_ms"] for r in rows), 3) for name in ready}, flush=True)
    return report


def audit_norm(norm, lengths, repeats, seed):
    rows = {}
    for size in lengths:
        x = torch.randn((1, size, norm.weight.numel()), device=norm.weight.device, dtype=norm.weight.dtype)
        optimized = lambda: rms_norm(x, norm.weight, norm.variance_epsilon)
        rows[size] = {"output_nmse": nmse(optimized(), norm(x)), "trials": samples(
            {"native": lambda: norm(x), "fused": optimized}, repeats, seed + size)}
    return rows


def graph_audit(model, size, repeats, seed, fused=None):
    ids = torch.randint(256, 25000, (1, size), generator=torch.Generator().manual_seed(seed)).cuda()
    second = ids.roll(1, 1)
    continuation = ids[:, :1].contiguous()
    fused = fused or FFNPolicy(fused_dense=True, minimum_tokens=1)

    def forward(tokens):
        with prefill_ffn(fused):
            return model(input_ids=tokens, use_cache=True, logits_to_keep=1)

    start = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    try:
        graph = FreshPrefillGraph(model, ids, forward)
    except (RuntimeError, ValueError) as exc:
        return {"error": str(exc)[-4000:]}
    allocated = torch.cuda.memory_allocated() - start
    reserved_delta = torch.cuda.memory_reserved() - reserved

    def replay(tokens):
        with graph.request(tokens):
            pass

    checks = []
    for tokens in (ids, second, ids):
        eager = forward(tokens)
        with graph.request(tokens) as value:
            check = {"prefill_nmse": nmse(value.logits, eager.logits),
                     "cache_tokens": value.past_key_values.get_seq_length()}
            decoded = [model(input_ids=continuation, past_key_values=out.past_key_values,
                             use_cache=True, logits_to_keep=1).logits for out in (value, eager)]
            check["decode_nmse"] = nmse(*decoded)
            check["decode_cache_tokens"] = value.past_key_values.get_seq_length()
            checks.append(check)
    def request(use_graph, decode=False):
        with (graph.request(ids) if use_graph else nullcontext(forward(ids))) as value:
            value.logits[:, -1].argmax(-1).item()
            if not decode:
                return
            cache = value.past_key_values
            for token in ids[:, :8].split(1, dim=1):
                model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            if cache.get_seq_length() != size + 8:
                raise RuntimeError("native decode did not advance the leased request cache")

    return {"capture_ms": graph.preparation_ms, "persistent_allocated_bytes": allocated,
            "reserved_bytes_delta_at_capture": reserved_delta,
            "cache_buffer_bytes": sum(layer.keys.nbytes + layer.values.nbytes for layer in graph.cache.layers),
            "checks": checks,
            "trials": samples({"eager": lambda: forward(ids), "graph": lambda: replay(ids)}, repeats, seed),
            "ttft_trials": samples({"eager": lambda: request(False), "graph": lambda: request(True)}, repeats, seed),
            "fixed_request_trials": samples({"eager": lambda: request(False, True), "graph": lambda: request(True, True)},
                                            repeats, seed)}


@torch.inference_mode()
def run(args):
    model = load_model(args.model)
    info = provenance(args.model)
    info["bf16_reduced_precision_reduction"] = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    report = {"provenance": info}
    if args.dense is None:
        report["inductor_cache_override"] = "TORCHINDUCTOR_CACHE_DIR" in os.environ
        report["isolated"] = audit_mlp(model.model.layers[7].mlp, args.lengths, args.repeats, args.seed)
        report["norm"] = audit_norm(model.model.layers[7].input_layernorm, args.lengths, args.repeats, args.seed)
        policy = None
    else:
        from .phase6_dense import DENSE

        report["graph_dense"] = json.loads(args.dense.read_text(encoding="utf-8"))["frozen_dense"]
        policy = DENSE[report["graph_dense"]]
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        report["graph"] = {}
        for size in args.lengths:
            row = graph_audit(model, size, args.repeats, args.seed, policy)
            report["graph"][size] = row
            if "error" in row:
                break
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[256, 1024, 4983])
    parser.add_argument("--repeats", type=int, default=13)
    parser.add_argument("--seed", type=int, default=61419)
    parser.add_argument("--dense", type=Path, help="only replay the frozen dense policy")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf-8")
