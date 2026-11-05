"""Account for native BF16 decode regions on the pinned Qwen model."""

import argparse
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
from transformers.cache_utils import DynamicLayer

from .ffn_probe import EventStages
from .ffn_runtime import install_ffn
from .phase5_analysis import load_model, provenance
from .phase6_dense import save
from .phase7_quant import prefill
from .phase7_workloads import request_ids
from .reuse_experiment import _dispatch
from transformers import AutoTokenizer


@contextmanager
def trace_decode(model, events):
    methods = []

    def install(owner, attribute, label):
        old = getattr(owner, attribute)

        @wraps(old)
        def traced(*args, **kwargs):
            with events(label):
                return old(*args, **kwargs)

        methods.append((owner, attribute, old))
        setattr(owner, attribute, traced)

    try:
        install(DynamicLayer, "update", "kv_update")
        install(model.model.rotary_emb, "forward", "rotary_tables")
        install(model.model.norm, "forward", "norm")
        install(model.lm_head, "forward", "logits")
        for layer in model.model.layers:
            attention = layer.self_attn
            install(attention, "forward", "attention_total")
            for key in ("q_proj", "k_proj", "v_proj", "o_proj"):
                install(getattr(attention, key), "forward", key)
            for key in ("gate_proj", "up_proj", "down_proj", "act_fn"):
                install(getattr(layer.mlp, key), "forward", key)
            install(layer.mlp, "forward", "ffn_total")
            install(layer.input_layernorm, "forward", "norm")
            install(layer.post_attention_layernorm, "forward", "norm")
        yield
    finally:
        for owner, attribute, original in reversed(methods):
            setattr(owner, attribute, original)


def step(model, token, cache):
    return model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)


def batch(model, ids, count):
    first = prefill(model, ids)
    token = first.logits[:, -1].argmax(-1, keepdim=True)
    cache = first.past_key_values
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(count):
        out = step(model, token, cache)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
    submit = perf_counter()
    torch.cuda.synchronize()
    finish = perf_counter()
    return {"wall_ms": 1000 * (finish - start), "host_submit_ms": 1000 * (submit - start),
            "final_sync_ms": 1000 * (finish - submit), "steps": count}


def profile(model, ids):
    # The first pass populates plans for the exact K/V lengths in the control.
    batch(model, ids, 12)
    wall = [batch(model, ids, 12) for _ in range(3)]
    first = prefill(model, ids)
    token = first.logits[:, -1].argmax(-1, keepdim=True)
    events = EventStages()
    with trace_decode(model, events):
        with events("full_step"):
            out = step(model, token, first.past_key_values)
            with events("token_select"):
                out.logits[:, -1].argmax(-1)
    regions = events.elapsed()
    regions["attention_rope_and_dispatch"] = regions["attention_total"] - sum(regions[k] for k in (
        "q_proj", "k_proj", "v_proj", "o_proj", "kv_update",
    ))
    regions["ffn_multiply_and_dispatch"] = regions["ffn_total"] - sum(regions[k] for k in (
        "gate_proj", "up_proj", "down_proj", "act_fn",
    ))
    first = prefill(model, ids)
    token = first.logits[:, -1].argmax(-1, keepdim=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        step(model, token, first.past_key_values)
    calls = {x.key: {"count": x.count, "cpu_us": x.self_cpu_time_total}
             for x in trace.key_averages() if x.key.startswith(("aten::", "cuda"))}
    return {"wall": wall, "instrumented_cuda_event_ms": regions, "framework_calls": calls,
            "median_step_wall_ms": median(r["wall_ms"] / r["steps"] for r in wall)}


def dispatch_compare(model, tokenizer, lengths):
    profiles = {}
    for index, length in enumerate(lengths):
        ids = request_ids(tokenizer, length).cuda()
        modes = ("default", "cudnn") if index % 2 == 0 else ("cudnn", "default")
        profiles[length] = {}
        for mode in modes:
            with _dispatch("dense", SimpleNamespace(sdpa_mode=mode)):
                cold = batch(model, ids, 32)
                warm = [batch(model, ids, 32) for _ in range(3)]
                first = prefill(model, ids)
                token = first.logits[:, -1].argmax(-1, keepdim=True)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
                    step(model, token, first.past_key_values)
            kernels = {item.key: item.count for item in trace.key_averages() if "attention" in item.key}
            profiles[length][mode] = {"first_32_steps": cold, "warm": warm, "framework_attention_calls": kernels}
            print(length, mode, round(cold["wall_ms"] / 32, 2), round(median(r["wall_ms"] for r in warm) / 32, 2),
                  flush=True)
    return {"flash_attention_built": torch.backends.cuda.is_flash_attention_available(), "profiles": profiles}


@torch.inference_mode()
def run(args):
    model = load_model(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.dispatch_ablation:
        with install_ffn(model):
            return {"provenance": provenance(args.model), **dispatch_compare(model, tokenizer, args.lengths)}
    results = {}
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        for length in args.lengths:
            results[length] = profile(model, request_ids(tokenizer, length).cuda())
            print(length, results[length]["median_step_wall_ms"], flush=True)
    return {"provenance": provenance(args.model), "profiles": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=(512, 4096, 8192))
    parser.add_argument("--dispatch-ablation", action="store_true")
    args = parser.parse_args()
    save(args.output, run(args))
