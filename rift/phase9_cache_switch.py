"""Measure saving and restoring request KV state around one shared graph."""

import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from .phase6_dense import save
from .phase8_benchmark import device_state
from .phase8_quantize import hash_file
from .phase9_benchmark import percentiles
from .phase9_data import SEED


@torch.inference_mode()
def run(args):
    torch.manual_seed(SEED)
    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    heads = config["num_key_value_heads"]
    dimension = config["hidden_size"] // config["num_attention_heads"]
    shape = (1, heads, args.context, dimension)
    planes = 2 * config["num_hidden_layers"]
    workspace = [torch.empty(shape, dtype=torch.bfloat16, device="cuda") for _ in range(planes)]
    states = [[torch.randn_like(tensor) for tensor in workspace] for _ in range(2)]
    token = torch.zeros(1, device="cuda", dtype=torch.long)
    position = torch.zeros_like(token)
    saved_tokens = [torch.full_like(token, i) for i in range(2)]
    saved_positions = [position.clone() for _ in range(2)]

    def switch(active, length):
        for target, source in zip(states[active], workspace, strict=True):
            target[:, :, :length].copy_(source[:, :, :length])
        saved_tokens[active].copy_(token)
        saved_positions[active].copy_(position)
        incoming = 1-active
        for target, source in zip(workspace, states[incoming], strict=True):
            target[:, :, :length].copy_(source[:, :, :length])
        token.copy_(saved_tokens[incoming])
        position.copy_(saved_positions[incoming])
        return incoming

    active = 0
    for target, source in zip(workspace, states[active], strict=True):
        target.copy_(source)
    lengths = (512, 2048, 4096, 8192)
    for length in lengths:
        for target, source in zip(workspace, states[active], strict=True):
            target[:, :, :length].copy_(source[:, :, :length])
        for value in saved_positions:
            value.fill_(length)
        position.fill_(length)
        for _ in range(3):
            active = switch(active, length)
    torch.cuda.synchronize()
    report = {"movement_only": True, "context": args.context, "values": "seeded BF16 normal", "seed": SEED,
              "config_sha256": hash_file(args.model / "config.json"),
              "device_ready": device_state(), "cache_bytes_per_request": sum(t.nbytes for t in workspace),
              "resident_cache_bytes": 3*sum(t.nbytes for t in workspace), "trials": []}
    rng = random.Random(SEED)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for trial in range(args.repeats):
        order = list(lengths)
        rng.shuffle(order)
        for length in order:
            for target, source in zip(workspace, states[active], strict=True):
                target[:, :, :length].copy_(source[:, :, :length])
            for value in saved_positions:
                value.fill_(length)
            position.fill_(length)
            torch.cuda.synchronize()
            start = perf_counter()
            begin.record()
            active = switch(active, length)
            end.record()
            end.synchronize()
            report["trials"].append({"round": trial, "tokens": length, "gpu_ms": begin.elapsed_time(end),
                                    "wall_ms": 1000*(perf_counter()-start),
                                    "copied_bytes": 2*planes*heads*length*dimension*2 + 32})
    report["valid_state_preserved"] = (token.item() == active and position.item() == length
        and all(torch.equal(a[:, :, :length], b[:, :, :length]) for a, b in zip(workspace, states[active], strict=True)))
    if not report["valid_state_preserved"]:
        raise RuntimeError("saved and restored cache states differ")
    report["by_length"] = {length: {metric: percentiles([row[metric] for row in report["trials"] if row["tokens"] == length])
                                    for metric in ("gpu_ms", "wall_ms")} for length in lengths}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--context", type=int, default=9216)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 8192 <= args.context <= 16384 or args.repeats < 1:
        parser.error("provide context 8192–16384 and positive repetitions")
    save(args.output, run(args))
