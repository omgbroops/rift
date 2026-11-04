"""Select a query tile on synthetic Sonion-shaped tensors before model evaluation."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from .block_routing import route_donor_blocks
from .fused_reuse import fused_reuse
from .triton_routing import route_donor_blocks_triton


def _latency(operation):
    for _ in range(8):
        operation()
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(32):
            operation()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) / 32)
    return samples


@torch.inference_mode()
def run():
    torch.manual_seed(11)
    report = []
    for length in (3088, 4983):
        query = torch.randn(length, 16, 128, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
        key = torch.randn(length, 2, 128, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
        value = torch.randn_like(key)
        heads = torch.tensor([0, 2, 11, 13], device="cuda")
        mapping = torch.tensor([[0, 0, 0, 0], [2, 2, 0, 0], [11, 11, 1, 1], [13, 13, 1, 1]],
                               dtype=torch.int32, device="cuda")
        output = torch.empty_like(query.transpose(0, 1))
        routing = {"block_size": 64, "max_blocks": 16, "local_blocks": 2}
        route = route_donor_blocks_triton(query, key, heads, **routing)
        results = {
            "tokens": length,
            "torch_route_ms": _latency(lambda: route_donor_blocks(query, key, heads, **routing)),
            "triton_route_ms": _latency(lambda: route_donor_blocks_triton(query, key, heads, **routing)),
            "generic_consumer_ms": _latency(lambda: fused_reuse(query, key, value, route, mapping, output,
                                                              block_size=64)),
        }
        for tile in (32, 64):
            results[f"packed_query{tile}_ms"] = _latency(lambda: fused_reuse(
                query, key, value, route, mapping, output, block_size=64, packed_plan=True, query_tile=tile,
            ))
        report.append(results)
    preferred = min((32, 64), key=lambda tile: sum(median(row[f"packed_query{tile}_ms"]) for row in report))
    return {"gpu": torch.cuda.get_device_name(), "probe": report, "preferred_query_tile": preferred}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["preferred_query_tile"])
