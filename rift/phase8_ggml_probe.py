"""Isolate the pinned GGML CUDA Graph contribution in a fresh process."""

import argparse
import os
from pathlib import Path

from transformers import AutoTokenizer

from .llama_native import NativeWorker
from .phase6_dense import save
from .phase7_workloads import request_ids


def run(args):
    if args.no_graphs:
        os.environ["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    elif "GGML_CUDA_DISABLE_GRAPHS" in os.environ:
        raise ValueError("clear GGML_CUDA_DISABLE_GRAPHS for the enabled control")
    if args.no_fusion:
        os.environ["GGML_CUDA_DISABLE_FUSION"] = "1"
    elif "GGML_CUDA_DISABLE_FUSION" in os.environ:
        raise ValueError("clear GGML_CUDA_DISABLE_FUSION for the enabled control")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = {}
    with NativeWorker(args.binary_dir, args.gguf, cuda_dir=args.cuda_dir) as engine:
        for length in (512, 4096, 8192):
            ids = request_ids(tokenizer, length)[0].tolist()
            cold = engine.request(ids, 64, stop=False)
            warm = [engine.request(ids, 64, stop=False) for _ in range(3)]
            rows[length] = {"first_shape_request": cold, "warm": warm,
                            "split_sync_diagnostic": engine.request(ids, 16, stop=False, split_sync=True)}
            print(length, [round(63000 / t["decode_ms"], 2) for t in warm], flush=True)
        return {"graphs_disabled": args.no_graphs, "fusion_disabled": args.no_fusion, "setup_ms": engine.setup_ms,
                "log": "".join(engine.log), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--binary-dir", required=True, type=Path)
    parser.add_argument("--cuda-dir", required=True, type=Path)
    parser.add_argument("--gguf", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--no-graphs", action="store_true")
    parser.add_argument("--no-fusion", action="store_true")
    args = parser.parse_args()
    save(args.output, run(args))
