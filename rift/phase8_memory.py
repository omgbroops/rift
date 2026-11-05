"""Audit allocator and sampled device peaks outside the paired latency trials."""

from pathlib import Path
import subprocess
from tempfile import TemporaryFile
from types import SimpleNamespace

import torch

from .ffn_runtime import install_ffn
from .llama_native import NativeWorker
from .phase5_analysis import load_model
from .phase6_dense import save
from .phase8_benchmark import device_state
from .phase8_data import arguments, frozen
from .phase8_frontier import regions
from .phase8_graph import StaticDecoder
from .reuse_experiment import _dispatch


def sample(request):
    command = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--loop-ms=100"]
    with TemporaryFile(mode="w+t", encoding="utf-8") as trace:
        sampler = subprocess.Popen(command, stdout=trace, stderr=subprocess.DEVNULL)
        try:
            result = request()
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
        trace.seek(0)
        values = [int(line.strip()) for line in trace if line.strip().isdigit()]
    if not values:
        raise RuntimeError("no device memory samples collected")
    return {"device_used_samples_mib": values, "device_peak_mib": max(values),
            "torch_peak_bytes": result.get("peak_bytes"), "torch_peak_reserved_bytes": result.get("peak_reserved_bytes")}


def allocator():
    torch.cuda.synchronize()
    return {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved()}


@torch.inference_mode()
def run(args):
    _, _, tokens = frozen(args)
    prompt = tokens["fixed/8192/256"]["prompt"]
    rows = {}
    for name in args.arms:
        path = args.bf16 if name == "llama-bf16" else args.models / f"{name}.gguf"
        idle = device_state()
        with NativeWorker(args.binary_dir, path, cuda_dir=args.cuda_dir) as engine:
            engine.request(prompt, 256, stop=False)
            ready = device_state()
            result = sample(lambda: engine.request(prompt, 256, stop=False))
            rows[name] = {"idle": idle, "ready_after_warm": ready, "cuda_buffers_mib": regions("".join(engine.log)), **result}
            print(name, result["device_peak_mib"], flush=True)
    model = load_model(args.model)
    ids = torch.tensor([prompt], device="cuda")
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        for graph in (False, True):
            torch.cuda.empty_cache()
            before = allocator()
            decoder = StaticDecoder(model, 8192 + 256 - 1, graph=graph)
            after = allocator()
            decoder.request(ids, 256, stop=False)
            label = "rift-graph" if graph else "rift-static"
            rows[label] = {"allocator_before_decoder": before, "allocator_after_decoder": after,
                           "decoder_persistent": {key: after[key] - before[key] for key in after},
                           "cache_bytes": decoder.cache_bytes,
                           **sample(lambda: decoder.request(ids, 256, stop=False))}
            print(label, rows[label]["decoder_persistent"], flush=True)
            del decoder
    return {"input_tokens": len(prompt), "output_tokens": 256, "sample_interval_ms": 100, "rows": rows}


if __name__ == "__main__":
    parser = arguments(__doc__)
    for key in ("binary-dir", "bf16", "cuda-dir", "models", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    args = parser.parse_args()
    save(args.output, run(args))
