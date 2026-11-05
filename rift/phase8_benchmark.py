"""Fixed-output and natural-EOS requests with the same IDs and BF16 caches."""

from contextlib import nullcontext
from pathlib import Path
import random
import subprocess
from time import perf_counter
from types import SimpleNamespace

import torch

from .ffn_runtime import install_ffn
from .llama_native import CONTEXT, EOS_IDS, NativeWorker
from .phase5_analysis import load_model, provenance
from .phase6_dense import save
from .phase7_quant import prefill
from .phase8_data import SEED, SHAPES, arguments, frozen
from .phase8_quantize import hash_file
from .reuse_experiment import _dispatch
from .speculative import cache_bytes


def device_state():
    fields = "name,driver_version,memory.used,memory.total,clocks.sm,clocks.mem,temperature.gpu,pstate"
    result = subprocess.run(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True)
    return dict(zip(fields.split(","), (value.strip() for value in result.stdout.splitlines()[0].split(",")), strict=True))


def torch_request(model, ids, cap, *, stop):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = perf_counter()
    fresh = prefill(model, ids)
    torch.cuda.synchronize()
    prefill_end = perf_counter()
    token = fresh.logits[:, -1].argmax(-1, keepdim=True)
    first_id = token.item()
    first = perf_counter()
    cache = fresh.past_key_values
    stops = model.generation_config.eos_token_id or []
    stops = {stops} if isinstance(stops, int) else set(stops)
    output = [token]
    current = first_id
    for _ in range(1, cap):
        if stop and current in stops:
            break
        out = model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        if stop:
            current = token.item()
        output.append(token)
    torch.cuda.synchronize()
    decoded = perf_counter()
    generated = torch.cat(output, dim=1)[0].tolist()
    end = perf_counter()
    return {"tokens": generated, "prefill_ms": (prefill_end - begin) * 1000,
            "ttft_ms": (first - begin) * 1000, "decode_ms": (decoded - first) * 1000,
            "request_ms": (end - begin) * 1000, "output_copy_ms": (end - decoded) * 1000,
            "cache_tokens": cache.get_seq_length(),
            "cache_bytes": cache_bytes(cache), "peak_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def scenarios(cases, tokens, *, quick=False):
    shapes = SHAPES[:4] if quick else SHAPES
    fixed = [(f"fixed/{n}/{g}", tokens[f"fixed/{n}/{g}"]["prompt"], g, False) for n, g in shapes]
    natural = [(c.case_id, tokens[c.case_id]["prompt"], min(64, c.max_new_tokens), True)
               for c in cases["validation"] if c.kind in ("coding", "summary")]
    return fixed + natural


def measured(request, shapes, repeats, seed):
    rng = random.Random(seed)
    order = list(shapes)
    results = {name: {"id": name, "input_tokens": len(prompt), "output_cap": cap,
                      "natural_eos": stop, "trials": []} for name, prompt, cap, stop in shapes}
    cold = None
    trial_order = []
    warmup = {}
    warmup_ms = None
    for shape in shapes:
        _, prompt, cap, stop = shape
        key = tuple(prompt), stop
        if key not in warmup or cap > warmup[key][2]:
            warmup[key] = shape
    for repetition in range(-1, repeats):
        choices = list(warmup.values()) if repetition < 0 else order
        rng.shuffle(choices)
        trial_order.append([item[0] for item in choices])
        started = perf_counter()
        for name, prompt, cap, stop in choices:
            if repetition < 0:
                print("warmup", name, flush=True)
            row = request(prompt, cap, stop=stop)
            actual = len(row["tokens"])
            if not stop and actual != cap:
                raise RuntimeError("fixed-output path must continue through the requested token cap")
            if row["cache_tokens"] != len(prompt) + actual - 1:
                raise RuntimeError("decode did not populate the expected K/V positions")
            row["prefill_tok_s"] = 1000 * len(prompt) / row["prefill_ms"]
            row["decode_tok_s"] = 1000 * (actual - 1) / row["decode_ms"] if actual > 1 else None
            row["request_tok_s"] = 1000 * actual / row["request_ms"]
            if cold is None:
                cold = {"id": name, **row}
            if repetition >= 0:
                results[name]["trials"].append(row)
                print(name, repetition, round(row["request_ms"], 1), flush=True)
        if repetition < 0:
            warmup_ms = (perf_counter() - started) * 1000
    return {"first_request": cold, "warmup_ms": warmup_ms,
            "order_warmup_then_trials": trial_order, "rows": list(results.values())}


@torch.inference_mode()
def run(args):
    _, cases, tokens = frozen(args)
    shapes = scenarios(cases, tokens, quick=args.quick)
    report = {"cache_dtype": "bf16", "context_limit": CONTEXT, "batch": 1,
              "device_before": device_state(), "seed": args.seed, "label": args.label,
              "eos_ids": sorted(EOS_IDS)}
    start = perf_counter()
    if args.gguf:
        report["gguf_sha256"] = hash_file(args.gguf)
        with NativeWorker(args.binary_dir, args.gguf, cuda_dir=args.cuda_dir) as engine:
            report["setup_ms"] = engine.setup_ms
            report["device_ready"] = device_state()
            report.update(measured(engine.request, shapes, args.repeats, args.seed))
            report["device_after"] = device_state()
            report["native_log"] = "".join(engine.log)
        return report
    model = load_model(args.model)
    if set(model.generation_config.eos_token_id) != EOS_IDS:
        raise ValueError("benchmark requires the pinned Qwen2.5 EOS configuration")
    torch.cuda.synchronize()
    report["setup_ms"] = (perf_counter() - start) * 1000
    report["provenance"] = provenance(args.model)
    report["model_bytes"] = sum(p.nbytes for p in model.parameters())
    report["device_ready"] = device_state()
    scope = _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")) if args.attention == "cudnn" else nullcontext()
    device_inputs = {id(ids): torch.tensor([ids], device="cuda") for _, ids, _, _ in shapes}
    with install_ffn(model), scope:
        request = lambda ids, cap, stop: torch_request(model, ids, cap, stop=stop)
        if args.decoder != "native":
            from .phase8_graph import StaticDecoder
            start = perf_counter()
            decoder = StaticDecoder(model, max(len(ids) + cap - 1 for _, ids, cap, _ in shapes),
                                    graph=args.decoder == "graph")
            torch.cuda.synchronize()
            report["decoder_setup_ms"] = (perf_counter() - start) * 1000
            report["cache_capacity"] = decoder.capacity
            report["device_decoder_ready"] = device_state()
            request = decoder.request
        report.update(measured(lambda ids, cap, stop: request(device_inputs[id(ids)], cap, stop=stop),
                               shapes, args.repeats, args.seed))
    report["device_after"] = device_state()
    report["attention"] = args.attention
    report["decoder"] = args.decoder
    return report


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--binary-dir", type=Path)
    parser.add_argument("--cuda-dir", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--attention", choices=("cudnn", "default"), default="cudnn")
    parser.add_argument("--decoder", choices=("native", "static", "graph"), default="native")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.gguf and not (args.binary_dir and args.cuda_dir):
        parser.error("GGUF benchmark requires --binary-dir and --cuda-dir")
    if args.repeats < 1:
        parser.error("at least one measured round is required")
    save(args.output, run(args))
