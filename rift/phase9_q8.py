"""Separate Q8_0 weight reconstruction, arithmetic, and baseline runtime drift."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch

from .ffn_runtime import install_ffn
from .llama_native import NativeWorker
from .phase5_analysis import load_model, provenance
from .phase6_dense import capture_hooks
from .phase7_quant import prefill
from .phase8_data import frozen as previous_frozen
from .phase8_eval_suite import save_gzip
from .phase8_quality import likelihood, log_softmax, score
from .phase8_quantize import SOURCE_SHA, hash_file
from .phase8_sensitivity import tensor_mapping, substitute
from .phase9_data import arguments, frozen
from .phase9_parity import RETROSPECTIVE, delta, stock
from .reuse_experiment import _dispatch


FAILURES = ("phase8/heldout/policy/0", "phase8/heldout/reasoning/1", "phase8/heldout/policy/3",
            "qasper/db4afd55783aaf6d069c5228152492cf0804e9cf310cb238")
SAMPLED = ("token_embd.weight", "blk.0.attn_v.weight", "blk.7.ffn_down.weight", "blk.7.ffn_up.weight",
           "blk.14.ffn_gate.weight", "blk.14.attn_q.weight", "blk.14.attn_k.weight", "blk.14.attn_v.weight",
           "blk.21.attn_output.weight", "blk.21.ffn_down.weight", "blk.28.ffn_gate.weight",
           "blk.35.attn_q.weight", "blk.35.ffn_down.weight", "blk.35.ffn_up.weight")


def select(args):
    old_args = SimpleNamespace(model=args.model, archive=args.archive,
                              manifest=Path("experiments/sonion-phase8-splits.json"),
                              previous=Path("experiments/sonion-phase7-splits.json"))
    tokenizer, old, tokens = previous_frozen(old_args)
    historic = old["heldout"]
    chosen = [case for case in historic if case.case_id in FAILURES]
    controls = []
    for case in chosen:
        prefix = case.case_id.split("/")[0]
        same = [other for other in historic if other.case_id not in FAILURES and other not in controls
                and other.kind == case.kind and other.case_id.split("/")[0] == prefix]
        controls.append(min(same, key=lambda c: abs(len(tokens[c.case_id]["prompt"]) - len(tokens[case.case_id]["prompt"]))))
    _, current, new_tokens = frozen(args)
    # Fixed stratification by source family. No candidate output selects these cases.
    def arm(case):
        return case.case_id.split("/")[0] if not case.case_id.startswith("phase9/") else case.kind
    dev = []
    for name in ("policy", "reasoning", "retrieval", "coding", "gsm8k", "HumanEval", "qasper", "multifieldqa_en"):
        dev.append(next(case for case in current["development"] if arm(case) == name))
    extra = [case for case in historic if case.case_id in RETROSPECTIVE and case not in chosen + controls]
    return tokenizer, chosen + controls + extra, dev, {**tokens, **new_tokens}


def token_details(actual, expected, refs):
    candidate, base = log_softmax(actual), log_softmax(expected)
    scores = likelihood(actual, expected, refs)
    records = []
    for step, token in enumerate(refs):
        x, y = candidate[step], base[step]
        indices = np.argpartition(y, -5)[-5:]
        base_top = indices[np.argsort(-y[indices], kind="stable")]
        indices = np.argpartition(x, -5)[-5:]
        candidate_top = indices[np.argsort(-x[indices], kind="stable")]
        records.append({"step": step, "stage": "prefill" if step == 0 else "forced_decode",
                        "reference_token": token, "teacher_probability": float(np.exp(y[token])),
                        "candidate_probability": float(np.exp(x[token])),
                        "reference_rank": int(np.count_nonzero(y > y[token])) + 1,
                        "candidate_rank": int(np.count_nonzero(x > x[token])) + 1,
                        "teacher_top_ids": base_top.tolist(), "candidate_top_ids": candidate_top.tolist(),
                        "teacher_greedy": int(np.argmax(y)), "candidate_greedy": int(np.argmax(x)),
                        "teacher_margin": float(y[base_top[0]]-y[base_top[1]]),
                        "candidate_margin": float(x[candidate_top[0]]-x[candidate_top[1]])})
    return {**scores, "tokens": records}


def head_control(tensor, hidden, ref, device):
    """Hold the incoming hidden state fixed while quantizing only head activations."""
    x = hidden.to(device=device, dtype=torch.float32).view(-1, 32)
    scale = x.abs().amax(dim=-1) / 127
    units = x / scale.clamp_min(torch.finfo(torch.float32).tiny)[:, None]
    q = units.sign() * (units.abs() + .5).floor()
    half_scale = scale.half().float()
    result, quantized = [], []
    for start in range(0, len(tensor.data), 4096):
        packed = tensor.data[start:start+4096].reshape(-1, x.shape[0], 34)
        block_scale = torch.tensor(packed[:, :, :2].copy().view("<f2")[..., 0], device=device).float()
        weights = torch.tensor(packed[:, :, 2:].view(np.int8), device=device).float()
        result.append(((weights * x).sum(-1) * block_scale).sum(-1))
        quantized.append(((weights * q).sum(-1) * (block_scale * half_scale)).sum(-1))
    a, b = (torch.cat(parts).unsqueeze(0).cpu().numpy() for parts in (result, quantized))
    return token_details(b, a, [ref])


def torch_case(model, prompt, refs, *, hidden=False, start=prefill):
    captured = {}

    def collect(i):
        def hook(_module, _inputs, out):
            captured[i] = (out[0] if isinstance(out, tuple) else out)[:, -1].clone()
        return hook

    modules = [*model.model.layers, model.model.norm]
    hooks = [(module, collect(i)) for i, module in enumerate(modules)] if hidden else []
    ids = torch.tensor([prompt], device=model.device)
    states, output = [], []
    with capture_hooks(hooks):
        first = start(model, ids)
        output.append(first.logits[:, -1].float())
        if hidden:
            states.append(torch.stack([captured[i] for i in range(len(modules))]))
        if len(refs) > 1:
            tail = model(input_ids=ids.new_tensor([refs[:-1]]), use_cache=True,
                         past_key_values=first.past_key_values, logits_to_keep=0)
            output.append(tail.logits[0].float())
            if hidden:
                states.append(torch.stack([captured[i] for i in range(len(modules))]))
    return torch.cat(output).cpu().numpy(), torch.stack(states).cpu() if hidden else None


def torch_greedy(model, prompt, count, *, start=prefill):
    ids = torch.tensor([prompt], device=model.device)
    stops = model.generation_config.eos_token_id
    stops = {stops} if isinstance(stops, int) else set(stops or ())
    result = start(model, ids)
    output = []
    for i in range(count):
        token = result.logits[:, -1].argmax(dim=-1, keepdim=True)
        output.append(token.item())
        if output[-1] in stops or i + 1 == count:
            break
        result = model(input_ids=token, past_key_values=result.past_key_values, use_cache=True, logits_to_keep=1)
    return output


def overwrite(model, name, source, candidate):
    from gguf import dequantize
    module = tensor_mapping(name)[2]
    param = model.get_submodule(module).weight
    check = min(2, len(source.data))
    expected = torch.from_numpy(dequantize(source.data[:check], source.tensor_type)).bfloat16().float().numpy()
    if not np.array_equal(param[:check].float().cpu().numpy(), expected):
        raise ValueError(f"original checkpoint layout differs at {name}")
    for start in range(0, len(candidate.data), 2048):
        region = slice(start, start+2048)
        param[region].copy_(torch.from_numpy(dequantize(candidate.data[region], candidate.tensor_type)))


@contextmanager
def restore_tensor(model, name, quantized, original):
    parameter = model.get_submodule(tensor_mapping(name)[2]).weight
    snapshot = parameter.detach().clone()
    try:
        overwrite(model, name, quantized, original)
        yield
    finally:
        parameter.copy_(snapshot)


def data_rows(path):
    from gguf import GGUFReader
    reader = GGUFReader(path)
    return {tensor.name: tensor for tensor in reader.tensors if tensor_mapping(tensor.name)}


@torch.inference_mode()
def torch_probe(args):
    tokenizer, old, dev, tokens = select(args)
    model = load_model(args.model)
    baseline = {}
    refs = {}
    if hash_file(args.bf16) != SOURCE_SHA:
        raise ValueError("diagnosis requires the original pinned BF16 conversion")
    b, q = data_rows(args.bf16), data_rows(args.q8)
    result = {"provenance": provenance(args.model), "q8_sha256": hash_file(args.q8),
              "retrospective": {}, "development": {}, "individual_substitutions": {}, "restorations_in_q8": {}}

    def grade(case, ids):
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        return {"ids": ids, "answer": text, "score": score(case, text)}

    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        for case in old + dev:
            name = case.case_id
            row = tokens[name]
            refs[name] = row["reference"]
            start = prefill if case in old else stock
            raw, states = torch_case(model, row["prompt"], row["reference"], hidden=True, start=start)
            baseline[name] = (raw, states)
            generation = torch_greedy(model, row["prompt"], min(48, case.max_new_tokens), start=start)
            domain = "retrospective" if case in old else "development"
            result[domain][name] = {"known_failure": name in FAILURES, "input_tokens": len(row["prompt"]),
                                    "torch_bf16": grade(case, generation)}
        for tensor in SAMPLED:
            rows = {}
            with substitute(model, tensor_mapping(tensor)[2], b[tensor], q[tensor]):
                for case in dev:
                    name = case.case_id
                    raw, _ = torch_case(model, tokens[name]["prompt"], refs[name], start=stock)
                    rows[name] = likelihood(raw, baseline[name][0], refs[name])
            result["individual_substitutions"][tensor] = rows
            print(tensor, round(mean(r["forced_kl"] for r in rows.values()), 6), flush=True)
        for tensor in q:
            overwrite(model, tensor, b[tensor], q[tensor])
        for case in old + dev:
            name = case.case_id
            row = tokens[name]
            start = prefill if case in old else stock
            raw, states = torch_case(model, row["prompt"], row["reference"], hidden=True, start=start)
            expected, teacher_hidden = baseline[name]
            comparison = token_details(raw, expected, refs[name])
            comparison["layerwise"] = [{"boundary": "prefill" if j == 0 else "end_of_forced_continuation",
                "layers": [delta(x, y) for x, y in zip(trial, base, strict=True)]}
                for j, (trial, base) in enumerate(zip(states, teacher_hidden, strict=True))]
            comparison["generation"] = grade(case, torch_greedy(model, row["prompt"], min(48, case.max_new_tokens), start=start))
            if case in old:
                comparison["q8_1_head_activation_same_state"] = head_control(
                    q["token_embd.weight"], states[0, -1, 0], refs[name][0], model.device)
            domain = "retrospective" if case in old else "development"
            result[domain][name]["torch_dequant_bf16"] = comparison
            if args.logits:
                label = name.replace("/", "_")
                np.savez(args.logits / (label + ".npz"), torch_bf16=expected, torch_dequant_bf16=raw)
        for tensor in SAMPLED:
            rows = {}
            with restore_tensor(model, tensor, q[tensor], b[tensor]):
                for case in dev:
                    name = case.case_id
                    raw, _ = torch_case(model, tokens[name]["prompt"], refs[name], start=stock)
                    rows[name] = likelihood(raw, baseline[name][0], refs[name])
            result["restorations_in_q8"][tensor] = rows
            print("restore", tensor, round(mean(r["forced_kl"] for r in rows.values()), 6), flush=True)
    return result


def native_probe(args):
    tokenizer, old, dev, tokens = select(args)
    group = old + dev
    result = {"arms": {}, "retrospective_ids": [case.case_id for case in old], "known_failures": list(FAILURES)}
    captured = {}
    arms = [("gguf_bf16", args.bf16), ("gguf_q8", args.q8), ("gguf_dequant_bf16", args.dequant)]
    if args.restorations:
        built = json.loads(args.restorations.read_text(encoding="utf-8"))
        if built["q8_sha256"] != hash_file(args.q8):
            raise ValueError("restoration report uses different Q8 weights")
        for name, metadata in built["models"].items():
            path = args.models_directory / f"{name}.gguf"
            if hash_file(path) != metadata["sha256"]:
                raise ValueError(f"restored payload differs for {name}")
            arms.append((name, path))
        result["restoration_report_sha256"] = hash_file(args.restorations)
    for arm, model_path in arms:
        if not model_path:
            continue
        captured[arm] = {}
        result["arms"][arm] = {"sha256": hash_file(model_path), "cases": {}}
        with NativeWorker(args.binary_dir, model_path, cuda_dir=args.cuda_dir) as engine:
            for case in group:
                name = case.case_id
                row = tokens[name]
                raw = engine.forced(row["prompt"], row["reference"])
                captured[arm][name] = raw
                generated = engine.request(row["prompt"], min(48, case.max_new_tokens), stop=True)["tokens"]
                text = tokenizer.decode(generated, skip_special_tokens=True).strip()
                reference = np.load(args.logits / (name.replace("/", "_") + ".npz"), allow_pickle=False)
                result["arms"][arm]["cases"][name] = {
                    "vs_torch_bf16": token_details(raw, reference["torch_bf16"], row["reference"]),
                    "vs_torch_weight_only": token_details(raw, reference["torch_dequant_bf16"], row["reference"]),
                    "vs_gguf_bf16": token_details(raw, captured["gguf_bf16"][name], row["reference"]),
                    "generation": {"ids": generated, "answer": text, "score": score(case, text)}}
                if arm == "gguf_bf16" and name in RETROSPECTIVE:
                    repeat = engine.forced(row["prompt"], row["reference"])
                    result["arms"][arm]["cases"][name]["repeat"] = {
                        "likelihood": likelihood(repeat, raw, row["reference"]),
                        "natural_ids": engine.request(row["prompt"], min(48, case.max_new_tokens), stop=True)["tokens"],
                        "fixed_ids": [engine.request(row["prompt"], 12, stop=False)["tokens"] for _ in range(2)]}
        print(arm, flush=True)
    if "gguf_dequant_bf16" in captured:
        for case in group:
            name = case.case_id
            result["arms"]["gguf_q8"]["cases"][name]["vs_gguf_weight_only"] = token_details(
                captured["gguf_q8"][name], captured["gguf_dequant_bf16"][name], tokens[name]["reference"])
    return result


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--mode", choices=("torch", "native"), required=True)
    for key in ("bf16", "q8", "logits", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("dequant", "binary-dir", "cuda-dir", "restorations", "models-directory"):
        parser.add_argument(f"--{key}", type=Path)
    args = parser.parse_args()
    if args.restorations and (args.mode != "native" or not args.models_directory):
        parser.error("restorations require native mode and --models-directory")
    args.logits.mkdir(parents=True, exist_ok=True)
    save_gzip(args.output, (torch_probe if args.mode == "torch" else native_probe)(args))
