"""Controlled batch-shape decode probes; this module does not benchmark serving.

Native and Rift decode start from the same original native batch-one prefill.
Repeating an append-only cache avoids an eight-fold long-prompt prefill. This
isolates decode geometry; it is not a substitute for full-request qualification.
Only selected same-state operations use FP64, with unchanged BF16 input values
and weights. All batch capacities are allocated and released sequentially.
"""

import argparse
from contextlib import contextmanager
import gc
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .dense_ffn import fork_full_attention_cache
from .ffn_runtime import install_ffn
from .kernels.decode_attention import decode_attention
from .kernels.dense_norm import rms_norm
from .phase5_analysis import load_model, provenance
from .phase6_dense import save
from .phase7_quant import prefill
from .phase8_graph import StaticDecoder, static_capacity
from .phase9_parity import delta
from .reuse_experiment import _dispatch


PROJECTIONS = ("q", "k", "v", "attention_out", "gate", "up", "down")


def distribution(actual, reference, target):
    """A single complete-vocabulary distribution at the same causal prefix."""
    candidate = actual.float().reshape(-1).log_softmax(-1)
    baseline = reference.float().reshape(-1).log_softmax(-1)
    values, ids = actual.float().reshape(-1).topk(2)
    return {"kl": float((baseline.exp() * (baseline-candidate)).sum().clamp_min(0)),
            "reference_nll": float(-candidate[target]),
            "reference_nll_delta": float(baseline[target]-candidate[target]),
            "top_ids": ids.tolist(), "top_logits": values.tolist(),
            "top_two_margin": float(values[0]-values[1]),
            **delta(actual, reference)}


def trace_modules(model):
    modules = {}
    for i, layer in enumerate(model.model.layers):
        modules.update({(i, "input_norm"): layer.input_layernorm,
                        (i, "post_norm"): layer.post_attention_layernorm,
                        (i, "q"): layer.self_attn.q_proj,
                        (i, "k"): layer.self_attn.k_proj,
                        (i, "v"): layer.self_attn.v_proj,
                        (i, "attention_out"): layer.self_attn.o_proj,
                        (i, "gate"): layer.mlp.gate_proj,
                        (i, "up"): layer.mlp.up_proj,
                        (i, "down"): layer.mlp.down_proj})
    modules[-1, "norm"] = model.model.norm
    modules[-1, "logits"] = model.lm_head
    return modules


@contextmanager
def capture(model, target, rotations):
    """Retain graph-addressable aliases; clone only outside graph capture."""
    handles = []
    for key, module in trace_modules(model).items():
        def collect(_module, inputs, output, key=key):
            target[key] = (inputs[0].detach(), output.detach())
        handles.append(module.register_forward_hook(collect))

    def rotary(*args, **kwargs):
        q, k = apply_rotary_pos_emb(*args, **kwargs)
        rotations.append((q.detach(), k.detach()))
        return q, k

    try:
        with patch("transformers.models.qwen2.modeling_qwen2.apply_rotary_pos_emb", rotary), \
                patch("rift.phase8_graph.apply_rotary_pos_emb", rotary):
            yield
    finally:
        for handle in handles:
            handle.remove()


class TracedDecoder(StaticDecoder):
    """The original step, with observation aliases and no changed arithmetic."""

    def __init__(self, model, capacity, *, batch, graph, observed):
        self.observed = observed
        self.norm_names = {id(module): key for key, module in trace_modules(model).items()
                           if key[1] in ("input_norm", "post_norm", "norm")}
        super().__init__(model, capacity, batch=batch, graph=graph)

    def norm(self, module, hidden):
        value = super().norm(module, hidden)
        self.observed[self.norm_names[id(module)]] = (hidden.detach(), value.detach())
        return value


def snapshot(observed, rotations, layers):
    if len(rotations) < layers:
        raise RuntimeError("the decode probe did not capture every RoPE operation")
    return {"modules": {key: tuple(t.clone() for t in values) for key, values in observed.items()},
            "rotary": [tuple(t.clone() for t in values) for values in rotations[-layers:]]}


def repeat_cache(cache, batch):
    copied = fork_full_attention_cache(cache)
    if batch != 1:
        copied.batch_repeat_interleave(batch)
    return copied


def native_trace(model, initial, forced, batch, oracle_layers):
    cache = repeat_cache(initial.past_key_values, batch)
    observed, rotations, outputs = {}, [], []
    for i, token in enumerate(forced[:-1]):
        ids = torch.full((batch, 1), token, dtype=torch.long, device=model.device)
        if i == 0:
            with capture(model, observed, rotations):
                result = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            trace = snapshot(observed, rotations, len(model.model.layers))
            trace["cache"] = {j: (cache.layers[j].keys.clone(), cache.layers[j].values.clone())
                              for j in oracle_layers}
        else:
            result = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        outputs.append(result.logits[:, -1].float().cpu())
    return trace, outputs


def native_greedy(model, initial, batch, cap):
    cache = repeat_cache(initial.past_key_values, batch)
    token = initial.logits[:, -1].argmax(-1, keepdim=True).repeat(batch, 1)
    result = [int(token[0, 0])]
    for _ in range(cap-1):
        token = model(input_ids=token, past_key_values=cache, use_cache=True,
                      logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
        result.append(int(token[0, 0]))
    return result


def first_difference(reference, actual):
    return next((i for i, (a, b) in enumerate(zip(reference, actual, strict=True)) if a != b), None)


def reset(decoder, initial, token, slots, *, short=None, poison=False):
    if decoder.batch > 1:
        for slot in range(decoder.batch):
            decoder.release_slot(slot)
    if poison:
        for pair in decoder.kv:
            for plane in pair:
                plane.fill_(float("nan"))
    for slot in slots:
        fresh = short if short is not None and slot != 0 else initial
        length = fresh.past_key_values.get_seq_length()
        decoder.initialize(fresh.past_key_values, length,
                           decoder.token.new_full((1, 1), token), slot=slot)


def static_probe(model, initial, short, forced, batch, graph, capacity, oracle_layers, greedy_cap):
    observed, rotations = {}, []
    start = perf_counter()
    with capture(model, observed, rotations):
        decoder = TracedDecoder(model, capacity, batch=batch, graph=graph, observed=observed)
    torch.cuda.synchronize(model.device)
    preparation = 1000*(perf_counter()-start)
    reset(decoder, initial, forced[0], range(batch))
    outputs = []
    for i, token in enumerate(forced[:-1]):
        decoder.token.fill_(token)
        if i == 0 and not graph:
            rotations.clear()
            with capture(model, observed, rotations):
                logits, _ = decoder.advance()
        else:
            logits, _ = decoder.advance()
        if i == 0:
            trace = snapshot(observed, rotations, len(model.model.layers))
            length = initial.past_key_values.get_seq_length()+1
            trace["cache"] = {j: tuple(plane[:, :, :length].clone() for plane in decoder.kv[j])
                              for j in oracle_layers}
        outputs.append(logits[:, -1].float().cpu())

    populations = []
    control = None
    counts = sorted({1, max(1, batch//2), max(1, batch-1), batch})
    settings = [(f"active_{count}", list(range(count)), None) for count in counts]
    settings += [("single_last", [batch-1], None), ("short_companions", list(range(batch)), short)]
    if batch >= 4:
        settings.append(("alternating_slots", list(range(0, batch, 2)), None))
    for name, slots, companion in settings:
        reset(decoder, initial, forced[0], slots, short=companion, poison=True)
        logits, _ = decoder.advance()
        target = batch-1 if name == "single_last" else 0
        actual = logits[target, -1].float().clone()
        if control is None:
            control = actual.clone()
        populations.append({"name": name, "active_slots": slots, "target_slot": target,
                            "companion_prompt_tokens": companion.past_key_values.get_seq_length() if companion else None,
                            "all_active_logits_finite": bool(torch.isfinite(logits[slots]).all()),
                            "target_exact_to_single_first": torch.equal(actual, control),
                            "target_vs_single_first": distribution(actual, control, forced[1])})

    first = int(initial.logits[:, -1].argmax(-1)[0])
    reset(decoder, initial, first, range(batch))
    greedy = [first]
    for _ in range(greedy_cap-1):
        decoder.advance()
        greedy.append(int(decoder.token[0, 0]))
    torch.cuda.synchronize(model.device)
    metrics = {"preparation_ms": preparation, "cache_bytes": decoder.cache_bytes,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(model.device),
               "reserved_bytes": torch.cuda.memory_reserved(model.device), "populations": populations,
               "greedy_tokens": greedy}
    del decoder, observed, rotations
    return trace, outputs, metrics


def compare_traces(actual, reference, layers):
    records = []
    earliest = None
    for i in range(layers):
        fields = {name: delta(actual["modules"][i, name][1][:1], reference["modules"][i, name][1][:1])
                  for name in ("input_norm", *PROJECTIONS, "post_norm")}
        fields["layer_input"] = delta(actual["modules"][i, "input_norm"][0][:1],
                                      reference["modules"][i, "input_norm"][0][:1])
        fields["attention_output"] = delta(actual["modules"][i, "attention_out"][0][:1],
                                           reference["modules"][i, "attention_out"][0][:1])
        fields["attention_residual"] = delta(actual["modules"][i, "post_norm"][0][:1],
                                             reference["modules"][i, "post_norm"][0][:1])
        next_key = (i+1, "input_norm") if i+1 < layers else (-1, "norm")
        fields["ffn_residual"] = delta(actual["modules"][next_key][0][:1], reference["modules"][next_key][0][:1])
        fields.update({name: delta(actual["rotary"][i][j][:1], reference["rotary"][i][j][:1])
                       for j, name in enumerate(("rope_query", "rope_key"))})
        if i in reference["cache"] and i in actual["cache"]:
            fields["cache"] = {name: {"old_prefix": delta(a[:1, :, :-1], b[:1, :, :-1]),
                                      "new_position": delta(a[:1, :, -1:], b[:1, :, -1:])}
                               for name, a, b in zip(("key", "value"), actual["cache"][i], reference["cache"][i], strict=True)}
        order = ("layer_input", "input_norm", "q", "k", "v", "rope_query", "rope_key",
                 "attention_output", "attention_out", "attention_residual", "post_norm",
                 "gate", "up", "down", "ffn_residual")
        if earliest is None:
            first = next((name for name in order if fields[name]["max_abs"] != 0), None)
            if first is not None:
                earliest = {"layer": i, "stage": first}
        records.append({"layer": i, **fields})
    return {"layers": records, "earliest_observed_divergence": earliest,
            "interpretation": "Evolved-state comparison; use the same-state controls to distinguish local arithmetic from propagated input error.",
            "final_norm": delta(actual["modules"][-1, "norm"][1][:1], reference["modules"][-1, "norm"][1][:1]),
            "logits": delta(actual["modules"][-1, "logits"][1][:1], reference["modules"][-1, "logits"][1][:1])}


def fp64_linear(module, x, *, selected_rows=None):
    """Chunk output rows so the language head never creates a full FP64 copy."""
    weights = module.weight if selected_rows is None else module.weight[selected_rows]
    bias = module.bias if selected_rows is None or module.bias is None else module.bias[selected_rows]
    result = []
    for start in range(0, weights.shape[0], 512):
        offset = None if bias is None else bias[start:start+512].double()
        result.append(F.linear(x.double(), weights[start:start+512].double(), offset))
    return torch.cat(result, -1)


def same_state(model, reference, batch, oracle_layers, oracle_projections, capacity):
    modules = trace_modules(model)
    rows = []
    for i in range(len(model.model.layers)):
        item = {"layer": i}
        for name in ("input_norm", *PROJECTIONS, "post_norm"):
            module = modules[i, name]
            x, baseline = (t[:1] for t in reference["modules"][i, name])
            repeated = x.repeat(batch, 1, 1)
            actual = module(repeated)[:1]
            detail = delta(actual, baseline)
            if name in ("input_norm", "post_norm"):
                detail["triton_norm_same_input"] = delta(rms_norm(repeated, module.weight, module.variance_epsilon)[:1], baseline)
            if i in oracle_layers and name in oracle_projections:
                oracle = fp64_linear(module, x)
                detail["batch_one_to_fp64"] = delta(baseline, oracle, dtype=torch.float64)
                detail["batched_to_fp64"] = delta(actual, oracle, dtype=torch.float64)
                detail["batched_to_bf16_rounded_fp64"] = delta(actual, oracle.bfloat16())
            item[name] = detail
        if i in oracle_layers:
            q = reference["rotary"][i][0][:1]
            k, v = (plane[:1] for plane in reference["cache"][i])
            groups = model.config.num_attention_heads // model.config.num_key_value_heads
            scale = model.model.layers[i].self_attn.scaling
            oracle = ((q.double() @ k.repeat_interleave(groups, 1).double().transpose(-1, -2))*scale).softmax(-1)
            oracle = (oracle @ v.repeat_interleave(groups, 1).double()).reshape(1, 1, -1)
            length = k.shape[2]
            shape = (batch, k.shape[1], capacity, k.shape[-1])
            keys, values = (q.new_full(shape, float("nan")) for _ in range(2))
            keys[:, :, :length].copy_(k.expand(batch, -1, -1, -1))
            values[:, :, :length].copy_(v.expand(batch, -1, -1, -1))
            position = torch.full((batch,), length-1, device=q.device, dtype=torch.long)
            parts = (batch*model.config.num_attention_heads, capacity//256)
            scratch = (torch.empty((*parts, q.shape[-1]), device=q.device),
                       torch.empty(parts, device=q.device), torch.empty(parts, device=q.device))
            attention = decode_attention(q.repeat(batch, 1, 1, 1), keys, values, position, scratch, scale)[:1]
            native = reference["modules"][i, "attention_out"][0][:1]
            item["attention_same_native_qkv"] = {"native_to_fp64": delta(native, oracle, dtype=torch.float64),
                "triton_to_fp64": delta(attention, oracle, dtype=torch.float64), "triton_to_native": delta(attention, native)}
        rows.append(item)
    x, baseline = (t[:1] for t in reference["modules"][-1, "logits"])
    actual = model.lm_head(x.repeat(batch, 1, 1))[:1]
    selected = sorted(set(baseline.float().flatten().topk(8).indices.tolist() + actual.float().flatten().topk(8).indices.tolist()))
    oracle = fp64_linear(model.lm_head, x, selected_rows=selected)
    return {"layers": rows, "language_head": {"full_vocabulary_batch_difference": delta(actual, baseline),
        "fp64_selected_rows": selected, "batch_one_selected_to_fp64": delta(baseline[..., selected], oracle, dtype=torch.float64),
        "batched_selected_to_fp64": delta(actual[..., selected], oracle, dtype=torch.float64)}}


def logit_comparisons(outputs, baseline, forced):
    return [{"step": i, "target_token": forced[i+1],
             "slot_zero": distribution(value[0], control[0], forced[i+1]),
             "identical_prefix_slot_differences": [delta(row, value[0]) for row in value]}
            for i, (value, control) in enumerate(zip(outputs, baseline, strict=True))]


def deterministic_prompt(tokenizer, length, *, variant=0):
    text = ("A technical incident ledger records the owner, evidence, and next action. "
            if variant == 0 else "Compute the sum of two small integers and explain the result. ")
    source = tokenizer.encode(text, add_special_tokens=False)
    return (source * ((length+len(source)-1)//len(source)))[:length]


@torch.inference_mode()
def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.oracle_layers is None:
        args.oracle_layers = [0, len(model.model.layers)//2, len(model.model.layers)-1]
    if any(not 0 <= i < len(model.model.layers) for i in args.oracle_layers):
        raise ValueError("oracle layer is outside the original model")
    report = {"provenance": provenance(args.model), "scope": __doc__, "rows": [],
              "tf32_disabled": True, "oracle_layers": args.oracle_layers,
              "oracle_projections": args.oracle_projections, "source_parameters_modified": False,
              "greedy_scope": "Fixed cap, including EOS; diagnostic only, not natural serving semantics."}
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
            for length in args.lengths:
                ids = torch.tensor([deterministic_prompt(tokenizer, length)], device=model.device)
                initial = model(input_ids=ids, use_cache=True, logits_to_keep=1)
                fused = prefill(model, ids)
                forced = tokenizer.encode(" The next recorded action is to inspect the available evidence.", add_special_tokens=False)
                forced = (forced*((args.steps+len(forced))//len(forced)))[:args.steps+1]
                row = {"prompt_tokens": length, "forced_tokens": forced, "native": {}, "static": {},
                       "prefill_phase6_vs_original": distribution(fused.logits[0, -1], initial.logits[0, -1], forced[0])}
                del fused
                short = model(input_ids=torch.tensor([deterministic_prompt(tokenizer, min(32, length), variant=1)],
                                                    device=model.device), use_cache=True, logits_to_keep=1)
                baseline, baseline_logits = native_trace(model, initial, forced, 1, args.oracle_layers)
                baseline_greedy = native_greedy(model, initial, 1, args.greedy_cap)
                row["native"][1] = {"greedy_tokens": baseline_greedy,
                    "logits": logit_comparisons(baseline_logits, baseline_logits, forced)}
                capacity = static_capacity(length+max(args.steps+1, args.greedy_cap))
                for batch in args.batches:
                    native, logits = native_trace(model, initial, forced, batch, args.oracle_layers)
                    greedy = native_greedy(model, initial, batch, args.greedy_cap)
                    row["native"][batch] = {"first_state": compare_traces(native, baseline, len(model.model.layers)),
                        "logits": logit_comparisons(logits, baseline_logits, forced), "greedy_tokens": greedy,
                        "first_greedy_difference": first_difference(baseline_greedy, greedy)}
                    del native, logits
                    row.setdefault("same_state", {})[batch] = same_state(model, baseline, batch, args.oracle_layers,
                                                                         args.oracle_projections, capacity)
                    eager = eager_logits = None
                    for graph in (False, True):
                        torch.cuda.reset_peak_memory_stats(model.device)
                        trace, logits, metrics = static_probe(model, initial, short, forced, batch, graph,
                                                             capacity, args.oracle_layers, args.greedy_cap)
                        detail = {**metrics, "first_state_vs_native_one": compare_traces(trace, baseline, len(model.model.layers)),
                                  "logits_vs_native_one": logit_comparisons(logits, baseline_logits, forced),
                                  "first_greedy_difference": first_difference(baseline_greedy, metrics["greedy_tokens"])}
                        if graph:
                            detail["first_state_vs_eager"] = compare_traces(trace, eager, len(model.model.layers))
                            detail["logits_vs_eager"] = logit_comparisons(logits, eager_logits, forced)
                            del eager, eager_logits
                        else:
                            eager, eager_logits = trace, logits
                        row["static"][f"{batch}/{'graph' if graph else 'eager'}"] = detail
                        if graph:
                            del trace, logits
                        gc.collect()
                    print("diagnosis", length, batch, flush=True)
                report["rows"].append(row)
                save(args.output, report)
                del initial, short, baseline, baseline_logits
                gc.collect()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    report["complete"] = True
    save(args.output, report)
    return report


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--batches", type=int, nargs="+", choices=(2, 4, 8), default=[2, 4, 8])
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--greedy-cap", type=int, default=8)
    parser.add_argument("--oracle-layers", type=int, nargs="+")
    parser.add_argument("--oracle-projections", choices=PROJECTIONS, nargs="+", default=["q", "attention_out", "down"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.greedy_cap < 2 or any(length < 1 or length+max(args.steps+1, args.greedy_cap) > 16384
                                                  for length in args.lengths):
        parser.error("positive lengths and steps must fit the bounded 16384-token context")
    return args


if __name__ == "__main__":
    run(arguments())
