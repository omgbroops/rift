"""Localize BF16 decode drift using identical token prefixes and cache states."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .ffn_runtime import install_ffn
from .kernels.decode_attention import decode_attention
from .kernels.dense_norm import rms_norm
from .phase5_analysis import load_model, provenance
from .phase6_dense import capture_hooks, save
from .phase7_quant import prefill
from .phase8_data import arguments, frozen
from .phase8_graph import StaticDecoder
from .phase8_quality import baseline_path, likelihood
from .reuse_experiment import _dispatch


RETROSPECTIVE = ("phase8/heldout/coding/2", "phase8/heldout/coding/3", "phase8/heldout/coding/0",
                 "phase8/heldout/retrieval/0")


def delta(actual, reference):
    x, y = actual.float(), reference.float()
    error = (x - y).square().mean()
    return {"nmse": float(error / y.square().mean().clamp_min(1e-30)),
            "max_abs": float((x-y).abs().max()), "changed_fraction": float((x != y).float().mean())}


def stock(model, prompt):
    return model(input_ids=prompt, use_cache=True, logits_to_keep=1)


def rows(model, ids, reference, *, start, decoder=None, batched=False):
    first = start(model, ids)
    answer = [first.logits[:, -1].float()]
    if not reference[:-1]:
        return torch.cat(answer).cpu().numpy()
    if batched:
        follow = torch.tensor([reference[:-1]], device=ids.device)
        out = model(input_ids=follow, use_cache=True, past_key_values=first.past_key_values, logits_to_keep=0)
        answer.append(out.logits[0].float())
    else:
        token = torch.empty((1, 1), dtype=torch.long, device=ids.device)
        if decoder:
            decoder.initialize(first.past_key_values, ids.shape[1], token.fill_(reference[0]))
        for value in reference[:-1]:
            token.fill_(value)
            if decoder:
                decoder.token.copy_(token)
                logits, _ = decoder.advance()
            else:
                logits = model(input_ids=token, past_key_values=first.past_key_values, use_cache=True,
                               logits_to_keep=1).logits
            answer.append(logits[:, -1].float().clone())
    return torch.cat(answer).cpu().numpy()


def greedy(model, ids, cap, decoder=None, *, stop):
    first = prefill(model, ids)
    logits = first.logits[:, -1]
    values, top_ids = logits.float().topk(2)
    token = logits.argmax(dim=-1, keepdim=True)
    if decoder:
        decoder.initialize(first.past_key_values, ids.shape[1], token)
    outputs = []
    stops = model.generation_config.eos_token_id
    stops = {stops} if isinstance(stops, int) else set(stops or ())
    for step in range(cap):
        chosen = token.item()
        outputs.append({"token": chosen, "top_ids": top_ids[0].tolist(), "top_logits": values[0].tolist()})
        if step + 1 == cap or (stop and chosen in stops):
            break
        if decoder:
            logits, _ = decoder.advance()
        else:
            logits = model(input_ids=token, past_key_values=first.past_key_values, use_cache=True,
                           logits_to_keep=1).logits
        logits = logits[:, -1]
        values, top_ids = logits.float().topk(2)
        token = logits.argmax(dim=-1, keepdim=True)
    return outputs


def divergent(a, b):
    for index, (x, y) in enumerate(zip(a, b)):
        if x["token"] != y["token"]:
            return {"step": index, "reference": x, "candidate": y}
    return {"step": min(len(a), len(b)), "different_stop": True} if len(a) != len(b) else None


def stages(model, decoder, ids, prefix):
    """Compare operators on the native incoming hidden state at each layer."""
    start = prefill(model, ids)
    cache = start.past_key_values
    for forced in prefix[:-1]:
        model(input_ids=ids.new_tensor([[forced]]), past_key_values=cache, use_cache=True, logits_to_keep=1)
    position = cache.get_seq_length()
    token = ids.new_tensor([[prefix[-1]]])
    decoder.initialize(cache, position, token)
    captured = {}

    def hook(layer, name):
        def collect(module, inputs, output):
            captured[layer, name] = (inputs[0].detach(), (output[0] if isinstance(output, tuple) else output).detach())
        return collect

    hooks = []
    for index, layer in enumerate(model.model.layers):
        parts = {"input_norm": layer.input_layernorm, "q": layer.self_attn.q_proj,
                 "k": layer.self_attn.k_proj, "v": layer.self_attn.v_proj,
                 "attention_out": layer.self_attn.o_proj, "post_norm": layer.post_attention_layernorm,
                 "gate": layer.mlp.gate_proj, "up": layer.mlp.up_proj, "down": layer.mlp.down_proj,
                 "layer": layer}
        hooks.extend((module, hook(index, name)) for name, module in parts.items())
    hooks.extend(((model.model.norm, hook(-1, "norm")), (model.lm_head, hook(-1, "logits"))))
    with capture_hooks(hooks):
        model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
    cosine, sine = model.model.rotary_emb(model.model.embed_tokens(token), decoder.position[None])
    records = []
    for index, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        original, native_norm = captured[index, "input_norm"]
        norm = rms_norm(original, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon)
        q, k, v = (captured[index, name][1].view(1, -1, 1, attn.head_dim) for name in ("q", "k", "v"))
        rq, rk = apply_rotary_pos_emb(q, k, cosine, sine)
        keys, values = decoder.kv[index]
        keys.index_copy_(2, decoder.position, rk)
        values.index_copy_(2, decoder.position, v)
        heads = attn.num_key_value_groups
        k64 = keys[:, :, :position+1].repeat_interleave(heads, dim=1).double()
        v64 = values[:, :, :position+1].repeat_interleave(heads, dim=1).double()
        scores = (rq.double() @ k64.transpose(-1, -2)) * attn.scaling
        p64 = scores.softmax(-1)
        oracle = (p64 @ v64).reshape(1, 1, -1)
        rounded = (p64.bfloat16().double() @ v64).reshape_as(oracle)
        selected = decode_attention(rq, keys, values, decoder.position, decoder.scratch, attn.scaling)
        compensated = decode_attention(rq, keys, values, decoder.position, decoder.scratch, attn.scaling,
                                       compensate=True)
        native_attention, native_out = captured[index, "attention_out"]
        residual, post = captured[index, "post_norm"]
        gate, up = (captured[index, n][1] for n in ("gate", "up"))
        active, down = captured[index, "down"]
        records.append({"layer": index, "input_norm": delta(norm, native_norm),
                        "qkv_after_triton_norm": {name: delta(getattr(attn, name + "_proj")(norm), captured[index, name][1])
                                                    for name in ("q", "k", "v")},
                        "qkv_same_norm": {name: delta(getattr(attn, name + "_proj")(native_norm), captured[index, name][1])
                                            for name in ("q", "k", "v")},
                        "rope_key_write": delta(rk, cache.layers[index].keys[:, :, -1:]),
                        "value_write": delta(v, cache.layers[index].values[:, :, -1:]),
                        "oracle_probability_rounding": delta(rounded, oracle),
                        "native_attention_to_fp64": delta(native_attention, oracle),
                        "triton_attention_to_fp64": delta(selected, oracle),
                        "triton_attention_to_native": delta(selected, native_attention),
                        "compensated_attention_to_native": delta(compensated, native_attention),
                        "compensated_attention_to_fp64": delta(compensated, oracle),
                        "native_attention_after_bf16_round": delta(native_attention, oracle.bfloat16()),
                        "attention_output": delta(attn.o_proj(selected), native_out),
                        "attention_residual_same_state": delta(original + native_out, residual),
                        "post_norm": delta(rms_norm(residual, layer.post_attention_layernorm.weight,
                                                     layer.post_attention_layernorm.variance_epsilon), post),
                        "swiglu": delta(layer.mlp.act_fn(gate) * up, active),
                        "down_same_state": delta(layer.mlp.down_proj(active), down),
                        "ffn_residual_same_state": delta(residual + down, captured[index, "layer"][1])})
    norm_input, normalized = captured[-1, "norm"]
    return {"position": position, "layers": records,
            "final_norm": delta(rms_norm(norm_input, model.model.norm.weight, model.model.norm.variance_epsilon), normalized),
            "logits_same_state": delta(model.lm_head(normalized), captured[-1, "logits"][1])}


@torch.inference_mode()
def run(args):
    _, cases, tokens = frozen(args)
    model = load_model(args.model)
    result = {}
    capacity = max(len(tokens[k]["prompt"]) for k in RETROSPECTIVE) + 32
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        eager = StaticDecoder(model, capacity, graph=False)
        graph = StaticDecoder(model, capacity)
        compensated = StaticDecoder(model, capacity, compensate_attention=True)
        for i, case in enumerate(cases["heldout"]):
            name = case.case_id
            if name not in RETROSPECTIVE:
                continue
            ids = torch.tensor([tokens[name]["prompt"]], device=model.device)
            ref = tokens[name]["reference"]
            arms = {"stock_batched": rows(model, ids, ref, start=stock, batched=True),
                    "phase6_batched": rows(model, ids, ref, start=prefill, batched=True),
                    "phase6_sequential": rows(model, ids, ref, start=prefill),
                    "native_repeat": rows(model, ids, ref, start=prefill),
                    "static_eager": rows(model, ids, ref, start=prefill, decoder=eager),
                    "graph": rows(model, ids, ref, start=prefill, decoder=graph),
                    "graph_compensated": rows(model, ids, ref, start=prefill, decoder=compensated)}
            reference = np.load(baseline_path(args.references, "heldout", i), allow_pickle=False)
            probes = {}
            for stop in (True, False):
                run_name = "natural" if stop else "fixed"
                control = greedy(model, ids, 12, stop=stop)
                variants = {"native_repeat": greedy(model, ids, 12, stop=stop),
                            "static_eager": greedy(model, ids, 12, eager, stop=stop),
                            "graph": greedy(model, ids, 12, graph, stop=stop),
                            "compensated": greedy(model, ids, 12, compensated, stop=stop)}
                probes[run_name] = {"reference": control, "arms": variants,
                                    "first_divergence": {key: divergent(control, trial) for key, trial in variants.items()}}
            result[name] = {"likelihood": {k: likelihood(v, reference, ref) for k, v in arms.items()},
                            "vs_sequential": {k: likelihood(v, arms["phase6_sequential"], ref) for k,v in arms.items()},
                            "greedy": probes, "identical_state_stages": stages(model, eager, ids, ref[:-1] or ref)}
            print(name, result[name]["likelihood"]["graph"]["nll_delta"], flush=True)
    return {"provenance": provenance(args.model), "retrospective": result}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, run(args))
