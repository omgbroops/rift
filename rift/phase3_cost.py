"""CUDA event spans for the pinned Qwen2 model, outside timed trials."""

from collections import defaultdict

import torch


def execution_cost(model, forward):
    layers = model.model.layers
    modules = {
        "query_projection": [layer.self_attn.q_proj for layer in layers],
        "key_value_projection": [module for layer in layers
                                 for module in (layer.self_attn.k_proj, layer.self_attn.v_proj)],
        "attention_total": [layer.self_attn for layer in layers],
        "output_projection": [layer.self_attn.o_proj for layer in layers],
        "feed_forward": [layer.mlp for layer in layers],
        "normalization": [model.model.norm, *(module for layer in layers
                                             for module in (layer.input_layernorm, layer.post_attention_layernorm))],
        "embedding_and_rotary_tables": [model.model.embed_tokens, model.model.rotary_emb],
        "language_head": [model.lm_head],
    }
    spans = defaultdict(list)
    handles = []

    def register(module, name):
        pending = []

        def begin(*_):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            pending.append(event)

        def end(*_):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            spans[name].append((pending.pop(), event))

        handles.append(module.register_forward_pre_hook(begin))
        handles.append(module.register_forward_hook(end))

    try:
        for name, group in modules.items():
            for module in group:
                register(module, name)
        register(model, "model_total")
        forward()
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    samples = {name: [start.elapsed_time(end) for start, end in rows] for name, rows in spans.items()}
    costs = {name: sum(rows) for name, rows in samples.items()}
    attention = costs.pop("attention_total")
    costs["attention_including_rope_and_cache"] = attention - sum(
        costs.get(name, 0.0) for name in ("query_projection", "key_value_projection", "output_projection")
    )
    total = costs["model_total"]
    costs["unattributed_including_residual_and_dispatch"] = total - sum(
        value for key, value in costs.items() if key != "model_total"
    )
    return {
        "totals": costs,
        "query_projection_by_layer": samples["query_projection"],
        "attention_module_by_layer": samples["attention_total"],
    }
