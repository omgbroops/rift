"""Optional Qwen2 prefill projection for donor-score replay."""

from contextlib import contextmanager
from time import perf_counter

import torch
from torch.nn import functional as F

from .cross_layer import ATTENTION_BACKEND, _active, _compact_target


def _forward(original, attention):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    def forward(hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        state = _active.get()
        plan = state.plan if state is not None else None
        layer = attention.layer_idx
        packed = plan.selective_q.get(layer) if plan is not None else None
        if (
            packed is None or layer not in state.snapshots or attention.training or torch.is_grad_enabled()
            or attention.config._attn_implementation != ATTENTION_BACKEND
            or attention_mask is not None or attention.sliding_window is not None
            or hidden_states.shape[0] != 1 or hidden_states.shape[1] < plan.compact.min_tokens
            or hidden_states.device != packed[0].device or hidden_states.dtype != packed[0].dtype
            or (past_key_values is not None and past_key_values.get_seq_length(layer) != 0)
        ):
            return original(hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)

        shape = (*hidden_states.shape[:-1], -1, attention.head_dim)
        with state.stage("selective_q_projection"):
            q = F.linear(hidden_states, *packed).view(shape).transpose(1, 2)
        with state.stage("selective_kv_rope_cache"):
            k = attention.k_proj(hidden_states).view(shape).transpose(1, 2)
            v = attention.v_proj(hidden_states).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
            if past_key_values is not None:
                k, v = past_key_values.update(k, v, layer)
        output = _compact_target(
            state, plan, plan.targets[layer], q[0], k[0], v[0], attention.scaling, packed_query=True,
        )
        return attention.o_proj(output.flatten(-2)), None

    return forward


@contextmanager
def selective_projection(model, plans):
    """Pack active rows once per layer and restore model methods on exit."""
    if not plans:
        yield {}
        return
    originals = {}
    packed_weights = {}
    start = perf_counter()
    try:
        with torch.no_grad():
            for plan in plans:
                if not plan.compact_available or plan.compact.scores != "donor":
                    raise ValueError("selective Q requires CUDA donor-score replay")
                for layer, pair in plan.targets.items():
                    attention = model.model.layers[layer].self_attn
                    projection = attention.q_proj
                    key = (layer, pair.pair.target_heads)
                    if key not in packed_weights:
                        offsets = torch.arange(attention.head_dim, device=projection.weight.device)
                        rows = (pair.target_dense[:, None] * attention.head_dim + offsets).flatten()
                        packed_weights[key] = (
                            projection.weight.index_select(0, rows),
                            projection.bias.index_select(0, rows) if projection.bias is not None else None,
                        )
                    plan.selective_q[layer] = packed_weights[key]
                    if layer not in originals:
                        originals[layer] = attention.forward
                        attention.forward = _forward(attention.forward, attention)
        torch.cuda.synchronize()
        yield {
            "wall_ms": 1000 * (perf_counter() - start),
            "packed_bytes": sum(t.numel() * t.element_size()
                                for weights in packed_weights.values() for t in weights if t is not None),
        }
    finally:
        for layer, original in originals.items():
            model.model.layers[layer].self_attn.forward = original
        for plan in plans:
            plan.selective_q.clear()
