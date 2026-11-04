"""Opt-in Qwen2 FFN policies for fresh prefill with native cached continuation."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from importlib.util import find_spec

import torch
from torch.nn import functional as F

from .ffn_salience import features


@dataclass
class LayerFFN:
    mode: str
    block: int = 64
    count: int = 0
    ids: torch.Tensor | None = None
    predictor: object = None
    pair: torch.Tensor | None = None
    down: torch.Tensor | None = None
    correction: tuple[torch.Tensor, ...] = ()
    adaptive: object = None
    bias: torch.Tensor | None = None


@dataclass
class FFNPolicy:
    layers: dict[int, LayerFFN] = field(default_factory=dict)
    group: int = 256
    minimum_tokens: int = 256
    fused_dense: bool = False
    fused_norm: bool = False
    fused_projection: bool = False


@dataclass
class _Request:
    policy: FFNPolicy
    stage: object
    previous: torch.Tensor | None = None
    skipped: int = 0
    omitted_macs: int = 0
    correction_macs: int = 0
    executed_layers: int = 0
    routes: dict[int, str] = field(default_factory=dict)


_policy = ContextVar("rift_ffn_policy", default=None)
_request = ContextVar("rift_ffn_request", default=None)


@contextmanager
def prefill_ffn(policy, stage=nullcontext):
    state = _Request(policy, stage)
    token = _policy.set(state)
    try:
        yield state
    finally:
        _policy.reset(token)


def pack_layer(mlp, channels):
    with torch.no_grad():
        pair = torch.cat((mlp.gate_proj.weight.index_select(0, channels),
                          mlp.up_proj.weight.index_select(0, channels)))
        down = mlp.down_proj.weight.index_select(1, channels).contiguous()
    return LayerFFN("packed", count=channels.numel(), pair=pair, down=down)


def packed_bytes(policy):
    return sum(t.numel() * t.element_size() for layer in policy.layers.values()
               for t in (layer.pair, layer.down, layer.bias, *layer.correction) if t is not None)


def run_packed(x, plan, stage, prefix="packed"):
    from .kernels.sparse_ffn import swiglu

    with stage(f"{prefix}_gate_up"):
        pair = F.linear(x, plan.pair)
    with stage(f"{prefix}_activation"):
        act = swiglu(pair)
    with stage(f"{prefix}_down"):
        return F.linear(act, plan.down, plan.bias)


def _mlp_forward(index, mlp, original):
    from transformers.activations import SiLUActivation

    from .dense_ffn import fused_projections
    from .kernels.sparse_ffn import selected_ffn, swiglu

    @wraps(original)
    def forward(x):
        request = _request.get()
        if (request is None or mlp.training or not x.is_cuda or x.dtype != torch.bfloat16
                or not x.is_contiguous() or x.ndim != 3 or x.size(0) != 1):
            return original(x)
        policy = request.policy
        plan = policy.layers.get(index)
        next_plan = policy.layers.get(index + 1)
        previous = request.previous
        request.previous = None
        if next_plan is not None and next_plan.mode in ("cross", "hybrid_cross"):
            with request.stage("cross_features"):
                request.previous = features(x, policy.group)
        if plan is not None and plan.mode in ("cross", "hybrid_cross") and index and previous is None:
            return original(x)
        if plan is None:
            if (type(mlp.act_fn) not in (SiLUActivation, torch.nn.SiLU) or mlp.act_fn._forward_pre_hooks
                    or mlp.act_fn._forward_hooks):
                return original(x)
            if policy.fused_projection and x.size(1) >= 768 and x.size(-1) == 2048:
                projections = (mlp.gate_proj, mlp.up_proj)
                if all(type(proj) is torch.nn.Linear and proj.bias is None
                       and not (proj._forward_pre_hooks or proj._forward_hooks)
                       and proj.weight.shape == (11008, 2048) and proj.weight.is_contiguous()
                       and proj.weight.dtype == x.dtype and proj.weight.device == x.device for proj in projections):
                    with request.stage("dense_gate_up_activation"):
                        act = fused_projections(x, *(proj.weight for proj in projections), tile=(64, 64, 32))
                    with request.stage("dense_down"):
                        return mlp.down_proj(act)
            if not policy.fused_dense:
                return original(x)
            with request.stage("dense_gate"):
                gate = mlp.gate_proj(x)
            with request.stage("dense_up"):
                up = mlp.up_proj(x)
            with request.stage("dense_activation"):
                act = swiglu(gate, up)
            with request.stage("dense_down"):
                return mlp.down_proj(act)
        if plan.adaptive is not None:
            inputs = previous if plan.mode == "hybrid_cross" and index else None
            output, omitted, route = plan.adaptive.execute(x, inputs, mlp, policy.group, request.stage)
            request.routes[index] = route
        elif plan.mode == "packed":
            output = run_packed(x, plan, request.stage)
            if plan.correction:
                first, first_bias, second, second_bias = plan.correction
                with request.stage("correction"):
                    output = output + F.linear(F.linear(x, first, first_bias), second, second_bias)
                request.correction_macs += x.size(1) * (first.numel() + second.numel())
            omitted = x.size(1) * (mlp.intermediate_size - plan.count)
        else:
            with request.stage("predict"):
                if plan.mode == "static":
                    groups = (x.size(1) + policy.group - 1) // policy.group
                    ids = plan.ids.expand(groups, -1).contiguous()
                else:
                    inputs = previous if plan.mode == "cross" and index else features(x, policy.group)
                    ids = plan.predictor.rank(inputs, plan.count)
            output = selected_ffn(x, mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight,
                                  ids, plan.block, policy.group, request.stage)
            omitted = x.size(1) * (mlp.intermediate_size - plan.block * plan.count)
        request.skipped += omitted
        request.omitted_macs += 3 * omitted * mlp.hidden_size
        request.executed_layers += int(omitted > 0)
        return output

    return forward


def _norm_forward(module, original):
    from .kernels.dense_norm import rms_norm

    @wraps(original)
    def forward(x):
        request = _request.get()
        if (request is None or not request.policy.fused_norm or module.training
                or x.ndim != 3 or x.size(0) != 1 or not x.is_cuda or x.dtype != torch.bfloat16
                or not x.is_contiguous() or module.weight.dtype != x.dtype or x.size(-1) != 2048
                or not module.weight.is_contiguous() or module.weight.device != x.device):
            return original(x)
        with request.stage("fused_norm"):
            return rms_norm(x, module.weight, module.variance_epsilon)

    return forward


@contextmanager
def install_ffn(model):
    """Install request-scoped dispatch. Model parameters and state dict stay intact."""
    if find_spec("triton") is None or not torch.cuda.is_available() or model.config.model_type != "qwen2":
        yield
        return
    original_model = model.forward
    originals = []

    @wraps(original_model)
    def forward(*args, **kwargs):
        state = _policy.get()
        ids = kwargs.get("input_ids", args[0] if args else None)
        if (state is None or torch.is_grad_enabled() or model.training or ids is None or ids.ndim != 2
                or not ids.is_cuda or ids.size(0) != 1 or ids.size(1) < state.policy.minimum_tokens
                or kwargs.get("attention_mask") is not None or kwargs.get("past_key_values") is not None
                or len(args) > 1):
            return original_model(*args, **kwargs)
        token = _request.set(state)
        try:
            return original_model(*args, **kwargs)
        finally:
            state.previous = None
            _request.reset(token)

    try:
        for index, layer in enumerate(model.model.layers):
            mlp = layer.mlp
            originals.append((mlp, mlp.forward))
            mlp.forward = _mlp_forward(index, mlp, mlp.forward)
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                originals.append((norm, norm.forward))
                norm.forward = _norm_forward(norm, norm.forward)
        norm = model.model.norm
        originals.append((norm, norm.forward))
        norm.forward = _norm_forward(norm, norm.forward)
        model.forward = forward
        yield
    finally:
        model.forward = original_model
        for mlp, original in originals:
            mlp.forward = original
