"""Fresh-prefill cross-layer attention reuse for Qwen2's public attention interface."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

if TYPE_CHECKING:
    from .reuse_correction import ReuseCorrection


ATTENTION_BACKEND = "rift_qwen2_cross_layer"
Observer = Callable[[int, Tensor, Tensor, Tensor, float], None]


@dataclass(frozen=True)
class HeadPair:
    """Earlier donor layer. Head indices are listed in corresponding target order."""

    source_layer: int
    target_layer: int
    source_heads: tuple[int, ...]
    target_heads: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.source_layer < 0 or self.target_layer <= self.source_layer:
            raise ValueError("head reuse requires an earlier donor layer")
        if (
            not self.source_heads
            or len(self.source_heads) != len(self.target_heads)
            or len(set(self.target_heads)) != len(self.target_heads)
            or min(*self.source_heads, *self.target_heads) < 0
        ):
            raise ValueError("source and target head mappings must be nonempty and compatible")


@dataclass(frozen=True)
class CompactReuse:
    block_size: int = 64
    max_blocks: int | None = 16
    local_blocks: int = 2
    min_tokens: int = 2
    routing: str = "torch"
    packed_plan: bool = False
    query_tile: int | None = None
    share_identical: bool = False
    scores: str = "donor"
    tile_source: str = "donor"

    def __post_init__(self) -> None:
        if self.block_size not in {32, 64} or self.local_blocks < 1 or self.min_tokens < 2:
            raise ValueError("invalid tile size, local budget, or minimum context")
        if self.max_blocks is not None and self.max_blocks < self.local_blocks:
            raise ValueError("the local budget must fit inside the total tile budget")
        if self.routing not in {"torch", "triton"} or self.query_tile not in {None, 32, self.block_size}:
            raise ValueError("invalid compact router or query tile")
        if self.scores not in {"donor", "target"} or self.tile_source not in {"donor", "target"}:
            raise ValueError("invalid score or tile source")
        if self.scores == "donor" and self.tile_source != "donor":
            raise ValueError("donor scores require donor routing")
        if self.scores == "target" and self.share_identical:
            raise ValueError("distinct target queries cannot share output")


@dataclass(frozen=True)
class _PreparedPair:
    pair: HeadPair
    source: Tensor
    source_dense: Tensor
    target: Tensor
    target_dense: Tensor
    donor_order: Tensor | None
    correction: ReuseCorrection | None
    compact_mapping: Tensor | None
    compact_donor_order: Tensor | None
    compact_aliases: Tensor | None
    compact_dense_kv: Tensor | None
    compact_dense_native_gqa: bool
    dense_group_slices: tuple[tuple[int, int, int], ...]


class ReusePlan:
    """Prebuild GPU index tensors. Each layer takes part in at most one pair."""

    def __init__(
        self,
        pairs: tuple[HeadPair, ...],
        heads: int,
        kv_heads: int,
        device: torch.device,
        corrections: dict[int, ReuseCorrection] | None = None,
        *,
        recompute_targets: bool = False,
        compact: CompactReuse | None = None,
    ) -> None:
        if not heads or not kv_heads or heads % kv_heads:
            raise ValueError("incompatible query and KV head counts")
        self.kv_lookup = torch.arange(heads, device=device) // (heads // kv_heads)
        self.recompute_targets = recompute_targets
        self.compact = compact
        self.selective_q: dict[int, tuple[Tensor, Tensor | None]] = {}
        self.grouped_complement = False
        self.compact_available = (
            compact is not None
            and torch.device(device).type == "cuda"
            and torch.version.cuda is not None
            and torch.cuda.get_device_capability(device)[0] >= 8
            and find_spec("triton") is not None
        )
        if compact is not None and (corrections is not None or recompute_targets):
            raise ValueError("compact replay has a separate score representation")
        self.sources: dict[int, _PreparedPair] = {}
        self.targets: dict[int, _PreparedPair] = {}
        layers: set[int] = set()
        target_only = compact is not None and compact.tile_source == "target"
        if corrections is not None and set(corrections) != {pair.target_layer for pair in pairs}:
            raise ValueError("provide one learned correction for each target layer")
        for pair in pairs:
            if pair.target_layer in self.targets or (
                not target_only and layers.intersection((pair.source_layer, pair.target_layer))
            ):
                raise ValueError("reuse pairs must be disjoint")
            if max(*pair.source_heads, *pair.target_heads) >= heads:
                raise ValueError("invalid head index for this model")
            layers.update((pair.source_layer, pair.target_layer))
            source_heads = tuple(dict.fromkeys(pair.source_heads))
            target_dense = [head for head in range(heads) if head not in pair.target_heads]
            dense_kv = [head // (heads // kv_heads) for head in target_dense]
            balanced = bool(dense_kv) and all(
                dense_kv.count(index) == len(dense_kv) // kv_heads for index in range(kv_heads)
            )
            correction = corrections[pair.target_layer] if corrections is not None else None
            if correction is not None and (
                correction.source_heads != pair.source_heads or correction.target_heads != pair.target_heads
            ):
                raise ValueError("learned correction mapping differs from the live pair")
            mapping = compact_order = aliases = None
            if compact is not None:
                group_size = heads // kv_heads
                groups: dict[tuple[int, int], list[int]] = {}
                rows = []
                for target, source in zip(pair.target_heads, pair.source_heads, strict=True):
                    target_kv = target // group_size
                    score_head = source if compact.scores == "donor" else target
                    if compact.share_identical:
                        group = groups.setdefault((source, target_kv), [])
                        group.append(target)
                        if len(group) > 1:
                            continue
                    rows.append((target, score_head, score_head // group_size, target_kv))
                mapping = torch.tensor(rows, dtype=torch.int32, device=device)
                if compact.tile_source == "donor":
                    route_heads = (row[1] for row in rows) if compact.scores == "donor" else pair.source_heads
                    order = tuple(source_heads.index(head) for head in route_heads)
                    if order != tuple(range(len(source_heads))):
                        compact_order = torch.tensor(order, device=device)
                alias_count = max((len(group) - 1 for group in groups.values()), default=0)
                if alias_count:
                    aliases = torch.tensor(
                        [group[1:] + [-1] * (alias_count + 1 - len(group)) for group in groups.values()],
                        dtype=torch.int32, device=device,
                    )
            prepared = _PreparedPair(
                pair,
                torch.tensor(source_heads, device=device),
                torch.tensor([head for head in range(heads) if head not in source_heads],
                             dtype=torch.long, device=device),
                torch.tensor(pair.target_heads, device=device),
                torch.tensor(target_dense, dtype=torch.long, device=device),
                None if source_heads == pair.source_heads else torch.tensor(
                    [source_heads.index(head) for head in pair.source_heads], device=device
                ),
                correction,
                mapping, compact_order, aliases,
                None if compact is None else torch.tensor(
                    dense_kv, dtype=torch.long, device=device,
                ),
                balanced,
                tuple((group, dense_kv.index(group), dense_kv.count(group))
                      for group in dict.fromkeys(dense_kv)),
            )
            if not target_only:
                self.sources[pair.source_layer] = prepared
            self.targets[pair.target_layer] = prepared


class Prefill:
    def __init__(self, plan: ReusePlan | None, observer: Observer | None, trace: bool) -> None:
        self.plan = plan
        self.observer = observer
        self.maps: dict[int, Tensor] = {}
        self.snapshots: dict[int, tuple[Tensor, Tensor, float]] = {}
        self.targets_executed = 0
        self.reused_heads = 0
        self.dense_qk_macs_omitted = 0
        self.replayed_qk_macs_upper_bound = 0
        self._mask: Tensor | None = None
        self.events: list | None = [] if trace else None

    @contextmanager
    def _timed_stage(self, name: str):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self.events.append((name, start, end))

    def stage(self, name: str):
        return nullcontext() if self.events is None else self._timed_stage(name)

    def mask(self, length: int, device: torch.device) -> Tensor:
        if self._mask is None:
            positions = torch.arange(length, device=device)
            self._mask = positions[None, :] > positions[:, None]
        return self._mask


_active: ContextVar[Prefill | None] = ContextVar("rift_cross_layer_prefill", default=None)


@contextmanager
def fresh_prefill(
    plan: ReusePlan | None = None, observer: Observer | None = None, *, trace: bool = False
) -> Iterator[Prefill]:
    """One unpadded contiguous request. Decode retains native attention and the same cache ABI."""
    if plan is not None and observer is not None:
        raise ValueError("inspection and replacement are separate execution modes")
    state = Prefill(plan, observer, trace)
    token = _active.set(state)
    try:
        yield state
        if state.maps or state.snapshots:
            raise RuntimeError("unconsumed donor attention map")
    finally:
        _active.reset(token)


def _select_kv(x: Tensor, indices: Tensor, plan: ReusePlan) -> Tensor:
    return x.index_select(0, plan.kv_lookup.index_select(0, indices))


def _logits(query: Tensor, key: Tensor, heads: Tensor, plan: ReusePlan, scale: float, state, stage: str) -> Tensor:
    length = query.size(-2)
    with state.stage(f"{stage}_gather_allocate"):
        output = query.new_empty((heads.numel(), length, length))
        q = query.index_select(0, heads)
        k = _select_kv(key, heads, plan).transpose(1, 2)
    with state.stage(f"{stage}_qk"):
        return torch.baddbmm(output, q, k, beta=0, alpha=scale, out=output)


def _merge(
    query: Tensor, key: Tensor, value: Tensor, selected: Tensor, selected_out: Tensor,
    remaining: Tensor, plan: ReusePlan, scale: float, state,
) -> Tensor:
    with state.stage("explicit_result_scatter"):
        out = torch.empty_like(query)
        out.index_copy_(0, selected, selected_out)
    if remaining.numel():
        with state.stage("dense_complement_gather"):
            q = query.index_select(0, remaining).unsqueeze(0)
            k = _select_kv(key, remaining, plan).unsqueeze(0)
            v = _select_kv(value, remaining, plan).unsqueeze(0)
        with state.stage("dense_complement_sdpa"):
            dense = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
        with state.stage("dense_result_scatter"):
            out.index_copy_(0, remaining, dense[0])
    with state.stage("output_layout"):
        return out.transpose(0, 1).unsqueeze(0).contiguous()


def _compact_target(state, plan, pair, query, key, value, scale, *, packed_query=False):
    from .kernels.fused_reuse import fused_reuse

    config = plan.compact
    if config.tile_source == "donor":
        donor = state.snapshots.pop(pair.pair.target_layer, None)
        if donor is None:
            return None
        route_q, route_k, route_scale = donor
        route_heads = pair.source
    else:
        route_q, route_k, route_scale = query, key, scale
        route_heads = pair.target
    score_q, score_k, score_scale = (
        (route_q, route_k, route_scale) if config.scores == "donor" else (query, key, scale)
    )
    if config.routing == "triton":
        from .kernels.triton_routing import route_donor_blocks_triton as route
    else:
        from .kernels.block_routing import route_donor_blocks as route
    mapping = pair.compact_mapping
    length = query.shape[-2]
    output = query.new_empty((length, plan.kv_lookup.numel(), query.shape[-1]))
    dense_heads = pair.target_dense
    if dense_heads.numel():
        native_gqa = pair.compact_dense_native_gqa
        with state.stage("dense_complement_gather"):
            dense_query = (query if packed_query else query.index_select(0, dense_heads)).unsqueeze(0)
        grouped = plan.grouped_complement and not native_gqa
        groups = pair.dense_group_slices if grouped else ((None, 0, dense_heads.numel()),)
        for group, start, count in groups:
            with state.stage("dense_complement_gather"):
                if group is not None:
                    dense_key, dense_value = key[group:group + 1], value[group:group + 1]
                else:
                    dense_key = key if native_gqa else key.index_select(0, pair.compact_dense_kv)
                    dense_value = value if native_gqa else value.index_select(0, pair.compact_dense_kv)
            with state.stage("dense_complement_sdpa"):
                dense = F.scaled_dot_product_attention(
                    dense_query[:, start:start + count], dense_key.unsqueeze(0), dense_value.unsqueeze(0),
                    is_causal=True, scale=scale, enable_gqa=count != dense_key.shape[0],
                )
            with state.stage("dense_result_scatter"):
                output.index_copy_(1, dense_heads[start:start + count], dense[0].transpose(0, 1))
    with state.stage("compact_route"):
        routes = route(
            route_q, route_k, route_heads, block_size=config.block_size,
            max_blocks=config.max_blocks, local_blocks=config.local_blocks,
        )
        if pair.compact_donor_order is not None:
            routes = routes.index_select(0, pair.compact_donor_order)
    with state.stage("compact_consume"):
        fused_reuse(
            score_q, score_k, value, routes, mapping, output,
            block_size=config.block_size, scale=score_scale,
            packed_plan=config.packed_plan, query_tile=config.query_tile,
            output_aliases=pair.compact_aliases,
        )
    state.targets_executed += 1
    state.reused_heads += pair.target.numel()
    state.dense_qk_macs_omitted += pair.target.numel() * length * (length + 1) // 2 * query.shape[-1]
    blocks, slots = routes.shape[1:]
    full_rows = slots * (slots + 1) // 2 + (blocks - slots) * slots
    state.replayed_qk_macs_upper_bound += (
        mapping.shape[0] * full_rows * config.block_size**2 * query.shape[-1]
    )
    return output.unsqueeze(0)


def install_attention() -> str:
    """Register a callback using HF's own SDPA mask factory and fallback."""
    from transformers import AttentionInterface, AttentionMaskInterface

    stock_sdpa = AttentionInterface()["sdpa"]

    def cross_layer_attention(module, query, key, value, attention_mask, **kwargs):
        state = _active.get()
        if (
            state is None
            or torch.is_grad_enabled()
            or attention_mask is not None
            or module.training
            or not getattr(module, "is_causal", False)
            or query.shape[0] != 1
            or query.shape[-2] != key.shape[-2]
            or query.shape[-2] < 2
            or kwargs.get("sliding_window") is not None
        ):
            if state is not None and state.snapshots:
                state.snapshots.pop(getattr(module, "layer_idx", None), None)
            return stock_sdpa(module, query, key, value, attention_mask, **kwargs)
        scale = kwargs.get("scaling", query.shape[-1] ** -0.5)
        layer = module.layer_idx
        if state.observer is not None:
            state.observer(layer, query[0], key[0], value[0], scale)
        plan = state.plan
        if plan is None or (layer not in plan.sources and layer not in plan.targets):
            return stock_sdpa(module, query, key, value, attention_mask, **kwargs)

        q, k, v = query[0], key[0], value[0]
        length = q.shape[-2]
        if plan.compact is not None:
            if (
                not plan.compact_available or length < plan.compact.min_tokens
                or q.device.type != "cuda" or q.dtype not in {torch.bfloat16, torch.float16}
                or q.shape[-1] not in {16, 32, 64, 128, 256}
                or q.shape[-1] != k.shape[-1] or k.shape[-1] != v.shape[-1]
            ):
                state.snapshots.pop(layer, None)
                return stock_sdpa(module, query, key, value, attention_mask, **kwargs)
            if layer in plan.sources:
                pair = plan.sources[layer]
                state.snapshots[pair.pair.target_layer] = (q, k, scale)
                with state.stage("donor_native_sdpa"):
                    return stock_sdpa(module, query, key, value, attention_mask, **kwargs)
            else:
                output = _compact_target(state, plan, plan.targets[layer], q, k, v, scale)
                if output is not None:
                    return output, None
            return stock_sdpa(module, query, key, value, attention_mask, **kwargs)

        if layer in plan.sources:
            pair = plan.sources[layer]
            logits = _logits(q, k, pair.source, plan, scale, state, "donor")
            with state.stage("donor_mask_softmax"):
                mask = state.mask(length, q.device)
                if pair.correction is None:
                    probabilities = logits.masked_fill_(mask, -torch.inf).softmax(dim=-1)
                    state.maps[pair.pair.target_layer] = probabilities
                else:
                    probabilities = logits.masked_fill(mask, -torch.inf).softmax(dim=-1)
                    state.maps[pair.pair.target_layer] = logits
            with state.stage("donor_pv"):
                output = torch.bmm(probabilities, _select_kv(v, pair.source, plan))
            return _merge(q, k, v, pair.source, output, pair.source_dense, plan, scale, state), None

        pair = plan.targets[layer]
        donor = state.maps.pop(layer, None)
        if donor is None:
            raise RuntimeError(f"target layer {layer} reached without a matching donor prefill")
        if plan.recompute_targets:
            # Keep the source map live through the target, as in the reuse arm.
            target_logits = _logits(q, k, pair.target, plan, scale, state, "receiver")
            with state.stage("receiver_mask_softmax"):
                probabilities = target_logits.masked_fill_(state.mask(length, q.device), -torch.inf).softmax(dim=-1)
        else:
            if pair.donor_order is not None:
                donor = donor.index_select(0, pair.donor_order)
            if pair.correction is not None:
                corrected = pair.correction.apply(donor, q, k, mask=False)
                corrected.masked_fill_(state.mask(length, q.device), -torch.inf)
                donor = corrected.softmax(dim=-1).to(v.dtype)
            probabilities = donor
            state.reused_heads += pair.target.numel()
            state.dense_qk_macs_omitted += pair.target.numel() * length * (length + 1) // 2 * q.shape[-1]
        with state.stage("receiver_pv"):
            output = torch.bmm(probabilities, _select_kv(v, pair.target, plan))
        state.targets_executed += 1
        return _merge(q, k, v, pair.target, output, pair.target_dense, plan, scale, state), None

    AttentionInterface.register(ATTENTION_BACKEND, cross_layer_attention)
    AttentionMaskInterface.register(ATTENTION_BACKEND, AttentionMaskInterface()["sdpa"])
    return ATTENTION_BACKEND
