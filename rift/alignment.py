"""Offline references for learned attention alignment and map translation.

Adapters accept explicit in-memory tensors from a trusted calibration. Both
references materialize dense maps for one sample and leave output gating,
projection, and runtime state to the caller. See docs/attention-research.md.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class LayerRevision:
    model: str
    revision: str
    layer: int

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in (self.model, self.revision)):
            raise ValueError("model and revision must be nonempty strings")
        if type(self.layer) is not int or self.layer < 0:
            raise ValueError("layer must be a nonnegative integer")


@dataclass(frozen=True)
class CausalContext:
    """One unpadded sequence with pure causal masking.

    The caller identifies the exact shared tokenization via context_id.
    position_convention names the shared logical token indexing scheme used
    during calibration. Model-specific position encodings are revision-bound.
    """

    context_id: str
    position_convention: str
    query_positions: tuple[int, ...]
    key_positions: tuple[int, ...]

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (self.context_id, self.position_convention)
        ):
            raise ValueError("context ID and position convention must be nonempty strings")
        for positions in (self.query_positions, self.key_positions):
            if (
                type(positions) is not tuple
                or not positions
                or any(type(position) is not int or position < 0 for position in positions)
                or any(left >= right for left, right in zip(positions, positions[1:]))
            ):
                raise ValueError("causal positions must be nonempty, strictly increasing integer tuples")
        if self.query_positions[0] < self.key_positions[0]:
            raise ValueError("each query must have at least one causal key")

    def mask(self, device: torch.device) -> Tensor:
        queries = torch.tensor(self.query_positions, device=device)
        keys = torch.tensor(self.key_positions, device=device)
        return keys <= queries[:, None]


@dataclass(frozen=True)
class AttentionProvenance:
    layer: LayerRevision
    context: CausalContext

    def __post_init__(self) -> None:
        if not isinstance(self.layer, LayerRevision) or not isinstance(self.context, CausalContext):
            raise ValueError("capture provenance requires a layer revision and a causal context")


@dataclass(frozen=True)
class AdapterProvenance:
    source: LayerRevision
    target: LayerRevision
    calibration_id: str
    position_convention: str

    def __post_init__(self) -> None:
        if not isinstance(self.source, LayerRevision) or not isinstance(self.target, LayerRevision):
            raise ValueError("the adapter needs source and target layer revisions")
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (self.calibration_id, self.position_convention)
        ):
            raise ValueError("calibration ID and position convention must be nonempty strings")

    def context_for(self, source: AttentionProvenance, target: AttentionProvenance) -> CausalContext:
        if not isinstance(source, AttentionProvenance) or not isinstance(target, AttentionProvenance):
            raise ValueError("source and target attention provenance are required")
        if (source.layer, target.layer) != (self.source, self.target):
            raise ValueError("capture layer or model revision differs from the adapter calibration")
        if source.context != target.context:
            raise ValueError("source and target must share tokenized context and causal positions")
        if source.context.position_convention != self.position_convention:
            raise ValueError("position convention differs from the adapter calibration")
        return source.context


@dataclass(frozen=True)
class AlignmentResult:
    output: Tensor  # [target query heads, queries, value width], in the receiver V dtype
    probabilities: Tensor  # [target query heads, queries, keys], in the computation dtype


def _computation_dtype(*inputs: tuple[str, Tensor, int]) -> torch.dtype:
    device = inputs[0][1].device if isinstance(inputs[0][1], Tensor) else None
    dtype = torch.float32
    supported = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
    for name, tensor, dimensions in inputs:
        if (
            not isinstance(tensor, Tensor)
            or tensor.layout != torch.strided
            or tensor.ndim != dimensions
            or 0 in tensor.shape
            or tensor.dtype not in supported
            or tensor.device != device
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"{name} must be a finite {dimensions}D float tensor on the capture device")
        if tensor.dtype == torch.float64:
            dtype = torch.float64
    return dtype


def _apply_values(probabilities: Tensor, values: Tensor) -> AlignmentResult:
    heads, queries, keys = probabilities.shape
    kv_heads, value_keys, value_width = values.shape
    if keys != value_keys or heads % kv_heads:
        raise ValueError("receiver values have incompatible key positions or GQA heads")
    grouped = probabilities.reshape(kv_heads, heads // kv_heads, queries, keys)
    output = torch.einsum("hgqk,hkd->hgqd", grouped, values.to(probabilities.dtype))
    return AlignmentResult(output.reshape(heads, queries, value_width).to(values.dtype), probabilities)


@dataclass(frozen=True)
class LiSAAdapter:
    """Mix calibrated low-rank and source logit channels, then apply receiver V.

    The caller supplies post-position-encoding target Q/K from the learned
    projections for this calibration. The first mixer matrix takes channels
    in [target low-rank logits, source full-attention logits] order.
    """

    provenance: AdapterProvenance
    rank: int
    hidden_weight: Tensor
    output_weight: Tensor
    hidden_bias: Tensor | None = None
    output_bias: Tensor | None = None

    def __post_init__(self) -> None:
        source, target = self.provenance.source, self.provenance.target
        if (source.model, source.revision) != (target.model, target.revision) or source.layer >= target.layer:
            raise ValueError("LiSA requires an earlier source layer of the same model revision")
        if type(self.rank) is not int or self.rank <= 0:
            raise ValueError("LiSA projection rank must be a positive integer")

    def apply(
        self,
        source_logits: Tensor,
        low_rank_query: Tensor,
        low_rank_key: Tensor,
        target_values: Tensor,
        *,
        source: AttentionProvenance,
        target: AttentionProvenance,
    ) -> AlignmentResult:
        context = self.provenance.context_for(source, target)
        tensors = [
            ("unmasked source logits", source_logits, 3),
            ("target low-rank Q", low_rank_query, 3),
            ("target low-rank K", low_rank_key, 3),
            ("target V", target_values, 3),
            ("hidden mixer weights", self.hidden_weight, 2),
            ("output mixer weights", self.output_weight, 2),
        ]
        for name, bias in (("hidden mixer bias", self.hidden_bias), ("output mixer bias", self.output_bias)):
            if bias is not None:
                tensors.append((name, bias, 1))
        dtype = _computation_dtype(*tensors)
        queries, keys = len(context.query_positions), len(context.key_positions)
        source_heads = source_logits.size(0)
        target_heads, kv_heads = low_rank_query.size(0), low_rank_key.size(0)
        if source_logits.shape[1:] != (queries, keys):
            raise ValueError("source logits do not match the causal positions")
        if (
            low_rank_query.shape[1:] != (queries, self.rank)
            or low_rank_key.shape[1:] != (keys, self.rank)
            or target_values.shape[:2] != (kv_heads, keys)
            or target_heads % kv_heads
        ):
            raise ValueError("target low-rank Q/K or V do not match rank, GQA heads, or causal positions")
        hidden_width = self.hidden_weight.size(0)
        if (
            self.hidden_weight.size(1) != target_heads + source_heads
            or self.output_weight.shape != (target_heads, hidden_width)
            or self.hidden_bias is not None and self.hidden_bias.shape != (hidden_width,)
            or self.output_bias is not None and self.output_bias.shape != (target_heads,)
        ):
            raise ValueError("LiSA mixer weights do not match the input and output head dimensions")

        grouped_query = low_rank_query.to(dtype).reshape(kv_heads, -1, queries, self.rank)
        correction = torch.einsum("hgqr,hkr->hgqk", grouped_query, low_rank_key.to(dtype))
        correction = correction.reshape(target_heads, queries, keys) / math.sqrt(self.rank)
        channels = torch.cat((correction, source_logits.to(dtype)), dim=0).movedim(0, -1)
        hidden_bias = self.hidden_bias.to(dtype) if self.hidden_bias is not None else None
        output_bias = self.output_bias.to(dtype) if self.output_bias is not None else None
        hidden = F.linear(channels, self.hidden_weight.to(dtype), hidden_bias).relu()
        logits = F.linear(hidden, self.output_weight.to(dtype), output_bias).movedim(-1, 0)
        if not torch.isfinite(logits).all():
            raise ValueError("LiSA mixer produced nonfinite logits")
        probabilities = logits.masked_fill(~context.mask(logits.device), -torch.inf).softmax(dim=-1)
        return _apply_values(probabilities, target_values)


def _normalize_probabilities(tensor: Tensor, dtype: torch.dtype, name: str) -> Tensor:
    values = tensor.to(dtype)
    mass = values.sum(dim=-1, keepdim=True)
    tolerance = 0.005 if tensor.dtype in {torch.float16, torch.bfloat16} else 1e-5
    if ((values < 0) | (values > 1)).any() or ((mass - 1).abs() > tolerance).any():
        raise ValueError(f"{name} must have nonnegative entries and row sums of one")
    return values / mass


@dataclass(frozen=True)
class MapFlowAdapter:
    """Translate causal probabilities with explicit [target, source] head weights."""

    provenance: AdapterProvenance
    head_weights: Tensor

    def __post_init__(self) -> None:
        source, target = self.provenance.source, self.provenance.target
        if (source.model, source.revision) == (target.model, target.revision):
            raise ValueError("MapFlow requires different source and target model revisions")

    def apply(
        self,
        source_probabilities: Tensor,
        target_values: Tensor,
        *,
        source: AttentionProvenance,
        target: AttentionProvenance,
    ) -> AlignmentResult:
        context = self.provenance.context_for(source, target)
        dtype = _computation_dtype(
            ("source probabilities", source_probabilities, 3),
            ("target V", target_values, 3),
            ("head weights", self.head_weights, 2),
        )
        if source_probabilities.shape[1:] != (len(context.query_positions), len(context.key_positions)):
            raise ValueError("source probabilities do not match the causal positions")
        if self.head_weights.size(1) != source_probabilities.size(0):
            raise ValueError("MapFlow weights do not match the number of source heads")
        if source_probabilities[..., ~context.mask(source_probabilities.device)].any():
            raise ValueError("source probabilities put mass on a future key")
        weights = _normalize_probabilities(self.head_weights, dtype, "head weights")
        source_map = _normalize_probabilities(source_probabilities, dtype, "source probabilities")
        translated = torch.einsum("ts,sqk->tqk", weights, source_map)
        return _apply_values(translated, target_values)
