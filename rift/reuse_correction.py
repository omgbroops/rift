"""Calibrate donor-logit reuse on sampled causal Q/K rows.

This is a LiSA-inspired experiment with fixed donor assignments and one
learned gain per target head. It learns low-rank projections of captured
post-RoPE Q/K directly, without LiSA's cross-head MLP or model retraining.
The online path needs existing donor logits and materializes selected dense
logit maps. The rank reduces target QK work; end-to-end savings depend on how
the caller obtains and stores the donor logits.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class QKSample:
    """One unpadded sequence with matching source/target token positions."""

    source_query: Tensor
    source_key: Tensor
    target_query: Tensor
    target_key: Tensor


@dataclass(frozen=True)
class ReuseCorrection:
    source_heads: tuple[int, ...]
    target_heads: tuple[int, ...]
    donor_gain: Tensor
    query_projection: Tensor
    key_projection: Tensor
    calibration_nmse: Tensor  # centered logit error relative to teacher energy, per target head
    _target_query_heads: int
    _target_key_heads: int
    _query_indices: Tensor = field(repr=False)
    _key_indices: Tensor = field(repr=False)

    @torch.no_grad()
    def apply(
        self, donor_logits: Tensor, target_query: Tensor, target_key: Tensor, *, mask: bool = True
    ) -> Tensor:
        """Return logits for selected target heads in target_heads order.

        donor_logits has shape [pairs, tokens, tokens] in source_heads order
        and already includes the source attention scale. It may carry a
        causal mask if mask=True. With mask=False, pass raw donor logits and
        apply the caller's causal mask before softmax.
        """
        width = self.query_projection.size(1)
        if (
            target_query.ndim != 3
            or target_key.ndim != 3
            or not target_query.is_floating_point()
            or target_query.dtype != target_key.dtype
            or target_query.size(0) != self._target_query_heads
            or target_key.size(0) != self._target_key_heads
            or target_query.size(1) == 0
            or target_query.shape[1:] != target_key.shape[1:]
            or target_query.size(-1) != width
        ):
            raise ValueError("target Q/K must match the calibrated GQA layout on a full sequence")
        tokens = target_query.size(1)
        if not donor_logits.is_floating_point() or donor_logits.shape != (
            len(self.target_heads), tokens, tokens
        ):
            raise ValueError("provide one floating-point donor logit map per calibrated pair")
        if any(t.device != self.donor_gain.device for t in (donor_logits, target_query, target_key)):
            raise ValueError("live tensors must be on the calibration device")

        query = target_query.index_select(0, self._query_indices)
        key = target_key.index_select(0, self._key_indices)
        query = query @ self.query_projection.to(query.dtype)
        key = key @ self.key_projection.to(key.dtype)
        logits = (query @ key.transpose(-1, -2)).to(donor_logits.dtype)
        logits.addcmul_(donor_logits, self.donor_gain.to(logits.dtype)[:, None, None])
        if mask:
            positions = torch.arange(tokens, device=logits.device)
            logits.masked_fill_(positions[None, :] > positions[:, None], -torch.inf)
        return logits


def _layout(sample: QKSample) -> tuple[int, ...]:
    sq, sk, tq, tk = sample.source_query, sample.source_key, sample.target_query, sample.target_key
    if any(
        t.ndim != 3 or 0 in t.shape or not t.is_floating_point() or t.device != sq.device
        for t in (sq, sk, tq, tk)
    ):
        raise ValueError("captures must be nonempty floating-point [heads, tokens, width] tensors on one device")
    if (
        sq.shape[1:] != sk.shape[1:]
        or tq.shape[1:] != tk.shape[1:]
        or sq.size(1) != tq.size(1)
        or sq.size(0) % sk.size(0)
        or tq.size(0) % tk.size(0)
    ):
        raise ValueError("captures must share token positions and valid grouped-query head layouts")
    return sq.size(0), sk.size(0), tq.size(0), tk.size(0), sq.size(-1), tq.size(-1)


def _indices(length: int, limit: int, device: torch.device) -> Tensor:
    count = min(length, limit)
    if count == 1:
        return torch.full((1,), length - 1, dtype=torch.long, device=device)
    return torch.arange(count, device=device) * (length - 1) // (count - 1)


def _center_rows(logits: Tensor, allowed: Tensor, counts: Tensor) -> Tensor:
    visible = logits.masked_fill(~allowed, 0.0)
    means = visible.sum(dim=-1, keepdim=True) / counts
    return (visible - means).masked_fill(~allowed, 0.0)


@torch.inference_mode(False)
@torch.enable_grad()
def fit_reuse_correction(
    samples: Sequence[QKSample],
    *,
    source_heads: Sequence[int],
    target_heads: Sequence[int],
    rank: int = 8,
    max_rows: int = 128,
    max_keys: int = 256,
    steps: int = 80,
    lr: float = 0.03,
    source_scale: float | None = None,
    target_scale: float | None = None,
    use_donor: bool = True,
) -> ReuseCorrection:
    """Fit per-head gain and Q/K projections by causal centered-logit MSE.

    Each sample contributes at most 128 evenly spaced query rows and up to
    max_keys keys. Removing each visible row's mean makes the objective
    invariant to constant logit offsets that leave softmax unchanged.
    """
    if not samples:
        raise ValueError("provide at least one paired calibration sample")
    source_heads, target_heads = tuple(source_heads), tuple(target_heads)
    sh, skh, th, tkh, source_width, target_width = layout = _layout(samples[0])
    device = samples[0].source_query.device
    if (
        not source_heads
        or len(source_heads) != len(target_heads)
        or any(type(head) is not int or not 0 <= head < sh for head in source_heads)
        or any(type(head) is not int or not 0 <= head < th for head in target_heads)
        or len(set(target_heads)) != len(target_heads)
    ):
        raise ValueError("assign one valid source head to each distinct target head")
    if type(rank) is not int or not 1 <= rank <= target_width:
        raise ValueError("rank must be between one and the target head width")
    if type(max_rows) is not int or not 1 <= max_rows <= 128:
        raise ValueError("max_rows must be an integer between 1 and 128")
    if type(max_keys) is not int or max_keys < 2 or type(steps) is not int or steps < 1:
        raise ValueError("max_keys must be at least two and steps must be positive")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("learning rate must be positive and finite")
    source_scale = source_width**-0.5 if source_scale is None else source_scale
    target_scale = target_width**-0.5 if target_scale is None else target_scale
    if any(not math.isfinite(scale) or scale <= 0 for scale in (source_scale, target_scale)):
        raise ValueError("source and target attention scales must be positive and finite")

    source_indices = torch.tensor(source_heads, device=device)
    target_indices = torch.tensor(target_heads, device=device)
    source_keys = source_indices // (sh // skh)
    target_keys = target_indices // (th // tkh)
    sampled = []
    covariance = torch.zeros(len(target_heads), target_width, target_width, device=device)
    energy = torch.zeros(len(target_heads), device=device)
    for sample in samples:
        if _layout(sample) != layout or sample.source_query.device != device:
            raise ValueError("calibration samples must use the same head layout and device")
        length = sample.target_query.size(1)
        if length < 2:
            raise ValueError("calibration samples need at least two tokens")
        rows = _indices(length, max_rows, device)
        columns = _indices(length, max_keys, device)
        allowed = columns[None, :] <= rows[:, None]
        counts = allowed.sum(dim=-1, keepdim=True)
        sq = sample.source_query.detach().index_select(1, rows).index_select(0, source_indices).float()
        sk = sample.source_key.detach().index_select(1, columns).index_select(0, source_keys).float()
        tq = sample.target_query.detach().index_select(1, rows).index_select(0, target_indices).float()
        tk = sample.target_key.detach().index_select(1, columns).index_select(0, target_keys).float()
        donor = _center_rows((sq @ sk.transpose(-1, -2)) * source_scale, allowed, counts)
        teacher = _center_rows((tq @ tk.transpose(-1, -2)) * target_scale, allowed, counts)
        energy += teacher.square().sum(dim=(-2, -1))
        covariance += (tq.transpose(-1, -2) @ tq) / rows.numel()
        covariance += (tk.transpose(-1, -2) @ tk) / columns.numel()
        sampled.append((tq, tk, donor, teacher, allowed, counts))
    if not torch.isfinite(covariance).all() or not torch.isfinite(energy).all() or any(
        not torch.isfinite(donor).all() for _, _, donor, _, _, _ in sampled
    ):
        raise ValueError("calibration captures produced nonfinite training data")
    if not energy.any():
        raise ValueError("calibration contains no variation in visible target logits")

    # Start from a shared principal subspace, then fit separate Q/K matrices.
    basis = torch.linalg.eigh(covariance).eigenvectors[..., -rank:].contiguous()
    basis = basis * math.sqrt(target_scale)
    query_projection = torch.nn.Parameter(basis.clone())
    key_projection = torch.nn.Parameter(basis.clone())
    covariance_with_donor = torch.zeros_like(energy)
    donor_energy = torch.zeros_like(energy)
    for tq, tk, donor, teacher, allowed, counts in sampled:
        correction = (tq @ basis) @ (tk @ basis).transpose(-1, -2)
        residual = teacher - _center_rows(correction, allowed, counts)
        covariance_with_donor += (residual * donor).sum(dim=(-2, -1))
        donor_energy += donor.square().sum(dim=(-2, -1))
    gain = covariance_with_donor / donor_energy.clamp_min(1e-12)
    donor_gain = torch.nn.Parameter(gain if use_donor else torch.zeros_like(gain), requires_grad=use_donor)
    optimized = (query_projection, key_projection, donor_gain) if use_donor else (query_projection, key_projection)
    optimizer = torch.optim.Adam(optimized, lr=lr)
    best_error = torch.full_like(energy, torch.inf)
    best_query = basis.clone()
    best_key = basis.clone()
    best_gain = donor_gain.detach().clone()

    for step in range(steps + 1):
        errors = torch.zeros_like(energy)
        for tq, tk, donor, teacher, allowed, counts in sampled:
            correction = (tq @ query_projection) @ (tk @ key_projection).transpose(-1, -2)
            difference = _center_rows(correction, allowed, counts) + donor_gain[:, None, None] * donor - teacher
            errors = errors + difference.square().sum(dim=(-2, -1))
        relative = errors / energy.clamp_min(1e-12)
        with torch.no_grad():
            improved = relative < best_error
            best_error = torch.where(improved, relative, best_error)
            best_query = torch.where(improved[:, None, None], query_projection, best_query)
            best_key = torch.where(improved[:, None, None], key_projection, best_key)
            best_gain = torch.where(improved, donor_gain, best_gain)
        if step < steps:
            optimizer.zero_grad(set_to_none=True)
            relative.mean().backward()
            optimizer.step()

    if not torch.isfinite(best_error).all():
        raise ValueError("calibration failed to produce finite per-head error")
    return ReuseCorrection(
        source_heads,
        target_heads,
        best_gain,
        best_query,
        best_key,
        best_error,
        th,
        tkh,
        target_indices,
        target_keys,
    )
