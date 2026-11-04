"""Offline cross-layer attention reuse measurements on one tokenized sequence.

High map similarity can come from self-attention on the diagonal or nearly
uniform attention over the causal prefix. Top-k overlap is also sensitive to
ties. Inspect diagonal mass, distance from causal uniform attention, and
receiver-output error together before evaluating frozen candidates on held-out
prompts. These measurements stop at the unprojected receiver head outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ReuseReport:
    """Pair matrices are indexed [source head, target head]."""

    query_count: int
    mean_tv: Tensor
    weighted_edge_jaccard: Tensor
    output_nmse: Tensor
    source_mean_diagonal_mass: Tensor
    target_mean_diagonal_mass: Tensor
    source_mean_tv_from_uniform: Tensor
    target_mean_tv_from_uniform: Tensor


@dataclass(frozen=True)
class ReuseStatistics:
    """Additive statistics for one pair of layers and one top-k configuration."""

    query_count: int
    top_k: int
    tv_sum: Tensor
    shared_edge_mass: Tensor
    source_top_k_mass: Tensor
    target_top_k_mass: Tensor
    output_squared_error: Tensor
    target_output_energy: Tensor
    source_diagonal_mass: Tensor
    target_diagonal_mass: Tensor
    source_uniform_tv: Tensor
    target_uniform_tv: Tensor

    def summary(self) -> ReuseReport:
        """Pool query distances, edge mass, and output error across samples.

        Output NMSE is squared error divided by exact receiver output energy.
        A zero-energy receiver yields NaN for zero error and infinity otherwise.
        """
        union = self.source_top_k_mass[:, None] + self.target_top_k_mass[None, :]
        union = union - self.shared_edge_mass
        return ReuseReport(
            self.query_count,
            (self.tv_sum / self.query_count).clamp(0, 1),
            (self.shared_edge_mass / union).clamp(0, 1),
            self.output_squared_error / self.target_output_energy[None, :],
            self.source_diagonal_mass / self.query_count,
            self.target_diagonal_mass / self.query_count,
            self.source_uniform_tv / self.query_count,
            self.target_uniform_tv / self.query_count,
        )


class ReuseAccumulator:
    """Pool prompts from one split and one layer pair on the capture device."""

    def __init__(self) -> None:
        self._total: ReuseStatistics | None = None

    def add(self, sample: ReuseStatistics) -> None:
        total = self._total
        if total is None:
            self._total = sample
            return
        if (
            total.top_k != sample.top_k
            or total.tv_sum.shape != sample.tv_sum.shape
            or total.tv_sum.device != sample.tv_sum.device
            or total.tv_sum.dtype != sample.tv_sum.dtype
        ):
            raise ValueError("samples must share top_k, head counts, device, and computation dtype")
        self._total = ReuseStatistics(
            total.query_count + sample.query_count,
            total.top_k,
            total.tv_sum + sample.tv_sum,
            total.shared_edge_mass + sample.shared_edge_mass,
            total.source_top_k_mass + sample.source_top_k_mass,
            total.target_top_k_mass + sample.target_top_k_mass,
            total.output_squared_error + sample.output_squared_error,
            total.target_output_energy + sample.target_output_energy,
            total.source_diagonal_mass + sample.source_diagonal_mass,
            total.target_diagonal_mass + sample.target_diagonal_mass,
            total.source_uniform_tv + sample.source_uniform_tv,
            total.target_uniform_tv + sample.target_uniform_tv,
        )

    def summary(self) -> ReuseReport:
        if self._total is None:
            raise ValueError("add a sample before requesting a reuse summary")
        return self._total.summary()


def _valid_rows(rows: Tensor, mass: Tensor, causal: Tensor) -> Tensor:
    return (
        ((rows >= 0) & (rows <= 1) & (causal | (rows == 0))).all()
        & ((mass - 1).abs() <= 0.005).all()
    )


@torch.no_grad()
def measure_reuse(
    source_attention: Tensor,
    target_attention: Tensor,
    target_values: Tensor,
    *,
    target_head_outputs: Tensor | None = None,
    top_k: int = 8,
    query_chunk_size: int = 32,
) -> ReuseStatistics:
    """Measure all source/target head pairs without forming [Hs, Ht, S, S].

    Supply post-softmax [heads, S, S] maps for the same unpadded causal
    prefill, expanded receiver V [Ht, S, D], and optionally exact target
    head outputs [Ht, S, D] before the output projection or any output gate.
    If outputs are absent, the baseline is target attention applied to V.
    Map distances normalize away rounding in each row sum. The output
    calculation uses the captured attention weights and target V directly.
    """
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if type(query_chunk_size) is not int or query_chunk_size < 1:
        raise ValueError("query_chunk_size must be a positive integer")

    tensors = [source_attention, target_attention, target_values]
    if target_head_outputs is not None:
        tensors.append(target_head_outputs)
    if any(
        not isinstance(tensor, Tensor)
        or tensor.layout != torch.strided
        or not tensor.is_floating_point()
        or tensor.ndim != 3
        or 0 in tensor.shape
        for tensor in tensors
    ):
        raise ValueError("captures must be nonempty, three-dimensional floating point tensors")
    device = source_attention.device
    if device.type not in {"cpu", "cuda"} or any(tensor.device != device for tensor in tensors):
        raise ValueError("captures must share one CPU or CUDA device")
    source_heads, sequence, source_keys = source_attention.shape
    target_heads = target_attention.shape[0]
    if source_keys != sequence or target_attention.shape[1:] != (sequence, sequence):
        raise ValueError("source and target must use the same square causal token domain")
    if target_values.shape[:2] != (target_heads, sequence):
        raise ValueError("target_values must provide expanded V for each target head and token")
    if target_head_outputs is not None and target_head_outputs.shape != target_values.shape:
        raise ValueError("target_head_outputs must have the same shape as target_values")

    dtype = torch.float64 if any(tensor.dtype == torch.float64 for tensor in tensors) else torch.float32
    values = target_values.to(dtype)
    value_width = values.shape[-1]
    value_matrix = values.transpose(0, 1).reshape(sequence, target_heads * value_width)
    positions = torch.arange(sequence, device=device)
    k = min(sequence, top_k)
    tv_sum = values.new_zeros((source_heads, target_heads))
    shared_edge_mass = torch.zeros_like(tv_sum)
    output_squared_error = torch.zeros_like(tv_sum)
    source_top_k_mass = values.new_zeros(source_heads)
    target_top_k_mass = values.new_zeros(target_heads)
    target_output_energy = values.new_zeros(target_heads)
    source_uniform_tv = values.new_zeros(source_heads)
    target_uniform_tv = values.new_zeros(target_heads)
    source_diagonal_mass = values.new_zeros(source_heads)
    target_diagonal_mass = values.new_zeros(target_heads)
    valid = torch.isfinite(values).all()

    with torch.autocast(device_type=device.type, enabled=False):
        for start in range(0, sequence, query_chunk_size):
            stop = min(start + query_chunk_size, sequence)
            query_count = stop - start
            queries = positions[start:stop]
            causal = positions <= queries[:, None]
            source = source_attention[:, start:stop, :].to(dtype)
            target = target_attention[:, start:stop, :].to(dtype)
            source_mass = source.sum(dim=-1, keepdim=True)
            target_mass = target.sum(dim=-1, keepdim=True)
            valid = valid & _valid_rows(source, source_mass, causal) & _valid_rows(target, target_mass, causal)

            # One GEMM applies every sender map to every receiver head's V.
            estimates = source.reshape(source_heads * query_count, sequence) @ value_matrix
            estimates = estimates.reshape(source_heads, query_count, target_heads, value_width)
            estimates = estimates.transpose(1, 2)
            if target_head_outputs is None:
                exact = target @ values
            else:
                exact = target_head_outputs[:, start:stop].to(dtype)
            valid = valid & torch.isfinite(exact).all()
            output_squared_error.add_((estimates - exact).square_().sum(dim=(-1, -2)))
            target_output_energy.add_(exact.square().sum(dim=(-1, -2)))

            source = source / source_mass
            target = target / target_mass
            chunk_tv = torch.cdist(source.flatten(1), target.flatten(1), p=1) / 2
            tv_sum.add_(chunk_tv)
            local_queries = positions[:query_count]
            source_diagonal_mass.add_(source[:, local_queries, queries].sum(dim=-1))
            target_diagonal_mass.add_(target[:, local_queries, queries].sum(dim=-1))
            uniform = causal / (queries[:, None] + 1).to(dtype)
            source_uniform_tv.add_((source - uniform).abs_().sum(dim=(-1, -2)) / 2)
            target_uniform_tv.add_((target - uniform).abs_().sum(dim=(-1, -2)) / 2)

            if k == sequence:
                source_edge_mass = source.sum(dim=(-1, -2))
                target_edge_mass = target.sum(dim=(-1, -2))
                source_top_k_mass.add_(source_edge_mass)
                target_top_k_mass.add_(target_edge_mass)
                # For all edges, min(a,b) = (a+b)/2 - |a-b|/2.
                shared_edge_mass.add_((source_edge_mass[:, None] + target_edge_mass[None, :]) / 2 - chunk_tv)
                continue
            source_weights, source_indices = source.topk(k, dim=-1, sorted=False)
            target_weights, target_indices = target.topk(k, dim=-1, sorted=False)
            source_top_k_mass.add_(source_weights.sum(dim=(-1, -2)))
            target_top_k_mass.add_(target_weights.sum(dim=(-1, -2)))
            # The expanded lookup is a view. Gather materializes [Hs, Ht, Q, k].
            lookup = torch.zeros_like(target).scatter_(-1, target_indices, target_weights)
            receiver_edges = lookup.unsqueeze(0).expand(source_heads, -1, -1, -1).gather(
                -1, source_indices[:, None].expand(-1, target_heads, -1, -1)
            )
            shared_edge_mass.add_(torch.minimum(source_weights[:, None], receiver_edges).sum(dim=(-1, -2)))

    # One device status check for the whole capture, independent of head count.
    valid = valid & torch.isfinite(output_squared_error).all() & torch.isfinite(target_output_energy).all()
    if not bool(valid):
        raise ValueError("captures must yield finite output statistics and normalized causal probabilities")
    return ReuseStatistics(
        sequence,
        top_k,
        tv_sum,
        shared_edge_mass,
        source_top_k_mass,
        target_top_k_mass,
        output_squared_error,
        target_output_energy,
        source_diagonal_mass,
        target_diagonal_mass,
        source_uniform_tv,
        target_uniform_tv,
    )
