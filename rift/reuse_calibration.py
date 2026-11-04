"""Inspect dense Qwen2 activations and freeze adjacent head pairs before evaluation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import math

import torch
from torch.nn import functional as F

from .cross_layer import HeadPair, fresh_prefill
from .head_matching import match_heads
from .reuse_correction import QKSample, fit_reuse_correction
from .reuse_inspect import ReuseAccumulator, measure_reuse


def inspect_model(model, inputs: list[torch.Tensor], *, max_layer_distance: int = 1) -> dict:
    """Measure dense probabilities and receiver output error outside timed inference."""
    if max_layer_distance < 1:
        raise ValueError("max_layer_distance must be positive")
    layers = model.model.layers
    accumulators = defaultdict(ReuseAccumulator)
    shapes: dict[int, dict] = {}
    rms: dict[int, list] = defaultdict(list)
    cosines: dict[int, list] = defaultdict(list)
    previous_maps: dict[int, torch.Tensor] = {}
    previous_output = None
    previous_layer = -1

    def observe(layer, query, key, value, scale):
        nonlocal previous_layer
        if layer != previous_layer + 1:
            raise RuntimeError("inspector requires contiguous full-attention layers")
        groups = query.shape[0] // key.shape[0]
        expanded_key = key.repeat_interleave(groups, dim=0)
        expanded_value = value.repeat_interleave(groups, dim=0)
        scores = torch.bmm(query.float(), expanded_key.float().transpose(1, 2)).mul_(scale)
        causal = torch.ones_like(scores[0], dtype=torch.bool).triu_(1)
        weights = scores.masked_fill_(causal, -torch.inf).softmax(dim=-1)
        value_fp32 = expanded_value.float()
        for donor, donor_weights in previous_maps.items():
            stats = measure_reuse(donor_weights, weights, value_fp32)
            accumulators[donor, layer].add(stats)
        previous_maps[layer] = weights
        previous_maps.pop(layer - max_layer_distance, None)
        previous_layer = layer
        shapes[layer] = {"q": list(query.shape), "k": list(key.shape), "v": list(value.shape)}

    def inspect_output(layer):
        def observe_output(_module, _args, output):
            nonlocal previous_output
            hidden = (output[0] if isinstance(output, tuple) else output).float()
            rms[layer].append(hidden.square().mean().sqrt())
            if previous_output is not None:
                cosines[layer].append(F.cosine_similarity(previous_output, hidden, dim=-1).mean())
            previous_output = hidden
        return observe_output

    handles = [layer.register_forward_hook(inspect_output(i)) for i, layer in enumerate(layers)]
    try:
        with torch.inference_mode():
            for tokens in inputs:
                previous_maps.clear()
                previous_output = None
                previous_layer = -1
                with fresh_prefill(observer=observe):
                    model(input_ids=tokens, use_cache=False, logits_to_keep=1)
                if previous_layer != len(layers) - 1:
                    raise RuntimeError("inspector did not observe every model layer")
    finally:
        for handle in handles:
            handle.remove()

    pairs = {}
    for (source, layer), accumulator in accumulators.items():
        stats = accumulator.summary()
        pairs[source, layer] = {
            "query_count": stats.query_count,
            "mean_tv": stats.mean_tv.tolist(),
            "weighted_edge_jaccard": stats.weighted_edge_jaccard.tolist(),
            "output_nmse": stats.output_nmse.tolist(),
            "source_mean_diagonal_mass": stats.source_mean_diagonal_mass.tolist(),
            "target_mean_diagonal_mass": stats.target_mean_diagonal_mass.tolist(),
            "source_mean_tv_from_uniform": stats.source_mean_tv_from_uniform.tolist(),
            "target_mean_tv_from_uniform": stats.target_mean_tv_from_uniform.tolist(),
        }
    return {
        "capture_shapes": shapes,
        "input_lengths": [tokens.shape[-1] for tokens in inputs],
        "mean_layer_output_rms": {layer: torch.stack(rows).mean().item() for layer, rows in rms.items()},
        "mean_adjacent_hidden_cosine": {
            layer: torch.stack(rows).mean().item() for layer, rows in cosines.items()
        },
        "pairs_by_target_layer": {target: row for (source, target), row in pairs.items() if target == source + 1},
        **({"pairs_by_layer": pairs} if max_layer_distance > 1 else {}),
    }


def choose_pairs(
    inspection: dict, *, max_pairs: int, heads_per_pair: int, nmse_gate: float, first_source: int
) -> tuple[tuple[HeadPair, ...], tuple[HeadPair, ...], list[dict]]:
    """Use calibration only. Match by overlap after gating receiver output error."""
    ranked = []
    for layer, record in inspection["pairs_by_target_layer"].items():
        if layer - 1 < first_source:
            continue
        overlap, nmse = record["weighted_edge_jaccard"], record["output_nmse"]
        eligible = [
            [min(1.0, max(0.0, score)) if math.isfinite(error) and error <= nmse_gate else None
             for score, error in zip(source_scores, source_errors, strict=True)]
            for source_scores, source_errors in zip(zip(*overlap), zip(*nmse), strict=True)
        ]
        match = match_heads(eligible)
        candidates = sorted(
            (nmse[source][target], -overlap[source][target], target, source)
            for target, source in enumerate(match.global_sources)
            if source is not None
        )[:heads_per_pair]
        if candidates:
            ranked.append((len(candidates), sum(row[0] for row in candidates) / len(candidates),
                           layer, candidates, match.rowwise_sources, True))
    if not ranked:
        # An explicit stress arm lets the pilot run even when calibration rejects every edge.
        options = [
            (error, -record["weighted_edge_jaccard"][source][target], layer, target, source)
            for layer, record in inspection["pairs_by_target_layer"].items()
            if layer - 1 >= first_source
            for source, row in enumerate(record["output_nmse"])
            for target, error in enumerate(row)
            if math.isfinite(error)
        ]
        if not options:
            raise RuntimeError("no finite candidate pairs in calibration")
        error, neg_overlap, layer, target, source = min(options)
        donors = tuple(source if head == target else None for head in range(len(
            inspection["pairs_by_target_layer"][layer]["output_nmse"][0]
        )))
        ranked.append((1, error, layer, [(error, neg_overlap, target, source)], donors, False))

    used = set()
    structural, rowwise, diagnostics = [], [], []
    for count, error, layer, candidates, rowwise_heads, passed in sorted(
        ranked, key=lambda row: (-row[0], row[1], row[2])
    ):
        if used.intersection((layer - 1, layer)):
            continue
        target_heads = tuple(item[2] for item in candidates)
        pair = HeadPair(layer - 1, layer, tuple(item[3] for item in candidates), target_heads)
        alternative = HeadPair(layer - 1, layer, tuple(rowwise_heads[t] for t in target_heads), target_heads)
        structural.append(pair)
        rowwise.append(alternative)
        diagnostics.append({
            "pair": asdict(pair),
            "rowwise": asdict(alternative),
            "selected_heads": count,
            "structural_calibration_mean_output_nmse": error,
            "calibration_gate_passed": passed,
        })
        used.update((layer - 1, layer))
        if len(structural) == max_pairs:
            break
    return tuple(structural), tuple(rowwise), diagnostics


def _capture_pairs(model, inputs, pairs: tuple[HeadPair, ...]):
    layer_ids = {layer for pair in pairs for layer in (pair.source_layer, pair.target_layer)}
    captured = {}

    def observe(layer, query, key, value, scale):
        if layer in layer_ids:
            captured[layer] = (query.detach(), key.detach(), value.detach(), scale)

    for tokens in inputs:
        captured.clear()
        with torch.inference_mode():
            with fresh_prefill(observer=observe):
                model(input_ids=tokens, use_cache=False, logits_to_keep=1)
        yield captured


def fit_corrections(
    model, inputs, pairs: tuple[HeadPair, ...], *, rank: int, steps: int, use_donor: bool = True,
) -> dict:
    samples = defaultdict(list)
    scales = {}
    for captured in _capture_pairs(model, inputs, pairs):
        for pair in pairs:
            source_q, source_k, _, source_scale = captured[pair.source_layer]
            target_q, target_k, _, target_scale = captured[pair.target_layer]
            samples[pair.target_layer].append(QKSample(source_q, source_k, target_q, target_k))
            scales[pair.target_layer] = (source_scale, target_scale)
    corrections = {}
    for pair in pairs:
        source_scale, target_scale = scales[pair.target_layer]
        corrections[pair.target_layer] = fit_reuse_correction(
            samples[pair.target_layer], source_heads=pair.source_heads, target_heads=pair.target_heads,
            rank=rank, steps=steps, max_rows=64, max_keys=128,
            source_scale=source_scale, target_scale=target_scale,
            use_donor=use_donor,
        )
    return corrections


@torch.inference_mode()
def validate_corrections(model, inputs, pairs: tuple[HeadPair, ...], corrections: dict) -> dict:
    """Compare learned and direct reuse against the same receiver's dense head outputs."""
    totals = defaultdict(list)
    for captured in _capture_pairs(model, inputs, pairs):
        for pair in pairs:
            sq, sk, _, source_scale = captured[pair.source_layer]
            tq, tk, tv, target_scale = captured[pair.target_layer]
            device = tq.device
            source = torch.tensor(pair.source_heads, device=device)
            target = torch.tensor(pair.target_heads, device=device)
            sk = sk[source // (sq.shape[0] // sk.shape[0])]
            target_kv = target // (tq.shape[0] // tk.shape[0])
            donor = torch.bmm(sq[source].float(), sk.float().transpose(1, 2)).mul_(source_scale)
            exact = torch.bmm(tq[target].float(), tk[target_kv].float().transpose(1, 2)).mul_(target_scale)
            learned = corrections[pair.target_layer].apply(donor, tq.float(), tk.float(), mask=False)
            mask = torch.ones_like(donor[0], dtype=torch.bool).triu_(1)
            v = tv[target_kv].float()
            outputs = [
                torch.bmm(scores.masked_fill_(mask, -torch.inf).softmax(dim=-1), v)
                for scores in (exact, donor, learned)
            ]
            totals[pair.target_layer].append(torch.stack([
                outputs[0].square().sum(dim=(1, 2)),
                (outputs[0] - outputs[1]).square().sum(dim=(1, 2)),
                (outputs[0] - outputs[2]).square().sum(dim=(1, 2)),
            ]))
    result = {}
    for layer, entries in totals.items():
        energy, direct, learned = torch.stack(entries).sum(dim=0)
        result[layer] = {
            "direct_float32_output_nmse": (direct / energy).tolist(),
            "learned_float32_output_nmse": (learned / energy).tolist(),
        }
    return result
