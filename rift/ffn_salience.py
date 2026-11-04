"""Collect dense FFN teacher statistics and fit causal block predictors offline."""

from dataclasses import dataclass
from time import perf_counter

import torch
from torch.nn import functional as F


def features(hidden, group):
    """Use only the first position of each group, with a fixed feature budget."""
    stride = max(1, hidden.size(-1) // 32)
    return hidden[0, ::group, ::stride].float()


def energies(activation, down_norm, group, block):
    tokens, width = activation.shape[-2:]
    channel = activation[0].float().square() * down_norm
    padding = (-tokens) % group
    channel = torch.nn.functional.pad(channel, (0, 0, 0, padding))
    pooled = channel.reshape(-1, group, width).sum(1)
    blocks = pooled.reshape(-1, width // block, block).sum(-1)
    return pooled, blocks / blocks.sum(-1, keepdim=True).clamp_min(1e-12)


@dataclass(frozen=True)
class Predictor:
    weight: torch.Tensor
    bias: torch.Tensor

    def rank(self, input_features, count):
        scores = torch.addmm(self.bias, input_features, self.weight)
        return scores.topk(count, sorted=False).indices.sort(dim=-1).values.to(torch.int32)


def fit_predictor(inputs, scores):
    # Standardize features during fitting, then fold the transform into the linear layer.
    center = inputs.mean(0)
    scale = inputs.std(0, unbiased=False).clamp_min(1e-4)
    x = (inputs - center) / scale
    target = scores.mean(0)
    ridge = torch.eye(x.size(1), device=x.device) * (0.5 * x.size(0))
    weight = torch.linalg.solve(x.T @ x + ridge, x.T @ (scores - target)) / scale[:, None]
    return Predictor(weight, target - center @ weight)


@torch.inference_mode()
def inspect(model, requests, *, group, block):
    """Return prompt-local teacher rows, with no dense activation tensors retained."""
    layers = model.model.layers
    seen = [[] for _ in layers]
    handles = []
    start = perf_counter()

    def register(index, mlp):
        down_norm = mlp.down_proj.weight.float().square().sum(0)
        latest = {}

        def read_input(_, args):
            latest["features"] = features(args[0], group)

        def read_activation(_, args):
            activation = args[0]
            channel, scores = energies(activation, down_norm, group, block)
            seen[index].append({
                "features": latest.pop("features"),
                "scores": scores,
                "channel_energy": channel.sum(0),
                "activation_energy": activation[0].float().square().sum(0),
                "tokens": activation.size(1),
            })

        handles.append(mlp.register_forward_pre_hook(read_input))
        handles.append(mlp.down_proj.register_forward_pre_hook(read_activation))

    try:
        for index, layer in enumerate(layers):
            register(index, layer.mlp)
        for ids in requests:
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    return seen, 1000 * (perf_counter() - start)


def collect(rows, key):
    return torch.cat([row[key] for row in rows], dim=0)


def fit_layers(teacher):
    result = []
    for layer, rows in enumerate(teacher):
        score = collect(rows, "scores")
        result.append({
            "block_rank": score.mean(0).argsort(descending=True),
            "channel_rank": torch.stack([row["channel_energy"] for row in rows]).sum(0).argsort(descending=True),
            "target": fit_predictor(collect(rows, "features"), score),
            "cross": fit_predictor(collect(teacher[max(layer - 1, 0)], "features"), score),
        })
    return result


def compare(teacher, fitted, fraction):
    diagnostics = []
    for layer, (rows, fit) in enumerate(zip(teacher, fitted, strict=True)):
        scores = collect(rows, "scores")
        count = max(1, int(scores.size(1) * fraction))
        oracle = scores.topk(count).values.sum(-1)
        prev = collect(teacher[max(layer - 1, 0)], "scores")
        x = scores - scores.mean(-1, keepdim=True)
        y = prev - prev.mean(-1, keepdim=True)
        activations = torch.stack([r["activation_energy"] for r in rows]).sum(0)
        weighted = torch.stack([r["channel_energy"] for r in rows]).sum(0)
        channel_count = int(weighted.numel() * fraction)
        prompt_scores = torch.stack([r["scores"].mean(0) for r in rows])
        global_scores = prompt_scores.mean(0).expand_as(prompt_scores)
        diagnostics.append({
            "layer": layer,
            "static_mass": scores[:, fit["block_rank"][:count]].sum(-1).mean().item(),
            "target_mass": scores.gather(1, fit["target"].rank(collect(rows, "features"), count).long())
                .sum(-1).mean().item(),
            "cross_mass": scores.gather(1, fit["cross"].rank(
                collect(teacher[max(layer - 1, 0)], "features"), count).long()).sum(-1).mean().item(),
            "oracle_mass": oracle.mean().item(),
            "adjacent_same_index_correlation": torch.nn.functional.cosine_similarity(x, y).mean().item(),
            "prompt_stability": torch.nn.functional.cosine_similarity(prompt_scores, global_scores).mean().item(),
            "activation_only_weighted_mass": (weighted[activations.topk(channel_count).indices].sum()
                                               / weighted.sum().clamp_min(1e-12)).item(),
            "static_channel_weighted_mass": (weighted[fit["channel_rank"][:channel_count]].sum()
                                              / weighted.sum().clamp_min(1e-12)).item(),
            "activation_rms_by_prompt": [(r["activation_energy"].mean() / r["tokens"]).sqrt().item()
                                         for r in rows],
            "weighted_energy_by_prompt": [r["channel_energy"].sum().item() for r in rows],
        })
    return diagnostics


@torch.inference_mode()
def local_errors(model, requests, fitted, *, group, block, fractions):
    """Counterfactuals on identical native hidden states, including an offline oracle."""
    results = [{} for _ in fitted]
    handles = []

    def register(index, mlp, fit):
        weight = mlp.down_proj.weight
        norm = weight.float().square().sum(0)
        channel_offsets = torch.arange(block, device=weight.device)
        summary = results[index]

        def measure(_, args, output):
            act = args[0]
            reference = output.float()
            denominator = reference.square().sum().clamp_min(1e-12)
            _, scores = energies(act, norm, group, block)
            for fraction in fractions:
                count = int(scores.size(1) * fraction)
                channels = fit["channel_rank"][:count * block].sort().values
                projected = F.linear(act.index_select(-1, channels), weight.index_select(1, channels))
                error = (projected.float() - reference).square().sum() / denominator
                summary.setdefault(f"packed_{fraction}", []).append(error.item())
                if fraction != fractions[0]:
                    continue
                oracle = scores.topk(count).indices
                numerator = reference.new_zeros(())
                for i, ids in enumerate(oracle):
                    channels = (ids[:, None] * block + channel_offsets).flatten().sort().values
                    window = slice(i * group, (i + 1) * group)
                    projected = F.linear(act[:, window].index_select(-1, channels),
                                         weight.index_select(1, channels))
                    numerator += (projected.float() - reference[:, window]).square().sum()
                summary.setdefault(f"oracle_{fraction}", []).append((numerator / denominator).item())

        handles.append(mlp.down_proj.register_forward_hook(measure))

    try:
        for index, (layer, fit) in enumerate(zip(model.model.layers, fitted, strict=True)):
            register(index, layer.mlp, fit)
        for ids in requests:
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return results


@torch.inference_mode()
def fit_residuals(model, requests, channel_map, *, rank=64):
    """Distill the omitted contribution into a small affine map on calibration tokens."""
    samples = {index: ([], []) for index in channel_map}
    handles = []

    def register(index, mlp, channels):
        mask = torch.ones(mlp.intermediate_size, device=channels.device, dtype=torch.bool)
        mask[channels] = False
        omitted = mask.nonzero().flatten()
        weight = mlp.down_proj.weight.index_select(1, omitted)
        inputs, residuals = samples[index]

        def read_input(_, args):
            inputs.append(args[0][0, ::8].float())

        def read_activation(_, args):
            act = args[0][0, ::8].index_select(-1, omitted)
            residuals.append(F.linear(act, weight).float())

        handles.append(mlp.register_forward_pre_hook(read_input))
        handles.append(mlp.down_proj.register_forward_pre_hook(read_activation))

    try:
        for index, channels in channel_map.items():
            register(index, model.model.layers[index].mlp, channels)
        for ids in requests:
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    fitted = {}
    for index, (inputs, residuals) in samples.items():
        x = torch.cat(inputs)
        y = torch.cat(residuals)
        x_center, y_center = x.mean(0), y.mean(0)
        scale = x.std(0, unbiased=False).clamp_min(0.05)
        z = (x - x_center) / scale
        centered_y = y - y_center
        _, _, basis = torch.pca_lowrank(centered_y, q=min(rank, *centered_y.shape), center=False, niter=2)
        # The dual system is small because the teacher is sampled at a fixed stride.
        kernel = z @ z.T
        ridge = 0.1 * kernel.diagonal().mean().clamp_min(1)
        kernel.diagonal().add_(ridge)
        coeff = (z.T @ torch.linalg.solve(kernel, centered_y @ basis)) / scale[:, None]
        fitted[index] = tuple(t.to(torch.bfloat16).contiguous() for t in (
            coeff.T, -(x_center @ coeff), basis, y_center,
        ))
    return fitted
