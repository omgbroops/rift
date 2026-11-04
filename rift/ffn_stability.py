"""Inspect channel contributions across causal token groups and prompt domains."""

from itertools import combinations
from time import perf_counter

import torch
from torch.nn import functional as F

from .ffn_salience import features


def unit_mass(values):
    return values / values.sum(-1, keepdim=True).clamp_min(1e-20)


@torch.inference_mode()
def capture(model, requests, group):
    rows = [[] for _ in model.model.layers]
    handles = []
    start = perf_counter()

    def register(layer, mlp):
        norm = mlp.down_proj.weight.float().square().sum(0)
        first = None

        def record_input(_, args):
            nonlocal first
            first = features(args[0], group)

        def record_activation(_, args):
            tokens, channels = args[0].shape[-2:]
            activation = args[0][0].float().square()
            pooled = F.pad(activation, (0, 0, 0, (-tokens) % group)).view(-1, group, channels).sum(1)
            weighted = pooled * norm
            rows[layer].append({
                "features": first.cpu(), "mass": unit_mass(weighted).cpu(),
                "prompt_mass": unit_mass(weighted.sum(0)).cpu(),
                "activation": (pooled.sum(0) / tokens).cpu(),
                "tokens": tokens,
            })

        handles.extend((mlp.register_forward_pre_hook(record_input),
                        mlp.down_proj.register_forward_pre_hook(record_activation)))

    try:
        for i, layer in enumerate(model.model.layers):
            register(i, layer.mlp)
        for case, ids in requests:
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
            print(f"Captured {case.case_id} at {ids.size(1)} tokens", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return rows, 1000 * (perf_counter() - start)


def robust_rank(prompts, group_mass):
    # The median discounts rare spikes while the mean protects globally large channels.
    return (0.7 * prompts.mean(0) + 0.3 * group_mass.median(0).values).argsort(descending=True)


def _compare(a, b):
    width = a.numel()
    k = width // 4
    a_order, b_order = a.argsort(descending=True), b.argsort(descending=True)
    rank_a = a_order.argsort().float()
    rank_b = b_order.argsort().float()
    return {
        "top_quartile_overlap": torch.isin(a_order[:k], b_order[:k]).float().mean().item(),
        "rank_correlation": F.cosine_similarity(rank_a - rank_a.mean(), rank_b - rank_b.mean(), dim=0).item(),
        "salience_cosine": F.cosine_similarity(a, b, dim=0).item(),
    }


def analyze(teacher, validation, calibration_domains, validation_domains):
    report = []
    for layer, (training, held) in enumerate(zip(teacher, validation, strict=True)):
        prompts = torch.stack([r["prompt_mass"] for r in training])
        groups = torch.cat([r["mass"] for r in training])
        rank = robust_rank(prompts, groups)
        count = groups.shape[-1]
        top = groups.topk(count // 4).indices
        frequency = torch.bincount(top.flatten(), minlength=count) / groups.size(0)
        by_domain = {name: prompts[[i for i, tag in enumerate(calibration_domains) if tag == name]].mean(0)
                     for name in sorted(set(calibration_domains))}
        actual = {name: torch.stack([r["prompt_mass"] for r, tag in zip(held, validation_domains, strict=True)
                                     if tag == name]).mean(0) for name in sorted(set(validation_domains))}
        width = 64 * int(count * 0.875 / 64)
        domain_transfer = {
            source: {target: mass[vector.topk(width).indices].sum().item() for target, mass in actual.items()}
            for source, vector in by_domain.items()
        }
        early = torch.stack([r["mass"][0] for r in training]).mean(0)
        late = torch.stack([r["mass"][-1] for r in training]).mean(0)
        order = sorted(range(len(training)), key=lambda i: training[i]["tokens"])
        split = len(order) // 2
        short = prompts[order[:split]].mean(0)
        long = prompts[order[split:]].mean(0)
        # These classes are diagnostics; runtime core size is a separate budget.
        stable = frequency >= 0.75
        low = (frequency <= 0.05) & (prompts.amax(0) < 1 / count)
        report.append({
            "layer": layer,
            "stable_high_frequency_channels": int(stable.sum()),
            "low_frequency_low_peak_channels": int(low.sum()),
            "conditional_or_unclassified_channels": int((~(stable | low)).sum()),
            "channel_mean_mass": prompts.mean(0).tolist(),
            "channel_max_prompt_mass": prompts.amax(0).tolist(),
            "channel_prompt_mass_variance": prompts.var(0, unbiased=False).tolist(),
            "channel_top_quartile_frequency": frequency.tolist(),
            "channel_mean_activation_squared": torch.stack([r["activation"] for r in training]).mean(0).tolist(),
            "by_domain": {f"{a}:{b}": _compare(by_domain[a], by_domain[b]) for a, b in combinations(by_domain, 2)},
            "cross_domain_validation_mass": domain_transfer,
            "early_late": _compare(early, late),
            "short_long": _compare(short, long),
            "validation_core_mass": {name: mass[rank[:width]].sum().item() for name, mass in actual.items()},
        })
    return report


@torch.inference_mode()
def reconstruct(model, requests, masks):
    """Measure selected and omitted sums on the same dense-model inputs."""
    output = {layer: [] for layer in masks}
    handles = []

    def register(layer, mlp):
        down = mlp.down_proj.weight

        def probe(_, args, full):
            sample = args[0][:, ::8]
            reference = full[:, ::8].float()
            denom = reference.square().sum().clamp_min(1e-12)
            record = {}
            for name, ids in masks[layer].items():
                selected = F.linear(sample.index_select(-1, ids), down.index_select(1, ids)).float()
                omitted = reference - selected
                record[name] = {
                    "nmse": (omitted.square().sum() / denom).item(),
                    "cross_term": (2 * (selected * omitted).sum() / denom).item(),
                    "selected_energy": (selected.square().sum() / denom).item(),
                }
            output[layer].append(record)

        handles.append(mlp.down_proj.register_forward_hook(probe))

    try:
        for layer in masks:
            register(layer, model.model.layers[layer].mlp)
        for _, ids in requests:
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return output


@torch.inference_mode()
def fit_output_bias(model, requests, masks):
    """Fit a BF16 down-projection bias from the mean omitted calibration contribution."""
    sums = {}
    handles = []
    omitted_ids = {}
    for i, retained in masks.items():
        mlp = model.model.layers[i].mlp
        all_ids = torch.arange(mlp.intermediate_size, device=retained.device)
        ids = all_ids[~torch.isin(all_ids, retained)]
        omitted_ids[i] = ids
        sums[i] = torch.zeros_like(ids, dtype=torch.float32)

        def observe(_, args, index=i, channels=ids):
            sums[index].add_(args[0][0, ::8].index_select(-1, channels).float().mean(0))

        handles.append(mlp.down_proj.register_forward_pre_hook(observe))
    try:
        for _, ids in requests:
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return {
        i: F.linear(total / len(requests),
                    model.model.layers[i].mlp.down_proj.weight.index_select(1, omitted_ids[i]).float())
        .to(torch.bfloat16)
        for i, total in sums.items()
    }
