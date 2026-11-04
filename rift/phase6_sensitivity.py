"""Measure how controlled FFN errors propagate and rank channel groups offline."""

import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .ffn_runtime import install_ffn, pack_layer, prefill_ffn
from .ffn_stability import capture, robust_rank, unit_mass
from .phase2_experiment import _forced
from .phase5_analysis import load_model, provenance
from .phase6_dense import DENSE, arguments, capture_hooks, compare_logits, nmse, prepare, reference_for, save
from .reuse_experiment import _dispatch, _tokenize


LAYERS = (1, 7, 30, 35)
GROUP = 256
OMITTED = 5 * GROUP
SPEED_GATE = 1.01
SPARSE_LIMITS = {"forced_kl": 0.015, "nll_delta": 0.05}


def packed_policy(model, dense, omitted_by_layer):
    from dataclasses import replace

    plans = {}
    for index, omitted in omitted_by_layer.items():
        mlp = model.model.layers[index].mlp
        keep = torch.ones(mlp.intermediate_size, dtype=torch.bool, device=mlp.down_proj.weight.device)
        keep[torch.as_tensor(omitted, dtype=torch.long, device=keep.device)] = False
        plans[index] = pack_layer(mlp, keep.nonzero().flatten())
    return replace(dense, layers=plans)


def local_intervention(mlp, groups, directions, record):
    """Diagnostic subtraction on the same receiving state, with a one-shot hook."""
    indices = torch.as_tensor(groups, dtype=torch.long, device=mlp.down_proj.weight.device)

    def hook(module, args, y):
        if record:
            return
        x, = args
        gate = F.linear(x, module.gate_proj.weight.index_select(0, indices))
        up = F.linear(x, module.up_proj.weight.index_select(0, indices))
        original = -F.linear(F.silu(gate) * up, module.down_proj.weight.index_select(1, indices)).float()
        delta = original if directions is None else original * directions
        altered = (y.float() + delta).to(y.dtype)
        energy = original.square().sum()
        record.update({"raw_delta_norm": delta.norm().item(), "same_state_nmse": nmse(altered, y),
                       "last_token_nmse": nmse(altered[:, -1], y[:, -1]),
                       "cosine_to_original": ((delta * original).sum() / energy.clamp_min(1e-20)).item()})
        return altered

    return hook


def observe(model, ids, ref, policy, base=None, intervention=None, local_layers=(), trace=False):
    last, deltas, trajectory = [], {}, {}
    hooks = [(model.model.norm, lambda _m, _a, y: last.append(y[:, -1].float()))]
    if trace:
        def layer_hook(index):
            def hook(_m, _a, y):
                if index not in trajectory:
                    stride = max(1, y.size(1) // 16)
                    trajectory[index] = y[:, ::stride].float()
            return hook
        hooks.extend((layer, layer_hook(i)) for i, layer in enumerate(model.model.layers))
    if intervention is not None:
        index, mask, direction = intervention
        mlp = model.model.layers[index].mlp
        hooks.append((mlp, local_intervention(mlp, mask, direction, deltas)))
    for index in local_layers:
        def local_hook(module, args, y, index=index):
            if index in deltas:
                return
            x, = args
            stride = max(1, x.size(1) // 32)
            reference = F.linear(F.silu(F.linear(x, module.gate_proj.weight)) * F.linear(x, module.up_proj.weight),
                                 module.down_proj.weight)[:, ::stride]
            actual = y[:, ::stride]
            deltas[index] = {"same_state_nmse": nmse(actual, reference), "sampled_rows": actual.size(1)}
        hooks.append((model.model.layers[index].mlp, local_hook))
    with prefill_ffn(policy), capture_hooks(hooks):
        logp = _forced(model, ids, None, ref).log_softmax(-1)
    if base is None:
        return logp, last[0], trajectory
    output = {**compare_logits(logp, base[0], ref), "last_hidden_nmse": nmse(last[0], base[1]),
              "local": deltas}
    if trace:
        output["layer_hidden_nmse"] = [nmse(trajectory[i], base[2][i]) for i in trajectory]
    return output, logp


def spearman(a, b):
    # Average ties, including multiple cases with no measured change.
    def ranks(xs):
        ordered = sorted(enumerate(xs), key=lambda pair: pair[1])
        output = [0.0] * len(xs)
        start = 0
        while start < len(xs):
            end = start + 1
            while end < len(xs) and ordered[end][1] == ordered[start][1]:
                end += 1
            for i in range(start, end):
                output[ordered[i][0]] = (start + end - 1) / 2
            start = end
        return torch.tensor(output)
    x, y = ranks(a), ranks(b)
    if x.std() == 0 or y.std() == 0:
        return None
    return F.cosine_similarity(x - x.mean(), y - y.mean(), dim=0).item()


def risk(row):
    return row["forced_kl"] / SPARSE_LIMITS["forced_kl"] + max(0.0, row["nll_delta"]) / SPARSE_LIMITS["nll_delta"]


def track(model, tokenizer, items, dense, masks):
    rows = []
    for case, ids in items:
        ref = reference_for(tokenizer, case, ids.device)
        baseline = observe(model, ids, ref, dense, trace=True)
        singles, single_lp = {}, {}
        for layer, omitted in masks.items():
            policy = packed_policy(model, dense, {layer: omitted})
            singles[layer], lp = observe(model, ids, ref, policy, baseline, local_layers=(layer,), trace=True)
            if layer in LAYERS:
                single_lp[layer] = lp
            del policy
        cumulative, direction = [], []
        for coverage in (2, len(LAYERS)):
            selected = LAYERS[:coverage]
            policy = packed_policy(model, dense, {i: masks[i] for i in selected})
            measured, _ = observe(model, ids, ref, policy, baseline, local_layers=selected, trace=True)
            add = baseline[0] + sum(single_lp[i] - baseline[0] for i in selected)
            cumulative.append({"layers": selected, "measured": measured,
                               "additive_logit_control": compare_logits(add.log_softmax(-1), baseline[0], ref),
                               "sum_single_nll_delta": sum(singles[i]["nll_delta"] for i in selected)})
        for index in (1, 7, 35):
            candidates = {"original": None, "opposite": -torch.ones(2048, device=ids.device)}
            for seed in (61, 62, 63):
                generator = torch.Generator(device=ids.device).manual_seed(seed)
                candidates[f"sign_flip_{seed}"] = torch.randint(0, 2, (2048,), generator=generator,
                                                                 device=ids.device) * 2 - 1
            direction.append({"layer": index, "directions": {
                name: observe(model, ids, ref, dense, baseline, intervention=(index, masks[index], flip))[0]
                for name, flip in candidates.items()
            }})
        rows.append({"id": case.case_id, "tokens": ids.size(1), "singles": singles,
                     "cumulative": cumulative, "directions": direction})
        print(f"Layer interventions {case.case_id}, {len(masks)} layers", flush=True)
    return rows


def group_study(model, tokenizer, training, validation, dense, ranks, stats):
    studies, policies = {}, {name: {} for name in ("salience", "activation", "local_nmse", "sensitivity", "wider")}
    all_items = training + validation
    bases = []
    for case, ids in all_items:
        ref = reference_for(tokenizer, case, ids.device)
        bases.append((ref, observe(model, ids, ref, dense)))
    for layer in LAYERS:
        tail = ranks[layer][-2 * OMITTED:].flip(0)
        groups = list(tail.split(GROUP))
        mass = torch.stack([row["prompt_mass"] for row in stats[layer]]).mean(0)
        activation = torch.stack([unit_mass(row["activation"]) for row in stats[layer]]).mean(0)
        rows = [{"channels": g.tolist(), "salience": mass[g].sum().item(),
                 "activation": activation[g].sum().item(), "observations": []} for g in groups]
        interactions = []
        for i, ((case, ids), (ref, base)) in enumerate(zip(all_items, bases, strict=True)):
            for group, row in zip(groups, rows, strict=True):
                value, _ = observe(model, ids, ref, dense, base, intervention=(layer, group, None))
                row["observations"].append({"id": case.case_id, "split": "analysis" if i < len(training) else "calibration",
                                            **value})
            union, _ = observe(model, ids, ref, dense, base, intervention=(layer, torch.cat(groups[:2]), None))
            interactions.append({"id": case.case_id, "union": union, "sum_single_nll_delta":
                                 sum(row["observations"][-1]["nll_delta"] for row in rows[:2])})
        for row in rows:
            early = row["observations"][:len(training)]
            row["local_nmse"] = mean(r["local"]["same_state_nmse"] for r in early)
            row["sensitivity"] = max(map(risk, early))
            row["unseen_risk"] = max(map(risk, row["observations"][len(training):]))
        correlations = {metric: spearman([r[metric] for r in rows], [r["unseen_risk"] for r in rows])
                        for metric in ("salience", "activation", "local_nmse", "sensitivity")}
        for name in ("local_nmse", "sensitivity"):
            policies[name][layer] = [c for row in sorted(rows, key=lambda r: r[name])[:OMITTED // GROUP]
                                     for c in row["channels"]]
        policies["activation"][layer] = activation.argsort()[:OMITTED].tolist()
        policies["salience"][layer] = ranks[layer][-OMITTED:].tolist()
        policies["wider"][layer] = ranks[layer][-(OMITTED - 2 * GROUP):].tolist()
        studies[layer] = {"groups": rows, "interactions": interactions, "unseen_risk_spearman": correlations}
        print(f"Measured group sensitivity at layer {layer}: {correlations}", flush=True)
    return studies, policies


def phase5_mask(path, width):
    report = json.loads(path.read_text(encoding="utf-8"))
    return {int(layer): sorted(set(range(width)).difference(config["static"]))
            for layer, config in report["masks"].items()}


@torch.inference_mode()
def run(args):
    start = perf_counter()
    tokenizer, splits = prepare(args)
    model = load_model(args.model)
    dense_name = json.loads(args.dense.read_text(encoding="utf-8"))["frozen_dense"]
    dense = DENSE[dense_name]
    items = {key: [(case, _tokenize(tokenizer, case.prompt, "cuda")) for case in splits[key]]
             for key in ("analysis", "calibration")}
    with _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        stats, capture_ms = capture(model, items["analysis"], GROUP)
    ranks = [robust_rank(torch.stack([r["prompt_mass"] for r in rows]), torch.cat([r["mass"] for r in rows]))
             for rows in stats]
    masks = {i: rank[-OMITTED:].tolist() for i, rank in enumerate(ranks)}
    with install_ffn(model), _dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")):
        traces = track(model, tokenizer, [items["analysis"][i] for i in (0, 8, 11)], dense, masks)
        groups, policies = group_study(model, tokenizer, [items["analysis"][i] for i in (0, 8, 11)],
                                       [items["calibration"][i] for i in (1, 8, 11)], dense, ranks, stats)
    phase5 = phase5_mask(args.manifest.parent / "sonion-qwen25-phase5.json", model.config.intermediate_size)
    screen = sorted(LAYERS, key=lambda i: median(risk(row["singles"][i]) for row in traces))
    policies["sensitivity_conservative"] = {i: policies["sensitivity"][i] for i in screen[:2]}
    policies["salience_conservative"] = {i: policies["salience"][i] for i in screen[:2]}
    policies["phase5_static"] = phase5
    single = [(v["local"][i]["same_state_nmse"], v["last_hidden_nmse"], v["forced_kl"], v["nll_delta"])
              for row in traces for i, v in row["singles"].items()]
    return {"provenance": provenance(args.model), "dense": dense_name, "capture_ms": capture_ms,
            "wall_s": perf_counter() - start, "group_size": GROUP, "omitted_per_matched_layer": OMITTED,
            "traces": traces, "groups": groups, "omitted_by_policy": policies,
            "single_layer_correlations": {label: spearman([a[0] for a in single], [a[column] for a in single])
                                          for column, label in enumerate(("hidden_nmse", "kl", "nll"), start=1)}}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--dense", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, run(args))
