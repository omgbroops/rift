"""Prepacked stable cores, packed residual banks, and causal dispatch."""

from dataclasses import dataclass

import torch

from .ffn_runtime import LayerFFN, pack_layer, run_packed
from .ffn_salience import features, fit_predictor
from .ffn_stability import robust_rank


@dataclass(frozen=True)
class ProfileMasks:
    core: torch.Tensor
    residual: tuple[torch.Tensor, torch.Tensor]
    static: torch.Tensor

    def full(self, profile):
        return torch.cat((self.core, self.residual[profile])).sort().values


def make_masks(rows, core_width, residual_width):
    """Fit two equal-width residual alternatives on calibration group energy."""
    groups = torch.cat([row["mass"] for row in rows])
    prompts = torch.stack([row["prompt_mass"] for row in rows])
    rank = robust_rank(prompts, groups)
    if not 0 < core_width < core_width + residual_width < rank.numel():
        raise ValueError("invalid core and residual budget")
    core = rank[:core_width].sort().values
    remainder = rank[core_width:]
    candidates = groups.index_select(1, remainder)
    static = prompts.mean(0).topk(core_width + residual_width).indices.sort().values
    first = candidates.mean(0).topk(residual_width).indices
    gap = candidates.topk(residual_width, dim=1).values.sum(1) - candidates[:, first].sum(1)
    seed = candidates[int(gap.argmax())]
    second = (0.5 * seed + 0.5 * candidates.mean(0)).topk(residual_width).indices
    # Fix profile zero to the best average residual for the shared core.
    for _ in range(3):
        preferred = candidates[:, second].sum(1) > candidates[:, first].sum(1)
        if not preferred.any():
            break
        second = candidates[preferred].mean(0).topk(residual_width).indices
    return ProfileMasks(core, (remainder[first].sort().values, remainder[second].sort().values), static)


def fit_profiles(rows, source, masks, *, suffix=False):
    selected = torch.stack([masks.full(0), masks.full(1)])
    labels, inputs = [], []
    for target, earlier in zip(rows, source, strict=True):
        scores = torch.stack([target["mass"][:, ids].sum(1) for ids in selected], dim=1)
        x = earlier["features"]
        if suffix:
            if scores.size(0) < 2:
                continue
            scores, x = scores[1:].mean(0, keepdim=True), x[1:2]
        labels.append(scores)
        inputs.append(x)
    data = torch.cat(inputs)
    predictor = fit_predictor(data, torch.cat(labels))
    # Confidence uses a calibration feature distance and the predicted residual gap.
    center = data.mean(0)
    scale = data.std(0, unbiased=False).clamp_min(0.1)
    distances = ((data - center) / scale).square().mean(-1)
    limits = distances.quantile(torch.tensor([0.75, 0.95]))
    return predictor, center, scale, limits


def packed_residual(mlp, masks, device):
    ids = torch.cat(masks.residual).to(device)
    with torch.no_grad():
        return (mlp.gate_proj.weight.index_select(0, ids),
                mlp.up_proj.weight.index_select(0, ids),
                mlp.down_proj.weight.index_select(1, ids).contiguous())


@dataclass
class AdaptiveFFN:
    mode: str
    width: int
    core: LayerFFN | None = None
    bank: tuple[torch.Tensor, ...] = ()
    profiles: tuple[LayerFFN, ...] = ()
    larger: LayerFFN | None = None
    predictor: object = None
    center: torch.Tensor | None = None
    scale: torch.Tensor | None = None
    limits: torch.Tensor | None = None

    def tensors(self):
        packs = [*self.profiles, self.core, self.larger]
        predictor = () if self.predictor is None else (self.predictor.weight, self.predictor.bias)
        return (*self.bank, *predictor, self.center, self.scale, self.limits,
                *(t for plan in packs if plan is not None for t in (plan.pair, plan.down)))

    def execute(self, x, earlier, mlp, group, stage):
        from .kernels.sparse_ffn import selected_ffn, swiglu

        tokens = x.size(1)
        full = mlp.intermediate_size
        confidence = self.mode == "confidence"

        def dense(chunk, label):
            with stage(label):
                return mlp.down_proj(swiglu(mlp.gate_proj(chunk), mlp.up_proj(chunk)))

        with stage("hybrid_predict"):
            if self.mode == "fixed":
                choices = torch.zeros((tokens + group - 1) // group, dtype=torch.int32, device=x.device)
            elif self.mode in ("target", "cross"):
                inputs = features(x, group) if earlier is None else earlier
                scores = torch.addmm(self.predictor.bias, inputs, self.predictor.weight)
                choices = scores.argmax(-1).to(torch.int32)
            elif tokens > group:
                signal = x[0, group:group + 1, ::max(1, x.size(-1) // 32)].float()
                scores = torch.addmm(self.predictor.bias, signal, self.predictor.weight)[0]
                choice = scores.argmax()
                if confidence:
                    distance = ((signal[0] - self.center) / self.scale).square().mean()
                    narrow_gap = (scores[0] - scores[1]).abs() < 1e-5
                    choice = torch.where((distance > self.limits[0]) | narrow_gap, 2, choice)
                    choice = torch.where(distance > self.limits[1], 3, choice)
                # One device-to-host choice, measured inside the forward.
                selected = int(choice.item())
            else:
                selected = 0
        if self.core is not None:
            base = run_packed(x, self.core, stage, "core")
            result = selected_ffn(x, *self.bank, choices, 64, group, stage,
                                  profile_width=self.width - self.core.count, core=base)
            return result, tokens * (full - self.width), "gpu_groups"
        if confidence and tokens <= group:
            return dense(x, "confidence_prefix"), 0, "dense_prefix_only"
        if not confidence and (tokens <= group or selected == 0):
            result = run_packed(x, self.profiles[0], stage, "profile")
            return result, tokens * (full - self.width), "profile_0"
        if confidence:
            first = dense(x[:, :group], "confidence_prefix")
            prefix_omitted = 0
        else:
            first = run_packed(x[:, :group], self.profiles[0], stage, "profile_prefix")
            prefix_omitted = group * (full - self.width)
        rest = x[:, group:]
        if selected == 3:
            suffix = dense(rest, "confidence_dense")
            width = full
        else:
            active = self.larger if selected == 2 else self.profiles[selected]
            suffix = run_packed(rest, active, stage, "profile")
            width = active.count
        with stage("profile_merge"):
            output = torch.cat((first, suffix), dim=1)
        return output, prefix_omitted + (tokens - group) * (full - width), f"profile_{selected}"
