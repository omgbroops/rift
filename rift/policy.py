"""Resolve requested optimizations against capabilities of the actual runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class ModelConfig:
    runtime: str
    model: str
    url: str = "http://127.0.0.1:11434"
    revision: str | None = None
    context: int = 4096
    gpu_memory_utilization: float = 0.85
    device: str = "cuda"

    def __post_init__(self) -> None:
        if self.runtime not in {"ollama", "vllm", "transformers"}:
            raise ValueError(f"unknown runtime {self.runtime!r}")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a nonempty name")
        if type(self.context) is not int or self.context < 2:
            raise ValueError("context must be an integer of at least 2")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")


@dataclass(frozen=True)
class Policy:
    attention: str = "dense"
    kv_cache: str = "runtime"
    reuse: str = "runtime"
    layer_sharing: str = "off"
    map_transfer: str = "off"
    speculative_tokens: int = 0
    kv_budget_bytes: int | None = None
    on_unsupported: str = "error"
    sparse_min_context: int = 2048
    sparse_block_size: int = 64
    sparse_max_blocks: int = 16
    sparse_local_blocks: int = 2

    def __post_init__(self) -> None:
        allowed = {
            "attention": {"dense", "sparse"},
            "kv_cache": {"runtime", "fp8", "kivi", "evict", "cluster"},
            "reuse": {"runtime", "off", "exact", "reconstruct"},
            "layer_sharing": {"off", "lisa"},
            "map_transfer": {"off", "mapflow"},
            "on_unsupported": {"error", "fallback"},
        }
        for name, choices in allowed.items():
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {', '.join(sorted(choices))}")
        if type(self.speculative_tokens) is not int or self.speculative_tokens < 0:
            raise ValueError("speculative_tokens must be a nonnegative integer")
        if self.kv_budget_bytes is not None and (
            type(self.kv_budget_bytes) is not int or self.kv_budget_bytes < 1
        ):
            raise ValueError("kv_budget_bytes must be a positive integer")
        for name in ("sparse_min_context", "sparse_block_size", "sparse_max_blocks", "sparse_local_blocks"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.sparse_local_blocks > self.sparse_max_blocks:
            raise ValueError("sparse_local_blocks must fit within sparse_max_blocks")


@dataclass(frozen=True)
class SparsePrefill:
    min_context: int
    block_size: int
    max_blocks: int
    local_blocks: int


@dataclass(frozen=True)
class Plan:
    runtime: str
    attention: str
    kv_cache: str
    reuse: str
    speculative_tokens: int
    kv_budget_bytes: int | None
    fallbacks: tuple[str, ...]
    sparse: SparsePrefill | None


def resolve(model: ModelConfig, policy: Policy) -> Plan:
    """Require explicit consent for fallbacks and report each effective change."""
    fallbacks: list[str] = []

    def unsupported(feature: str, reason: str) -> None:
        message = f"{feature}: {reason}"
        if policy.on_unsupported == "error":
            raise ValueError(message)
        fallbacks.append(message)

    sparse = None
    if policy.attention == "sparse":
        if model.runtime == "transformers":
            sparse = SparsePrefill(
                policy.sparse_min_context, policy.sparse_block_size,
                policy.sparse_max_blocks, policy.sparse_local_blocks,
            )
        else:
            unsupported("sparse attention", "no live sparse tensor hook in this adapter")
    if policy.layer_sharing != "off":
        unsupported("LiSA", "requires a compatible trained alignment and a live attention-map hook")
    if policy.map_transfer != "off":
        unsupported("MapFlow", "requires a compatible model-pair adapter and map hooks")

    kv_cache = policy.kv_cache
    if kv_cache != "runtime" and (model.runtime != "vllm" or kv_cache != "fp8"):
        unsupported(kv_cache, "no explicit cache codec for this runtime")
        kv_cache = "runtime"

    reuse = policy.reuse
    if model.runtime == "ollama":
        if reuse != "runtime":
            unsupported(reuse, "Ollama controls prefix reuse inside its runner")
        reuse = "runtime"
    elif reuse == "reconstruct" or (reuse == "exact" and model.runtime != "vllm"):
        unsupported(reuse, "no live cache reuse hook for this mode")
        reuse = "off"
    elif reuse == "runtime":
        reuse = "off"

    speculative = policy.speculative_tokens
    if speculative and model.runtime != "vllm":
        unsupported("MTP", "no explicit MTP control in this adapter")
        speculative = 0
    budget = policy.kv_budget_bytes
    if budget and model.runtime != "vllm":
        unsupported("KV byte budget", "no byte-budget control in this adapter")
        budget = None
    return Plan(
        model.runtime, "sparse" if sparse else "dense", kv_cache, reuse, speculative,
        budget, tuple(fallbacks), sparse,
    )


def load_config(path: Path) -> tuple[ModelConfig, Policy]:
    with path.open("rb") as handle:
        config = tomllib.load(handle)
    if config.keys() - {"model", "policy"}:
        raise ValueError("config accepts only [model] and [policy]")
    return ModelConfig(**config.get("model", {})), Policy(**config.get("policy", {}))
