"""Inference adapters. Model tensors and physical cache pages belong to the backend."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from time import perf_counter
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .policy import ModelConfig, Plan, Policy, resolve


@dataclass(frozen=True)
class Generation:
    text: str
    prompt_tokens: int | None
    output_tokens: int | None
    cached_prompt_tokens: int | None
    elapsed_seconds: float
    finish_reason: str | None
    sparse_prefill_calls: int | None = None


class Backend(Protocol):
    def generate(self, prompt: str, max_tokens: int, owner: str | None) -> Generation:
        ...


class Ollama:
    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def _request(self, path: str, payload: dict | None = None) -> dict:
        body = None if payload is None else json.dumps(payload).encode()
        request = Request(
            self.config.url.rstrip("/") + path,
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=180) as response:
                result = json.load(response)
        except HTTPError as error:
            detail = error.read(4096).decode(errors="replace")
            raise RuntimeError(f"Ollama HTTP {error.code} {detail}") from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"Ollama request failed: {error}") from error
        if not isinstance(result, dict):
            raise RuntimeError(f"Ollama returned an unexpected response for {path}")
        return result

    def generate(self, prompt: str, max_tokens: int, owner: str | None) -> Generation:
        if owner is not None:
            raise ValueError("Ollama offers no per-owner cache isolation; omit owner on a trusted runner")
        if self.config.revision is not None:
            model_name = self.config.model
            if ":" not in model_name.rsplit("/", 1)[-1]:
                model_name += ":latest"
            models = self._request("/api/tags").get("models", [])
            if not any(
                item.get("name") == model_name
                and item.get("digest") == self.config.revision
                for item in models
            ):
                raise RuntimeError(f"installed digest does not match the pin for {model_name}")
        start = perf_counter()
        result = self._request(
            "/api/generate",
            {
                "model": self.config.model,
                "prompt": prompt,
                "stream": False,
                "think": False,
                "options": {
                    "temperature": 0,
                    "seed": 42,
                    "num_ctx": self.config.context,
                    "num_predict": max_tokens,
                },
            },
        )
        if result.get("done") is not True or not isinstance(result.get("response"), str):
            raise RuntimeError("Ollama did not complete generation")
        return Generation(
            result["response"],
            result.get("prompt_eval_count"),
            result.get("eval_count"),
            result.get("prompt_eval_cached_count"),
            perf_counter() - start,
            result.get("done_reason"),
        )


class VLLM:
    def __init__(self, config: ModelConfig, plan: Plan) -> None:
        try:
            from vllm import LLM, SamplingParams
        except ImportError as error:
            raise RuntimeError("install vLLM on a supported GPU host to use this adapter") from error

        kwargs = {
            "model": config.model,
            "revision": config.revision,
            "max_model_len": config.context,
            "gpu_memory_utilization": config.gpu_memory_utilization,
            "enable_prefix_caching": plan.reuse == "exact",
            "kv_cache_dtype": "auto" if plan.kv_cache == "runtime" else plan.kv_cache,
            "kv_cache_memory_bytes": plan.kv_budget_bytes,
        }
        if plan.speculative_tokens:
            kwargs["speculative_config"] = {
                "method": "mtp",
                "num_speculative_tokens": plan.speculative_tokens,
            }
        self._exact_prefix = plan.reuse == "exact"
        self._context = config.context
        self._sampling = SamplingParams
        self._llm = LLM(**kwargs)
        self._tokenizer = self._llm.get_tokenizer()

    def generate(self, prompt: str, max_tokens: int, owner: str | None) -> Generation:
        if self._exact_prefix and not owner:
            raise ValueError("vLLM exact prefix reuse requires an owner namespace")
        start = perf_counter()
        if getattr(self._tokenizer, "chat_template", None):
            rendered = self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            tokens = self._tokenizer.encode(rendered, add_special_tokens=False)
        else:
            tokens = self._tokenizer.encode(prompt)
        if len(tokens) + max_tokens > self._context:
            raise ValueError("prompt and requested output exceed the configured model context")
        request = {"prompt_token_ids": tokens}
        if self._exact_prefix:
            request["cache_salt"] = hashlib.sha256(owner.encode()).hexdigest()
        sampling = self._sampling(temperature=0, seed=42, max_tokens=max_tokens)
        result = self._llm.generate(request, sampling, use_tqdm=False)[0]
        output = result.outputs[0]
        return Generation(
            output.text,
            len(result.prompt_token_ids),
            len(output.token_ids),
            getattr(result, "num_cached_tokens", None),
            perf_counter() - start,
            output.finish_reason,
        )


class Engine:
    def __init__(self, config: ModelConfig, policy: Policy) -> None:
        self.plan = resolve(config, policy)
        self._context = config.context
        self._backend: Backend
        if config.runtime == "ollama":
            self._backend = Ollama(config)
        elif config.runtime == "vllm":
            self._backend = VLLM(config, self.plan)
        else:
            from .transformers_runtime import TransformersQwen

            self._backend = TransformersQwen(config, self.plan)

    def generate(self, prompt: str, max_tokens: int = 128, owner: str | None = None) -> Generation:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be nonempty")
        if type(max_tokens) is not int or not 0 < max_tokens < self._context:
            raise ValueError("max_tokens must be positive and smaller than the context")
        if owner is not None and (not isinstance(owner, str) or not owner.strip()):
            raise ValueError("owner must be a nonempty string")
        return self._backend.generate(prompt, max_tokens, owner)
