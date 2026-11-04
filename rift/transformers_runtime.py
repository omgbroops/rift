"""Text-only Qwen3.5 adapter using the public Transformers attention registry."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter

from .policy import ModelConfig, Plan, SparsePrefill
from .runtime import Generation


_ATTENTION_NAME = "rift_qwen35_sparse_prefill"


@dataclass
class _RequestPrefill:
    policy: SparsePrefill
    calls: int = 0


_active_prefill: ContextVar[_RequestPrefill | None] = ContextVar("rift_prefill", default=None)


def _register_attention() -> str:
    from transformers import AttentionInterface, AttentionMaskInterface
    from .attention import sparse_attention

    dense = AttentionInterface()["sdpa"]

    def rift_attention(module, query, key, value, attention_mask, **kwargs):
        active = _active_prefill.get()
        length = query.size(-2)
        if (
            active is not None
            and not module.training
            and getattr(module, "is_causal", False)
            and attention_mask is None
            and query.size(0) == 1
            and length == key.size(-2)
            and length >= active.policy.min_context
            and length > active.policy.block_size * active.policy.max_blocks
        ):
            sparse = active.policy
            result = sparse_attention(
                query, key, value, scale=kwargs.get("scaling"), block_size=sparse.block_size,
                max_blocks=sparse.max_blocks, local_blocks=sparse.local_blocks,
            )
            active.calls += 1
            return result.output.transpose(1, 2).contiguous(), None
        return dense(module, query, key, value, attention_mask, **kwargs)

    AttentionInterface.register(_ATTENTION_NAME, rift_attention)
    AttentionMaskInterface.register(_ATTENTION_NAME, AttentionMaskInterface()["sdpa"])
    return _ATTENTION_NAME


class TransformersQwen:
    def __init__(self, config: ModelConfig, plan: Plan) -> None:
        try:
            import torch
            from transformers import (
                AutoConfig,
                AutoTokenizer,
                Qwen3_5ForCausalLM,
                Qwen3_5ForConditionalGeneration,
            )
        except ImportError as error:
            raise RuntimeError("install the Rift transformers extra to use this adapter") from error
        device = torch.device(config.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Transformers CUDA device is unavailable")
        model_config = AutoConfig.from_pretrained(config.model, revision=config.revision)
        if model_config.model_type not in {"qwen3_5", "qwen3_5_text"}:
            raise ValueError("the Transformers adapter supports dense Qwen3.5 text checkpoints")
        backend = _register_attention() if plan.sparse else "sdpa"
        model_type = (
            Qwen3_5ForConditionalGeneration
            if model_config.model_type == "qwen3_5"
            else Qwen3_5ForCausalLM
        )
        self._model = model_type.from_pretrained(
            config.model, revision=config.revision, dtype="auto", attn_implementation=backend,
        ).to(device).eval()
        self._tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.revision)
        self._torch = torch
        self._device = device
        self._context = min(config.context, model_config.get_text_config().max_position_embeddings)
        self._sparse = plan.sparse

    def generate(self, prompt: str, max_tokens: int, owner: str | None) -> Generation:
        start = perf_counter()
        if self._tokenizer.chat_template:
            rendered = self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = self._tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        else:
            inputs = self._tokenizer(prompt, return_tensors="pt")
        prompt_tokens = inputs["input_ids"].size(-1)
        if prompt_tokens + max_tokens > self._context:
            raise ValueError("prompt and requested output exceed the configured model context")
        active = _RequestPrefill(self._sparse) if self._sparse else None
        reset = _active_prefill.set(active)
        try:
            with self._torch.inference_mode():
                tokens = self._model.generate(
                    **inputs.to(self._device), do_sample=False, max_new_tokens=max_tokens,
                    use_cache=True,
                )[0, prompt_tokens:]
            token_ids = tokens.tolist()
        finally:
            _active_prefill.reset(reset)
        return Generation(
            self._tokenizer.decode(token_ids, skip_special_tokens=True),
            prompt_tokens,
            len(token_ids),
            None,
            perf_counter() - start,
            "length" if len(token_ids) == max_tokens else "stop",
            active.calls if active else 0,
        )
