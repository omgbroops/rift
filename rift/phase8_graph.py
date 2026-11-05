"""Opt-in batch-one Qwen2 BF16 decoding with static KV and CUDA Graph replay."""

from time import perf_counter

import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .kernels.decode_attention import decode_attention
from .kernels.dense_norm import rms_norm
from .llama_native import CONTEXT
from .phase7_quant import prefill


def static_capacity(tokens):
    if not 1 <= tokens <= CONTEXT:
        raise ValueError("static decoding requires a request within the supported context")
    return (tokens + 255) // 256 * 256


class StaticDecoder:
    """A serial request workspace. Model weights are borrowed from the original model."""

    def __init__(self, model, capacity, *, graph=True, compensate_attention=False, batch=1):
        cfg = model.config
        if (model.training or cfg.model_type != "qwen2" or cfg.use_sliding_window
                or model.dtype != torch.bfloat16 or model.device.type != "cuda"
                or cfg.hidden_size // cfg.num_attention_heads != 128
                or cfg.num_attention_heads // cfg.num_key_value_heads > 16):
            raise ValueError("static decoding requires a full-attention BF16 CUDA Qwen2 model")
        self.model = model
        if batch not in (1, 2, 4, 8):
            raise ValueError("captured decode batches support 1, 2, 4, or 8 slots")
        self.batch = batch
        self.compensate_attention = compensate_attention
        self.capacity = static_capacity(capacity)
        device = model.device
        self.position = torch.zeros(batch, device=device, dtype=torch.long)
        self.token = torch.zeros((batch, 1), device=device, dtype=torch.long)
        self.active = torch.zeros(batch, device=device, dtype=torch.long) if batch > 1 else None
        dims = (batch, cfg.num_key_value_heads, self.capacity, 128)
        self.kv = [(torch.zeros(dims, device=device, dtype=model.dtype),
                    torch.zeros(dims, device=device, dtype=model.dtype)) for _ in model.model.layers]
        partial_dims = (batch * cfg.num_attention_heads, self.capacity // 256)
        self.scratch = (torch.empty((*partial_dims, 128), device=device),
                        torch.empty(partial_dims, device=device), torch.empty(partial_dims, device=device))
        output_shape = (self.capacity,) if batch == 1 else (batch, self.capacity)
        self.outputs = torch.empty(output_shape, device=device, dtype=torch.long)
        self.graph = None
        if graph:
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.step()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.last_logits, self.last_hidden = self.step()

    @property
    def cache_bytes(self):
        return sum(t.nbytes for pair in self.kv for t in pair)

    def initialize(self, cache, prompt_tokens, token, *, slot=0):
        if (not 0 < prompt_tokens <= self.capacity or cache.get_seq_length() != prompt_tokens
                or len(cache.layers) != len(self.kv) or not 0 <= slot < self.batch):
            raise ValueError("cache does not match the static decode workspace")
        for layer, (key, value) in zip(cache.layers, self.kv, strict=True):
            key[slot:slot+1, :, :prompt_tokens].copy_(layer.keys)
            value[slot:slot+1, :, :prompt_tokens].copy_(layer.values)
        self.position[slot:slot+1].fill_(prompt_tokens)
        self.token[slot:slot+1].copy_(token)
        if self.active is not None:
            self.active[slot].fill_(1)

    def release_slot(self, slot):
        if self.active is None or not 0 <= slot < self.batch:
            raise ValueError("release requires a valid batched slot")
        self.active[slot].zero_()
        self.position[slot].zero_()
        self.token[slot].zero_()

    @staticmethod
    def norm(module, hidden):
        return rms_norm(hidden, module.weight, module.variance_epsilon)

    def attend(self, query, keys, values, scale):
        return decode_attention(query, keys, values, self.position, self.scratch, scale,
                                compensate=self.compensate_attention)

    def step(self):
        decoder = self.model.model
        hidden = decoder.embed_tokens(self.token)
        cos, sin = decoder.rotary_emb(hidden, self.position[:, None])
        for layer, (keys, values) in zip(decoder.layers, self.kv, strict=True):
            attn = layer.self_attn
            norm = self.norm(layer.input_layernorm, hidden)
            q = attn.q_proj(norm).view(self.batch, -1, 1, attn.head_dim)
            k = attn.k_proj(norm).view(self.batch, -1, 1, attn.head_dim)
            v = attn.v_proj(norm).view(self.batch, -1, 1, attn.head_dim)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if self.batch == 1:
                keys.index_copy_(2, self.position, k)
                values.index_copy_(2, self.position, v)
            else:
                locations = self.position[:, None, None, None].expand_as(k)
                keys.scatter_(2, locations, k)
                values.scatter_(2, locations, v)
            attention = self.attend(q, keys, values, attn.scaling)
            hidden = hidden + attn.o_proj(attention)
            hidden = hidden + layer.mlp(self.norm(layer.post_attention_layernorm, hidden))
        hidden = self.norm(decoder.norm, hidden)
        logits = self.model.lm_head(hidden)
        self.token.copy_(logits[:, -1].argmax(dim=-1, keepdim=True))
        if self.batch == 1:
            self.outputs.index_copy_(0, self.position, self.token.flatten())
            self.position.add_(1)
        else:
            self.outputs.scatter_(1, self.position[:, None], self.token)
            self.position.add_(self.active)
        return logits, hidden

    def advance(self):
        if self.graph is None:
            return self.step()
        self.graph.replay()
        return self.last_logits, self.last_hidden

    def request(self, ids, cap, *, stop):
        length = ids.size(1)
        if self.batch != 1 or ids.shape[0] != 1 or cap < 1 or length + cap - 1 > self.capacity:
            raise ValueError("request exceeds static decoder geometry")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = perf_counter()
        fresh = prefill(self.model, ids)
        torch.cuda.synchronize()
        prefill_end = perf_counter()
        token = fresh.logits[:, -1].argmax(dim=-1, keepdim=True)
        first_token = token.item()
        first = perf_counter()
        eos = self.model.generation_config.eos_token_id or []
        eos = {eos} if isinstance(eos, int) else set(eos)
        current = first_token
        if cap > 1 and (not stop or current not in eos):
            self.initialize(fresh.past_key_values, length, token)
        del fresh
        steps = 0
        while steps < cap - 1 and (not stop or current not in eos):
            self.advance()
            steps += 1
            if stop:
                current = self.token.item()
        torch.cuda.synchronize()
        decoded = perf_counter()
        generated = [first_token] + self.outputs[length:length + steps].tolist()
        end = perf_counter()
        return {"tokens": generated, "prefill_ms": (prefill_end - begin) * 1000,
                "ttft_ms": (first - begin) * 1000, "decode_ms": (decoded - first) * 1000,
                "request_ms": (end - begin) * 1000, "output_copy_ms": (end - decoded) * 1000,
                "cache_tokens": length + steps,
                "cache_bytes": self.cache_bytes, "peak_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
