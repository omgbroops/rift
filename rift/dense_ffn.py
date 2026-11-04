"""Full-width projection epilogue and shape-specialized fresh prefill replay."""

from contextlib import contextmanager
from copy import copy
from threading import Lock
from time import perf_counter

import torch
from torch.nn import functional as F
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer
from transformers.modeling_outputs import CausalLMOutputWithPast


def fused_projections(x, gate, up, *, tile=(32, 64, 32), warps=4):
    """Compute both original BF16 projections and SwiGLU without spilling the pair."""
    import triton

    from .kernels.sparse_ffn import _gate_up

    tokens, hidden = x.shape[-2:]
    width = gate.size(0)
    m, n, k = tile
    act = x.new_empty((*x.shape[:-1], width))
    _gate_up[(triton.cdiv(tokens, m), width // n)](
        x, gate, up, x, act, tokens, hidden, width // n, m, n, m, n, k,
        False, True, num_warps=warps, num_stages=3,
    )
    return act


def native_ffn(x, gate, up, down):
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def fork_full_attention_cache(cache):
    """Fork append-only native cache metadata while sharing the prefill buffers."""
    if (type(cache) is not DynamicCache or cache.offloading
            or any(type(layer) is not DynamicLayer for layer in cache.layers)):
        raise ValueError("cache fork requires a non-offloaded full attention DynamicCache")
    result = copy(cache)
    result.layers = [copy(layer) for layer in cache.layers]
    return result


class FreshPrefillGraph:
    """One serial replay slot. The cache and logits are borrowed until lease exit.

    The graph only contains prefill with fresh state. Each lease builds a new
    DynamicCache around captured tensors. Native decode concatenates into that
    lease's cache, leaving the graph's K/V buffers alone. Consumers must finish
    on the capturing stream before the slot can be reused.
    """

    def __init__(self, model, tokens, forward):
        if (model.training or torch.is_grad_enabled() or tokens.ndim != 2
                or tokens.size(0) != 1 or not tokens.is_cuda or tokens.dtype != torch.long):
            raise ValueError("capture requires inference and one unpadded CUDA token sequence")
        self.model = model
        self.forward = forward
        self.ids = tokens.clone()
        self.stream = torch.cuda.current_stream(tokens.device)
        self.lease = Lock()
        begin = perf_counter()
        warm = torch.cuda.Stream(device=tokens.device)
        warm.wait_stream(self.stream)
        with torch.cuda.stream(warm):
            for _ in range(2):
                forward(self.ids)
        self.stream.wait_stream(warm)
        torch.cuda.synchronize(tokens.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=warm):
            captured = forward(self.ids)
        self.logits = captured.logits
        self.cache = fork_full_attention_cache(captured.past_key_values)
        torch.cuda.synchronize(tokens.device)
        self.preparation_ms = (perf_counter() - begin) * 1000

    @contextmanager
    def request(self, tokens):
        if not self.lease.acquire(blocking=False):
            raise RuntimeError("prefill graph is already leased")
        try:
            if (tokens.shape != self.ids.shape or tokens.device != self.ids.device
                    or tokens.dtype != self.ids.dtype or self.model.training or torch.is_grad_enabled()
                    or torch.cuda.current_stream(tokens.device) != self.stream):
                yield self.forward(tokens)
                return
            self.ids.copy_(tokens)
            self.graph.replay()
            cache = fork_full_attention_cache(self.cache)
            yield CausalLMOutputWithPast(logits=self.logits, past_key_values=cache)
        finally:
            self.lease.release()
