"""Single-forward target verification with native dynamic-cache rollback."""

from dataclasses import dataclass, field
from time import perf_counter

import torch


def _draw(probabilities, generator):
    return torch.multinomial(probabilities, 1, generator=generator).item()


def sampled_commit(p, proposed, q, generator=None):
    """Leviathan et al. rejection and positive-residual correction.

    An absent draft distribution means a point mass on the proposed token.
    p contains one extra row for the bonus draw if every proposal is accepted.
    """
    for i, token in enumerate(proposed):
        row = p[i]
        draft = None if q is None else q[i]
        chance = row[token] if draft is None else (row[token] / draft[token]).clamp(max=1)
        if torch.rand((), device=p.device, generator=generator).item() < chance.item():
            continue
        if draft is None:
            residual = row.clone()
            residual[token] = 0
        else:
            residual = (row - draft).clamp_min(0)
        # Rejection implies positive residual mass in exact arithmetic.
        return i, _draw(residual, generator)
    return len(proposed), _draw(p[len(proposed)], generator)


def greedy_commit(logits, proposed):
    selected = logits.argmax(dim=-1).tolist()
    for i, token in enumerate(proposed):
        if selected[i] != token:
            return i, selected[i]
    return len(proposed), selected[-1]


class PromptLookup:
    def __init__(self, order=5):
        self.tables = [{} for _ in range(order)]
        self.processed = 0

    def propose(self, history, count):
        # The suffix itself is excluded because it has no known continuation.
        for end in range(self.processed, len(history) - 1):
            for length, table in enumerate(self.tables, 1):
                if end + 1 >= length:
                    table[tuple(history[end + 1 - length:end + 1])] = end + 1
        self.processed = len(history) - 1
        for length in range(len(self.tables), 0, -1):
            start = self.tables[length - 1].get(tuple(history[-length:]))
            if start is not None:
                return history[start:start + count], None
        return [], None

    def commit(self, prefix_length):
        pass


class ModelDraft:
    def __init__(self, model, prompt, *, temperature=None, generator=None):
        self.model = model
        self.prompt = prompt
        self.cache = None
        self.temperature = temperature
        self.generator = generator
        self.prefill_ms = 0.0

    def propose(self, history, count):
        if not count:
            return [], None
        if self.cache is None:
            suffix = torch.tensor(history[self.prompt.size(1):], device=self.prompt.device)[None]
            tokens = torch.cat((self.prompt, suffix), dim=1)
        else:
            tokens = torch.tensor(history[self.cache.get_seq_length():], device=self.prompt.device)[None]
        result, distributions = [], []
        for _ in range(count):
            initial = self.cache is None
            started = perf_counter()
            out = self.model(input_ids=tokens, past_key_values=self.cache, use_cache=True, logits_to_keep=1)
            self.cache = out.past_key_values
            logits = out.logits[0, -1]
            if self.temperature is None:
                tokens = logits.argmax().view(1, 1)
            else:
                probs = (logits.float() / self.temperature).softmax(dim=-1)
                distributions.append(probs)
                tokens = torch.multinomial(probs, 1, generator=self.generator).view(1, 1)
            result.append(tokens.item())
            if initial:
                self.prefill_ms = (perf_counter() - started) * 1000
        return result, distributions if self.temperature is not None else None

    def commit(self, prefix_length):
        if self.cache is not None:
            crop_to(self.cache, prefix_length)


@dataclass
class DecodeTrace:
    proposed: int = 0
    accepted: int = 0
    forwards: int = 0
    rejected_rounds: int = 0
    draft_ms: float = 0.0
    target_verify_ms: float = 0.0
    rollback_ms: float = 0.0
    prefix_lengths: list[int] = field(default_factory=list)


def cache_bytes(cache):
    return sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers)


def crop_to(cache, length):
    # Transformers DynamicCache.crop takes a negative count to remove.
    remove = length - cache.get_seq_length()
    if remove < 0:
        cache.crop(remove)


def native_generate(model, prompt, prefill, limit):
    """Strong fixed-work greedy baseline. Tokens stay on device between steps."""
    torch.cuda.synchronize(prompt.device)
    torch.cuda.reset_peak_memory_stats(prompt.device)
    begin = perf_counter()
    out = prefill(prompt)
    torch.cuda.synchronize(prompt.device)
    prefill_ms = (perf_counter() - begin) * 1000
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    token.item()
    first = perf_counter()
    tokens = [token]
    for _ in range(1, limit):
        out = model(input_ids=token, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(token)
    torch.cuda.synchronize(prompt.device)
    end = perf_counter()
    return {"tokens": torch.cat(tokens, dim=1)[0].tolist(), "prefill_ms": prefill_ms,
            "ttft_ms": (first - begin) * 1000, "request_ms": (end - begin) * 1000,
            "decode_ms": (end - first) * 1000, "forwards": limit - 1,
            "cache_bytes": cache_bytes(out.past_key_values), "cache_tokens": out.past_key_values.get_seq_length(),
            "peak_bytes": torch.cuda.max_memory_allocated(prompt.device)}


def generate(model, prompt, prefill, limit, *, drafter=None, proposal_length=0, temperature=None,
             generator=None, stops=()):
    """Keep one pending token. Verify pending + proposals in one causal forward."""
    if prompt.ndim != 2 or prompt.size(0) != 1 or limit < 1 or proposal_length < 0:
        raise ValueError("expected batch-one tokens, a positive output cap and a nonnegative proposal length")
    if temperature is not None and temperature <= 0:
        raise ValueError("sampling temperature must be positive")
    sync = (lambda: torch.cuda.synchronize(prompt.device)) if prompt.is_cuda else (lambda: None)
    sync()
    if prompt.is_cuda:
        torch.cuda.reset_peak_memory_stats(prompt.device)
    begin = perf_counter()
    out = prefill(prompt)
    cache = out.past_key_values
    sync()
    prefill_ms = (perf_counter() - begin) * 1000
    first = out.logits[0, -1]
    pending = first.argmax().item() if temperature is None else _draw((first.float()/temperature).softmax(-1), generator)
    first_time = perf_counter()
    prompt_length = prompt.size(1)
    history = prompt[0].tolist() if drafter is not None else []
    generated = [pending]
    trace = DecodeTrace()
    while len(generated) < limit and pending not in stops:
        wanted = min(proposal_length, limit - len(generated) - 1)
        started = perf_counter()
        if drafter is None or not wanted:
            proposed, q = [], None
        else:
            proposed, q = drafter.propose(history + generated, wanted)
        trace.draft_ms += (perf_counter() - started) * 1000
        started = perf_counter()
        tokens = torch.tensor([[pending, *proposed]], device=prompt.device)
        prefix = prompt_length + len(generated)
        out = model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=0)
        cache = out.past_key_values
        logits = out.logits[0]
        if temperature is None:
            accepted, pending = greedy_commit(logits, proposed)
        else:
            accepted, pending = sampled_commit((logits.float() / temperature).softmax(-1), proposed, q, generator)
        trace.target_verify_ms += (perf_counter() - started) * 1000
        trace.forwards += 1
        trace.proposed += len(proposed)
        trace.accepted += accepted
        trace.rejected_rounds += accepted < len(proposed)
        trace.prefix_lengths.append(accepted)
        started = perf_counter()
        if accepted < len(proposed):
            crop_to(cache, prefix + accepted)
        if drafter is not None:
            drafter.commit(prefix + accepted)
        trace.rollback_ms += (perf_counter() - started) * 1000
        additions = proposed[:accepted] + [pending]
        for token in additions:
            generated.append(token)
            if token in stops:
                pending = token
                break
    sync()
    ended = perf_counter()
    crop_to(cache, prompt_length + len(generated) - 1)
    return {"tokens": generated, "prefill_ms": prefill_ms, "ttft_ms": (first_time - begin) * 1000,
            "request_ms": (ended - begin) * 1000, "decode_ms": (ended - first_time) * 1000,
            "cache_bytes": cache_bytes(cache), "cache_tokens": cache.get_seq_length(),
            "peak_bytes": torch.cuda.max_memory_allocated(prompt.device) if prompt.is_cuda else 0,
            **({"draft_cache_bytes": cache_bytes(drafter.cache), "draft_prefill_ms": drafter.prefill_ms}
               if isinstance(drafter, ModelDraft) and drafter.cache is not None else {}),
            **vars(trace)}
