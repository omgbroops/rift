"""Batch-one serving with exclusive ownership of each CUDA graph workspace."""

from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass
from queue import Full, Queue, SimpleQueue
from threading import Event, Lock, Thread
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import torch

from ..ffn_runtime import install_ffn
from ..llama_native import CONTEXT
from ..phase7_quant import prefill
from ..reuse_experiment import _dispatch


BACKENDS = ("native", "native-phase6", "static", "graph", "graph-compensated")
_MODEL_SCOPE = Lock()
_END = object()


class BusyError(RuntimeError):
    """The pending queue is at capacity."""


@dataclass(frozen=True, slots=True)
class Request:
    input_ids: tuple[int, ...]
    max_new_tokens: int
    id: str


@dataclass(frozen=True, slots=True)
class Response:
    request_id: str
    tokens: tuple[int, ...]
    finish_reason: str
    backend: str
    workspace: int
    queue_ms: float
    prefill_ms: float | None
    ttft_ms: float | None
    decode_ms: float
    total_ms: float
    host_submit_ms: float
    synchronization_ms: float
    cancellation_cleanup_ms: float | None


class Handle:
    def __init__(self, request, *, stream, fixed):
        self.request = request
        self.future = Future()
        self.future.set_running_or_notify_cancel()
        self._cancellation = Event()
        self._cancel_lock = Lock()
        self._events = SimpleQueue() if stream else None
        self._fixed = fixed
        self.submitted = perf_counter()
        self.cancelled_at = None

    def cancel(self):
        with self._cancel_lock:
            if not self._cancellation.is_set():
                self.cancelled_at = perf_counter()
                self._cancellation.set()

    def tokens(self):
        if self._events is None:
            raise ValueError("token events require stream=True at submission")
        while (token := self._events.get()) is not _END:
            yield token

    def _emit(self, token):
        if self._events is not None:
            self._events.put(token)

    def _finish(self):
        if self._events is not None:
            self._events.put(_END)


class RiftEngine:
    """One model owner per process, with a bounded queue and one stream per workspace.

    The caller keeps the model in eval mode and does not mutate it while the
    engine is open. Each worker owns its writable buffers through synchronization.
    """

    def __init__(self, model, *, backend="native", context=CONTEXT, workspaces=1, pending=16,
                 fallback=None, debug_poison=False):
        if backend not in BACKENDS or fallback not in (None, "native"):
            raise ValueError("unsupported backend or fallback")
        if type(context) is not int or not 2 <= context <= min(CONTEXT, model.config.max_position_embeddings):
            raise ValueError("context is outside the model's supported range")
        if type(workspaces) is not int or type(pending) is not int or not 1 <= workspaces <= 8 or not 1 <= pending <= 256:
            raise ValueError("configure 1–8 workspaces and 1–256 pending requests")
        if model.training or model.device.type != "cuda" or model.dtype != torch.bfloat16:
            raise ValueError("Rift serving requires an eval-mode BF16 CUDA model")
        self.model = model
        self.requested_backend = self.backend = backend
        self.fallback_reason = None
        self.context = context
        self.debug_poison = debug_poison
        self._queue = Queue(maxsize=pending)
        self._active = {}
        self._lock = Lock()
        self._close_lock = Lock()
        self._closed = False
        self._failure = None
        self._threads = []
        self._scopes = ExitStack()
        self._slots = []
        self.setup = []
        eos = model.generation_config.eos_token_id
        self.eos = {eos} if isinstance(eos, int) else set(eos or ())
        if not _MODEL_SCOPE.acquire(blocking=False):
            raise RuntimeError("only one Rift engine may own process-wide CUDA dispatch at a time")
        self._scopes.callback(_MODEL_SCOPE.release)
        try:
            self._scopes.enter_context(install_ffn(model))
            self._scopes.enter_context(_dispatch("dense", SimpleNamespace(sdpa_mode="cudnn")))
            try:
                self._prepare(workspaces)
            except (ImportError, ValueError) as exc:
                if fallback != "native" or backend.startswith("native"):
                    raise
                self.backend, self.fallback_reason = "native", str(exc)
                self._slots.clear()
                self.setup.clear()
                self._prepare(workspaces)
            for index, (stream, decoder) in enumerate(self._slots):
                worker = Thread(target=self._worker, args=(index, stream, decoder), name=f"rift-{index}")
                worker.start()
                self._threads.append(worker)
        except BaseException:
            self.close(cancel=True)
            raise

    @torch.inference_mode()
    def _prepare(self, count):
        if not self.backend.startswith("native"):
            from ..phase8_graph import StaticDecoder
        torch.cuda.synchronize(self.model.device)
        for _ in range(count):
            before = torch.cuda.memory_allocated(self.model.device)
            stream = torch.cuda.Stream(device=self.model.device)
            start = perf_counter()
            with torch.cuda.stream(stream):
                decoder = None if self.backend.startswith("native") else StaticDecoder(
                    self.model, self.context, graph=self.backend != "static",
                    compensate_attention=self.backend == "graph-compensated")
                stream.synchronize()
            self._slots.append((stream, decoder))
            self.setup.append({"milliseconds": (perf_counter() - start) * 1000,
                               "allocated_bytes": torch.cuda.memory_allocated(self.model.device) - before,
                               "cache_bytes": decoder.cache_bytes if decoder else 0})

    def create_request(self, *, input_ids, max_new_tokens, temperature=0.0, request_id=None):
        if type(temperature) not in (int, float) or temperature != 0:
            raise ValueError("serving supports greedy generation with temperature 0")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        ids = tuple(input_ids) if isinstance(input_ids, (tuple, list)) else ()
        if not ids or any(type(token) is not int or not 0 <= token < self.model.config.vocab_size for token in ids):
            raise ValueError("input_ids must be a nonempty sequence of vocabulary IDs")
        if len(ids) + max_new_tokens > self.context:
            raise ValueError("prompt and requested output exceed maximum context")
        if request_id is not None and (not isinstance(request_id, str) or not request_id or len(request_id) > 128):
            raise ValueError("request_id must be a nonempty string up to 128 characters")
        return Request(ids, max_new_tokens, request_id or uuid4().hex)

    def submit(self, request, *, stream=False):
        return self._submit(request, stream=stream, fixed=False)

    def submit_fixed(self, request):
        """Benchmark-only fixed work. The serving API always stops at EOS."""
        return self._submit(request, stream=False, fixed=True)

    def generate(self, request):
        return self.submit(request).future.result()

    def _submit(self, request, *, stream, fixed):
        request = self.create_request(input_ids=request.input_ids, max_new_tokens=request.max_new_tokens,
                                      request_id=request.id)
        handle = Handle(request, stream=stream, fixed=fixed)
        with self._lock:
            if self._closed or self._failure:
                raise RuntimeError(self._failure or "engine is closed")
            if request.id in self._active:
                raise ValueError("request_id is already active")
            try:
                self._queue.put_nowait(handle)
            except Full as exc:
                raise BusyError("request queue is full") from exc
            self._active[request.id] = handle
        return handle

    def cancel(self, request_id):
        with self._lock:
            handle = self._active.get(request_id)
            if handle is None:
                return False
            handle.cancel()
            return True

    def health(self):
        with self._lock:
            return {"ready": not self._closed and self._failure is None,
                    "requested_backend": self.requested_backend, "backend": self.backend,
                    "fallback_reason": self.fallback_reason, "context": self.context,
                    "workspaces": len(self.setup), "pending": self._queue.qsize(), "active": len(self._active),
                    "error": self._failure}

    def _worker(self, index, stream, decoder):
        while (handle := self._queue.get()) is not _END:
            result = error = None
            try:
                with torch.inference_mode(), torch.cuda.stream(stream):
                    if self._failure:
                        raise RuntimeError(self._failure)
                    result = self._execute(handle, index, stream, decoder)
            except BaseException as exc:
                error = exc
            finally:
                try:
                    stream.synchronize()
                except RuntimeError as exc:
                    error = exc
                    with self._lock:
                        self._failure = f"CUDA workspace synchronization failed: {exc}"
                with self._lock:
                    del self._active[handle.request.id]
                handle._finish()
                if error is None:
                    handle.future.set_result(result)
                else:
                    handle.future.set_exception(error)

    def _execute(self, handle, index, stream, decoder):
        request = handle.request
        start = perf_counter()
        first = None
        tokens = []
        prefill_ms = None
        sync = submit = 0.0
        reason = "cancelled"
        if not handle._cancellation.is_set():
            ids = torch.tensor([request.input_ids], device=self.model.device)
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
            event_start.record(stream)
            entered = perf_counter()
            fresh = (self.model(input_ids=ids, use_cache=True, logits_to_keep=1) if self.backend == "native"
                     else prefill(self.model, ids))
            event_end.record(stream)
            token = fresh.logits[:, -1].argmax(dim=-1, keepdim=True)
            launched = perf_counter()
            current = token.item()
            now = perf_counter()
            submit += launched - entered
            sync += now - launched
            prefill_ms = event_start.elapsed_time(event_end)
            if not handle._cancellation.is_set():
                first = now
                tokens.append(current)
                handle._emit(current)
                reason = "eos" if not handle._fixed and current in self.eos else "length"
                if reason != "eos" and request.max_new_tokens > 1:
                    submit_delta, sync_delta, reason = self._continue(handle, decoder, fresh.past_key_values,
                                                                      ids.shape[1], token, tokens)
                    submit += submit_delta
                    sync += sync_delta
        waiting = perf_counter()
        stream.synchronize()
        sync += perf_counter() - waiting
        if handle._cancellation.is_set() and reason != "eos":
            reason = "cancelled"
        end = perf_counter()
        cancelled = (end - handle.cancelled_at) * 1000 if reason == "cancelled" and handle.cancelled_at else None
        return Response(request.id, tuple(tokens), reason, self.backend, index, (start-handle.submitted)*1000,
                        prefill_ms, (first-handle.submitted)*1000 if first is not None else None,
                        (end-first)*1000 if first is not None else 0.0, (end-handle.submitted)*1000,
                        submit*1000, sync*1000, cancelled)

    def _continue(self, handle, decoder, cache, length, token, tokens):
        started = perf_counter()
        if decoder:
            if self.debug_poison:
                for pair in decoder.kv:
                    for plane in pair:
                        plane[:, :, length:].fill_(float("nan"))
            decoder.initialize(cache, length, token)
        submit = perf_counter() - started
        sync = 0.0
        reason = "length"
        outputs = []
        steps = 0
        for _ in range(handle.request.max_new_tokens - 1):
            if handle._cancellation.is_set():
                reason = "cancelled"
                break
            start = perf_counter()
            if decoder:
                decoder.advance()
                token = decoder.token
            else:
                result = self.model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
                token = result.logits[:, -1].argmax(dim=-1, keepdim=True)
            steps += 1
            launched = perf_counter()
            submit += launched - start
            if handle._fixed:
                if decoder is None:
                    outputs.append(token)
                continue
            current = token.item()
            sync += perf_counter() - launched
            if handle._cancellation.is_set():
                reason = "cancelled"
                break
            tokens.append(current)
            handle._emit(current)
            if current in self.eos:
                reason = "eos"
                break
        if handle._fixed and steps:
            copied = perf_counter()
            values = decoder.outputs[length:length+steps] if decoder else torch.cat(outputs, dim=1)[0]
            tokens.extend(values.tolist())
            sync += perf_counter() - copied
        return submit, sync, reason

    def close(self, *, cancel=False):
        with self._close_lock:
            with self._lock:
                if self._closed:
                    return
                self._closed = True
                if cancel:
                    for handle in self._active.values():
                        handle.cancel()
            for _ in self._threads:
                self._queue.put(_END)
            for worker in self._threads:
                worker.join()
            self._threads.clear()
            self._slots.clear()
            self._scopes.close()

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close(cancel=error[0] is not None)
