"""Minimal ctypes binding for the pinned Windows llama.cpp b12119 C ABI."""

import ctypes as C
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


DLL_SHA = "6f473b9523715319ad4613eca7c72bf4b1983ebf20555de8ff0d1a02c0bfe3dc"
CUDA_DLL_SHA = "862951d9342112e6bc980a968bff8682d60bd95fe7fb7e2fa973cd34ab6b25c6"
CONTEXT = 16384
EOS_IDS = frozenset((151643, 151645))
_P, _I, _U, _F, _B, _S = C.c_void_p, C.c_int32, C.c_uint32, C.c_float, C.c_bool, C.c_size_t
_IP = C.POINTER(_I)
_FP = C.POINTER(_F)


def fields(names, dtype):
    return [(name, dtype) for name in names.split()]


class ModelParams(C.Structure):
    _fields_ = (fields("devices tensor_buft_overrides", _P)
                + fields("n_gpu_layers split_mode load_mode lazy_mode main_gpu", _I)
                + fields("tensor_split progress_callback progress_callback_user_data kv_overrides", _P)
                + fields("vocab_only check_tensors use_extra_bufts no_host no_alloc load_mtp", _B))


class ContextParams(C.Structure):
    _fields_ = (fields("n_ctx n_batch n_ubatch n_seq_max n_rs_seq n_outputs_max n_outputs_max_per_seq", _U)
                + fields("n_threads n_threads_batch ctx_type rope_scaling_type pooling_type attention_type flash_attn_type", _I)
                + fields("rope_freq_base rope_freq_scale yarn_ext_factor yarn_attn_factor yarn_beta_fast yarn_beta_slow", _F)
                + fields("yarn_orig_ctx", _U) + fields("defrag_thold", _F) + fields("cb_eval cb_eval_user_data", _P)
                + fields("type_k type_v", _I) + fields("moe_cache_size", _S)
                + fields("abort_callback abort_callback_data", _P)
                + fields("embeddings offload_kqv no_perf op_offload swa_full kv_unified", _B)
                + fields("samplers", _P) + fields("n_samplers", _S) + fields("ctx_other", _P))


class Batch(C.Structure):
    _fields_ = [("n_tokens", _I), ("token", _IP), ("embd", _FP), ("pos", _IP), ("n_seq_id", _IP),
                ("seq_id", C.POINTER(_IP)), ("logits", C.POINTER(C.c_int8))]


class Perf(C.Structure):
    _fields_ = (fields("t_start_ms t_load_ms t_p_eval_ms t_eval_ms", C.c_double)
                + fields("n_p_eval n_eval n_reused n_reallocs_same n_reallocs_diff", _I))


def bind(dll, name, result, *args):
    function = getattr(dll, name)
    function.restype = result
    function.argtypes = args
    return function


class NativeLlama:
    def __init__(self, binary_dir, model_path, *, cuda_dir=None, context=CONTEXT):
        binary_dir = Path(binary_dir).resolve()
        library = binary_dir / "llama.dll"
        cuda_library = binary_dir / "ggml-cuda.dll"
        for path, expected in ((library, DLL_SHA), (cuda_library, CUDA_DLL_SHA)):
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"C ABI binding requires the pinned b12119 {path.name}")
        self.dll_dirs = []
        self.model = self.ctx = self.sampler = None
        self.log = []
        self.capacity = context
        self.batch_size = 2048
        try:
            self.dll_dirs.append(os.add_dll_directory(str(binary_dir)))
            if cuda_dir:
                self.dll_dirs.append(os.add_dll_directory(str(Path(cuda_dir).resolve())))
            self.dll = C.CDLL(str(library))
            ggml = C.CDLL(str(binary_dir / "ggml.dll"))
            self.cuda_backend = C.CDLL(str(cuda_library))
            callback = C.CFUNCTYPE(None, C.c_int, C.c_char_p, _P)

            @callback
            def record(level, message, _):
                value = message.decode("utf-8", errors="replace")
                if level >= 2 and len(self.log) < 1000:
                    self.log.append(value)
                if level == 4:
                    print(value, file=sys.stderr, end="", flush=True)

            self.callback = record
            self._api("log_set", None, callback, _P)(record, None)
            bind(ggml, "ggml_backend_load_all_from_path", None, C.c_char_p)(os.fsencode(binary_dir))
            self._api("backend_init", None)()
            device = bind(ggml, "ggml_backend_dev_by_name", _P, C.c_char_p)(b"CUDA0")
            if not device:
                raise RuntimeError("llama.cpp CUDA backend failed to load: " + "".join(self.log))
            start = perf_counter()
            m = self._api("model_default_params", ModelParams)()
            devices = (_P * 2)(device, None)
            m.devices = C.cast(devices, _P)
            m.n_gpu_layers = 99
            self.model = self._api("model_load_from_file", _P, C.c_char_p, ModelParams)(os.fsencode(model_path), m)
            if not self.model:
                raise RuntimeError("could not load GGUF: " + "".join(self.log[-12:]))
            c = self._api("context_default_params", ContextParams)()
            c.n_ctx, c.n_batch, c.n_ubatch, c.n_seq_max = context, self.batch_size, 512, 1
            c.n_threads, c.n_threads_batch = 8, 8
            c.flash_attn_type, c.type_k, c.type_v = 1, 30, 30  # enabled, GGML BF16, GGML BF16
            c.no_perf = False
            self.ctx = self._api("init_from_model", _P, _P, ContextParams)(self.model, c)
            if not self.ctx:
                raise RuntimeError("could not initialize BF16 cache: " + "".join(self.log[-12:]))
            startup = "".join(self.log)
            if "CUDA0 model buffer" not in startup or "CUDA0 KV buffer" not in startup:
                raise RuntimeError("weights and KV cache must be resident on CUDA0: " + startup[-6000:])
            self.memory = self._api("get_memory", _P, _P)(self.ctx)
            self.vocab = self._api("model_get_vocab", _P, _P)(self.model)
            self.vocab_size = self._api("vocab_n_tokens", _I, _P)(self.vocab)
            self.sampler = self._api("sampler_init_greedy", _P)()
            self.batch = self._api("batch_init", Batch, _I, _I, _I)(self.batch_size, 0, 1)
            self.decode = self._api("decode", _I, _P, Batch)
            self.logits = self._api("get_logits_ith", _FP, _P, _I)
            self.sample = self._api("sampler_sample", _I, _P, _P, _I)
            self.sync = self._api("synchronize", None, _P)
            self.reset_perf = self._api("perf_context_reset", None, _P)
            self.perf = self._api("perf_context", Perf, _P)
            self.clear = self._api("memory_clear", None, _P, _B)
            self.position = 0
            self.setup_ms = (perf_counter() - start) * 1000
        except BaseException:
            self.close()
            raise

    def _api(self, name, result, *args):
        return bind(self.dll, "llama_" + name, result, *args)

    def close(self):
        if getattr(self, "batch", None) is not None:
            self._api("batch_free", None, Batch)(self.batch)
            self.batch = None
        for field, api in (("sampler", "sampler_free"), ("ctx", "free"), ("model", "model_free")):
            value = getattr(self, field, None)
            if value:
                self._api(api, None, _P)(value)
                setattr(self, field, None)
        if getattr(self, "callback", None):
            self._api("log_set", None, _P, _P)(None, None)
        for directory in self.dll_dirs:
            directory.close()
        self.dll_dirs.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def reset(self):
        self.sync(self.ctx)
        self.clear(self.memory, False)
        self.position = 0
        self.reset_perf(self.ctx)

    def _feed(self, tokens, *, output="last"):
        count = len(tokens)
        if not 0 < count <= self.batch_size or self.position + count > self.capacity:
            raise ValueError("token batch exceeds the native context or batch capacity")
        self.batch.n_tokens = count
        for i, token in enumerate(tokens):
            self.batch.token[i] = token
            self.batch.pos[i] = self.position + i
            self.batch.n_seq_id[i] = 1
            self.batch.seq_id[i][0] = 0
            self.batch.logits[i] = output == "all" or (output == "last" and i == count - 1)
        result = self.decode(self.ctx, self.batch)
        if result:
            raise RuntimeError(f"llama_decode returned {result} at position {self.position}")
        self.position += count

    def _prompt(self, prompt):
        for start in range(0, len(prompt), self.batch_size):
            end = min(start + self.batch_size, len(prompt))
            self._feed(prompt[start:end], output="last" if end == len(prompt) else "none")

    def _logits(self, index):
        address = self.logits(self.ctx, index)
        if not address:
            raise RuntimeError(f"no logits for batch row {index}")
        return np.ctypeslib.as_array(address, shape=(self.vocab_size,)).copy()

    def forced(self, prompt, reference):
        self.reset()
        self._prompt(prompt)
        rows = [self._logits(-1)]
        if len(reference) > 1:
            self._feed(reference[:-1], output="all")
            rows.extend(self._logits(i) for i in range(len(reference) - 1))
        return np.stack(rows)

    def request(self, prompt, cap, *, stop=True, split_sync=False):
        if not prompt or cap < 1 or len(prompt) + cap - 1 > self.capacity:
            raise ValueError("request exceeds native decode geometry")
        self.reset()
        begin = perf_counter()
        self._prompt(prompt)
        self.sync(self.ctx)
        prefill_end = perf_counter()
        output = []
        sampling = 0.0
        wait = 0.0
        for i in range(cap):
            started = perf_counter()
            if split_sync and i:
                self.sync(self.ctx)
                synced = perf_counter()
                wait += synced - started
                started = synced
            token = self.sample(self.sampler, self.ctx, -1)
            ended = perf_counter()
            sampling += ended - started
            output.append(token)
            if i == 0:
                first = ended
            if i + 1 == cap or (stop and token in EOS_IDS):
                break
            self._feed((token,))
        end = perf_counter()
        p = self.perf(self.ctx)
        return {"tokens": output, "prefill_ms": 1000 * (prefill_end - begin), "ttft_ms": 1000 * (first - begin),
                "decode_ms": 1000 * (end - first), "request_ms": 1000 * (end - begin),
                "sampling_wall_ms": 1000 * sampling, "cache_tokens": self.position,
                "explicit_decode_sync_ms": 1000 * wait if split_sync else None,
                "native_regions": {name: getattr(p, name) for name, _ in Perf._fields_}}


class NativeWorker:
    """Keep the pinned CUDA build and its OpenMP runtime outside the Torch process."""

    def __init__(self, binary_dir, model_path, *, cuda_dir, context=CONTEXT):
        self.directory = TemporaryDirectory(prefix="rift-llama-")
        self.logits = Path(self.directory.name) / "logits.npy"
        self.process = subprocess.Popen(
            [sys.executable, "-m", "rift.llama_native", str(binary_dir), str(model_path), str(cuda_dir),
             str(self.logits), str(context)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
             env={**os.environ, "PATH": os.pathsep.join((str(binary_dir), str(cuda_dir), os.environ.get("PATH", "")))},
        )
        try:
            self.setup_ms = self._receive()["setup_ms"]
        except BaseException:
            self.close()
            raise

    def _receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"llama.cpp worker exited before responding ({self.process.wait()})")
        return json.loads(line)

    def _call(self, operation, **kwargs):
        self.process.stdin.write(json.dumps([operation, kwargs]) + "\n")
        self.process.stdin.flush()
        try:
            return self._receive()
        except RuntimeError:
            prompt = kwargs.get("prompt", [])
            fingerprint = sha256(str(prompt).encode()).hexdigest()
            print(f"Native worker failed during {operation}, prompt_tokens={len(prompt)}, prompt_sha256={fingerprint}",
                  file=sys.stderr, flush=True)
            raise

    @property
    def log(self):
        return self._call("log")

    def request(self, prompt, cap, *, stop=True, split_sync=False):
        return self._call("request", prompt=prompt, cap=cap, stop=stop, split_sync=split_sync)

    def forced(self, prompt, reference):
        self._call("forced", prompt=prompt, reference=reference)
        return np.load(self.logits, allow_pickle=False)

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
        self.directory.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def serve(binary_dir, model_path, cuda_dir, logits_path, context=CONTEXT):
    with NativeLlama(binary_dir, model_path, cuda_dir=cuda_dir, context=int(context)) as engine:
        print(json.dumps({"setup_ms": engine.setup_ms}), flush=True)
        for line in sys.stdin:
            operation, kwargs = json.loads(line)
            if operation == "forced":
                np.save(logits_path, engine.forced(**kwargs), allow_pickle=False)
                result = None
            elif operation == "request":
                result = engine.request(**kwargs)
            elif operation == "log":
                result = engine.log
            else:
                raise ValueError(operation)
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    serve(*sys.argv[1:])
