"""Time and score a standalone llama.cpp CUDA server on exact token IDs."""

from contextlib import contextmanager
from hashlib import file_digest
import json
from pathlib import Path
import random
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from urllib.error import URLError

from .phase5_analysis import domain
from .phase6_dense import save
from .phase7_serving import http, read
from .phase7_workloads import SEED, SHAPES, arguments, frozen_workloads, request_ids
from .reuse_experiment import _tokenize


def gpu_memory_mib():
    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True)
    return int(result.stdout.splitlines()[0])


@contextmanager
def server(binary, gguf, cache_type, *, audit=False, extra_flags=()):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    version = subprocess.run([str(binary), "--version"], capture_output=True, text=True, check=True)
    command = [str(binary), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), "-ngl", "99",
               "-c", "16384", "-np", "1", "-fa", "on", "-ctk", cache_type, "-ctv", cache_type,
               "--no-cache-prompt"]
    command += extra_flags
    if audit:
        command += ["--log-verbosity", "5"]
        start_memory = gpu_memory_mib()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "llama.log"
        with path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                start = perf_counter()
                while perf_counter() - start < 120:
                    if process.poll() is not None:
                        raise RuntimeError(path.read_text(encoding="utf-8", errors="replace")[-5000:])
                    try:
                        if read(base, "/health").get("status") == "ok":
                            break
                    except URLError:
                        sleep(.2)
                else:
                    raise RuntimeError("llama.cpp server failed to become ready")
                info = {"version": (version.stdout + version.stderr).strip(), "flags": command[3:], "pid": process.pid,
                        "startup_ms": (perf_counter() - start) * 1000}
                if audit:
                    info["device_memory_before_mib"] = start_memory
                    info["device_memory_ready_mib"] = gpu_memory_mib()
                startup = path.read_text(encoding="utf-8", errors="replace").splitlines()
                info["device_log"] = [line for line in startup if any(
                    keyword in line.lower() for keyword in ("cuda", "kv buffer", "offloaded", "flash_attn", "file type"))]
                yield base, info
            finally:
                process.terminate()
                process.wait(timeout=20)


def completion(base, ids, limit, *, stop, streaming):
    payload = {"prompt": ids, "n_predict": limit, "ignore_eos": not stop, "stream": streaming,
               "temperature": 0, "seed": SEED, "cache_prompt": False, "return_tokens": True}
    if not streaming:
        return read(base, "/completion", payload)
    start = perf_counter()
    first = None
    final = None
    chunks, generated = [], []
    with http(base, "/completion", payload) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            row = json.loads(line[6:])
            if row.get("stop"):
                final = row
                break
            if first is None and (row.get("tokens") or row.get("content")):
                first = perf_counter()
            chunks.append(row.get("content", ""))
            generated.extend(row.get("tokens", []))
    if first is None or final is None:
        raise RuntimeError("llama.cpp returned an incomplete response")
    return {"wall_ms": (perf_counter() - start) * 1000, "ttft_ms": (first - start) * 1000,
            "text": "".join(chunks), "tokens": generated, "final": final}


def run(args):
    tokenizer, splits = frozen_workloads(args)
    report = {"cache_type": args.cache_type, "rows": [], "quality": []}
    with args.gguf.open("rb") as stream:
        report["model_sha256"] = file_digest(stream, "sha256").hexdigest()
    with server(args.binary, args.gguf, args.cache_type, audit=args.audit_only) as (base, info):
        report["server"] = info
        if args.audit_only:
            ids = request_ids(tokenizer, 8192)[0].tolist()
            row = completion(base, ids, 8, stop=False, streaming=False)
            info["device_memory_after_request_mib"] = gpu_memory_mib()
            report["audit_timings"] = row["timings"]
            return report
        shapes = list(SHAPES) + [(512, k) for k in (32, 256, 512)]
        rng = random.Random(SEED)
        for repetition in range(-1, args.repeats):
            rng.shuffle(shapes)
            for length, cap in shapes:
                ids = request_ids(tokenizer, length)[0].tolist()
                row = completion(base, ids, cap if repetition >= 0 else min(cap, 8), stop=False, streaming=True)
                timings = row["final"]["timings"]
                if timings["prompt_n"] != length:
                    raise RuntimeError(f"unexpected prompt reuse or token count: {timings}")
                if repetition >= 0:
                    if timings["predicted_n"] != cap:
                        raise RuntimeError(f"expected fixed output length: {timings}")
                    report["rows"].append({"shape": [length, cap], "repetition": repetition, **row})
                    print(length, cap, timings["predicted_per_second"], flush=True)
        for case in splits["heldout"]:
            ids = _tokenize(tokenizer, case.prompt, "cpu")[0].tolist()
            row = completion(base, ids, min(case.max_new_tokens, 28), stop=True, streaming=False)
            text = row["content"].strip()
            score = case.score(text)
            if case.kind == "retrieval" and case.case_id.startswith("phase7/"):
                score["contains_reference"] = case.expected.casefold() in text.casefold()
            report["quality"].append({"id": case.case_id, "domain": domain(case), "tokens": row.get("tokens", []),
                                      "answer": text, "score": score, "timings": row["timings"]})
    return report


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--cache-type", default="bf16")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, run(args))
