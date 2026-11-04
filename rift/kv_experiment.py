"""Compare Ollama f16 and q8_0 KV caches in isolated loopback servers."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from .benchmark import MODEL, OllamaClient, run_benchmark


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _wait_for_server(process: subprocess.Popen, client: OllamaClient) -> None:
    deadline = monotonic() + 30
    while process.poll() is None and monotonic() < deadline:
        try:
            if client.request("/api/version").get("version"):
                return
        except OSError:
            sleep(0.25)
    raise RuntimeError("isolated Ollama server did not start")


def _arm(
    executable: str, codec: str, run_id: str, context: int, repetitions: int, records: int
) -> dict:
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    env = dict(
        os.environ,
        OLLAMA_HOST=f"127.0.0.1:{port}",
        OLLAMA_FLASH_ATTENTION="1",
        OLLAMA_KV_CACHE_TYPE=codec,
        OLLAMA_NUM_PARALLEL="1",
        OLLAMA_DEBUG="1",
    )
    with TemporaryDirectory(prefix="rift-ollama-") as temporary:
        log_path = Path(temporary) / "runner.log"
        with log_path.open("wb") as log:
            process = subprocess.Popen(
                [executable, "serve"],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            started = False
            try:
                _wait_for_server(process, OllamaClient(url, 1))
                started = True
                report = run_benchmark(
                    OllamaClient(url, 180), MODEL, repetitions, records, context, 42, run_id=run_id
                )
            except (RuntimeError, OSError, ValueError) as error:
                tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-10:]
                raise RuntimeError(f"{codec} arm failed: {error}\n" + "\n".join(tail)) from error
            finally:
                if started and process.poll() is None:
                    try:
                        OllamaClient(url, 5).request(
                            "/api/generate", {"model": MODEL, "keep_alive": 0, "stream": False}
                        )
                    except (RuntimeError, OSError):
                        pass
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

        allocation = [
            line.strip()
            for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if re.search(
                r"^(llama_kv_cache:.*(?:size|type|buffer)|"
                r"llama_memory_hybrid:.*(?:size|type|buffer)|"
                r"llama_memory_recurrent:.*(?:size|type|buffer)|"
                r"llama_context:\s+flash_attn\s*=\s*(?:enabled|disabled))",
                line,
                re.IGNORECASE,
            )
        ]
        codecs = {
            pair
            for line in allocation
            for pair in re.findall(r"^llama_kv_cache:.*\bK \((\w+)\):.*\bV \((\w+)\):", line)
        }
        if codecs != {(codec, codec)}:
            raise RuntimeError(f"runner did not confirm K and V in {codec}: {sorted(codecs)}")
    return {"requested_kv_codec": codec, "runner_allocation_log": allocation, "benchmark": report}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--long-records", type=int, default=320)
    args = parser.parse_args()
    if args.context < 128 or args.repetitions < 1 or args.long_records < 8:
        parser.error("require at least 128 context tokens, 1 repetition, and 8 records")
    executable = shutil.which("ollama")
    if executable is None:
        parser.exit(1, "Ollama executable was not found on PATH.\n")

    run_id = secrets.token_hex(8)
    try:
        arms = [
            _arm(executable, codec, run_id, args.context, args.repetitions, args.long_records)
            for codec in ("f16", "q8_0")
        ]
        digests = {arm["benchmark"]["model"]["digest"] for arm in arms}
        if len(digests) != 1:
            raise RuntimeError("model digest changed between arms")
        prompt_hashes = [
            [sample["prompt_sha256"] for sample in arm["benchmark"]["samples"]]
            for arm in arms
        ]
        if prompt_hashes[0] != prompt_hashes[1]:
            raise RuntimeError("measured prompts differed between arms")
        result = {
            "schema_version": 1,
            "method": [
                "Serial, isolated processes on ephemeral loopback ports; the installed model is shared on disk.",
                "Both arms request Flash Attention and the same context, runner parallelism, prompts and seed.",
                "Arm order is fixed; compare allocation logs before treating the requested codec as active.",
                "Use steady-state observations rather than comparing process startup or model-load time.",
            ],
            "arms": arms,
        }
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"KV experiment failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
