"""Measure Ollama prefix-cache behavior on a resident model."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import secrets
import socket
from statistics import median
from time import perf_counter_ns
from urllib.error import HTTPError
from urllib.request import Request, urlopen


MODEL = "qwen3.5:4b"
BASE_URL = "http://127.0.0.1:11434"


@dataclass(frozen=True)
class Trial:
    name: str
    prompt: str
    expected: str
    num_predict: int
    followup: str | None = None
    followup_expected: str | None = None


def make_trials(run_id: str, index: int, records: int, seed: int) -> tuple[Trial, ...]:
    rng = random.Random(f"{seed}:{index}")
    namespaces = {
        label: sha256(f"{run_id}:{index}:{label}".encode()).hexdigest()[:16]
        for label in ("short", "long", "decode")
    }
    short_code = f"{rng.randrange(16**6):06X}"
    codes = [f"{rng.randrange(16**8):08X}" for _ in range(records)]
    rows = [f"Record {number:04d} maps to code {code}." for number, code in enumerate(codes)]
    targets = (records // 8, records // 2, records * 7 // 8)
    first = targets[index % len(targets)]
    second = targets[(index + 1) % len(targets)]
    table = "\n".join(rows)
    prefix = (
        f"{namespaces['long']}\nRegistry below. Use the record number to find its code. "
        f"Return the code verbatim with no explanation.\n\n{table}\n\n"
    )
    words = "amber blue coral dusk elm frost gold haze iris jade lake mint navy ochre pine rose".split()
    sequence = " ".join(rng.choices(words, k=48))

    return (
        Trial("short_extract", f"{namespaces['short']}\nReturn just the code: {short_code}", short_code, 24),
        Trial(
            "long_retrieval", f"{prefix}What is the code for record {first:04d}?",
            codes[first], 24,
            f"{prefix}Look up the code assigned to record {second:04d}.",
            codes[second],
        ),
        Trial(
            "decode_copy",
            f"{namespaces['decode']}\nCopy the following sequence verbatim. Output only the sequence.\n{sequence}",
            sequence, 96,
        ),
    )


class OllamaClient:
    def __init__(self, base_url: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(self, path: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(self.base_url + path, data, {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama returned HTTP {error.code} for {path}: {details}") from error
        if not isinstance(result, dict) or "error" in result:
            raise RuntimeError(f"Unexpected Ollama response for {path}: {result!r}")
        return result


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def _rate(tokens: int | None, duration_ns: int | None) -> float | None:
    return _ratio(None if tokens is None else tokens * 1_000_000_000, duration_ns)


def _cache_observation(prompt_count: int | None, cached_count: int | None) -> str:
    if not prompt_count or cached_count is None or not 0 <= cached_count <= prompt_count:
        return "unverified"
    if cached_count <= max(4, min(16, prompt_count // 5)):
        return "miss"
    if cached_count / prompt_count >= 0.7:
        return "hit"
    return "partial"


def _measure(
    client: OllamaClient,
    settings: dict,
    trial_index: int,
    workload: str,
    condition: str,
    prompt: str,
    expected: str,
    num_predict: int,
) -> dict:
    payload = {**settings, "prompt": prompt, "options": {**settings["options"], "num_predict": num_predict}}
    start = perf_counter_ns()
    raw = client.request("/api/generate", payload)
    wall_ns = perf_counter_ns() - start
    if raw.get("done") is not True or not isinstance(raw.get("response"), str):
        raise RuntimeError(f"Ollama returned an incomplete generation for {workload}/{condition}")

    result = dict(raw)
    # The deprecated array dominates report size. Its length retains useful context diagnostics.
    context = result.pop("context", None)
    prompt_count = raw.get("prompt_eval_count")
    cached_count = raw.get("prompt_eval_cached_count")
    cache = _cache_observation(prompt_count, cached_count)
    uncached_count = None if cache == "unverified" else prompt_count - cached_count
    return {
        "trial": trial_index,
        "workload": workload,
        "condition": condition,
        "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt_chars": len(prompt),
        "num_predict": num_predict,
        "expected": expected,
        "exact_match": raw["response"].strip() == expected,
        "observed_cache": cache,
        "uncached_prompt_tokens": uncached_count,
        "context_headroom": None if prompt_count is None else settings["options"]["num_ctx"] - prompt_count - num_predict,
        "context_token_count": len(context) if isinstance(context, list) else None,
        "wall_duration_ns": wall_ns,
        "uncached_prefill_tokens_per_second": _rate(uncached_count, raw.get("prompt_eval_duration")),
        "decode_tokens_per_second": _rate(raw.get("eval_count"), raw.get("eval_duration")),
        "server_response": result,
    }


def _median(values) -> float | None:
    available = [value for value in values if value is not None]
    return median(available) if available else None


def _summarize(samples: list[dict]) -> dict:
    by_workload = {}
    for sample in samples:
        by_workload.setdefault(sample["workload"], {}).setdefault(sample["condition"], []).append(sample)
    summary = {}
    for workload, conditions in by_workload.items():
        by_condition = {}
        for condition, rows in conditions.items():
            by_condition[condition] = {
                "samples": len(rows),
                "exact_matches": sum(row["exact_match"] for row in rows),
                "confirmed_hits": sum(row["observed_cache"] == "hit" for row in rows),
                "confirmed_misses": sum(row["observed_cache"] == "miss" for row in rows),
                "median_wall_ms": median(row["wall_duration_ns"] for row in rows) / 1_000_000,
                "median_prompt_eval_ns": _median(row["server_response"].get("prompt_eval_duration") for row in rows),
                "median_prompt_tokens": _median(row["server_response"].get("prompt_eval_count") for row in rows),
                "median_cached_prompt_tokens": _median(row["server_response"].get("prompt_eval_cached_count") for row in rows),
                "median_decode_tokens_per_second": _median(row["decode_tokens_per_second"] for row in rows),
            }

        misses = {row["trial"]: row for row in conditions["fresh_prefix"]}
        prefill_ratios = []
        wall_ratios = []
        for hit in conditions["identical_repeat"]:
            miss = misses[hit["trial"]]
            miss_raw = miss["server_response"]
            hit_raw = hit["server_response"]
            if (
                miss["observed_cache"] != "miss" or hit["observed_cache"] != "hit"
                or miss["prompt_sha256"] != hit["prompt_sha256"]
                or miss_raw.get("prompt_eval_count") != hit_raw.get("prompt_eval_count")
                or miss["context_headroom"] < 0 or hit["context_headroom"] < 0
            ):
                continue
            prefill_ratios.append(_ratio(miss_raw.get("prompt_eval_duration"), hit_raw.get("prompt_eval_duration")))
            if miss["exact_match"] and hit["exact_match"] and miss_raw.get("eval_count") == hit_raw.get("eval_count"):
                wall_ratios.append(miss["wall_duration_ns"] / hit["wall_duration_ns"])

        summary[workload] = {
            "conditions": by_condition,
            "verified_identical_prompt_pairs": len(prefill_ratios),
            "median_identical_prompt_prefill_speedup": _median(prefill_ratios),
            "median_identical_prompt_wall_speedup_with_exact_output": _median(wall_ratios),
        }
    return summary


def run_benchmark(
    client: OllamaClient, model: str, repetitions: int, long_records: int, num_ctx: int, seed: int,
    *, run_id: str | None = None,
) -> dict:
    if run_id is None:
        run_id = secrets.token_hex(8)
    started_at = datetime.now(timezone.utc).isoformat()
    version = client.request("/api/version")
    models = client.request("/api/tags")["models"]
    model_info = next((entry for entry in models if model in (entry.get("name"), entry.get("model"))), None)
    if model_info is None:
        raise RuntimeError(f"Model {model!r} is not listed by the Ollama server")

    settings = {
        "model": model,
        "think": False,
        "stream": False,
        "keep_alive": "5m",
        "options": {"num_ctx": num_ctx, "seed": seed, "temperature": 0},
    }
    warmup = _measure(client, settings, -1, "warmup", "unmeasured", f"Warmup {run_id}. Reply OK.", "OK", 16)
    resident = client.request("/api/ps").get("models", [])
    samples = []
    for index in range(repetitions):
        for trial in make_trials(run_id, index, long_records, seed):
            for condition in ("fresh_prefix", "identical_repeat"):
                samples.append(_measure(client, settings, index, trial.name, condition, trial.prompt, trial.expected, trial.num_predict))
            if trial.followup is not None:
                samples.append(_measure(
                    client, settings, index, trial.name, "shared_prefix_new_query",
                    trial.followup, trial.followup_expected, trial.num_predict,
                ))

    return {
        "schema_version": 1,
        "started_at_utc": started_at,
        "client_host": socket.gethostname(),
        "base_url": client.base_url,
        "ollama_version": version["version"],
        "model": model_info,
        "resident_after_warmup": resident,
        "run_id": run_id,
        "repetitions": repetitions,
        "long_records": long_records,
        "request_settings": settings,
        "warmup": warmup,
        "method": [
            "Sequential requests against the same resident model, without unloading or changing cache settings.",
            "Each workload uses a fresh namespace and then repeats the exact prompt. The order is fixed by the need to prime the cache.",
            "The shared-prefix request keeps the registry fixed and changes the question and expected code.",
            "Cache observations use the server's cached-token count. Small common template prefixes are allowed for misses. Missing telemetry is unverified.",
            "Paired wall speedups require identical prompts, confirmed cache states, correct outputs and equal generated token counts.",
            "Exact matching ignores leading and trailing whitespace only. These synthetic tasks are smoke checks for output quality.",
        ],
        "summary": _summarize(samples),
        "samples": samples,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--long-records", type=int, default=320)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", help="Reuse the same prompts against an isolated runner for a paired comparison.")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--output", type=Path, help="Write JSON to this file instead of stdout.")
    args = parser.parse_args(argv)
    if args.repetitions < 1 or args.long_records < 8 or args.num_ctx < 128 or args.timeout <= 0:
        parser.error("require positive repetitions and timeout, at least 8 records, and a context of at least 128 tokens")
    try:
        result = run_benchmark(
            OllamaClient(args.base_url, args.timeout), args.model, args.repetitions, args.long_records, args.num_ctx, args.seed,
            run_id=args.run_id,
        )
        report = json.dumps(result, indent=2, allow_nan=False)
        if args.output is None:
            print(report)
        else:
            args.output.write_text(report + "\n", encoding="utf-8")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Benchmark failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
