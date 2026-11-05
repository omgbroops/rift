"""Practical Q4_K_M control through the installed Ollama CUDA server."""

import argparse
import json
from pathlib import Path
import random
from time import perf_counter
from urllib.request import Request, urlopen

from transformers import AutoTokenizer

from .phase5_analysis import domain
from .phase6_dense import save
from .phase7_workloads import SEED, SHAPES, frozen_workloads, request_ids
from .reuse_experiment import _tokenize


def http(base, path, payload=None):
    request = Request(base + path, data=None if payload is None else json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    return urlopen(request, timeout=180)


def read(base, path, payload=None):
    with http(base, path, payload) as response:
        return json.load(response)


def run(args):
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    target = args.tag
    if any(model["name"] == target for model in read(args.url, "/api/ps")["models"]):
        raise RuntimeError("serving benchmark requires an idle test model to enforce fresh requests")
    show = read(args.url, "/api/show", {"model": target})
    tags = read(args.url, "/api/tags")["models"]
    tag = next(row for row in tags if row["name"] == target)
    report = {"server": read(args.url, "/api/version"), "model": tag, "details": show["details"],
              "options": {"num_ctx": 12288, "num_gpu": 999, "temperature": 0, "seed": SEED}, "rows": []}
    if args.archive:
        tok, splits = frozen_workloads(args)
        report["options"]["num_ctx"] = 16384
        try:
            for case in splits["heldout"]:
                ids = _tokenize(tok, case.prompt, "cpu")[0]
                prompt = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                payload = {"model": target, "raw": True, "prompt": prompt, "stream": False, "keep_alive": "2m",
                           "options": {**report["options"], "num_predict": min(28, case.max_new_tokens)}}
                result = read(args.url, "/api/generate", payload)
                answer = result["response"].strip()
                score = case.score(answer)
                if case.kind == "retrieval" and case.case_id.startswith("phase7/"):
                    score["contains_reference"] = case.expected.casefold() in answer.casefold()
                report["rows"].append({"id": case.case_id, "domain": domain(case), "tokens": ids.numel(),
                                       "answer": answer, "score": score, "reported": result})
        finally:
            read(args.url, "/api/generate", {"model": target, "keep_alive": 0, "stream": False})
        return report
    rng = random.Random(SEED)
    order = list(SHAPES)
    for repetition in range(args.repeats):
        rng.shuffle(order)
        for length, limit in order:
            ids = request_ids(tok, length)[0].tolist()
            prompt = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            options = {**report["options"], "num_predict": limit}
            common = {"model": target, "raw": True, "keep_alive": "2m"}
            try:
                # Fresh runner per measured prompt. Warmup uses a different initial token.
                read(args.url, "/api/generate", {**common, "prompt": "Abracadabra, one word:", "stream": False,
                                                 "options": {**options, "num_predict": 1}})
                begin = perf_counter()
                first = None
                chunks = []
                with http(args.url, "/api/generate", {**common, "prompt": prompt, "stream": True,
                                                      "options": options}) as response:
                    for line in response:
                        result = json.loads(line)
                        if result.get("response"):
                            if first is None:
                                first = perf_counter()
                            chunks.append(result["response"])
                        if result.get("done"):
                            break
                end = perf_counter()
                details = next(row for row in read(args.url, "/api/ps")["models"] if row["name"] == target)
                report["rows"].append({"shape": [length, limit], "repetition": repetition, "options": options,
                                       "wall_ms": 1000 * (end - begin), "first_text_ms": 1000 * (first - begin)
                                       if first is not None else None, "reported": result,
                                       "gpu_bytes": details["size_vram"], "runner_bytes": details["size"],
                                       "output": "".join(chunks)})
                print(length, result.get("prompt_eval_count"), result.get("eval_count"), flush=True)
            finally:
                read(args.url, "/api/generate", {"model": target, "keep_alive": 0, "stream": False})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tag", default="qwen2.5:3b")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--archive", type=Path, help="score the reserved quality split instead of fixed-work timing")
    parser.add_argument("--prior", type=Path, default=Path("experiments/sonion-phase6-splits.json"))
    parser.add_argument("--manifest", type=Path, default=Path("experiments/sonion-phase7-splits.json"))
    args = parser.parse_args()
    save(args.output, run(args))
