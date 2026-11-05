"""Reserve source-disjoint Phase IX data before either track selects a policy."""

import argparse
from dataclasses import dataclass, replace
from decimal import Decimal
import gzip
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile

from transformers import AutoTokenizer

from .phase2_workloads import Phase2Workload
from .phase3_qasper import ARCHIVE_REVISION, build_qasper_workloads
from .phase5_analysis import ARCHIVE_SHA
from .phase5_workloads import synthetic
from .phase6_workloads import digest
from .phase7_workloads import request_ids
from .phase8_data import PRACTICAL, STRICT
from .phase8_eval_suite import save_gzip
from .phase8_quantize import hash_file
from .reuse_experiment import REVISION, _tokenize


SEED = 97153
SPLITS = ("training", "calibration", "development", "validation", "heldout")
SHAPES = ((512, 128), (2048, 256), (4096, 128), (8192, 256),
          (512, 32), (512, 512), (512, 1024), (8192, 512))
GSM_REV = "3101c7d5072418e28b9008a6636bde82a006892c"
HUMAN_REV = "b9453e8f1865df0a0057a1383767caa400acfbcf"
GSM_SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
HUMAN_SHA = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"


@dataclass(frozen=True)
class MathCase(Phase2Workload):
    def score(self, output):
        lines = output.strip().splitlines()
        candidate = lines[-1].replace(",", "") if lines else ""
        answer = re.search(r"(?:####\s*|^)(-?\d+(?:\.\d+)?)[.!]?$", candidate.strip())
        marked = re.findall(r"####\s*(?:\\?\$\s*)?(-?\d+(?:\.\d+)?)", output.replace(",", ""))
        number = answer[1] if answer else None
        if marked:
            number = marked[-1]
        return {"exact_match": number is not None and Decimal(number) == Decimal(self.expected), "completed": number is not None,
                "final_line_format": bool(answer)}


@dataclass(frozen=True)
class CodeCase(Phase2Workload):
    entry_point: str = ""
    tests: str = ""

    def score(self, output):
        from .phase9_code_grade import grade
        return grade(output, self.tests, self.entry_point)


def batches(records, counts):
    first = 0
    for split, count in zip(SPLITS, counts, strict=True):
        yield split, records[first:first + count]
        first += count
    if len(records) < first:
        raise ValueError("insufficient distinct cases for Phase IX splits")


def reserve(args):
    checks = ((args.archive, ARCHIVE_SHA), (args.gsm8k, GSM_SHA), (args.humaneval, HUMAN_SHA))
    for path, expected in checks:
        if hash_file(path) != expected:
            raise ValueError(f"source hash mismatch for {path.name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=REVISION, local_files_only=True)
    history = json.loads(args.previous.read_text(encoding="utf-8"))
    excluded = set(history["historical_document_hashes"])
    excluded.update(r["document_sha256"] for group in history["splits"].values()
                    for r in group if r["document_sha256"])
    sources, cases = {}, {key: [] for key in SPLITS}
    cities = iter((("France", "Paris"), ("Japan", "Tokyo"), ("Ireland", "Dublin"), ("Poland", "Warsaw"),
                   ("Spain", "Madrid"), ("Italy", "Rome"), ("Finland", "Helsinki"), ("Canada", "Ottawa"),
                   ("Mexico", "Mexico City"), ("Brazil", "Brasilia")))
    for split in SPLITS:
        rng = random.Random(f"phase9/{split}/{SEED}")
        for case in synthetic("heldout", f"phase9/{split}/{SEED}", 6 if split == "heldout" else 1):
            case = replace(case, case_id=case.case_id.replace("heldout/", f"phase9/{split}/", 1))
            if case.kind == "factual":
                country, capital = next(cities)
                case = replace(case, prompt=f"Give only the capital city of {country}.",
                               expected=capital, continuation=capital)
            elif case.kind == "reasoning":
                a, b, c, d = rng.sample(("Ava", "Leo", "Mira", "Omar", "Iris", "Nora", "Seth", "Zoe"), 4)
                question = (f"{c} finished after {b}. {a} finished before {b}. {d} finished after {c}. "
                            "The four finishes were distinct. Who finished second? Return only the name.")
                case = replace(case, prompt=question, expected=b, continuation=b)
            elif case.kind == "constraints":
                answer = f"RIFT-{rng.randrange(100000, 999999)}"
                prompt = case.prompt.rsplit("\n\n", 1)[0] + f"\n\nOutput this dispatch code exactly: {answer}"
                case = replace(case, prompt=prompt, expected=answer, continuation=answer)
            cases[split].append(case)
            sources[case.case_id] = digest(case.prompt)
    seen = set(excluded)
    for dataset, counts, maximum in (("qasper", (2, 2, 2, 2, 16), 8192),
                                     ("multifieldqa_en", (2, 2, 2, 2, 10), 15000)):
        with ZipFile(args.archive) as archive, archive.open(f"data/{dataset}.jsonl") as stream:
            docs = {f"{dataset}/{row['_id']}": digest(row["context"]) for line in stream if (row := json.loads(line))}
        pool = build_qasper_workloads(args.archive, lambda p: _tokenize(tokenizer, p, "cpu").size(1),
                                      maximum, SEED, sum(counts), dataset=dataset, unique_documents=True,
                                      excluded_documents=seen, minimum_tokens=512)
        for split, group in batches(pool, counts):
            cases[split].extend(group)
            sources.update({c.case_id: docs[c.case_id] for c in group})
            seen.update(docs[c.case_id] for c in group)
    math = list(enumerate(json.loads(line) for line in args.gsm8k.read_text(encoding="utf-8").splitlines()))
    math.sort(key=lambda row: digest(f"{SEED}:gsm8k:{row[0]}"))
    for split, group in batches(math, (5, 5, 5, 5, 24)):
        for index, row in group:
            name = f"gsm8k/test/{index}"
            answer = row["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            prompt = row["question"] + "\n\nShow your reasoning, then give the final number on a line starting with ####."
            continuation = re.sub(r"<<[^>]+>>", "", row["answer"])
            cases[split].append(MathCase(name, "reasoning", prompt, answer, continuation, 512))
            sources[name] = digest(row["question"])
    with gzip.open(args.humaneval, "rt", encoding="utf-8") as stream:
        code = [json.loads(line) for line in stream if line.strip()]
    code.sort(key=lambda row: digest(f"{SEED}:{row['task_id']}"))
    for split, group in batches(code, (4, 4, 4, 4, 22)):
        for row in group:
            name = row["task_id"]
            prompt = ("Complete this Python function. Return the complete Python implementation, including its "
                      "signature and any imports. Do not include an explanation.\n\n" + row["prompt"])
            cases[split].append(CodeCase(name, "coding", prompt, None, row["prompt"] + row["canonical_solution"], 192,
                                         entry_point=row["entry_point"], tests=row["test"]))
            sources[name] = digest(row["prompt"])
    if len(set(sources.values())) != len(sources) or set(sources.values()) & excluded:
        raise ValueError("Phase IX reservation repeats a source")

    manifest = {"seed": SEED, "model_revision": REVISION, "archive_revision": ARCHIVE_REVISION,
                "archive_sha256": ARCHIVE_SHA, "gsm8k": {"revision": GSM_REV, "sha256": GSM_SHA},
                "humaneval": {"revision": HUMAN_REV, "sha256": HUMAN_SHA},
                "historical_document_hashes": sorted(excluded), "strict": STRICT, "practical": PRACTICAL,
                "splits": {}, "requests": []}
    tokens = {}
    for split, group in cases.items():
        manifest["splits"][split] = []
        for case in group:
            prompt = _tokenize(tokenizer, case.prompt, "cpu")[0].tolist()
            limit = 96 if isinstance(case, (CodeCase, MathCase)) else 32
            reference = tokenizer.encode(case.continuation, add_special_tokens=False)[:limit]
            tokens[case.case_id] = {"prompt": prompt, "reference": reference}
            manifest["splits"][split].append({"id": case.case_id, "kind": case.kind, "tokens": len(prompt),
                "max_output": case.max_new_tokens, "document_sha256": sources[case.case_id],
                "token_ids_sha256": digest(str(prompt)), "reference_ids_sha256": digest(str(reference))})
    for length, cap in SHAPES:
        key = f"fixed/{length}/{cap}"
        ids = request_ids(tokenizer, length, variation=SEED)[0].tolist()
        tokens[key] = {"prompt": ids}
        manifest["requests"].append({"id": key, "input_tokens": length, "output_tokens": cap,
                                     "token_ids_sha256": digest(str(ids))})
    return tokenizer, cases, tokens, manifest


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--gsm8k", type=Path, required=True)
    parser.add_argument("--humaneval", type=Path, required=True)
    parser.add_argument("--previous", type=Path, default=Path("experiments/sonion-phase8-splits.json"))
    parser.add_argument("--manifest", type=Path, default=Path("experiments/sonion-phase9-splits-v2.json"))
    return parser


def frozen(args):
    tokenizer, cases, tokens, manifest = reserve(args)
    if manifest != json.loads(args.manifest.read_text(encoding="utf-8")):
        raise ValueError("Phase IX inputs differ from the reservation")
    return tokenizer, cases, tokens


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--token-output", type=Path, required=True)
    args = parser.parse_args()
    _, _, tokens, manifest = reserve(args)
    if args.manifest.exists():
        if json.loads(args.manifest.read_text(encoding="utf-8")) != manifest:
            raise ValueError("refusing to rewrite the Phase IX reservation")
    else:
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    save_gzip(args.token_output, tokens)
    print({key: len(rows) for key, rows in manifest["splits"].items()})
