"""Reserve fresh Phase X cases and immutable batching/serving quality budgets.

No model forward pass is used to select this reservation. Public benchmark
graders are the unchanged Phase IX implementations. The larger output caps
are a new, pre-output Phase X protocol rather than a revision to old results.
"""

import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile

from transformers import AutoTokenizer

from .phase2_workloads import Phase2Workload
from .phase3_qasper import ARCHIVE_REVISION, QasperWorkload
from .phase5_analysis import ARCHIVE_SHA
from .phase5_workloads import synthetic
from .phase6_workloads import digest
from .phase7_workloads import request_ids
from .phase8_data import PRACTICAL, STRICT
from .phase8_eval_suite import save_gzip
from .phase8_quantize import hash_file
from .phase9_data import CodeCase, GSM_REV, GSM_SHA, HUMAN_REV, HUMAN_SHA, MathCase
from .reuse_experiment import REVISION, _tokenize


SEED = 101903
SPLITS = ("analysis", "development", "validation", "heldout")
HELDOUT_COUNT = 192
SHAPES = ((512, 128), (2048, 256), (4096, 128), (8192, 256),
          (512, 32), (512, 512), (512, 1024), (8192, 512), (8192, 32), (512, 256))
OUTPUT_CAPS = {"gsm8k": 768, "HumanEval": 512, "qasper": 48, "multifieldqa_en": 48,
               "coding": 32, "reasoning": 32, "constraints": 32, "retrieval": 32,
               "policy": 32, "factual": 16, "summary": 128, "long_form": 384}
REFERENCE_CAPS = {"gsm8k": 192, "HumanEval": 192, "summary": 96, "long_form": 96,
                  "other": 64}
PERFORMANCE = {"minimum_throughput_ratio": 1.10, "minimum_paired_lower_bound_exclusive": 1.05,
               "maximum_p95_latency_ratio": 1.10, "maximum_additional_request_failures": 0,
               "minimum_fresh_process_pairs": 3, "peak_torch_allocated_gib": 12.0,
               "peak_torch_reserved_gib": 13.0, "sampled_total_device_used_mib": 15800,
               "serving_context_per_slot": 9216, "quality_context_upper_bound": 16384,
               "precision": "bf16", "cache_precision": "bf16"}

FACTS = (("Germany", "Berlin"), ("Sweden", "Stockholm"), ("Denmark", "Copenhagen"),
         ("Switzerland", "Bern"), ("Belgium", "Brussels"), ("the Netherlands", "Amsterdam"),
         ("Australia", "Canberra"), ("New Zealand", "Wellington"), ("India", "New Delhi"),
         ("China", "Beijing"), ("Thailand", "Bangkok"), ("the Philippines", "Manila"),
         ("Malaysia", "Kuala Lumpur"), ("South Korea", "Seoul"), ("Morocco", "Rabat"),
         ("Egypt", "Cairo"), ("Algeria", "Algiers"), ("Czechia", "Prague"),
         ("Slovakia", "Bratislava"), ("Hungary", "Budapest"), ("Croatia", "Zagreb"),
         ("Slovenia", "Ljubljana"), ("Serbia", "Belgrade"), ("Romania", "Bucharest"),
         ("Bulgaria", "Sofia"), ("Estonia", "Tallinn"), ("Latvia", "Riga"),
         ("Lithuania", "Vilnius"), ("Iceland", "Reykjavik"), ("Turkey", "Ankara"))


def partition(records, counts):
    if len(counts) != len(SPLITS) or len(records) < sum(counts):
        raise ValueError("insufficient distinct records for Phase X splits")
    offset = 0
    for split, count in zip(SPLITS, counts, strict=True):
        yield split, records[offset:offset + count]
        offset += count


def historical_inputs(directory, previous):
    """Include old synthetic prompt fingerprints, not just LongBench sources."""
    prior = json.loads(previous.read_text(encoding="utf-8"))
    sources = set(prior["historical_document_hashes"])
    prompts, tokens, ids, files = set(), set(), set(), {}

    def walk(value):
        if isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key == "document_sha256" and item:
                    sources.add(item)
                elif key in ("prompt_sha256", "prompt_hash") and isinstance(item, str):
                    prompts.add(item)
                elif key in ("token_ids_sha256", "prompt_ids_sha256", "ids_sha256") and isinstance(item, str):
                    tokens.add(item)
                elif key in ("id", "case_id") and isinstance(item, str):
                    ids.add(item)
                elif key == "prompt" and isinstance(item, str):
                    prompts.add(digest(item))
                walk(item)

    candidates = sorted(set(directory.rglob("*.json")) | set(directory.rglob("*.json.gz")))
    for path in candidates:
        if "phase10" in str(path.relative_to(directory)).lower():
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            walk(json.load(stream))
        files[path.as_posix()] = hash_file(path)
    # Phase IX stores synthetic prompt hashes in this generic source column.
    for rows in prior["splits"].values():
        for row in rows:
            ids.add(row["id"])
            if row["document_sha256"]:
                sources.add(row["document_sha256"])
                if row["id"].startswith("phase9/"):
                    prompts.add(row["document_sha256"])
    return {"sources": sources, "prompts": prompts, "tokens": tokens, "ids": ids,
            "files": files}


def synthetic_cases(excluded_prompts=()):
    """New seed, new factual pool, and short objective code/ordering controls."""
    facts = iter((country, capital) for country, capital in FACTS
                 if digest(f"Give only the capital city of {country}.") not in excluded_prompts)
    for split in SPLITS:
        rng = random.Random(f"phase10/{split}/{SEED}")
        count = 13 if split == "heldout" else 1
        for case in synthetic("heldout", f"phase10/{split}/{SEED}", count):
            case = replace(case, case_id=case.case_id.replace("heldout/", f"phase10/{split}/", 1),
                           max_new_tokens=OUTPUT_CAPS[case.kind])
            if case.kind == "factual":
                country, capital = next(facts)
                case = replace(case, prompt=f"Give only the capital city of {country}.",
                               expected=capital, continuation=capital)
            elif case.kind == "coding":
                a, b, c = rng.sample(range(11, 99), 3)
                increment = rng.randrange(2, 16)
                code = (f"values = [{a}, {b}, {c}]\nshadow = values\nsnapshot = values.copy()\n"
                        f"shadow[1] += {increment}\nsnapshot.append(values[1])\n"
                        "print([sum(values), snapshot[-1], snapshot[0]])")
                answer = json.dumps([a+b+c+increment, b+increment, a])
                case = replace(case, prompt="What does this Python code print? Return only the JSON array.\n\n"
                               f"```python\n{code}\n```", expected=answer, continuation=answer, answer_format="json")
            elif case.kind == "reasoning":
                a, b, c, d = rng.sample(("Ava", "Leo", "Mira", "Omar", "Iris", "Nora", "Seth", "Zoe"), 4)
                question = (f"{c} finished after {b}. {a} finished before {b}. {d} finished after {c}. "
                            "The four finishes were distinct. Who finished second? Return only the name.")
                case = replace(case, prompt=question, expected=b, continuation=b)
            elif case.kind == "constraints":
                answer = f"RIFT-X-{rng.randrange(100000, 999999)}"
                case = replace(case, prompt=case.prompt.rsplit("\n\n", 1)[0] +
                               f"\n\nOutput this dispatch code exactly: {answer}", expected=answer, continuation=answer)
            yield split, case


def qa_pool(archive, dataset, token_count, excluded, maximum=15360):
    """Expose remaining source counts before applying the fixed quota policy."""
    with ZipFile(archive) as bundle, bundle.open(f"data/{dataset}.jsonl") as stream:
        rows = [json.loads(line) for line in stream]
    rows.sort(key=lambda row: digest(f"{SEED}:{row['_id']}"))
    documents = {digest(row["context"]) for row in rows}
    seen, cases, sources = set(excluded), [], {}
    for row in rows:
        source = digest(row["context"])
        if source in seen:
            continue
        noun = "research article" if dataset == "qasper" else "document"
        reference = "article" if dataset == "qasper" else "document"
        prompt = (f"Read the {noun} below. Answer from the {reference} in one short phrase or sentence. "
                  f"For yes/no questions reply yes or no. If the {reference} does not provide the answer, "
                  f"reply unanswerable.\n\n{row['context']}\n\nQuestion: {row['input']}")
        references = tuple(answer for answer in row["answers"] if answer.strip())
        if not references or not 512 <= token_count(prompt) <= maximum:
            continue
        case = QasperWorkload(f"{dataset}/{row['_id']}", "retrieval", prompt, references[0], references[0],
                             OUTPUT_CAPS[dataset], references=references)
        cases.append(case)
        sources[case.case_id] = source
        seen.add(source)
    return cases, sources, {"archive_unique_documents": len(documents),
                            "unseen_documents_before_length_filter": len(documents - set(excluded)),
                            "eligible_unseen_documents": len(cases), "maximum_prompt_tokens": maximum}


def reserve(args):
    for path, expected in ((args.archive, ARCHIVE_SHA), (args.gsm8k, GSM_SHA), (args.humaneval, HUMAN_SHA)):
        if hash_file(path) != expected:
            raise ValueError(f"source hash mismatch for {path.name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=REVISION, local_files_only=True)
    history = historical_inputs(args.history, args.previous)
    cases, sources = {split: [] for split in SPLITS}, {}
    for split, case in synthetic_cases(history["prompts"] | history["sources"]):
        cases[split].append(case)
        sources[case.case_id] = digest(case.prompt)

    limits = {}
    missing_qa = 0
    seen = set(history["sources"])
    for dataset in ("qasper", "multifieldqa_en"):
        pool, hashes, stats = qa_pool(args.archive, dataset, lambda text: _tokenize(tokenizer, text, "cpu").size(1), seen)
        final = min(16, len(pool)-3)
        if final < 4:
            raise ValueError(f"fewer than four untouched held-out documents available in {dataset}")
        missing_qa += 16-final
        counts = (1, 1, 1, final)
        for split, group in partition(pool, counts):
            cases[split].extend(group)
            sources.update({case.case_id: hashes[case.case_id] for case in group})
            seen.update(hashes[case.case_id] for case in group)
        limits[dataset] = {**stats, "selected_by_split": dict(zip(SPLITS, counts, strict=True))}

    math = [(i, json.loads(line)) for i, line in enumerate(args.gsm8k.read_text(encoding="utf-8").splitlines())]
    math = [(i, row) for i, row in math if f"gsm8k/test/{i}" not in history["ids"]
            and digest(row["question"]) not in history["sources"]]
    math.sort(key=lambda row: digest(f"{SEED}:gsm8k:{row[0]}"))
    for split, group in partition(math, (4, 4, 4, 32+missing_qa)):
        for index, row in group:
            name = f"gsm8k/test/{index}"
            answer = row["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            prompt = row["question"] + "\n\nShow your reasoning, then give the final number on a line starting with ####."
            continuation = re.sub(r"<<[^>]+>>", "", row["answer"])
            cases[split].append(MathCase(name, "reasoning", prompt, answer, continuation, OUTPUT_CAPS["gsm8k"]))
            sources[name] = digest(row["question"])
    with gzip.open(args.humaneval, "rt", encoding="utf-8") as stream:
        code = [json.loads(line) for line in stream if line.strip()]
    code = [row for row in code if row["task_id"] not in history["ids"]
            and digest(row["prompt"]) not in history["sources"]]
    code.sort(key=lambda row: digest(f"{SEED}:{row['task_id']}"))
    for split, group in partition(code, (4, 4, 4, 24)):
        for row in group:
            name = row["task_id"]
            prompt = ("Complete this Python function. Return the complete Python implementation, including its "
                      "signature and any imports. Do not include an explanation.\n\n" + row["prompt"])
            cases[split].append(CodeCase(name, "coding", prompt, None, row["prompt"]+row["canonical_solution"],
                                        OUTPUT_CAPS["HumanEval"], entry_point=row["entry_point"], tests=row["test"]))
            sources[name] = digest(row["prompt"])
    if len(cases["heldout"]) != HELDOUT_COUNT:
        raise ValueError("unexpected held-out count")
    if len(set(sources.values())) != len(sources) or set(sources.values()) & history["sources"]:
        raise ValueError("Phase X reservation repeats an old or cross-split source")

    manifest = {"phase": 10, "seed": SEED, "model_revision": REVISION,
                "archive_revision": ARCHIVE_REVISION, "archive_sha256": ARCHIVE_SHA,
                "gsm8k": {"revision": GSM_REV, "sha256": GSM_SHA},
                "humaneval": {"revision": HUMAN_REV, "sha256": HUMAN_SHA},
                "previous_manifest_sha256": hash_file(args.previous),
                "historical_document_hashes": sorted(history["sources"]),
                "historical_prompt_hashes": sorted(history["prompts"]),
                "historical_public_ids": sorted(name for name in history["ids"] if name.startswith(("gsm8k/", "HumanEval/"))),
                "historical_exclusion_sources": history["files"],
                "strict": STRICT, "practical": PRACTICAL, "performance_gates": PERFORMANCE,
                "output_caps": OUTPUT_CAPS, "forced_reference_caps": REFERENCE_CAPS,
                "qa_source_limits": limits,
                "qa_shortage_policy": "Reserve one eligible unseen document per auxiliary split, then up to sixteen held-out; replace unavailable held-out QA places with fresh GSM8K, without inspecting model outputs.",
                "grading_sources": {name: hash_file(Path(name)) for name in
                                    ("rift/phase9_data.py", "rift/phase9_code_grade.py", "rift/phase2_workloads.py", "rift/phase3_qasper.py")},
                "batch_qualification": {"captured_capacities": [1, 2, 4, 8], "active_counts": "every integer from one through captured capacity",
                    "companions": ["identical", "unrelated_short", "long_document"], "slot_positions": "first, last, and cyclic placements",
                    "dynamic_states": ["admission", "completion", "cancellation", "slot_reuse"]},
                "splits": {}, "requests": []}
    tokens = {}
    for split, group in cases.items():
        manifest["splits"][split] = []
        for case in group:
            prompt = _tokenize(tokenizer, case.prompt, "cpu")[0].tolist()
            family = case.case_id.split("/", 1)[0]
            limit = REFERENCE_CAPS.get(family, REFERENCE_CAPS.get(case.kind, REFERENCE_CAPS["other"]))
            refs = tokenizer.encode(case.continuation, add_special_tokens=False)[:limit]
            if digest(case.prompt) in history["prompts"] or digest(str(prompt)) in history["tokens"]:
                raise ValueError(f"previously evaluated prompt: {case.case_id}")
            if len(prompt) + max(case.max_new_tokens, len(refs)) > PERFORMANCE["quality_context_upper_bound"]:
                raise ValueError(f"quality context overflow: {case.case_id}")
            tokens[case.case_id] = {"prompt": prompt, "reference": refs}
            manifest["splits"][split].append({"id": case.case_id, "kind": case.kind, "tokens": len(prompt),
                "max_output": case.max_new_tokens, "document_sha256": sources[case.case_id],
                "prompt_sha256": digest(case.prompt), "reference_sha256": digest(case.continuation),
                "token_ids_sha256": digest(str(prompt)), "reference_ids_sha256": digest(str(refs))})
    for length, cap in SHAPES:
        key = f"fixed/{length}/{cap}"
        ids = request_ids(tokenizer, length, variation=SEED)[0].tolist()
        tokens[key] = {"prompt": ids}
        manifest["requests"].append({"id": key, "input_tokens": length, "output_tokens": cap,
                                     "token_ids_sha256": digest(str(ids))})
    return tokenizer, cases, tokens, manifest


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    for key in ("model", "archive", "gsm8k", "humaneval"):
        parser.add_argument(f"--{key}", required=True, type=str if key == "model" else Path)
    parser.add_argument("--history", type=Path, default=Path("experiments"))
    parser.add_argument("--previous", type=Path, default=Path("experiments/sonion-phase9-splits-v2.json"))
    parser.add_argument("--manifest", type=Path, default=Path("experiments/sonion-phase10-splits.json"))
    return parser


def frozen(args):
    tokenizer, cases, tokens, manifest = reserve(args)
    if manifest != json.loads(args.manifest.read_text(encoding="utf-8")):
        raise ValueError("Phase X inputs differ from the frozen reservation")
    return tokenizer, cases, tokens


def write_manifest(path, manifest):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("refusing to rewrite the Phase X reservation")
    else:
        path.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8", newline="\r\n")


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--token-output", type=Path, required=True)
    args = parser.parse_args()
    _, _, tokens, manifest = reserve(args)
    write_manifest(args.manifest, manifest)
    save_gzip(args.token_output, tokens)
    print({split: len(rows) for split, rows in manifest["splits"].items()}, flush=True)
    print(manifest["qa_source_limits"], flush=True)
