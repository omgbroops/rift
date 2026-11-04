"""Reserve Phase VI data by source document before collecting model outputs."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import file_digest, sha256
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
from .reuse_experiment import REVISION, _tokenize


SEED = 61419
SPLITS = ("analysis", "calibration", "validation", "heldout")
DOC_COUNTS = (3, 3, 3, 24)
SYNTHETIC_COPIES = (1, 1, 1, 4)
DATASETS = ("qasper", "multifieldqa_en")


def digest(value):
    return sha256(value.encode()).hexdigest()


def synthetic_cases(split, count, seed):
    rng = random.Random(f"phase6/{split}/{seed}")
    for i, case in enumerate(synthetic("heldout", f"phase6/{split}/{seed}", count)):
        case_id = f"phase6/{split}/{case.kind}/{i // 8}"
        if case.kind == "factual":
            # A different factual source family from the earlier element-symbol prompts.
            facts = [("Jupiter", "Ganymede"), ("Saturn", "Titan"), ("Neptune", "Triton"),
                     ("Pluto", "Charon"), ("Uranus", "Titania"), ("Earth", "Moon"), ("Mars", "Phobos")]
            planet, moon = facts[sum(SYNTHETIC_COPIES[:SPLITS.index(split)]) + i // 8]
            yield Phase2Workload(case_id, "factual", f"Name the largest natural satellite of {planet}. "
                                 "Give only its common name in English.", moon, moon, 12)
        elif case.kind == "constraints":
            command = f"GO-{rng.randrange(100000, 999999)}"
            yield replace(case, case_id=case_id, prompt=case.prompt.rsplit("\n\n", 1)[0] +
                          f"\n\nOutput the following dispatch code exactly and nothing else: {command}",
                          expected=command, continuation=command)
        else:
            yield replace(case, case_id=case_id)


def build(model, archive, history, seed=SEED):
    with archive.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("expected the pinned LongBench archive")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=REVISION, local_files_only=True)
    history_text = "\n".join(path.read_text(encoding="utf-8")
                             for path in sorted(history.glob("sonion-qwen25-phase*.json"))
                             if path.name.startswith(tuple(f"sonion-qwen25-phase{i}" for i in (3, 4, 5))))
    used_ids = set(re.findall(r"(?:qasper|multifieldqa_en)/[0-9a-f]+", history_text))
    if not used_ids:
        raise ValueError("Phase III–V QA history is required to exclude previously seen documents")
    cases = {split: list(synthetic_cases(split, count, seed))
             for split, count in zip(SPLITS, SYNTHETIC_COPIES, strict=True)}
    source = {}
    with ZipFile(archive) as bundle:
        for dataset in DATASETS:
            with bundle.open(f"data/{dataset}.jsonl") as stream:
                for line in stream:
                    row = json.loads(line)
                    source[f"{dataset}/{row['_id']}"] = digest(row["context"])
    seen = {source[case] for case in used_ids if case in source}
    excluded = sorted(seen)
    for dataset in DATASETS:
        # Filter before document deduplication and selecting the deterministic slice.
        rows = build_qasper_workloads(
            archive, lambda prompt: _tokenize(tokenizer, prompt, "cpu").size(1), 8192, seed,
            sum(DOC_COUNTS), dataset=dataset, unique_documents=True, excluded_documents=seen,
            minimum_tokens=1600 if dataset == "multifieldqa_en" else 3200,
        )
        offset = 0
        for split, count in zip(SPLITS, DOC_COUNTS, strict=True):
            subset = rows[offset:offset + count]
            seen.update(source[case.case_id] for case in subset)
            cases[split].extend(subset)
            offset += count
    manifest = {"seed": seed, "archive_revision": ARCHIVE_REVISION, "archive_sha256": ARCHIVE_SHA,
                "historical_document_hashes": excluded, "splits": {}}
    for split, group in cases.items():
        manifest["splits"][split] = [
            {"id": case.case_id, "kind": case.kind, "tokens": _tokenize(tokenizer, case.prompt, "cpu").size(1),
             "prompt_sha256": digest(case.prompt), "reference_sha256": digest(case.continuation),
             "document_sha256": source.get(case.case_id)} for case in group
        ]
    hashes = [row["prompt_sha256"] for rows in manifest["splits"].values() for row in rows]
    if len(hashes) != len(set(hashes)):
        raise ValueError("duplicate Phase VI prompts")
    return tokenizer, cases, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--history", type=Path, default=Path("experiments"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, _, manifest = build(args.model, args.archive, args.history)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print({split: dict(Counter(row["id"].split("/")[0] for row in rows))
           for split, rows in manifest["splits"].items()})
