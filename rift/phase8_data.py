"""Freeze Phase VIII source-disjoint splits and exact tokenized inputs."""

import argparse
from dataclasses import replace
import gzip
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile

from transformers import AutoTokenizer

from .phase3_qasper import ARCHIVE_REVISION, build_qasper_workloads
from .phase5_analysis import ARCHIVE_SHA
from .phase6_workloads import digest, synthetic_cases
from .phase7_workloads import request_ids
from .reuse_experiment import REVISION, _tokenize


SEED = 83197
SPLITS = ("analysis", "calibration", "development", "validation", "heldout")
STRICT = {"forced_kl": 0.015, "nll_delta": 0.05}
PRACTICAL = {"forced_kl": 0.08, "nll_delta": 0.25, "max_mean_domain_f1_drop": 0.05,
             "lost_designated_correct": 0}
SHAPES = ((512, 128), (2048, 256), (4096, 128), (8192, 256),
          (512, 32), (512, 256), (512, 512), (512, 1024))


def build(model, archive, previous):
    with archive.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("LongBench archive differs from the pinned revision")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=REVISION, local_files_only=True)
    history = json.loads(previous.read_text(encoding="utf-8"))
    excluded = set(history["historical_document_hashes"])
    excluded.update(row["document_sha256"] for rows in history["splits"].values()
                    for row in rows if row["document_sha256"])
    source = {}
    with ZipFile(archive) as bundle:
        for dataset in ("qasper", "multifieldqa_en"):
            with bundle.open(f"data/{dataset}.jsonl") as stream:
                for line in stream:
                    row = json.loads(line)
                    source[f"{dataset}/{row['_id']}"] = digest(row["context"])
    cases = {}
    places = iter((("Peru", "Lima"), ("Kenya", "Nairobi"), ("Norway", "Oslo"), ("Vietnam", "Hanoi"),
                   ("Greece", "Athens"), ("Portugal", "Lisbon"), ("Chile", "Santiago"),
                   ("Austria", "Vienna")))
    for split in SPLITS:
        group = []
        for case in synthetic_cases("heldout", 4 if split == "heldout" else 1, f"phase8/{split}/{SEED}"):
            case = replace(case, case_id=case.case_id.replace("phase6/heldout", f"phase8/{split}"))
            if case.kind == "factual":
                place, answer = next(places)
                case = replace(case, prompt=f"Give only the capital city of {place}.",
                               expected=answer, continuation=answer)
            group.append(case)
        cases[split] = group
    seen = set(excluded)
    for dataset, counts, maximum in (("qasper", (2, 2, 2, 2, 10), 8192),
                                      ("multifieldqa_en", (1, 1, 1, 1, 6), 15360)):
        pool = build_qasper_workloads(archive, lambda p: _tokenize(tokenizer, p, "cpu").size(1),
                                       maximum, SEED, sum(counts), dataset=dataset, unique_documents=True,
                                       excluded_documents=seen, minimum_tokens=512)
        begin = 0
        for split, count in zip(SPLITS, counts, strict=True):
            subset = pool[begin:begin+count]
            cases[split].extend(subset)
            seen.update(source[case.case_id] for case in subset)
            begin += count
    tokenized = {}
    manifest = {"seed": SEED, "model_revision": REVISION, "archive_revision": ARCHIVE_REVISION,
                "archive_sha256": ARCHIVE_SHA, "historical_document_hashes": sorted(excluded),
                "strict": STRICT, "practical": PRACTICAL, "splits": {}, "requests": []}
    for split, group in cases.items():
        manifest["splits"][split] = []
        for case in group:
            prompt = _tokenize(tokenizer, case.prompt, "cpu")[0].tolist()
            ref = tokenizer.encode(case.continuation, add_special_tokens=False)[:32]
            tokenized[case.case_id] = {"prompt": prompt, "reference": ref}
            manifest["splits"][split].append({"id": case.case_id, "tokens": len(prompt), "kind": case.kind,
                                             "document_sha256": source.get(case.case_id),
                                             "token_ids_sha256": digest(str(prompt)), "reference_ids_sha256": digest(str(ref))})
    for length, cap in SHAPES:
        ids = request_ids(tokenizer, length, variation=SEED)[0].tolist()
        key = f"fixed/{length}/{cap}"
        tokenized[key] = {"prompt": ids}
        manifest["requests"].append({"id": key, "input_tokens": length, "output_tokens": cap,
                                     "token_ids_sha256": digest(str(ids))})
    return tokenizer, cases, manifest, tokenized


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", required=True)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--previous", type=Path, default=Path("experiments/sonion-phase7-splits.json"))
    parser.add_argument("--manifest", type=Path, default=Path("experiments/sonion-phase8-splits.json"))
    return parser


def frozen(args):
    tokenizer, cases, manifest, tokens = build(args.model, args.archive, args.previous)
    if manifest != json.loads(args.manifest.read_text(encoding="utf-8")):
        raise ValueError("Phase VIII reservation differs from the frozen manifest")
    return tokenizer, cases, tokens


def main():
    parser = arguments(__doc__)
    parser.add_argument("--token-output", required=True, type=Path)
    parser.add_argument("--calibration-output", required=True, type=Path)
    args = parser.parse_args()
    tokenizer, cases, manifest, tokens = build(args.model, args.archive, args.previous)
    corpus = "\n\n".join(tokenizer.decode(tokens[case.case_id]["prompt"], skip_special_tokens=False,
                                           clean_up_tokenization_spaces=False) + "\n" + case.continuation
                          for case in cases["calibration"])
    args.calibration_output.write_bytes(corpus.encode("utf-8"))
    with gzip.open(args.token_output, "wt", encoding="utf-8") as stream:
        json.dump(tokens, stream, separators=(",", ":"))
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print({split: len(group) for split, group in cases.items()})


if __name__ == "__main__":
    main()
