"""Freeze new document-disjoint Phase VII data and fixed-work request shapes."""

import argparse
from dataclasses import replace
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile

from transformers import AutoTokenizer

from .phase2_workloads import _document
from .phase3_qasper import ARCHIVE_REVISION, build_qasper_workloads
from .phase5_analysis import ARCHIVE_SHA
from .phase6_workloads import digest, synthetic_cases
from .reuse_experiment import REVISION, _tokenize


SEED = 72167
SHAPES = ((512, 128), (2048, 256), (4096, 128), (8192, 256))


def workloads(model, archive, prior):
    with archive.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("expected the pinned LongBench archive")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=REVISION, local_files_only=True)
    history = json.loads(prior.read_text(encoding="utf-8"))
    excluded = set(history["historical_document_hashes"])
    excluded.update(r["document_sha256"] for group in history["splits"].values()
                    for r in group if r["document_sha256"])
    seen = set(excluded)
    names = ("training", "calibration", "development", "heldout")
    phase6 = ("analysis", "calibration", "validation", "heldout")
    facts = iter(("BRL", "CAD", "JPY", "GBP", "CHF", "INR"))
    countries = iter(("Brazil", "Canada", "Japan", "the United Kingdom", "Switzerland", "India"))
    splits = {}
    for split, recipe in zip(names, phase6, strict=True):
        group = []
        for case in synthetic_cases(recipe, 3 if split == "heldout" else 1, SEED):
            case = replace(case, case_id=case.case_id.replace(f"phase6/{recipe}", f"phase7/{split}"))
            if case.kind == "factual":
                answer, country = next(facts), next(countries)
                case = replace(case, prompt=f"Give only the three-letter ISO currency code for {country}.",
                               expected=answer, continuation=answer)
            group.append(case)
        splits[split] = group
    sources = {}
    for dataset, minimum, maximum, count, development in (
        ("qasper", 2500, 8192, 15, 2), ("multifieldqa_en", 384, 12288, 10, 1),
    ):
        with ZipFile(archive) as bundle, bundle.open(f"data/{dataset}.jsonl") as stream:
            for line in stream:
                item = json.loads(line)
                sources[f"{dataset}/{item['_id']}"] = digest(item["context"])
        cases = build_qasper_workloads(archive, lambda prompt: _tokenize(tokenizer, prompt, "cpu").size(1),
                                       maximum, SEED, count, dataset=dataset, unique_documents=True,
                                       excluded_documents=seen, minimum_tokens=minimum)
        for i, split in enumerate(names):
            subset = cases[development*i:development*(i+1)] if split != "heldout" else cases[3*development:]
            splits[split].extend(subset)
            seen.update(sources[c.case_id] for c in subset)
    manifest = {"seed": SEED, "archive_revision": ARCHIVE_REVISION, "archive_sha256": ARCHIVE_SHA,
                "historical_document_hashes": sorted(excluded), "splits": {}}
    for split, cases in splits.items():
        manifest["splits"][split] = [{"id": c.case_id, "kind": c.kind,
                                      "tokens": _tokenize(tokenizer, c.prompt, "cpu").size(1),
                                      "prompt_sha256": digest(c.prompt), "reference_sha256": digest(c.continuation),
                                      "document_sha256": sources.get(c.case_id)} for c in cases]
    manifest["requests"] = [{"prompt_tokens": n, "generation_tokens": g, "ids_sha256": digest(str(
        request_ids(tokenizer, n).tolist()[0]))} for n, g in SHAPES]
    return tokenizer, splits, manifest


def request_ids(tokenizer, size, variation=0):
    """Exact-length chat-wrapped technical requests, with the question at the end."""
    body = _document(f"Municipal incident ledger {size}/{variation}", size // 40 + 50, SEED + size + variation,
                     "The primary contact is the night coordinator.", "The transfer uses a sealed orange case.")
    suffix = ("\n\nWrite a detailed incident briefing. Explain the risks, give an ordered handoff checklist, "
              "and draft separate follow-up instructions for the operations and audit teams.")
    template = _tokenize(tokenizer, f"Log {size}-{variation}\n\n{suffix}", "cpu")
    marker = _tokenize(tokenizer, f"Log {size}-{variation}\n\n", "cpu")
    # Leave the suffix and chat delimiters intact. Insert the body before the question.
    offset = next(i for i, (a, b) in enumerate(zip(template[0], marker[0])) if a != b)
    body_ids = tokenizer.encode(body, add_special_tokens=False, return_tensors="pt")
    import torch
    ids = torch.cat((template[:, :offset], body_ids[:, :size-template.size(1)], template[:, offset:]), dim=1)
    if ids.size(1) != size:
        raise ValueError("document generator supplied too few tokens")
    return ids


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", required=True)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--prior", type=Path, default=Path("experiments/sonion-phase6-splits.json"))
    parser.add_argument("--manifest", type=Path, default=Path("experiments/sonion-phase7-splits.json"))
    return parser


def frozen_workloads(args):
    tokenizer, splits, manifest = workloads(args.model, args.archive, args.prior)
    if manifest != json.loads(args.manifest.read_text(encoding="utf-8")):
        raise ValueError("Phase VII data differs from the frozen manifest")
    return tokenizer, splits


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    _, splits, manifest = workloads(args.model, args.archive, args.prior)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print({split: len(cases) for split, cases in splits.items()})
