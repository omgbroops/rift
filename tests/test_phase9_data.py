import json
from pathlib import Path

from rift.phase9_data import MathCase
from rift.phase9_restore import designs


def test_reserved_splits_exclude_historical_sources_and_hold_out_120():
    manifest = json.loads(Path("experiments/sonion-phase9-splits.json").read_text(encoding="utf-8"))
    splits = manifest["splits"]
    assert len(splits["heldout"]) == 120
    assert sum(r["id"].startswith("HumanEval/") for r in splits["heldout"]) == 22
    assert sum(r["id"].startswith("gsm8k/") for r in splits["heldout"]) == 24
    sources = [r["document_sha256"] for group in splits.values() for r in group]
    assert len(sources) == len(set(sources))
    assert not set(sources).intersection(manifest["historical_document_hashes"])


def test_gsm8k_requires_the_final_number():
    case = MathCase("gsm8k/test/3", "reasoning", "How many?", "1000", "#### 1000", 160)
    assert case.score("The sum is 1000.\n#### 1,000")["exact_match"]
    assert not case.score("The first count is 1000.\n#### 999")["exact_match"]


def test_random_restoration_matches_ranked_bytes():
    names = [f"blk.{i}.attn_v.weight" for i in range(5)]
    tensors = {name: {"type": "Q8_0", "bytes": 12} for name in names}
    original = {name: {"type": "BF16", "bytes": 20} for name in names}
    diagnosis = {"development": {"x": {"torch_dequant_bf16": {"forced_kl": 1, "nll_delta": 0}}},
                 "restorations_in_q8": {name: {"x": {"forced_kl": .1*i, "nll_delta": 0}} for i, name in enumerate(names)}}
    plan, _ = designs(tensors, original, diagnosis, budget=16)
    assert plan["ranked"] == names[:2]
    assert len(plan["random"]) == len(plan["ranked"])
    assert not set(plan["random"]).intersection(plan["ranked"])
