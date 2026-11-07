import json
from pathlib import Path

import pytest

from rift.phase10_data import (HELDOUT_COUNT, OUTPUT_CAPS, PERFORMANCE, REFERENCE_CAPS,
                               SPLITS, CodeCase, MathCase, partition, synthetic_cases, write_manifest)
from rift.phase6_workloads import digest


def test_phase10_reserves_192_new_cases_and_all_public_ids_are_fresh():
    manifest = json.loads(Path("experiments/sonion-phase10-splits.json").read_text(encoding="utf-8"))
    old = json.loads(Path("experiments/sonion-phase9-splits-v2.json").read_text(encoding="utf-8"))
    assert set(manifest["splits"]) == set(SPLITS)
    assert len(manifest["splits"]["heldout"]) == HELDOUT_COUNT
    prior_ids = {row["id"] for rows in old["splits"].values() for row in rows}
    rows = [row for group in manifest["splits"].values() for row in group]
    assert not {row["id"] for row in rows}.intersection(prior_ids)
    for key in ("document_sha256", "prompt_sha256", "token_ids_sha256"):
        values = [row[key] for row in rows]
        assert len(values) == len(set(values))
    assert not {row["document_sha256"] for row in rows}.intersection(manifest["historical_document_hashes"])
    assert not {row["prompt_sha256"] for row in rows}.intersection(manifest["historical_prompt_hashes"])
    for family in ("qasper/", "multifieldqa_en/", "gsm8k/", "HumanEval/"):
        assert sum(row["id"].startswith(family) for row in manifest["splits"]["heldout"]) >= 16
    assert manifest["strict"] == old["strict"]
    assert manifest["practical"] == old["practical"]


def test_phase10_keeps_public_graders_and_predeclares_larger_caps():
    from rift.phase9_data import CodeCase as OldCodeCase, MathCase as OldMathCase

    assert CodeCase is OldCodeCase and MathCase is OldMathCase
    assert OUTPUT_CAPS["gsm8k"] == 768
    assert OUTPUT_CAPS["HumanEval"] == 512
    assert OUTPUT_CAPS["long_form"] == 384
    assert REFERENCE_CAPS["gsm8k"] == REFERENCE_CAPS["HumanEval"] == 192
    assert PERFORMANCE["minimum_throughput_ratio"] == 1.10
    assert PERFORMANCE["minimum_paired_lower_bound_exclusive"] == 1.05
    assert PERFORMANCE["maximum_p95_latency_ratio"] == 1.10
    assert PERFORMANCE["minimum_fresh_process_pairs"] == 3


def test_synthetic_factual_pool_really_skips_previously_seen_prompts():
    excluded = digest("Give only the capital city of Germany.")
    cases = list(synthetic_cases({excluded}))
    facts = [case for _, case in cases if case.kind == "factual"]
    assert len(facts) == 16
    assert not any(digest(case.prompt) == excluded for case in facts)
    assert len({case.prompt for case in facts}) == len(facts)
    for _, case in cases:
        if case.kind == "coding":
            scope = {}
            code = case.prompt.split("```python\n", 1)[1].split("\n```", 1)[0]
            # Execute only our fixed generator's arithmetic, without executing model output.
            exec(code.rsplit("\nprint(", 1)[0], {}, scope)
            expected = json.dumps([sum(scope["values"]), scope["snapshot"][-1], scope["snapshot"][0]])
            assert case.score(expected)["exact_match"]


def test_phase10_reservation_is_immutable_and_preserves_windows_fingerprints(tmp_path):
    path = tmp_path / "manifest.json"
    write_manifest(path, {"splits": {"heldout": ["untouched"]}})
    before = path.read_bytes()
    assert b"\r\n" in before and b"\n" not in before.replace(b"\r\n", b"")
    write_manifest(path, {"splits": {"heldout": ["untouched"]}})
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="refusing to rewrite"):
        write_manifest(path, {"splits": {"heldout": ["replacement"]}})


def test_partition_never_silently_reuses_a_missing_public_case():
    with pytest.raises(ValueError, match="insufficient distinct"):
        list(partition(list(range(10)), (2, 2, 2, 5)))
    groups = dict(partition(list(range(10)), (2, 2, 2, 4)))
    assert groups["heldout"] == [6, 7, 8, 9]
