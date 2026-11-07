import json
from pathlib import Path

from rift.phase9_data import MathCase
from rift.phase9_restore import designs


def test_reserved_splits_exclude_historical_sources_and_hold_out_120():
    manifest = json.loads(Path("experiments/sonion-phase9-splits-v2.json").read_text(encoding="utf-8"))
    splits = manifest["splits"]
    assert len(splits["heldout"]) == 120
    assert sum(r["id"].startswith("HumanEval/") for r in splits["heldout"]) == 22
    assert sum(r["id"].startswith("gsm8k/") for r in splits["heldout"]) == 24
    sources = [r["document_sha256"] for group in splits.values() for r in group]
    assert len(sources) == len(set(sources))
    assert not set(sources).intersection(manifest["historical_document_hashes"])
    pilot = json.loads(Path("experiments/sonion-phase9-splits.json").read_text(encoding="utf-8"))
    assert manifest["requests"] == pilot["requests"]
    for split, rows in splits.items():
        for row, original in zip(rows, pilot["splits"][split], strict=True):
            assert {k: v for k, v in row.items() if k != "max_output"} == {k: v for k, v in original.items() if k != "max_output"}
            assert row["max_output"] == (512 if row["id"].startswith("gsm8k/") else original["max_output"])


def test_gsm8k_requires_the_final_number():
    case = MathCase("gsm8k/test/3", "reasoning", "How many?", "1000", "#### 1000", 160)
    assert case.score("The sum is 1000.\n#### 1,000")["exact_match"]
    assert not case.score("The first count is 1000.\n#### 999")["exact_match"]
    trailing = case.score("#### 1,000\nThat is the required count.")
    assert trailing["exact_match"] and trailing["completed"]
    assert not trailing["final_line_format"]
    assert case.score("#### \\$1,000.00")["exact_match"]
    assert not case.score("#### \\$999.00")["exact_match"]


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


def test_wave_pairs_match_launch_and_report_different_output_work():
    from rift.phase9_frontier import wave_pairs

    def launch(seed, throughput, elapsed, count):
        return {"seed": seed, "waves": [{"round": 0, "clients": 1, "transport": "stream",
                 "aggregate_tok_s": throughput, "elapsed_ms": elapsed, "output_tokens": count,
                 "rows": [{"input_tokens": 512}]}]}

    baseline = [launch(10, 4, 1000, 4), launch(11, 3, 1000, 3)]
    candidate = [launch(12, 999, 1000, 999), launch(10, 8, 500, 4), launch(11, 8, 500, 4)]
    paired = wave_pairs(baseline, candidate)["1/stream"]
    assert paired["pairs"] == 2
    assert paired["baseline_tokens"] == [4, 3]
    assert paired["candidate_tokens"] == [4, 4]
    assert paired["latency_speedup"]["median"] == 2
    assert paired["throughput_ratio"]["median"] == (2 + 8/3)/2


def test_standalone_agreement_matches_seed_shape_and_trial():
    from rift.phase9_frontier import fixed_token_agreement

    def report(seed, tokens, trial=0):
        return {"seed": seed, "fixed": [{"input_tokens": 512, "output_tokens": 3, "round": trial, "tokens": tokens}]}

    reference = [report(1, [4, 7, 2]), report(2, [5, 3, 2])]
    actual = [report(1, [4, 7, 2]), report(2, [5, 8, 2]), report(1, [4, 1, 2], trial=1)]
    result = fixed_token_agreement(reference, actual)
    assert result["matched_tokens"] == 1
    assert result["compared"] == 2
    assert result["changed_requests"] == [{"seed": 2, "input_tokens": 512, "output_tokens": 3, "round": 0,
                                            "first_divergent_token": 1}]


def test_timing_period_filter_excludes_later_confirmation(tmp_path):
    from rift.phase9_frontier import timing

    for label, tag, seed in (("native", "a", 97153), ("native", "b", 97154), ("native-recheck", "a", 97153)):
        (tmp_path / f"{label}-{tag}.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")
    assert timing(tmp_path, "native", tags={"a"}) == [{"seed": 97153}]
    assert timing(tmp_path, "native") == [{"seed": 97153}, {"seed": 97154}]
    assert timing(tmp_path, "native-recheck", tags={"a"}) == [{"seed": 97153}]


def test_transport_agreement_records_changes_despite_equal_output_lengths():
    from rift.phase9_frontier import transport_agreement

    waves = [{"round": 0, "clients": 1, "transport": mode,
              "rows": [{"input_tokens": 512, "tokens": tokens}]}
             for mode, tokens in (("json", [4, 2]), ("stream", [4, 3]))]
    result = transport_agreement([{"seed": 97153, "waves": waves}])
    assert result["matched_tokens"] == 0 and result["compared"] == 1
    assert result["changed_requests"] == [{"seed": 97153, "round": 0, "clients": 1,
                                           "input_tokens": 512, "first_divergent_token": 1}]


def test_native_failure_reports_request_fingerprint_without_changing_error(capsys):
    from hashlib import sha256
    from io import StringIO
    from types import SimpleNamespace

    import pytest
    from rift.llama_native import NativeWorker

    worker = NativeWorker.__new__(NativeWorker)
    worker.process = SimpleNamespace(stdin=StringIO())

    def fail():
        raise RuntimeError("worker exited")

    worker._receive = fail
    with pytest.raises(RuntimeError, match="^worker exited$"):
        worker._call("request", prompt=[7, 12], cap=1)
    log = capsys.readouterr().err
    assert "during request, prompt_tokens=2" in log
    assert sha256(str([7, 12]).encode()).hexdigest() in log
    assert json.loads(worker.process.stdin.getvalue()) == ["request", {"prompt": [7, 12], "cap": 1}]
