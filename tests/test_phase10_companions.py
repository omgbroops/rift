import numpy as np
import pytest

from rift.phase10_companions import (expected_states, materialize, matrix_summary,
                                     placements, reference_prefix, scenarios, validate_states)


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_companion_plan_covers_every_population_slot_and_recycled_request(batch):
    plans = scenarios(batch)
    ordinary = [row for row in plans if row["kind"] == "companions"]
    assert {row["initial_active_count"] for row in ordinary} == set(range(1, batch+1))
    assert {row["order"][0] for row in ordinary} == set(range(batch))
    if batch > 1:
        assert {row["mode"] for row in ordinary if row["initial_active_count"] > 1} == {
            "identical", "unrelated_short", "long_document"}
    for plan in plans:
        assert sorted(plan["order"]) == list(range(batch))
        assert plan["jobs"][0]["source"] == "target"
        assert sum(row["source"] == "long" for row in plan["jobs"]) <= 1
    refill = next(row for row in plans if row["kind"] == "refill")
    assert len(refill["jobs"]) > batch
    sources = {"target": {"id": "analysis/A", "prompt": [3]*5, "reference": list(range(8))},
               "short": {"id": "analysis/short", "prompt": [7]*2, "reference": [11]},
               "long": {"id": "qasper/analysis", "prompt": [9]*30, "reference": [15, 16]}}
    jobs, metadata = materialize(refill, sources)
    states = expected_states(jobs, batch, refill["order"])
    used = {index for state in states for index in state["jobs"].values()}
    assert used == set(range(len(jobs)))
    if batch > 1:
        # A later request is admitted while an original companion still decodes.
        assert any(any(i >= batch for i in state["jobs"].values()) and
                   any(i < batch for i in state["jobs"].values()) for state in states)
        # Later A survives removal of a different slot, exercising population change.
        later_a = [i for i, row in enumerate(metadata) if i >= batch and row["source"] == "target"]
        assert any(len({len(state["slots"]) for state in states if index in state["jobs"].values()}) > 1
                   for index in later_a)
    assert any(row["reference_repeated"] for row in metadata)


def test_causal_schedule_releases_old_position_before_reusing_a_slot():
    jobs = [([1]*3, [2]*3), ([3]*5, [4]*5), ([5]*2, [6]*2)]
    states = expected_states(jobs, 2, [0, 1])
    assert [row["positions"] for row in states] == [[3, 5], [4, 6], [2, 7], [0, 8]]
    actual = [{key: row[key] for key in ("slots", "positions")} for row in states]
    validate_states(actual, states)
    actual[2]["positions"] = [5, 7]
    with pytest.raises(RuntimeError, match="causal schedule"):
        validate_states(actual, states)


def test_artificial_reference_cycles_are_explicit_and_never_empty():
    assert reference_prefix([7], 8) == [7]*8
    assert reference_prefix([3, 5], 9) == [3, 5, 3, 5, 3, 5, 3, 5, 3]
    assert reference_prefix(list(range(20)), 8) == list(range(8))
    for ids, length in (([], 8), ([3], 0), ([3], 17)):
        with pytest.raises(ValueError):
            reference_prefix(ids, length)
    assert len(placements(1, 1)) == 1


def test_full_vocabulary_metrics_detect_changes_outside_the_target_and_argmax():
    baseline = np.array([[8, 2, -3, -4], [6, -3, 0, -5]], dtype=np.float32)
    actual = baseline.copy()
    actual[1, 3] += 4
    summary = matrix_summary(actual, baseline, [0, 0])
    assert summary["first_different_logit_position"] == 1
    assert summary["greedy_id_changes"] == 0
    assert summary["forced_kl"] > 0 and len(summary["token_kl"]) == 2
    assert summary["max_abs_logit_delta"] == 4
    assert summary["nmse"] > 0 and len(summary["logits_sha256"]) == 64
    actual[0, 1] = np.nan
    with pytest.raises(RuntimeError, match="nonfinite"):
        matrix_summary(actual, baseline, [0, 0])
