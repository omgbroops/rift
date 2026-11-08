from rift.phase10_frontier import domain_scores, eligibility


def test_numerical_pass_cannot_override_correct_answer_loss():
    reports = {split: {"practical_pass": True, "practical": {"over_budget": [], "lost_dense_correct": []}}
               for split in ("analysis", "development", "validation")}
    assert eligibility(reports)
    # Reject even a contradictory aggregate flag if the recorded loss exists.
    reports["validation"] = {"practical_pass": True,
                             "practical": {"over_budget": [], "lost_dense_correct": ["code/correct-control"]}}
    assert not eligibility(reports)


def test_validation_is_required_and_analysis_does_not_replace_it():
    reports = {split: {"practical_pass": True, "practical": {"over_budget": [], "lost_dense_correct": []}}
               for split in ("analysis", "development", "validation")}
    reports["validation"]["practical_pass"] = False
    assert not eligibility(reports)


def test_domain_denominators_keep_ungraded_metrics_separate():
    rows = [{"domain": "qasper", "quality": {"dense": {"score": {"exact_match": None, "answer_f1": .5},
                                                       "finish_reason": "length"}}},
            {"domain": "code", "quality": {"dense": {"score": {"exact_match": True, "completed": True},
                                                     "finish_reason": "eos"}}}]
    result = domain_scores(rows, "dense")
    assert "exact_match" not in result["qasper"]["metrics"]
    assert result["qasper"]["metrics"]["answer_f1"] == {"sum": .5, "count": 1, "mean": .5}
    assert result["qasper"]["reached_cap"] == 1
    assert result["code"]["metrics"]["exact_match"] == {"sum": 1., "count": 1, "mean": 1.}
