import math
import tempfile
import unittest
from pathlib import Path

from rift.reuse_selection import FrozenReusePolicy, ReuseMapping, SelectionConfig, select_reuse


def stats(nmse, jaccard=None):
    return {
        "output_nmse": nmse,
        "weighted_edge_jaccard": jaccard if jaccard is not None else [[1.0] * len(row) for row in nmse],
    }


def identity_stats(heads):
    return stats([[0.0 if left == right else math.inf for right in range(heads)] for left in range(heads)])


class ReuseSelectionTests(unittest.TestCase):
    def test_full_replay_is_not_counted_as_saved_score_work(self):
        candidates = {(0, 1): identity_stats(2)}
        self.assertEqual(select_reuse(candidates, SelectionConfig((512,), replay_block_budget=8)).pairs, ())
        limited = select_reuse(candidates, SelectionConfig((512,), replay_block_budget=2))
        self.assertEqual(limited.estimates[0].replay_causal_blocks, 30)

    def test_many_to_one_amortizes_donor_and_reports_causal_work(self):
        candidates = {(0, 1): stats([[0.01, 0.01], [0.0, math.inf]])}
        config = dict(context_lengths=(64, 65), heads_per_pair=2, max_live_donor_heads=1)
        injective = select_reuse(candidates, SelectionConfig(**config))
        shared = select_reuse(candidates, SelectionConfig(**config, assignment="many_to_one"))

        self.assertEqual(injective.pairs, (ReuseMapping(0, 1, (1,), (0,)),))
        self.assertEqual(shared.pairs, (ReuseMapping(0, 1, (0, 0), (0, 1)),))
        self.assertEqual(shared.pairs[0].unique_donor_heads, (0,))
        self.assertEqual((shared.peak_live_donors, shared.peak_live_donor_heads), (1, 1))
        estimate = shared.estimates[0]
        self.assertEqual(estimate.gross_causal_blocks_saved, 4)
        self.assertAlmostEqual(estimate.donor_capture_blocks, 0.4)
        self.assertAlmostEqual(estimate.retention_block_equivalents, 0.04)
        self.assertAlmostEqual(estimate.error_block_equivalents, 0.04)
        self.assertAlmostEqual(estimate.net_block_equivalents, 3.52)

    def test_capped_assignment_optimizes_at_the_requested_head_count(self):
        candidates = {(0, 1): stats([[0.01, 0.02], [0.03, math.inf]])}
        capped = select_reuse(candidates, SelectionConfig((64,), heads_per_pair=1))
        self.assertEqual(capped.pairs, (ReuseMapping(0, 1, (0,), (0,)),))
        uncapped = select_reuse(candidates, SelectionConfig((64,), heads_per_pair=2))
        self.assertEqual(uncapped.pairs, (ReuseMapping(0, 1, (1, 0), (0, 1)),))

    def test_schedule_can_prefer_two_shorter_intervals(self):
        candidates = {(0, 5): identity_stats(3), (1, 2): identity_stats(2), (3, 4): identity_stats(2)}
        config = SelectionConfig((64,), max_layer_distance=5, max_heads=4, retention_cost=0)
        result = select_reuse(candidates, config)
        self.assertEqual([(pair.source_layer, pair.target_layer) for pair in result.pairs], [(1, 2), (3, 4)])
        limited = select_reuse(candidates, SelectionConfig((64,), max_layer_distance=5, max_heads=3))
        self.assertEqual(sum(len(pair.target_heads) for pair in limited.pairs), 3)

    def test_retention_can_outweigh_lower_error_and_respects_layer_gates(self):
        candidates = {(0, 2): stats([[0.0]]), (1, 2): stats([[0.05]], [[0.8]])}
        strict = select_reuse(candidates, SelectionConfig((64,), max_layer_distance=2, retention_cost=0.2))
        self.assertEqual(strict.pairs, (ReuseMapping(0, 2, (0,), (0,)),))
        relaxed = select_reuse(
            candidates,
            SelectionConfig((64,), max_layer_distance=2, retention_cost=0.2, target_nmse_gates={2: 0.05}),
        )
        self.assertEqual(relaxed.pairs, (ReuseMapping(1, 2, (0,), (0,)),))
        no_match = select_reuse(candidates, SelectionConfig((64,), first_source=1, min_jaccard=0.9))
        self.assertEqual(no_match.pairs, ())

    def test_interleaving_obeys_snapshot_budget_head_budget_and_disjoint_endpoints(self):
        candidates = {(0, 3): identity_stats(1), (1, 4): identity_stats(1), (3, 6): identity_stats(1)}
        config = dict(context_lengths=(64,), max_layer_distance=3, max_pairs=3)
        interleaved = select_reuse(candidates, SelectionConfig(**config, max_live_donors=2))
        self.assertEqual(interleaved.pairs, (ReuseMapping(0, 3, (0,), (0,)), ReuseMapping(1, 4, (0,), (0,))))
        self.assertEqual((interleaved.peak_live_donors, interleaved.peak_live_donor_heads), (2, 2))
        single = select_reuse(candidates, SelectionConfig(**config, max_live_donors=2, max_live_donor_heads=1))
        self.assertEqual(single.pairs, (ReuseMapping(0, 3, (0,), (0,)),))
        reverse = select_reuse(dict(reversed(tuple(candidates.items()))), SelectionConfig(**config, max_live_donors=2))
        self.assertEqual(reverse, interleaved)

    def test_policy_roundtrip_and_validation(self):
        policy = FrozenReusePolicy("Qwen", "sha256:123", "held-out-v1-calibration", (
            ReuseMapping(0, 3, (1, 1), (0, 2)),
            ReuseMapping(1, 4, (0,), (3,)),
        ))
        self.assertEqual(FrozenReusePolicy.from_dict(policy.to_dict()), policy)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            policy.save(path)
            self.assertEqual(FrozenReusePolicy.load(path), policy)
        with self.assertRaises(ValueError):
            FrozenReusePolicy.from_dict({**policy.to_dict(), "version": True})
        malformed = policy.to_dict()
        malformed["pairs"][1]["source_layer"] = 0
        with self.assertRaisesRegex(ValueError, "at most one pair"):
            FrozenReusePolicy.from_dict(malformed)

    def test_malformed_candidates_and_nonpositive_work(self):
        with self.assertRaises(ValueError):
            select_reuse({(0, 1): stats([[0.0]], [[1.0, 0.5]])}, SelectionConfig((64,)))
        with self.assertRaises(ValueError):
            select_reuse({(2, 1): stats([[0.0]])}, SelectionConfig((64,)))
        empty = select_reuse({(0, 1): identity_stats(1)}, SelectionConfig((64,), pair_overhead_blocks=1))
        self.assertEqual((empty.pairs, empty.peak_live_donor_heads), ((), 0))
