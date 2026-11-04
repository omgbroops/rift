import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rift.structure import AttentionCapture, rank_head_alignments


class StructureTests(unittest.TestCase):
    def capture(self, weights, *, context="sample", queries=(4, 5), keys=(3, 4, 5)):
        return AttentionCapture.from_weights(
            weights, query_positions=queries, key_positions=keys, context_id=context
        )

    def test_ranks_only_allowed_sources_and_uses_dense_numeric_error(self):
        first = [[0.7, 0.3, 0], [0.8, 0.1, 0.1]]
        second = [[0.6, 0.4, 0], [0.6, 0.2, 0.2]]
        source = self.capture([first, second])
        target = self.capture([second, first])
        results = rank_head_alignments(source, target, candidates={1: [1], 0: [0, 1, 1]}, top_k=1)
        self.assertEqual(
            [(pair.target_head, pair.source_head) for pair in results],
            [(0, 1), (0, 0), (1, 1)],
        )
        exact, approximate, _ = results
        self.assertEqual(exact.mean_total_variation, 0)
        self.assertEqual(exact.weighted_edge_jaccard, 1)
        self.assertAlmostEqual(approximate.mean_total_variation, 0.15)
        self.assertAlmostEqual(approximate.max_total_variation, 0.2)
        self.assertAlmostEqual(approximate.weighted_edge_jaccard, 0.8)

    def test_distinct_token_edges_have_no_overlap(self):
        source = self.capture([[[0.7, 0.3, 0]]], queries=(4,))
        target = self.capture([[[0.3, 0.7, 0]]], queries=(4,))
        (pair,) = rank_head_alignments(source, target, candidates={0: [0]}, top_k=1)
        self.assertEqual(pair.weighted_edge_jaccard, 0)
        self.assertAlmostEqual(pair.mean_total_variation, 0.4)

    def test_requires_matching_context_and_token_positions(self):
        weights = [[[1, 0, 0]]]
        source = self.capture(weights, queries=(4,))
        for target in (
            self.capture(weights, queries=(4,), context="other-sample"),
            self.capture(weights, queries=(4,), keys=(2, 4, 5)),
            self.capture(weights, queries=(5,)),
        ):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "same context and token positions"):
                    rank_head_alignments(source, target, candidates={0: [0]})

    def test_rejects_future_mass_using_absolute_query_positions(self):
        with self.assertRaisesRegex(ValueError, "future key"):
            self.capture([[[0.1, 0.1, 0.8]]], queries=(4,))
        capture = self.capture([[[0.1, 0.1, 0.8]]], queries=(5,))
        self.assertEqual(capture.query_positions, (5,))

    def test_validates_probability_tensor_and_candidates(self):
        for weights, error in (
            ([[[float("nan"), 0, 0]]], "finite probabilities"),
            ([[[0.2, 0.3, 0]]], "sum to one"),
            ([[[1, 0]]], "one weight per key"),
            ([[]], "one row per query"),
            ([[[1, 0, 0], [1, 0, 0]]], "one row per query"),
            ([], "at least one head"),
        ):
            with self.subTest(weights=weights):
                with self.assertRaisesRegex(ValueError, error):
                    self.capture(weights, queries=(4,))
        capture = self.capture([[[1, 0, 0]]], queries=(4,))
        with self.assertRaisesRegex(ValueError, "source head index 1"):
            rank_head_alignments(capture, capture, candidates={0: [1]})
        with self.assertRaisesRegex(ValueError, "target head index -1"):
            rank_head_alignments(capture, capture, candidates={-1: [0]})
        with self.assertRaisesRegex(ValueError, "top_k must be positive"):
            rank_head_alignments(capture, capture, candidates={}, top_k=0)

    def test_cli_loads_exported_captures(self):
        capture = {
            "weights": [[[1, 0]]],
            "query_positions": [10],
            "key_positions": [10, 11],
            "context_id": "test-tokens",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "captures.json"
            path.write_text(
                json.dumps({"source": capture, "target": capture, "candidates": {"0": [0]}}),
                encoding="utf-8",
            )
            output = subprocess.check_output([sys.executable, "-m", "rift.structure", str(path)])
        (alignment,) = json.loads(output)
        self.assertEqual(alignment["weighted_edge_jaccard"], 1)
        self.assertEqual(alignment["mean_total_variation"], 0)


if __name__ == "__main__":
    unittest.main()
