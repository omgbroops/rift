import itertools
import math
import random
import unittest

from rift.head_matching import match_heads, validate_matching


class HeadMatchingTests(unittest.TestCase):
    def test_global_resolves_collision(self):
        result = match_heads([[0.9, 0.8], [0.85, 0.0]])
        self.assertEqual(result.global_sources, (1, 0))
        self.assertEqual(result.rowwise_sources, (0, 0))
        self.assertAlmostEqual(result.global_score, 1.65)
        self.assertAlmostEqual(result.rowwise_score, 1.75)

    def test_cardinality_and_missing_candidates(self):
        result = match_heads([[1.0, 0.0], [0.0, None], [None, None]])
        self.assertEqual(result.global_sources, (1, 0, None))
        self.assertEqual(result.rowwise_sources, (0, 0, None))
        self.assertEqual(result.global_score, 0)

    def test_ties_and_small_objective_differences(self):
        tied = match_heads([[0.25, 0.25], [0.25, 0.25]])
        self.assertEqual(tied.global_sources, (0, 1))
        self.assertEqual(tied.rowwise_sources, (0, 0))
        tiny = math.nextafter(0.0, 1.0)
        self.assertEqual(match_heads([[1.0, 1.0], [tiny, 0.0]]).global_sources, (1, 0))
        self.assertEqual(match_heads([[tiny]]).global_score, tiny)

    def test_matches_exhaustive_search_on_small_rectangular_inputs(self):
        rng = random.Random(17)
        for targets, sources in [(1, 3), (3, 1), (2, 3), (3, 2), (3, 3)]:
            for _ in range(40):
                scores = [[rng.choice([None, 0.0, 0.25, 0.5, 1.0]) for _ in range(sources)]
                          for _ in range(targets)]

                def objective(assignment):
                    matched = [source for source in assignment if source is not None]
                    weights = [scores[target][source] for target, source in enumerate(assignment)
                               if source is not None]
                    if len(matched) != len(set(matched)) or None in weights:
                        return -1, 0.0
                    return len(matched), sum(weights)

                exhaustive = itertools.product([None, *range(sources)], repeat=targets)
                assignment = match_heads(scores).global_sources
                self.assertEqual(objective(assignment), max(map(objective, exhaustive)))

    def test_heldout_gate_cannot_reassign_a_failed_pair(self):
        matching = match_heads([[0.9, 0.8], [0.85, 0.0]])
        validation = validate_matching(matching, [[True, False], [None, True]])
        self.assertEqual(validation.global_accepted, (None, None))
        self.assertEqual(validation.rowwise_accepted, (0, None))

    def test_rejects_invalid_summaries(self):
        for scores in ([], [[]], [[0.4], []], [[math.nan]], [[math.inf]], [[-0.1]], [[True]]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                match_heads(scores)
        matching = match_heads([[0.4]])
        for flags in ([], [[True, True]], [[1]], [["yes"]]):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                validate_matching(matching, flags)
