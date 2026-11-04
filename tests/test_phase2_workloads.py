from collections import Counter
import unittest

from rift.phase2_workloads import build_phase2_workloads


class Phase2WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.cases = {case.case_id: case for case in build_phase2_workloads()}

    def test_all_categories_have_replayable_references(self):
        self.assertEqual(Counter(case.kind for case in self.cases.values()), {
            "policy": 2, "reasoning": 2, "coding": 2, "long_form": 2,
        })
        for case in self.cases.values():
            with self.subTest(case=case.case_id):
                self.assertGreater(case.max_new_tokens, 0)
                scored = case.score(case.continuation)
                if case.kind == "long_form":
                    self.assertIsNone(scored["exact_match"])
                    self.assertEqual(scored["phrase_coverage"], 1.0)
                    self.assertGreaterEqual(scored["word_count"], 140)
                    self.assertNotIn(case.continuation, case.prompt)
                else:
                    self.assertEqual(case.continuation, case.expected)
                    self.assertTrue(scored["exact_match"])

    def test_context_scaling_preserves_questions_and_labels(self):
        shorter = build_phase2_workloads(sections=8, seed=33)
        longer = build_phase2_workloads(sections=48, seed=33)
        self.assertEqual(shorter, build_phase2_workloads(sections=8, seed=33))
        self.assertNotEqual(shorter[0].prompt, build_phase2_workloads(sections=8, seed=34)[0].prompt)
        for short, long in zip(shorter, longer, strict=True):
            self.assertEqual((short.case_id, short.expected), (long.case_id, long.expected))
            if short.kind == "policy":
                self.assertGreater(len(long.prompt), 3 * len(short.prompt))
                self.assertEqual(short.prompt.split("\n\n")[-1], long.prompt.split("\n\n")[-1])
            else:
                self.assertEqual(short.prompt, long.prompt)
        with self.assertRaisesRegex(ValueError, "sections"):
            build_phase2_workloads(sections=3)

    def test_exact_answer_scoring_rejects_additional_text(self):
        case = self.cases["reasoning/unboxed-stock"]
        self.assertTrue(case.score("\n 50 \n")["exact_match"])
        self.assertFalse(case.score("The answer is 50.")["exact_match"])
        self.assertFalse(case.score("500")["exact_match"])

    def test_json_answer_ignores_spacing_and_rejects_wrong_types_and_code(self):
        case = self.cases["coding/shallow-copy"]
        self.assertTrue(case.score("[[1,9],[2],[1,9]]")["exact_match"])
        self.assertFalse(case.score("[[true,9],[2],[1,9]]")["exact_match"])
        self.assertFalse(case.score("print([[1,9],[2],[1,9]])")["exact_match"])

    def test_lexical_coverage_uses_whole_tokens_and_records_what_matched(self):
        case = self.cases["long_form/operator-update"]
        scored = case.score("At 14:20 UTC, 11 percent failed. The queue is in the read only dashboard.")
        self.assertIsNone(scored["exact_match"])
        self.assertEqual(scored["matched_required_phrases"], ["14:20 UTC", "11%", "read-only", "queue"])
        self.assertEqual(scored["phrase_coverage"], 0.8)
        self.assertEqual(case.score("11 uploads from a queued job.")["phrase_coverage"], 0.0)


if __name__ == "__main__":
    unittest.main()
