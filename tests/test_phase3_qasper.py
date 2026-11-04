import unittest

from rift.phase3_qasper import QasperWorkload


class QasperScoreTests(unittest.TestCase):
    def test_normalized_scores_use_best_reference_and_count_repeated_tokens(self):
        case = QasperWorkload(
            "qasper/test", "retrieval", "question", "the reference", "the reference", 48,
            references=("the reference", "two red birds"),
        )
        self.assertEqual(case.score("A reference."), {"exact_match": True, "answer_f1": 1})
        self.assertEqual(case.score("two two birds"), {"exact_match": False, "answer_f1": 2 / 3})
