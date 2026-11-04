from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from rift.phase3_qasper import QasperWorkload, build_qasper_workloads


class QasperScoreTests(unittest.TestCase):
    def test_normalized_scores_use_best_reference_and_count_repeated_tokens(self):
        case = QasperWorkload(
            "qasper/test", "retrieval", "question", "the reference", "the reference", 48,
            references=("the reference", "two red birds"),
        )
        self.assertEqual(case.score("A reference."), {"exact_match": True, "answer_f1": 1})
        self.assertEqual(case.score("two two birds"), {"exact_match": False, "answer_f1": 2 / 3})

    def test_document_exclusion_applies_to_all_questions_before_sampling(self):
        rows = [{"_id": f"{i:x}", "context": context, "input": f"Question {i}", "answers": ["Answer"]}
                for i, context in enumerate(("excluded", "excluded", "included", "included", "different"))]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "qa.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("data/qasper.jsonl", "\n".join(map(json.dumps, rows)))
            selected = build_qasper_workloads(path, lambda _: 2000, 8192, 61, 2, unique_documents=True,
                                             excluded_documents=[sha256(b"excluded").hexdigest()],
                                             minimum_tokens=1600)
        ids = {case.case_id for case in selected}
        self.assertIn("qasper/4", ids)
        self.assertEqual(len(ids & {"qasper/2", "qasper/3"}), 1)
