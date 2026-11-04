import unittest

from rift.reuse_workloads import build_reuse_workloads


class ReuseWorkloadTests(unittest.TestCase):
    def test_each_target_is_present_in_its_row_and_absent_from_question(self):
        for split in ("calibration", "evaluation"):
            for case in build_reuse_workloads(split=split, count=6, rows=32):
                with self.subTest(case=case.case_id):
                    separator = "\n\n" if case.kind == "prose" else "\n"
                    rows = case.document.split(separator)
                    self.assertEqual(len(rows), 32)
                    self.assertIn(case.expected, rows[case.target_row])
                    self.assertEqual(case.prompt.count(case.expected), 1)
                    self.assertNotIn(case.case_id, case.prompt)
                    self.assertEqual(case.prompt, case.prefix + case.document + case.suffix)

    def test_splits_hold_out_domains_and_label_vocabulary(self):
        calibration = build_reuse_workloads(split="calibration", count=12)
        evaluation = build_reuse_workloads(split="evaluation", count=12)
        self.assertTrue({case.case_id for case in calibration}.isdisjoint(case.case_id for case in evaluation))
        self.assertTrue({case.prefix for case in calibration}.isdisjoint(case.prefix for case in evaluation))
        self.assertTrue(
            {case.expected.split("-")[0] for case in calibration}.isdisjoint(
                case.expected.split("-")[0] for case in evaluation
            )
        )

    def test_each_kind_rotates_target_positions_deterministically(self):
        args = {"split": "evaluation", "count": 6, "rows": 40, "seed": 123}
        cases = build_reuse_workloads(**args)
        self.assertEqual(cases, build_reuse_workloads(**args))
        self.assertNotEqual(cases, build_reuse_workloads(**{**args, "seed": 124}))
        for kind in ("prose", "registry"):
            self.assertEqual([case.target_row for case in cases if case.kind == kind], [5, 20, 35])
        short = build_reuse_workloads(**{**args, "rows": 8})
        self.assertTrue(all(len(a.prompt) > len(b.prompt) for a, b in zip(cases, short, strict=True)))

    def test_invalid_size_or_split_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "split"):
            build_reuse_workloads(split="training")
        with self.assertRaisesRegex(ValueError, "rows"):
            build_reuse_workloads(split="evaluation", rows=0)


if __name__ == "__main__":
    unittest.main()
