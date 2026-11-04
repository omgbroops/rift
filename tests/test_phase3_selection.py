import unittest

from rift.phase3_selection import choose_calibrated


class Phase3SelectionTests(unittest.TestCase):
    def test_speed_and_quality_gates_apply_to_every_calibration_case(self):
        passing = {"continuation_kl": 0.005, "nll_increase": 0.01, "paired_speedup": 1.02}
        noisy = {**passing, "paired_speedup": 1.001}
        harmful = {**passing, "continuation_kl": 0.02, "paired_speedup": 1.08}
        cases = {"donor": [passing, noisy], "target": [passing, harmful]}
        self.assertEqual(choose_calibrated(cases), "dense")
        cases["target"] = [passing, passing]
        self.assertEqual(choose_calibrated(cases), "target")
