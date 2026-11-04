import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("PyTorch is needed for the reuse measurements") from exc

from rift.reuse_inspect import ReuseAccumulator, measure_reuse


class ReuseInspectTests(unittest.TestCase):
    def test_chunked_rectangular_scores_against_direct_head_pairs(self):
        source = torch.tensor([
            [[1, 0, 0], [0.1, 0.9, 0], [0.05, 0.25, 0.70]],
            [[1, 0, 0], [0.6, 0.4, 0], [0.4, 0.5, 0.1]],
        ], dtype=torch.float64)
        target = torch.tensor([
            [[1, 0, 0], [0.9, 0.1, 0], [0.5, 0.35, 0.15]],
            [[1, 0, 0], [0.2, 0.8, 0], [0.05, 0.55, 0.4]],
            [[1, 0, 0], [0.3, 0.7, 0], [0.2, 0.35, 0.45]],
        ], dtype=torch.float64)
        values = torch.arange(1, 19, dtype=torch.float64).reshape(3, 2, 3).transpose(1, 2)
        stats = measure_reuse(source, target, values, query_chunk_size=2, top_k=1)
        report = stats.summary()
        self.assertEqual(report.query_count, 3)
        self.assertEqual(report.mean_tv.shape, (2, 3))
        for source_head, source_map in enumerate(source):
            for target_head, (target_map, target_value) in enumerate(zip(target, values)):
                with self.subTest(source=source_head, target=target_head):
                    pair = source_head, target_head
                    exact = target_map @ target_value
                    reused = source_map @ target_value
                    expected_nmse = ((exact - reused).square().sum() / exact.square().sum()).item()
                    self.assertAlmostEqual(report.output_nmse[pair].item(), expected_nmse, places=12)
                    tv = (source_map - target_map).abs().sum() / 6
                    self.assertAlmostEqual(report.mean_tv[pair].item(), tv.item(), places=12)
                    source_edges = torch.zeros_like(source_map)
                    target_edges = torch.zeros_like(target_map)
                    for row in range(3):
                        source_edges[row, source_map[row].argmax()] = source_map[row].max()
                        target_edges[row, target_map[row].argmax()] = target_map[row].max()
                    jaccard = source_edges.minimum(target_edges).sum() / source_edges.maximum(target_edges).sum()
                    self.assertAlmostEqual(report.weighted_edge_jaccard[pair].item(), jaccard.item(), places=12)

    def test_separates_diagonal_mass_and_uniform_attention(self):
        diagonal = torch.eye(3, dtype=torch.float64).unsqueeze(0)
        uniform = torch.ones_like(diagonal).tril() / torch.arange(1, 4)[:, None]
        report = measure_reuse(diagonal, uniform, torch.ones(1, 3, 1)).summary()
        self.assertEqual(report.source_mean_diagonal_mass.item(), 1)
        self.assertAlmostEqual(report.target_mean_diagonal_mass.item(), 11 / 18)
        self.assertAlmostEqual(report.source_mean_tv_from_uniform.item(), 7 / 18)
        self.assertEqual(report.target_mean_tv_from_uniform.item(), 0)
        self.assertAlmostEqual(report.weighted_edge_jaccard.item(), 11 / 25)
        self.assertEqual(report.output_nmse.item(), 0)

    def test_uses_provided_exact_head_outputs(self):
        attention = torch.eye(2).unsqueeze(0)
        values = torch.ones(1, 2, 1)
        report = measure_reuse(attention, attention, values, target_head_outputs=2 * values).summary()
        self.assertEqual(report.mean_tv.item(), 0)
        self.assertEqual(report.output_nmse.item(), 0.25)

    def test_accumulates_by_query_count_and_receiver_energy(self):
        source = torch.eye(2).unsqueeze(0)
        target = torch.tensor([[[1., 0.], [1., 0.]]])
        values = torch.tensor([[[1.], [3.]]])
        one_query = torch.ones(1, 1, 1)
        accumulator = ReuseAccumulator()
        with self.assertRaisesRegex(ValueError, "add a sample"):
            accumulator.summary()
        accumulator.add(measure_reuse(source, target, values, top_k=1))
        accumulator.add(measure_reuse(one_query, one_query, 3 * one_query, top_k=1))
        report = accumulator.summary()
        self.assertEqual(report.query_count, 3)
        self.assertAlmostEqual(report.mean_tv.item(), 1 / 3)
        self.assertAlmostEqual(report.output_nmse.item(), 4 / 11)
        self.assertAlmostEqual(report.weighted_edge_jaccard.item(), 0.5)
        with self.assertRaisesRegex(ValueError, "share top_k"):
            accumulator.add(measure_reuse(one_query, one_query, one_query))

    def test_validates_causal_probability_and_receiver_shapes(self):
        attention = torch.eye(2).unsqueeze(0)
        values = torch.ones(1, 2, 3)
        with self.assertRaisesRegex(ValueError, "normalized causal probabilities"):
            measure_reuse(attention.flip(-1), attention, values)
        with self.assertRaisesRegex(ValueError, "normalized causal probabilities"):
            measure_reuse(attention * 0.5, attention, values)
        with self.assertRaisesRegex(ValueError, "expanded V"):
            measure_reuse(attention, attention, values.expand(2, -1, -1))
        with self.assertRaisesRegex(ValueError, "same shape as target_values"):
            measure_reuse(attention, attention, values, target_head_outputs=values[:, :, :1])

    def test_zero_receiver_energy_is_undefined(self):
        attention = torch.ones(1, 1, 1)
        values = torch.zeros_like(attention)
        report = measure_reuse(attention, attention, values).summary()
        self.assertTrue(torch.isnan(report.output_nmse).all())


if __name__ == "__main__":
    unittest.main()
