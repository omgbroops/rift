from dataclasses import replace
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("PyTorch is needed for the alignment tests") from exc

from rift.alignment import (
    AdapterProvenance,
    AttentionProvenance,
    CausalContext,
    LayerRevision,
    LiSAAdapter,
    MapFlowAdapter,
)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.context = CausalContext("sample-token-digest", "test-rope", (4, 8), (4, 6, 8))
        self.source = AttentionProvenance(LayerRevision("sender", "rev-a", 2), self.context)
        self.layer_target = AttentionProvenance(LayerRevision("sender", "rev-a", 4), self.context)
        self.map_target = AttentionProvenance(LayerRevision("receiver", "rev-b", 3), self.context)

    def calibration(self, target):
        return AdapterProvenance(self.source.layer, target.layer, "calibration-01", "test-rope")

    def lisa_adapter(self):
        return LiSAAdapter(
            self.calibration(self.layer_target),
            rank=1,
            hidden_weight=torch.tensor([[1., 0., 1.], [0., -1., 0.]]),
            output_weight=torch.eye(2),
            hidden_bias=torch.tensor([1., -3.]),
        )

    def lisa_inputs(self):
        source_logits = torch.tensor([[[9., 0., 999.], [1., 4., 3.]]])
        low_rank_query = torch.tensor([[[0.], [1.]], [[0.], [-1.]]])
        low_rank_key = torch.tensor([[[0.], [2.], [4.]]])
        target_values = torch.tensor([[[10.], [40.], [70.]]], dtype=torch.bfloat16)
        return source_logits, low_rank_query, low_rank_key, target_values

    def map_adapter(self):
        weights = torch.tensor([[0.25, 0.75], [1., 0.], [0., 1.], [0.6, 0.4]])
        return MapFlowAdapter(self.calibration(self.map_target), weights)

    def map_inputs(self):
        source = torch.tensor([[[1., 0., 0.], [0.1, 0.2, 0.7]], [[1., 0., 0.], [0.6, 0.3, 0.1]]])
        values = torch.tensor([[[10.], [20.], [30.]], [[1.], [3.], [9.]]])
        return source, values

    def test_lisa_combines_logits_before_causality_and_receiver_values(self):
        adapter = self.lisa_adapter()
        *inputs, values = self.lisa_inputs()
        result = adapter.apply(*inputs, values, source=self.source, target=self.layer_target)
        expected = torch.tensor(
            [[[0., -torch.inf, -torch.inf], [2., 7., 8.]],
             [[0., -torch.inf, -torch.inf], [0., 0., 1.]]]
        ).softmax(-1)
        torch.testing.assert_close(result.probabilities, expected)
        torch.testing.assert_close(result.output, (expected @ values.float()).to(values.dtype))

    def test_mapflow_weights_both_sender_heads_and_groups_receiver_values(self):
        adapter = self.map_adapter()
        source, values = self.map_inputs()
        result = adapter.apply(source, values, source=self.source, target=self.map_target)
        expected = torch.tensor(
            [[[1., 0., 0.], [0.475, 0.275, 0.25]],
             [[1., 0., 0.], [0.1, 0.2, 0.7]],
             [[1., 0., 0.], [0.6, 0.3, 0.1]],
             [[1., 0., 0.], [0.3, 0.24, 0.46]]]
        )
        torch.testing.assert_close(result.probabilities, expected)
        torch.testing.assert_close(result.output, expected @ values.repeat_interleave(2, dim=0))

    def test_provenance_mismatches_are_rejected_even_when_shapes_match(self):
        adapter = self.map_adapter()
        inputs = self.map_inputs()
        changed_layer = replace(self.map_target.layer, revision="rev-c")
        with self.assertRaisesRegex(ValueError, "revision"):
            adapter.apply(*inputs, source=self.source, target=replace(self.map_target, layer=changed_layer))
        for context in (
            replace(self.context, context_id="another-sequence"),
            replace(self.context, key_positions=(4, 7, 8)),
        ):
            with self.subTest(context=context), self.assertRaisesRegex(ValueError, "share tokenized context"):
                adapter.apply(*inputs, source=self.source, target=replace(self.map_target, context=context))
        context = replace(self.context, position_convention="another-rope")
        with self.assertRaisesRegex(ValueError, "position convention"):
            adapter.apply(
                *inputs, source=replace(self.source, context=context), target=replace(self.map_target, context=context)
            )

    def test_mapflow_rejects_invalid_weights_and_source_probabilities(self):
        adapter = self.map_adapter()
        source, values = self.map_inputs()
        shifted = source.clone()
        shifted[0, 0] = torch.tensor([0.5, 0.5, 0.0])
        with self.assertRaisesRegex(ValueError, "future key"):
            adapter.apply(shifted, values, source=self.source, target=self.map_target)
        with self.assertRaisesRegex(ValueError, "row sums"):
            adapter.apply(source * 0.5, values, source=self.source, target=self.map_target)
        for weights in (torch.tensor([[0.6, 0.6]]), torch.tensor([[1.1, -0.1]])):
            with self.subTest(weights=weights), self.assertRaisesRegex(ValueError, "head weights"):
                replace(adapter, head_weights=weights).apply(
                    source, values, source=self.source, target=self.map_target
                )

    def test_lisa_rejects_wrong_rank_and_missing_calibrated_weights(self):
        adapter = self.lisa_adapter()
        inputs = self.lisa_inputs()
        with self.assertRaisesRegex(ValueError, "rank"):
            replace(adapter, rank=2).apply(*inputs, source=self.source, target=self.layer_target)
        with self.assertRaisesRegex(ValueError, "hidden mixer weights"):
            replace(adapter, hidden_weight=None).apply(*inputs, source=self.source, target=self.layer_target)
        with self.assertRaisesRegex(ValueError, "output head dimensions"):
            replace(adapter, output_weight=torch.ones(1, 2)).apply(
                *inputs, source=self.source, target=self.layer_target
            )

    def test_requires_appropriate_source_layer_and_valid_causal_context(self):
        with self.assertRaisesRegex(ValueError, "earlier source layer"):
            replace(self.lisa_adapter(), provenance=self.calibration(self.map_target))
        with self.assertRaisesRegex(ValueError, "different source and target"):
            replace(self.map_adapter(), provenance=self.calibration(self.layer_target))
        with self.assertRaisesRegex(ValueError, "at least one causal key"):
            replace(self.context, query_positions=(1, 8))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            replace(self.context, key_positions=(4, 4, 8))


if __name__ == "__main__":
    unittest.main()
