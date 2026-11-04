import unittest

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "transformers"}:
        raise
    raise unittest.SkipTest("The transformers extra is needed for cross-layer integration") from exc

from rift.cross_layer import HeadPair, ReusePlan, fresh_prefill, install_attention
from rift.reuse_calibration import choose_pairs, fit_corrections, inspect_model, validate_corrections
from rift.reuse_experiment import _forward


class CrossLayerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.hook = install_attention()
        config = Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=64,
        )
        config._attn_implementation = self.hook
        self.model = Qwen2ForCausalLM(config).eval()
        self.tokens = torch.tensor([[4, 3, 8, 9, 10, 11, 2, 5]])

    def test_inspection_and_receiver_pre_fill_keep_native_decode(self):
        inspection = inspect_model(self.model, [self.tokens])
        self.assertEqual(inspection["capture_shapes"][1], {"q": [4, 8, 8], "k": [2, 8, 8], "v": [2, 8, 8]})
        self.assertEqual(set(inspection["pairs_by_target_layer"]), {1, 2})
        self.assertEqual(set(inspection["mean_adjacent_hidden_cosine"]), {1, 2})
        pairs, _, _ = choose_pairs(inspection, max_pairs=1, heads_per_pair=2, nmse_gate=1, first_source=0)
        plan = ReusePlan(pairs, 4, 2, self.tokens.device)
        with torch.inference_mode():
            result, state = _forward(self.model, self.tokens, plan)
            self.assertGreater(state.reused_heads, 0)
            self.assertEqual(state.dense_qk_macs_omitted, state.reused_heads * 8 * 9 // 2 * 8)
            self.assertEqual(result.past_key_values.get_seq_length(), 8)
            with fresh_prefill(plan) as decode:
                next_token = result.logits.argmax(-1)
                result = self.model(input_ids=next_token, past_key_values=result.past_key_values, use_cache=True)
            self.assertEqual(decode.reused_heads, 0)
            self.assertEqual(result.past_key_values.get_seq_length(), 9)
            self.assertTrue(torch.isfinite(result.logits).all())

    def test_corrected_prefill_runs_selected_targets_and_rowwise_can_share_donor(self):
        pair = HeadPair(0, 1, (1, 1), (2, 3))
        correction = fit_corrections(self.model, [self.tokens], (pair,), rank=2, steps=3)
        errors = validate_corrections(self.model, [self.tokens.flip(-1)], (pair,), correction)
        self.assertEqual(len(errors[1]["learned_float32_output_nmse"]), 2)
        plan = ReusePlan((pair,), 4, 2, self.tokens.device, correction)
        with torch.inference_mode():
            result, state = _forward(self.model, self.tokens, plan)
        self.assertEqual(state.reused_heads, 2)
        self.assertTrue(torch.isfinite(result.logits).all())

    def test_matched_dense_control_executes_the_same_pairs_without_skipping_qk(self):
        pair = HeadPair(0, 1, (0, 1), (1, 3))
        control = ReusePlan((pair,), 4, 2, self.tokens.device, recompute_targets=True)
        with torch.inference_mode():
            reference, _ = _forward(self.model, self.tokens, None)
            output, state = _forward(self.model, self.tokens, control)
        self.assertEqual(state.targets_executed, 1)
        self.assertEqual(state.dense_qk_macs_omitted, 0)
        torch.testing.assert_close(output.logits, reference.logits)

    def test_inactive_registered_backend_matches_stock_sdpa(self):
        with torch.inference_mode():
            reference, _ = _forward(self.model, self.tokens, None)
            self.model.set_attn_implementation("sdpa")
            actual, _ = _forward(self.model, self.tokens, None)
        torch.testing.assert_close(actual.logits, reference.logits, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
