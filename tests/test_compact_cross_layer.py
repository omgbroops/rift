import importlib.util
import unittest

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "transformers"}:
        raise
    raise unittest.SkipTest("the Transformers extra is required") from exc

from rift.cross_layer import CompactReuse, HeadPair, ReusePlan, fresh_prefill, install_attention
from rift.selective_q import selective_projection


def _model(device, dtype):
    torch.manual_seed(23)
    config = Qwen2Config(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    config._attn_implementation = install_attention()
    return Qwen2ForCausalLM(config).to(device=device, dtype=dtype).eval()


class CompactPolicyTests(unittest.TestCase):
    def test_target_only_plan_accepts_consecutive_receivers_without_a_donor(self):
        pairs = (HeadPair(0, 1, (1,), (1,)), HeadPair(1, 2, (2,), (2,)))
        plan = ReusePlan(pairs, 4, 2, torch.device("cpu"),
                         compact=CompactReuse(scores="target", tile_source="target"))
        self.assertEqual(set(plan.targets), {1, 2})
        self.assertFalse(plan.sources)

    def test_cpu_falls_back_without_retaining_state(self):
        model = _model("cpu", torch.float32)
        tokens = torch.arange(1, 12).unsqueeze(0)
        plan = ReusePlan((HeadPair(0, 2, (1,), (2,)),), 4, 2, tokens.device, compact=CompactReuse())
        with torch.inference_mode():
            expected = model(tokens, use_cache=True)
            with fresh_prefill(plan) as state:
                actual = model(tokens, use_cache=True)
        self.assertFalse(plan.compact_available)
        self.assertEqual(state.targets_executed, 0)
        self.assertFalse(state.snapshots)
        torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)

    def test_plan_rejects_incompatible_correction_and_compact(self):
        with self.assertRaisesRegex(ValueError, "separate score representation"):
            ReusePlan((HeadPair(0, 1, (1,), (2,)),), 4, 2, torch.device("cpu"),
                      recompute_targets=True, compact=CompactReuse())


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "requires CUDA and Triton")
class CompactModelTests(unittest.TestCase):
    def test_target_score_controls_match_dense_when_all_tiles_are_visible(self):
        model = _model("cuda", torch.bfloat16)
        tokens = (torch.arange(67, device="cuda") % 61).unsqueeze(0)
        pairs = (HeadPair(0, 2, (1, 1), (0, 2)),)
        with torch.inference_mode():
            dense = model(tokens, use_cache=True)
            for source in ("target", "donor"):
                plan = ReusePlan(pairs, 4, 2, tokens.device, compact=CompactReuse(
                    32, None, routing="triton", packed_plan=True, scores="target", tile_source=source,
                ))
                with fresh_prefill(plan) as state:
                    actual = model(tokens, use_cache=True)
                self.assertEqual(state.targets_executed, 1)
                self.assertFalse(state.snapshots)
                self.assertEqual(actual.past_key_values.get_seq_length(), 67)
                torch.testing.assert_close(actual.logits, dense.logits, atol=0.008, rtol=0.03)
                for dense_layer, actual_layer in zip(dense.past_key_values.layers, actual.past_key_values.layers,
                                                     strict=True):
                    torch.testing.assert_close(actual_layer.keys, dense_layer.keys, atol=0, rtol=0)
                    torch.testing.assert_close(actual_layer.values, dense_layer.values, atol=0, rtol=0)

    def test_selective_q_runs_a_narrow_gemm_and_preserves_native_decode(self):
        model = _model("cuda", torch.bfloat16)
        tokens = (torch.arange(67, device="cuda") % 61).unsqueeze(0)
        pairs = (HeadPair(0, 2, (1,), (2,)),)
        compact = CompactReuse(32, 2, routing="triton", packed_plan=True)
        plan = ReusePlan(pairs, 4, 2, tokens.device, compact=compact)
        attention = model.model.layers[2].self_attn
        original = attention.forward
        full_q_calls = []
        handle = attention.q_proj.register_forward_hook(lambda *_: full_q_calls.append(True))
        try:
            with torch.inference_mode():
                with fresh_prefill(plan):
                    reference = model(tokens, use_cache=True)
                with selective_projection(model, [plan]) as preparation:
                    self.assertGreater(preparation["packed_bytes"], 0)
                    self.assertEqual(plan.selective_q[2][0].size(0), 3 * attention.head_dim)
                    full_q_calls.clear()
                    for grouped in (False, True):
                        plan.grouped_complement = grouped
                        with fresh_prefill(plan) as state:
                            actual = model(tokens, use_cache=True)
                        self.assertEqual(state.targets_executed, 1)
                        torch.testing.assert_close(actual.logits, reference.logits, atol=0.008, rtol=0.03)
                        self.assertEqual(actual.past_key_values.get_seq_length(2), 67)
                    self.assertFalse(full_q_calls)
                    with fresh_prefill(plan) as state:
                        result = model(tokens[:, :1], use_cache=True, past_key_values=actual.past_key_values)
                    self.assertEqual(state.targets_executed, 0)
                    self.assertEqual(result.past_key_values.get_seq_length(), 68)
                    self.assertEqual(len(full_q_calls), 1)
                    with fresh_prefill(plan) as state:
                        suffix = model(tokens[:, :4], use_cache=True, past_key_values=result.past_key_values)
                    self.assertEqual(state.targets_executed, 0)
                    self.assertEqual(suffix.past_key_values.get_seq_length(), 72)
                    self.assertEqual(len(full_q_calls), 2)
                self.assertEqual(attention.forward, original)
        finally:
            handle.remove()

    def test_all_tiles_match_explicit_donor_reuse_and_keep_decode_cache(self):
        model = _model("cuda", torch.bfloat16)
        tokens = (torch.arange(67, device="cuda") % 61).unsqueeze(0)
        pairs = (HeadPair(0, 2, (1, 1), (2, 3)),)
        explicit = ReusePlan(pairs, 4, 2, tokens.device)
        fused = ReusePlan(pairs, 4, 2, tokens.device, compact=CompactReuse(32, None))
        with torch.inference_mode():
            with fresh_prefill(explicit):
                reference = model(tokens, use_cache=True)
            with fresh_prefill(fused) as state:
                actual = model(tokens, use_cache=True)
            self.assertFalse(state.snapshots)
            self.assertEqual(state.reused_heads, 2)
            self.assertGreater(state.replayed_qk_macs_upper_bound, 0)
            self.assertEqual(actual.past_key_values.get_seq_length(), 67)
            torch.testing.assert_close(actual.logits, reference.logits, atol=0.008, rtol=0.03)
            with fresh_prefill(fused) as decode:
                generated = model(tokens[:, :1], use_cache=True, past_key_values=actual.past_key_values)
            self.assertEqual(decode.targets_executed, 0)
            self.assertEqual(generated.past_key_values.get_seq_length(), 68)
            with fresh_prefill(fused):
                again = model(tokens, use_cache=True)
            torch.testing.assert_close(actual.logits, again.logits, atol=0, rtol=0)
            grouped = ReusePlan(pairs, 4, 2, tokens.device, compact=CompactReuse(
                32, None, packed_plan=True, share_identical=True,
            ))
            with fresh_prefill(grouped) as shared:
                deduplicated = model(tokens, use_cache=True)
            self.assertEqual(shared.reused_heads, 2)
            self.assertEqual(shared.replayed_qk_macs_upper_bound * 2, state.replayed_qk_macs_upper_bound)
            torch.testing.assert_close(actual.logits, deduplicated.logits, atol=0, rtol=0)

    def test_batch_and_padding_use_dense_attention(self):
        model = _model("cuda", torch.bfloat16)
        tokens = torch.arange(11, device="cuda").expand(2, -1)
        plan = ReusePlan((HeadPair(0, 1, (1,), (2,)),), 4, 2, tokens.device, compact=CompactReuse())
        padded = torch.ones_like(tokens[:1])
        padded[:, :2] = 0
        with torch.inference_mode():
            for inputs, kwargs in ((tokens, {}), (tokens[:1], {"attention_mask": padded})):
                with fresh_prefill(plan) as state:
                    result = model(inputs, use_cache=True, **kwargs)
                self.assertFalse(state.snapshots)
                self.assertEqual(state.targets_executed, 0)
                torch.testing.assert_close(result.logits, model(inputs, use_cache=True, **kwargs).logits)


if __name__ == "__main__":
    unittest.main()
