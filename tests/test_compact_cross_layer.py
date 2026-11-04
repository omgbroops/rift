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


def _model(device, dtype):
    torch.manual_seed(23)
    config = Qwen2Config(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    config._attn_implementation = install_attention()
    return Qwen2ForCausalLM(config).to(device=device, dtype=dtype).eval()


class CompactPolicyTests(unittest.TestCase):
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
