import unittest
from importlib.util import find_spec

try:
    import torch
    from torch.nn import functional as F
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("requires torch") from exc


@unittest.skipUnless(find_spec("transformers") and find_spec("triton"), "requires Transformers and Triton")
class SparseGateTests(unittest.TestCase):
    def test_worst_case_likelihood_and_minimum_paired_speed_are_required(self):
        from rift.phase6_eval import gate

        def case(name, nll, slow):
            quality = {arm: {"forced_kl": 0., "nll_delta": delta, "last_hidden_nmse": 0.,
                             "answer": "same", "score": {"exact_match": True}}
                       for arm, delta in (("dense", 0.), ("risky", nll), ("slow", 0.), ("passing", 0.))}
            return {"id": name, "quality": quality,
                    "trials": {arm: [{"wall_ms": latency}] for arm, latency in (
                        ("dense", 100.), ("risky", 80.), ("slow", slow), ("passing", 97.),
                    )}}

        rows = [case("first", -.1, 90.), case("second", .051, 99.5)]
        selected, decisions = gate(rows)
        self.assertEqual(selected, "passing")
        self.assertFalse(decisions["risky"]["quality_pass"])
        self.assertFalse(decisions["slow"]["speed_pass"])


@unittest.skipUnless(torch.cuda.is_available() and find_spec("triton") and find_spec("transformers"),
                     "requires CUDA, Triton and Transformers")
class DenseCudaTests(unittest.TestCase):
    @torch.inference_mode()
    def test_full_width_epilogue_rounding_and_ragged_rows(self):
        from rift.dense_ffn import fused_projections

        torch.manual_seed(612)
        x = torch.randn(1, 67, 64, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn(256, 64, device=x.device, dtype=x.dtype) / 8
        up = torch.randn_like(gate) / 8
        expected = F.silu(F.linear(x, gate)) * F.linear(x, up)
        out = fused_projections(x, gate, up, tile=(64, 64, 32))
        self.assertEqual(out.shape, expected.shape)
        torch.testing.assert_close(out, expected, atol=2e-5, rtol=.01)

    @torch.inference_mode()
    def test_rms_uses_bf16_cast_and_handles_tail_rows(self):
        from rift.kernels.dense_norm import rms_norm

        torch.manual_seed(613)
        x = torch.randn((1, 17, 2048), dtype=torch.bfloat16, device="cuda")
        x[:, 0] = 0
        weight = torch.randn_like(x[0, 0])
        fp = x.float()
        expected = (fp * torch.rsqrt(fp.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * weight
        actual = rms_norm(x, weight, 1e-6)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=.01)

    def model(self, *, full_width=False):
        from transformers import Qwen2Config, Qwen2ForCausalLM

        width, intermediate, heads = (2048, 11008, 16) if full_width else (128, 256, 2)
        config = Qwen2Config(vocab_size=128, hidden_size=width, intermediate_size=intermediate,
                             num_hidden_layers=1, num_attention_heads=heads, num_key_value_heads=2)
        return Qwen2ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()

    @torch.inference_mode()
    def test_full_width_dispatch_is_causal_and_falls_back_for_padding_and_decode(self):
        from rift.ffn_probe import EventStages
        from rift.ffn_runtime import FFNPolicy, install_ffn, prefill_ffn

        torch.manual_seed(614)
        model = self.model(full_width=True)
        ids = torch.randint(1, 128, (1, 769), device="cuda")
        changed = ids.clone()
        changed[:, 384:] = 2
        batch = ids.repeat(2, 1)[:, :16].contiguous()
        mask = torch.ones_like(batch)
        mask[0, -2:] = 0
        reference = model(input_ids=ids, use_cache=True)
        padded = model(input_ids=batch, attention_mask=mask).logits
        expected_decode = model(input_ids=ids[:, :2], past_key_values=reference.past_key_values).logits
        stages = EventStages()
        policy = FFNPolicy(minimum_tokens=1, fused_dense=True, fused_norm=True, fused_projection=True)
        with install_ffn(model), prefill_ffn(policy, stages):
            result = model(input_ids=ids, use_cache=True)
            alternate = model(input_ids=changed, use_cache=True).logits
            torch.testing.assert_close(result.logits, reference.logits, atol=.012, rtol=.025)
            torch.testing.assert_close(result.logits[:, :384], alternate[:, :384], atol=0, rtol=0)
            self.assertEqual(result.past_key_values.get_seq_length(), 769)
            n = len(stages.events)
            self.assertIn("dense_gate_up_activation", {event[0] for event in stages.events})
            self.assertIn("fused_norm", {event[0] for event in stages.events})
            decoded = model(input_ids=ids[:, :2], past_key_values=result.past_key_values)
            torch.testing.assert_close(decoded.logits, expected_decode, atol=.012, rtol=.025)
            self.assertEqual(decoded.past_key_values.get_seq_length(), 771)
            torch.testing.assert_close(model(input_ids=batch, attention_mask=mask).logits, padded, atol=0, rtol=0)
            self.assertEqual(len(stages.events), n)
            calls = []
            handle = model.model.layers[0].mlp.gate_proj.register_forward_hook(lambda *_: calls.append(1))
            try:
                model(input_ids=ids, use_cache=False, logits_to_keep=1)
            finally:
                handle.remove()
            self.assertEqual(calls, [1])

    @torch.inference_mode()
    def test_graph_leases_fresh_native_caches_and_eager_shape_fallback(self):
        from rift.dense_ffn import FreshPrefillGraph

        torch.manual_seed(615)
        model = self.model()
        ids = torch.randint(1, 128, (1, 67), device="cuda")
        changed = ids.clone()
        changed[:, 33:] = 4

        def forward(tokens):
            return model(input_ids=tokens, use_cache=True)

        graph = FreshPrefillGraph(model, ids, forward)
        past_caches = []
        prefix = None
        for tokens in (ids, changed, ids):
            reference = forward(tokens)
            with graph.request(tokens) as value:
                with self.assertRaisesRegex(RuntimeError, "already leased"):
                    with graph.request(tokens):
                        self.fail("nested graph request entered")
                torch.testing.assert_close(value.logits, reference.logits, atol=0, rtol=0)
                if prefix is None:
                    prefix = value.logits[:, :33].clone()
                torch.testing.assert_close(value.logits[:, :33], prefix, atol=0, rtol=0)
                self.assertEqual(value.past_key_values.get_seq_length(), 67)
                if past_caches:
                    self.assertIsNot(value.past_key_values, past_caches[-1])
                past_caches.append(value.past_key_values)
                for prefill in (value, reference):
                    decoded = model(input_ids=tokens[:, :1], past_key_values=prefill.past_key_values)
                    self.assertEqual(decoded.past_key_values.get_seq_length(), 68)
                    if prefill is value:
                        expected = decoded.logits
                    else:
                        torch.testing.assert_close(decoded.logits, expected, atol=0, rtol=0)
        with graph.request(ids[:, :-1]) as fallback:
            self.assertEqual(fallback.past_key_values.get_seq_length(), 66)
