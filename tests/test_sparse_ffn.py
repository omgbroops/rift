from contextlib import nullcontext
from importlib.util import find_spec
import unittest

try:
    import torch
    from torch.nn import functional as F
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("requires torch") from exc

from rift.ffn_salience import energies, features, fit_predictor


class SalienceTests(unittest.TestCase):
    def test_group_features_are_causal_and_weighted_energy_changes_ranking(self):
        x = torch.randn(1, 5, 64)
        changed = x.clone()
        changed[:, 1:4] += 10
        torch.testing.assert_close(features(x, 4), features(changed, 4))
        act = torch.ones(1, 5, 4)
        norm = torch.tensor([1, 1, 4, 4], dtype=torch.float)
        channel, scores = energies(act, norm, 4, 2)
        torch.testing.assert_close(channel[-1], norm)
        torch.testing.assert_close(scores, torch.tensor([[0.2, 0.8], [0.2, 0.8]]))

    def test_predictor_maps_inputs_to_receiver_blocks(self):
        inputs = torch.tensor([[-2.], [-1.], [1.], [2.]])
        scores = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        fitted = fit_predictor(inputs, scores)
        torch.testing.assert_close(fitted.rank(inputs, 1).flatten(), torch.tensor([0, 0, 1, 1], dtype=torch.int32))


@unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "requires CUDA and Triton")
class SparseFFNTests(unittest.TestCase):
    def test_indexed_ffn_matches_selected_channels_in_each_group(self):
        from rift.kernels.sparse_ffn import selected_ffn, swiglu

        torch.manual_seed(410)
        opts = {"device": "cuda", "dtype": torch.bfloat16}
        x = torch.randn(1, 65, 64, **opts)
        gate = torch.randn(256, 64, **opts) * 0.05
        up = torch.randn_like(gate) * 0.05
        down = torch.randn(64, 256, **opts) * 0.05
        ids = torch.tensor([[0, 2], [1, 3]], device=x.device, dtype=torch.int32)
        actual = selected_ffn(x, gate, up, down, ids, 64, 64, nullcontext)
        expected = []
        for j, rows in enumerate(x.split(64, dim=1)):
            chosen = (64 * ids[j, :, None] + torch.arange(64, device=x.device)).flatten()
            g, u = F.linear(rows, gate[chosen]), F.linear(rows, up[chosen])
            expected.append(F.linear(F.silu(g) * u, down[:, chosen]))
            torch.testing.assert_close(swiglu(g, u), F.silu(g) * u, atol=0.004, rtol=0.01)
        torch.testing.assert_close(actual, torch.cat(expected, dim=1), atol=0.003, rtol=0.025)

    def test_model_uses_packed_projection_only_for_fresh_supported_prefill(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from rift.ffn_runtime import FFNPolicy, install_ffn, pack_layer, prefill_ffn

        cfg = Qwen2Config(vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2)
        model = Qwen2ForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
        layer = model.model.layers[1].mlp
        original = layer.forward
        tokens = torch.arange(1, 36, device="cuda")[None, :]
        selected = torch.arange(64, device="cuda")
        policy = FFNPolicy({1: pack_layer(layer, selected)}, minimum_tokens=2)
        with torch.inference_mode(), install_ffn(model), prefill_ffn(policy) as state:
            result = model(input_ids=tokens, use_cache=True)
            self.assertEqual(state.executed_layers, 1)
            self.assertEqual(state.skipped, tokens.numel() * 64)
            self.assertEqual(state.omitted_macs, tokens.numel() * 64 * 64 * 3)
            self.assertEqual(result.past_key_values.get_seq_length(), tokens.size(1))
            suffix = model(input_ids=tokens[:, :2], past_key_values=result.past_key_values, use_cache=True)
            self.assertEqual(suffix.past_key_values.get_seq_length(), tokens.size(1) + 2)
            self.assertEqual(state.executed_layers, 1)
        self.assertEqual(layer.forward, original)
