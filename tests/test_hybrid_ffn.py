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

from rift.ffn_salience import Predictor
from rift.hybrid_ffn import AdaptiveFFN, ProfileMasks, make_masks, packed_residual
from rift.ffn_runtime import FFNPolicy, LayerFFN, install_ffn, pack_layer, prefill_ffn


class CoreSelectionTests(unittest.TestCase):
    def test_profiles_keep_disjoint_core_at_matched_width(self):
        scores = torch.tensor([[.25, .24, .23, .20, .05, .03],
                               [.24, .25, .02, .02, .24, .23]])
        rows = [{"mass": values[None], "prompt_mass": values} for values in scores]
        masks = make_masks(rows, 2, 2)
        self.assertEqual(masks.core.tolist(), [0, 1])
        for index in range(2):
            self.assertEqual(masks.full(index).unique().numel(), masks.static.numel())
            self.assertFalse(torch.isin(masks.core, masks.residual[index]).any())


@unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "requires CUDA and Triton")
class HybridCudaTests(unittest.TestCase):
    def _model(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM

        config = Qwen2Config(vocab_size=96, hidden_size=64, intermediate_size=256, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2)
        return Qwen2ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()

    def _setup(self, mlp):
        channels = torch.arange(256, device="cuda")
        masks = ProfileMasks(channels[:64], (channels[64:128], channels[128:192]), channels[:128])
        weight = torch.zeros(32, 2, device="cuda")
        weight[0] = torch.tensor([-1., 1.], device="cuda")
        predictor = Predictor(weight, torch.zeros(2, device="cuda"))
        return channels, masks, predictor

    @torch.inference_mode()
    def test_packed_bank_executes_one_residual_and_fuses_the_sum(self):
        torch.manual_seed(607)
        model = self._model()
        mlp = model.model.layers[1].mlp
        _, masks, predictor = self._setup(mlp)
        x = torch.randn(1, 65, 64, device="cuda", dtype=torch.bfloat16)
        x[0, ::32, 0] = torch.tensor([-2, 2, -2], device="cuda", dtype=x.dtype)
        adaptive = AdaptiveFFN("target", 128, core=pack_layer(mlp, masks.core),
                               bank=packed_residual(mlp, masks, x.device), predictor=predictor)
        result, omitted, _ = adaptive.execute(x, None, mlp, 32, nullcontext)
        expected = []
        for chunk, choice in zip(x.split(32, dim=1), (0, 1, 0), strict=True):
            ids = masks.full(choice)
            gate = F.linear(chunk, mlp.gate_proj.weight[ids])
            up = F.linear(chunk, mlp.up_proj.weight[ids])
            expected.append(F.linear(F.silu(gate) * up, mlp.down_proj.weight[:, ids]))
        torch.testing.assert_close(result, torch.cat(expected, dim=1), atol=5e-5, rtol=.03)
        self.assertEqual(omitted, 65 * 128)
        changed = x.clone()
        changed[:, 32:] = -changed[:, 32:]
        alternate, _, _ = adaptive.execute(changed, None, mlp, 32, nullcontext)
        torch.testing.assert_close(result[:, :32], alternate[:, :32], atol=0, rtol=0)

    @torch.inference_mode()
    def test_confidence_prefix_is_causal_and_dense_route_executes_all_channels(self):
        torch.manual_seed(611)
        model = self._model()
        mlp = model.model.layers[1].mlp
        channels, masks, predictor = self._setup(mlp)
        x = torch.zeros(1, 65, 64, device="cuda", dtype=torch.bfloat16)
        x[:, :32] = torch.randn_like(x[:, :32])
        x[0, 32, 0] = .25
        profiles = tuple(pack_layer(mlp, masks.full(i)) for i in range(2))
        adaptive = AdaptiveFFN("confidence", 128, profiles=profiles, larger=pack_layer(mlp, channels[:192]),
                               predictor=predictor, center=torch.zeros(32, device=x.device),
                               scale=torch.ones(32, device=x.device),
                               limits=torch.tensor([.5, 1.5], device=x.device))
        normal, omitted, route = adaptive.execute(x, None, mlp, 32, nullcontext)
        self.assertEqual((omitted, route), (33 * 128, "profile_1"))
        x[0, 32] = 1
        wide, omitted, route = adaptive.execute(x, None, mlp, 32, nullcontext)
        self.assertEqual((omitted, route), (33 * 64, "profile_2"))
        torch.testing.assert_close(normal[:, :32], wide[:, :32], atol=0, rtol=0)
        x[0, 32] = 2
        larger, omitted, route = adaptive.execute(x, None, mlp, 32, nullcontext)
        self.assertEqual((omitted, route), (0, "profile_3"))
        torch.testing.assert_close(normal[:, :32], larger[:, :32], atol=0, rtol=0)
        torch.testing.assert_close(larger, mlp(x), atol=5e-5, rtol=.03)

    @torch.inference_mode()
    def test_hybrid_integration_keeps_prefix_logits_and_cached_decode_native(self):
        torch.manual_seed(615)
        model = self._model()
        mlp = model.model.layers[1].mlp
        _, masks, predictor = self._setup(mlp)
        adaptive = AdaptiveFFN("target", 128, core=pack_layer(mlp, masks.core),
                               bank=packed_residual(mlp, masks, torch.device("cuda")), predictor=predictor)
        policy = FFNPolicy({1: LayerFFN("hybrid_target", adaptive=adaptive)}, group=32, minimum_tokens=2)
        x = torch.arange(1, 66, device="cuda")[None]
        changed = x.clone()
        changed[:, 32:] = 2
        with install_ffn(model), prefill_ffn(policy) as state:
            result = model(input_ids=x, use_cache=True)
            altered = model(input_ids=changed, use_cache=False)
            torch.testing.assert_close(result.logits[:, :32], altered.logits[:, :32], atol=.005, rtol=.02)
            self.assertEqual(state.executed_layers, 2)
            suffix = model(input_ids=x[:, :2], past_key_values=result.past_key_values, use_cache=True)
            self.assertEqual(state.executed_layers, 2)
            self.assertEqual(suffix.past_key_values.get_seq_length(), 67)
