from importlib.util import find_spec
from types import SimpleNamespace
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("requires torch") from exc

from rift.speculative import PromptLookup, crop_to, generate, greedy_commit, sampled_commit


class Cache:
    def __init__(self):
        self.layers = [SimpleNamespace(keys=torch.empty(0, dtype=torch.long), values=torch.empty(0, dtype=torch.long))]

    def get_seq_length(self):
        return self.layers[0].keys.numel()

    def crop(self, remove):
        if remove >= 0:
            raise ValueError("expected a negative removal count")
        self.layers[0].keys = self.layers[0].keys[:remove]
        self.layers[0].values = self.layers[0].keys


class DeterministicModel:
    def __init__(self):
        self.calls = []

    def __call__(self, input_ids, past_key_values=None, **kwargs):
        cache = past_key_values or Cache()
        layer = cache.layers[0]
        self.calls.append(input_ids.size(1))
        all_tokens = torch.cat((layer.keys, input_ids[0]))
        # Every next token depends on the entire preceding cache.
        target = (all_tokens.cumsum(0) + 1).remainder(11)[-input_ids.size(1):]
        logits = torch.nn.functional.one_hot(target, 11).float()[None] * 10
        layer.keys = layer.values = all_tokens
        return SimpleNamespace(logits=logits, past_key_values=cache)


class SpeculationTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("transformers"), "requires Transformers")
    def test_native_dynamic_cache_rollback_removes_only_uncommitted_suffix(self):
        from transformers import DynamicCache

        cache = DynamicCache()
        keys = torch.arange(12).reshape(1, 1, 6, 2)
        cache.update(keys, keys, 0)
        crop_to(cache, 4)
        crop_to(cache, 4)
        self.assertEqual(cache.get_seq_length(), 4)
        torch.testing.assert_close(cache.layers[0].keys, keys[..., :4, :])

    def test_parallel_verification_and_rollback_match_deterministic_greedy(self):
        class AlternatingDraft:
            def propose(self, history, count):
                correct = (sum(history) + 1) % 11
                rejected = (sum(history) + correct + 2) % 11
                return [correct, rejected][:count], None

            def commit(self, prefix_length):
                pass

        ids = torch.tensor([[3, 1, 4, 1]])
        dense, spec = DeterministicModel(), DeterministicModel()
        base = generate(dense, ids, dense, 24)
        actual = generate(spec, ids, spec, 24, drafter=AlternatingDraft(), proposal_length=2)
        self.assertEqual(actual["tokens"], base["tokens"])
        self.assertEqual(actual["cache_tokens"], ids.size(1) + 23)
        self.assertGreater(actual["rejected_rounds"], 0)
        self.assertLess(actual["forwards"], base["forwards"])
        self.assertIn(3, spec.calls[1:])

    def test_bonus_and_prompt_lookup_require_a_known_continuation(self):
        self.assertEqual(greedy_commit(torch.eye(3), [0, 1]), (2, 2))
        lookup = PromptLookup()
        self.assertEqual(lookup.propose([1, 2, 3, 4, 1, 2], 2), ([3, 4], None))
        self.assertEqual(PromptLookup().propose([1, 2, 3], 2), ([], None))

    def test_sampled_rejection_and_point_mass_preserve_target_marginal(self):
        generator = torch.Generator().manual_seed(7201)
        p = torch.tensor([[.12, .29, .59], [.2, .3, .5]])
        q = torch.tensor([[.76, .14, .10]])
        for point_mass in (False, True):
            counts = [0, 0, 0]
            trials = 5000
            for _ in range(trials):
                proposal = 0 if point_mass else torch.multinomial(q[0], 1, generator=generator).item()
                accepted, corrected = sampled_commit(p, [proposal], None if point_mass else q, generator)
                counts[proposal if accepted else corrected] += 1
            torch.testing.assert_close(torch.tensor(counts) / trials, p[0], atol=.025, rtol=0)


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
                     and find_spec("triton") and hasattr(torch, "float4_e2m1fn_x2")
                     and hasattr(torch, "float8_e8m0fnu"), "requires SM120 and native low-precision CUDA support")
class NativePrecisionTests(unittest.TestCase):
    @torch.inference_mode()
    def test_fp8_and_block_scaled_native_gemms_with_ragged_rows(self):
        from rift.mixed_precision import factor_for, gemm, quantize

        torch.manual_seed(7202)
        x = torch.randn(17, 192, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(128, 192, dtype=x.dtype, device=x.device) * .06
        x[:, :64] *= 7
        x[0, 64:] *= .1
        expected = (x @ w.T).float()
        for mode, bound in (("fp8", .004), ("mxfp8", .004), ("nvfp4", .045)):
            with self.subTest(mode=mode):
                a, b = (quantize(t, None if mode == "mxfp8" else factor_for(t.abs().amax(), mode), mode)
                        for t in (x, w))
                output = gemm(a, b).float()
                self.assertEqual(output.shape, expected.shape)
                self.assertLess((output - expected).square().sum().item() / expected.square().sum().item(), bound)

    @torch.inference_mode()
    def test_module_swap_preserves_bf16_parameters_and_restores_on_failure(self):
        from rift.mixed_precision import MixedPlan

        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.projections = torch.nn.Module()
        model.model.projections.linear = torch.nn.Linear(64, 64, dtype=torch.bfloat16, device="cuda").eval()
        model.lm_head = torch.nn.Linear(64, 64, dtype=torch.bfloat16, device="cuda").eval()
        original = model.model.projections.linear
        weights = original.weight.clone()
        plan = MixedPlan(model, lambda name: "fp8" if name == "projections.linear" else None,
                         {"projections.linear": torch.tensor(4., device="cuda")})
        with self.assertRaisesRegex(ValueError, "force restoration"):
            with plan.activate():
                wrapped = model.model.projections.linear
                self.assertIs(wrapped.weight, original.weight)
                with self.assertRaisesRegex(RuntimeError, "already leased"):
                    with plan.activate():
                        self.fail("nested lease entered")
                self.assertEqual(wrapped(torch.ones(1, 1, 64, device="cuda", dtype=torch.bfloat16)).dtype,
                                 torch.bfloat16)
                raise ValueError("force restoration")
        self.assertIs(model.model.projections.linear, original)
        torch.testing.assert_close(weights, original.weight, atol=0, rtol=0)
