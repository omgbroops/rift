import unittest

from rift.policy import ModelConfig, Policy, resolve


class PolicyTests(unittest.TestCase):
    def test_ollama_never_claims_control_of_the_runner_cache(self):
        model = ModelConfig("ollama", "qwen3.5:4b")
        with self.assertRaisesRegex(ValueError, "controls prefix reuse"):
            resolve(model, Policy(reuse="off"))
        plan = resolve(model, Policy(attention="sparse", reuse="exact", on_unsupported="fallback"))
        self.assertEqual((plan.attention, plan.reuse), ("dense", "runtime"))
        self.assertEqual(len(plan.fallbacks), 2)

    def test_transformers_sparse_and_reuse_are_not_silently_composed(self):
        model = ModelConfig("transformers", "Qwen/Qwen3.5-4B")
        with self.assertRaisesRegex(ValueError, "no live cache reuse"):
            resolve(model, Policy(attention="sparse", reuse="exact"))
        plan = resolve(model, Policy(attention="sparse", reuse="off", sparse_min_context=8192))
        self.assertEqual(plan.attention, "sparse")
        self.assertEqual(plan.sparse.min_context, 8192)

    def test_vllm_delegates_explicit_kv_memory_and_speculation(self):
        model = ModelConfig("vllm", "Qwen/Qwen3.5-4B")
        plan = resolve(model, Policy(kv_cache="fp8", reuse="exact", speculative_tokens=1, kv_budget_bytes=1024))
        self.assertEqual((plan.kv_cache, plan.reuse, plan.speculative_tokens, plan.kv_budget_bytes),
                         ("fp8", "exact", 1, 1024))


if __name__ == "__main__":
    unittest.main()
