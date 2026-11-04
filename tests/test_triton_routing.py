import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("PyTorch is needed for block routing") from exc

from rift.kernels.block_routing import route_donor_blocks
from rift.kernels.triton_routing import route_donor_blocks_triton, triton


class TritonRoutingFallbackTests(unittest.TestCase):
    def test_cpu_preserves_reference_plans_and_validation(self):
        random = torch.Generator().manual_seed(18)
        query = torch.randn(4, 140, 16, generator=random).bfloat16()
        key = torch.randn(2, 140, 16, generator=random).bfloat16()
        mapping = torch.tensor([3, 0, 2], dtype=torch.int32)
        config = dict(block_size=32, max_blocks=3, local_blocks=2)
        expected = route_donor_blocks(query, key, mapping, **config)
        actual = route_donor_blocks_triton(query, key, mapping, **config)
        torch.testing.assert_close(actual, expected)
        with self.assertRaisesRegex(ValueError, "grouped-query heads"):
            route_donor_blocks_triton(query, query[:3], mapping, **config)


@unittest.skipUnless(
    triton is not None and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8,
    "requires Triton and an Ampere or newer CUDA device",
)
class TritonRoutingCudaTests(unittest.TestCase):
    def optimized(self, query, key, mapping, **config):
        with patch(
            "rift.kernels.triton_routing.route_donor_blocks",
            side_effect=AssertionError("expected Triton routing"),
        ):
            plan = route_donor_blocks_triton(query, key, mapping, **config)
        self.assertTrue(plan.is_cuda)
        self.assertTrue(plan.is_contiguous())
        self.assertEqual(plan.dtype, torch.int32)
        return plan

    def test_matches_grouped_reference_at_both_tile_sizes_and_with_tail(self):
        random = torch.Generator().manual_seed(92)
        tokens = 2061
        query = torch.randn(tokens, 8, 128, generator=random).bfloat16().cuda().transpose(0, 1)
        key = torch.randn(tokens, 2, 128, generator=random).bfloat16().cuda().transpose(0, 1)
        for tile, dtype in ((32, torch.int64), (64, torch.int32)):
            with self.subTest(tile=tile):
                mapping = torch.tensor([5, -1, 0, -1, 7, -1, 5], dtype=dtype, device="cuda")[::2]
                config = dict(block_size=tile, max_blocks=13, local_blocks=3)
                actual = self.optimized(query, key, mapping, **config)
                expected = route_donor_blocks(query, key, mapping, **config)
                torch.testing.assert_close(actual, expected)

    def test_exact_ties_keep_smaller_block_ids(self):
        query = torch.zeros(2, 64 * 18 + 5, 16, dtype=torch.float16, device="cuda")
        mapping = torch.tensor([1, 0], dtype=torch.int32, device="cuda")
        plan = self.optimized(query, query[:1], mapping, block_size=64, max_blocks=7, local_blocks=2)
        expected = torch.full(plan.shape, -1, dtype=plan.dtype)
        for query_block in range(plan.size(1)):
            local_first = max(0, query_block - 1)
            selected = list(range(min(5, local_first))) + list(range(local_first, query_block + 1))
            expected[:, query_block, :len(selected)] = torch.tensor(selected)
        torch.testing.assert_close(plan.cpu(), expected)

    def test_all_block_and_local_only_direct_plans(self):
        query = torch.ones(4, 33 * 32 + 3, 32, dtype=torch.float16, device="cuda")
        key = query[:2]
        mapping = torch.tensor([0, 3, 1], device="cuda")
        for budget in (None, 3):
            with self.subTest(budget=budget):
                config = dict(block_size=32, max_blocks=budget, local_blocks=3)
                expected = route_donor_blocks(query, key, mapping, **config)
                torch.testing.assert_close(self.optimized(query, key, mapping, **config), expected)


if __name__ == "__main__":
    unittest.main()
