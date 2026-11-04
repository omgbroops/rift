import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("PyTorch is needed for block routing") from exc

from rift.attention import sparse_attention
from rift.kernels.block_routing import route_donor_blocks


class BlockRoutingTests(unittest.TestCase):
    def test_ranked_remote_blocks_use_mapped_gqa_heads_and_pooled_keys(self):
        query = torch.ones(4, 9, 1)
        query[1].neg_()
        query[:, 1::2, :].mul_(-100)
        key = torch.tensor([
            [0., 6., 2., 0., 1., 9., 4., 4., 9.],
            [0., -4., 1., 13., 2., 0., 3., 3., 9.],
        ]).unsqueeze(-1)
        order = torch.tensor([2, 0, 1, 2], dtype=torch.int32)
        plan = route_donor_blocks(query, key, order, block_size=2, max_blocks=3, local_blocks=2)
        early = [[0, -1, -1], [0, 1, -1], [0, 1, 2]]
        expected = torch.tensor([
            early + [[1, 2, 3], [1, 3, 4]],
            early + [[0, 2, 3], [2, 3, 4]],
            early + [[1, 2, 3], [1, 3, 4]],
            early + [[1, 2, 3], [1, 3, 4]],
        ], dtype=torch.int32)
        torch.testing.assert_close(plan, expected)
        self.assertTrue(plan.is_contiguous())

    def test_future_queries_and_keys_cannot_change_earlier_routes(self):
        random = torch.Generator().manual_seed(123)
        query = torch.randn(4, 20, 8, generator=random)
        key = torch.randn(2, 20, 8, generator=random)
        order = torch.tensor([0, 3])
        config = dict(block_size=3, max_blocks=2, local_blocks=1)
        plan = route_donor_blocks(query, key, order, **config)
        # Block 3 may use its query at token 9, and uses no keys in that block to rank.
        query[:, 10:] *= -50
        key[:, 9:] *= 50
        changed = route_donor_blocks(query, key, order, **config)
        torch.testing.assert_close(changed[:, :4], plan[:, :4])

    def test_all_local_and_empty_routes(self):
        query = torch.zeros(2, 7, 1, dtype=torch.bfloat16)
        key = query[:1]
        order = torch.tensor([1, 0])
        all_blocks = route_donor_blocks(query, key, order, block_size=3, max_blocks=None)
        expected = torch.tensor([[0, -1, -1], [0, 1, -1], [0, 1, 2]], dtype=torch.int32)
        torch.testing.assert_close(all_blocks, expected.expand(2, -1, -1))
        local = route_donor_blocks(query, key, order, block_size=3, max_blocks=2)
        expected = torch.tensor([[0, -1], [0, 1], [1, 2]], dtype=torch.int32)
        torch.testing.assert_close(local, expected.expand(2, -1, -1))
        empty = route_donor_blocks(query, key, order[:0], block_size=3)
        self.assertEqual(empty.shape, (0, 3, 3))
        self.assertTrue(empty.is_contiguous())

    def test_matches_reference_block_plan_for_non_tied_scores(self):
        random = torch.Generator().manual_seed(24)
        query = torch.randn(21, 4, 8, generator=random).transpose(0, 1)
        key = torch.randn(21, 2, 8, generator=random).transpose(0, 1)
        order = torch.tensor([3, 0, 1])
        config = dict(block_size=4, max_blocks=4, local_blocks=2)
        reference = sparse_attention(query[None], key[None], key[None], **config)
        expected = reference.block_indices[0].index_select(0, order).int()
        torch.testing.assert_close(route_donor_blocks(query, key, order, **config), expected)

    def test_rejects_bad_shapes_device_metadata_and_counts(self):
        query = torch.zeros(4, 10, 2)
        key = query[:2]
        order = torch.tensor([0])
        with self.assertRaisesRegex(ValueError, "grouped-query heads"):
            route_donor_blocks(query, query[:3], order)
        with self.assertRaisesRegex(ValueError, "token/width"):
            route_donor_blocks(query, key[:, 1:], order)
        with self.assertRaisesRegex(ValueError, "one-dimensional int32 or int64"):
            route_donor_blocks(query, key, order.float())
        with self.assertRaisesRegex(ValueError, "at least local_blocks"):
            route_donor_blocks(query, key, order, max_blocks=1)
        with self.assertRaisesRegex(ValueError, "at least two tokens"):
            route_donor_blocks(query, key, order, block_size=1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the device routing check")
    def test_cuda_bfloat16_routes_match_cpu(self):
        random = torch.Generator().manual_seed(672)
        query = torch.randn(4, 20, 8, generator=random).bfloat16()
        key = torch.randn(2, 20, 8, generator=random).bfloat16()
        order = torch.tensor([3, 0, 2], dtype=torch.int32)
        config = dict(block_size=3, max_blocks=4, local_blocks=2)
        cpu = route_donor_blocks(query, key, order, **config)
        cuda = route_donor_blocks(query.cuda(), key.cuda(), order.cuda(), **config)
        self.assertTrue(cuda.is_cuda)
        torch.testing.assert_close(cuda.cpu(), cpu)


if __name__ == "__main__":
    unittest.main()
