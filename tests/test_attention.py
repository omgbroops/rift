import math
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("PyTorch is needed for the attention tests") from exc

from rift.attention import dense_attention, sparse_attention


def causal_reference(query, key, value, *, blocks=None, block_size=1, scale=None):
    group_size = query.size(1) // key.size(1)
    key = key.repeat_interleave(group_size, dim=1)
    value = value.repeat_interleave(group_size, dim=1)
    scores = query @ key.transpose(-1, -2)
    scores *= scale if scale is not None else 1 / math.sqrt(query.size(-1))
    key_positions = torch.arange(key.size(-2))
    query_positions = key_positions[-query.size(-2) :]
    keep = key_positions <= query_positions[:, None]
    if blocks is not None:
        per_query_blocks = blocks[:, :, query_positions // block_size, :]
        keep = keep & (key_positions[:, None] // block_size == per_query_blocks[..., None, :]).any(-1)
    return scores.masked_fill(~keep, float("-inf")).softmax(-1) @ value


class AttentionTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(9)
        self.query = torch.randn(2, 6, 11, 5, generator=generator)
        self.key = torch.randn(2, 2, 11, 5, generator=generator)
        self.value = torch.randn(2, 2, 11, 3, generator=generator)

    def test_dense_prefill_and_suffix_with_grouped_heads(self):
        for count in (11, 4, 1):
            with self.subTest(query_tokens=count):
                query = self.query[..., -count:, :]
                actual = dense_attention(query, self.key, self.value, scale=0.7)
                expected = causal_reference(query, self.key, self.value, scale=0.7)
                torch.testing.assert_close(actual, expected)

    def test_sparse_matches_selected_token_reference(self):
        result = sparse_attention(
            self.query, self.key, self.value, block_size=3, max_blocks=2, local_blocks=1, scale=0.7
        )
        self.assertEqual(result.block_indices.shape, (2, 6, 4, 2))
        expected = causal_reference(
            self.query, self.key, self.value, blocks=result.block_indices, block_size=3, scale=0.7
        )
        torch.testing.assert_close(result.output, expected)
        dense = dense_attention(self.query, self.key, self.value, scale=0.7)
        torch.testing.assert_close(result.output[..., :6, :], dense[..., :6, :])
        self.assertGreater(torch.linalg.vector_norm(result.output - dense).item(), 0.1)

    def test_budget_retains_local_and_selects_by_query_head(self):
        query = torch.ones(1, 2, 8, 1)
        query[:, 1] *= -1
        key = torch.tensor([10.0, 10.0, -10.0, -10.0, 1.0, 1.0, 0.0, 0.0]).reshape(1, 1, 8, 1)
        value = torch.arange(8.0).reshape(1, 1, 8, 1)
        result = sparse_attention(query, key, value, block_size=2, max_blocks=3, local_blocks=2)
        self.assertEqual(result.block_indices[0, :, -1].tolist(), [[0, 2, 3], [1, 2, 3]])

    def test_sparse_mask_blocks_future_values(self):
        query = torch.zeros(1, 1, 7, 1)
        key = torch.zeros_like(query)
        value = torch.arange(7.0).reshape_as(query)
        result = sparse_attention(query, key, value, block_size=2, max_blocks=1, local_blocks=1)
        self.assertEqual(result.block_indices.flatten().tolist(), [0, 1, 2, 3])
        torch.testing.assert_close(result.output.flatten(), torch.tensor([0., 0.5, 2., 2.5, 4., 4.5, 6.]))

    def test_future_queries_cannot_change_sparse_selection_for_earlier_tokens(self):
        # Changing the second query in the final block would flip a pooled-Q selector.
        query = torch.ones(1, 1, 8, 1)
        key = torch.tensor([10., 10., -10., -10., 0., 0., 0., 0.]).reshape_as(query)
        value = torch.arange(8.).reshape_as(query)
        before = sparse_attention(
            query[..., :7, :], key[..., :7, :], value[..., :7, :],
            block_size=2, max_blocks=2, local_blocks=1,
        )
        query[..., -1, :] = -100.
        after = sparse_attention(query, key, value, block_size=2, max_blocks=2, local_blocks=1)
        torch.testing.assert_close(before.block_indices, after.block_indices)
        torch.testing.assert_close(before.output, after.output[..., :7, :])

    def test_full_budget_delegates_to_dense(self):
        for block_size, count in ((20, 1), (3, 4)):
            with self.subTest(block_size=block_size):
                result = sparse_attention(
                    self.query, self.key, self.value, block_size=block_size, max_blocks=8
                )
                self.assertEqual(result.block_indices.shape, (2, 6, count, count))
                self.assertEqual(result.block_indices[0, 0, 0].tolist(), [0] + [-1] * (count - 1))
                torch.testing.assert_close(result.output, dense_attention(self.query, self.key, self.value))

    def test_incompatible_inputs_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, "GQA"):
            dense_attention(self.query[:, :3], self.key, self.value)
        with self.assertRaisesRegex(ValueError, "dtype"):
            dense_attention(self.query, self.key.double(), self.value)
        with self.assertRaisesRegex(ValueError, "full prefills"):
            sparse_attention(self.query[..., 1:, :], self.key, self.value)
        with self.assertRaisesRegex(ValueError, "block count"):
            sparse_attention(self.query, self.key, self.value, max_blocks=1, local_blocks=2)


if __name__ == "__main__":
    unittest.main()
