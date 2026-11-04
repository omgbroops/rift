import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("PyTorch is needed for fused reuse tests") from exc

from rift.kernels.fused_reuse import fused_reuse, triton


MAPPING = ((2, 0, 1, 0), (0, 2, 0, 1))


def reference(query, key, value, plans, mapping, *, block_size, scale):
    tokens = query.size(1)
    positions = torch.arange(tokens, device=query.device)
    blocks = positions // block_size
    causal = positions[None, :] <= positions[:, None]
    results = []
    for index, (_, q_head, k_head, v_head) in enumerate(mapping):
        selected = plans[index, blocks, :, None] == blocks[None, None, :]
        allowed = causal & selected.any(dim=1)
        scores = (query[q_head].float() @ key[k_head].float().T) * scale
        probabilities = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
        results.append((probabilities @ value[v_head].float()).to(value.dtype))
    return results


class FusedReuseInputTests(unittest.TestCase):
    def test_cpu_fails_before_device_kernel_launch(self):
        data = torch.empty((1, 8, 16), dtype=torch.bfloat16)
        plan = torch.zeros((1, 1, 1), dtype=torch.int32)
        mapping = torch.zeros((1, 4), dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "CUDA device"):
            fused_reuse(data, data, data, plan, mapping, data.transpose(0, 1), block_size=32)

    def test_rejects_query_tile_larger_than_logical_block(self):
        data = torch.empty((1, 8, 16), dtype=torch.bfloat16)
        plan = torch.zeros((1, 1, 1), dtype=torch.int32)
        mapping = torch.zeros((1, 4), dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "query_tile"):
            fused_reuse(data, data, data, plan, mapping, data.transpose(0, 1), block_size=32, query_tile=64)


@unittest.skipUnless(torch.cuda.is_available() and triton is not None, "requires CUDA and Triton")
class FusedReuseCudaTests(unittest.TestCase):
    def inputs(self, tokens, width, dtype, *, strided):
        random = torch.Generator(device="cuda").manual_seed(19)

        def data(heads):
            if strided:
                raw = torch.randn((heads, width, 2 * tokens), device="cuda", dtype=dtype, generator=random)
                return raw[..., ::2].transpose(1, 2)
            return torch.randn((heads, tokens, width), device="cuda", dtype=dtype, generator=random)

        return data(3), data(2), data(2)

    def check_attention(self, query, key, value, plan, *, block_size, scale, strided, **options):
        tokens, width = query.shape[1:]
        mapping = torch.tensor(MAPPING, device="cuda", dtype=torch.int32)
        if strided:
            mapping = mapping.T.contiguous().T
            plan_view = torch.empty((*plan.shape[:-1], plan.size(-1) * 2), device="cuda", dtype=torch.int32)
            plan_view[..., ::2].copy_(plan)
            plan = plan_view[..., ::2]
            output = torch.full((3, width, 2 * tokens), -9, device="cuda", dtype=query.dtype)[..., ::2]
            output = output.permute(2, 0, 1)
        else:
            output = torch.full((tokens, 3, width), -9, device="cuda", dtype=query.dtype)
        self.assertIs(
            fused_reuse(query, key, value, plan, mapping, output, block_size=block_size, scale=scale, **options),
            output,
        )
        expected = reference(query, key, value, plan, MAPPING, block_size=block_size, scale=scale)
        tolerance = 0.018 if query.dtype == torch.bfloat16 else 0.003
        for index, (out_head, _, _, _) in enumerate(MAPPING):
            torch.testing.assert_close(output[:, out_head], expected[index], rtol=tolerance, atol=tolerance)
        self.assertTrue((output[:, 1] == -9).all().item())
        return output

    def test_all_blocks_match_dense_causal_attention_with_tail_and_strides(self):
        for dtype, width, block_size in (
            (torch.float16, 16, 32),
            (torch.bfloat16, 128, 64),
            (torch.bfloat16, 256, 32),
        ):
            with self.subTest(dtype=dtype, width=width, block_size=block_size):
                tokens = 2 * block_size + 11
                query, key, value = self.inputs(tokens, width, dtype, strided=True)
                # All causal blocks in a deliberately different traversal order.
                plan = torch.tensor(
                    [[[0, -1, -1], [1, -1, 0], [2, 1, 0]]] * len(MAPPING),
                    device="cuda", dtype=torch.int32,
                )
                self.check_attention(query, key, value, plan, block_size=block_size, scale=width**-0.5, strided=True)

    def test_sparse_plan_matches_selected_keys_and_excludes_future_tiles(self):
        tokens, width = 74, 64
        query, key, value = self.inputs(tokens, width, torch.bfloat16, strided=False)
        plan = torch.tensor(
            [
                [[0, 2, -1], [1, -1, -1], [2, -1, 0]],
                [[-1, 0, -1], [1, 0, -1], [1, 2, -1]],
            ],
            device="cuda", dtype=torch.int32,
        )
        self.check_attention(query, key, value, plan, block_size=32, scale=0.21, strided=False)

    def test_packed_matches_generic_with_partial_tail_and_split_query_tiles(self):
        plan = torch.tensor(
            [
                [[0, -1], [1, 0], [0, 2], [3, 1]],
                [[0, -1], [0, 1], [1, 2], [2, 3]],
            ],
            device="cuda", dtype=torch.int32,
        )
        for block_size, query_tile in ((32, 32), (64, 64), (64, 32)):
            with self.subTest(block_size=block_size, query_tile=query_tile):
                tokens, width = 3 * block_size + 19, 128
                query, key, value = self.inputs(tokens, width, torch.bfloat16, strided=True)
                settings = {"block_size": block_size, "scale": width**-0.5, "strided": True}
                generic = self.check_attention(query, key, value, plan, **settings)
                packed = self.check_attention(
                    query, key, value, plan, packed_plan=True, query_tile=query_tile, **settings
                )
                torch.testing.assert_close(packed, generic, rtol=0.018, atol=0.018)

    def test_output_aliases_match_expanded_replay_and_skip_padding(self):
        tokens, width = 143, 128
        query, key, value = self.inputs(tokens, width, torch.bfloat16, strided=False)
        plan = torch.tensor(
            [[[0, -1], [1, 0], [0, 2]], [[0, -1], [0, 1], [2, 1]]],
            device="cuda", dtype=torch.int32,
        )
        aliases = torch.tensor([[1, 3], [4, -1]], device="cuda", dtype=torch.int32)
        mapping = torch.tensor(MAPPING, device="cuda", dtype=torch.int32)
        expanded_mapping = torch.tensor(
            [*MAPPING, (1, 0, 1, 0), (3, 0, 1, 0), (4, 2, 0, 1)],
            device="cuda", dtype=torch.int32,
        )
        output = torch.full((tokens, 6, width), -9, device="cuda", dtype=query.dtype)
        expected = torch.full_like(output, -9)
        options = {"block_size": 64, "query_tile": 32, "packed_plan": True}
        fused_reuse(query, key, value, plan, mapping, output, output_aliases=aliases, **options)
        fused_reuse(query, key, value, plan[[0, 1, 0, 0, 1]], expanded_mapping, expected, **options)
        torch.testing.assert_close(output, expected, rtol=0.018, atol=0.018)
        for primary, alias in ((2, 1), (2, 3), (0, 4)):
            torch.testing.assert_close(output[:, primary], output[:, alias], rtol=0, atol=0)
        self.assertTrue((output[:, 5] == -9).all().item())

    def test_rejects_malformed_plan_without_launch(self):
        query, key, value = self.inputs(16, 32, torch.bfloat16, strided=False)
        output = torch.empty((16, 3, 32), device="cuda", dtype=query.dtype)
        mapping = torch.tensor(MAPPING, device="cuda", dtype=torch.int32)
        plan = torch.zeros((2, 1, 1), device="cuda", dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "plan must be int32"):
            fused_reuse(query, key, value, plan, mapping, output, block_size=32)


if __name__ == "__main__":
    unittest.main()
