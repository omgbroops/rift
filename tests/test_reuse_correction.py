import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("PyTorch is needed for reuse calibration tests") from exc

from rift.reuse_correction import QKSample, fit_reuse_correction


SOURCE_HEADS = (2, 0)
TARGET_HEADS = (3, 1)
GAINS = (-1.4, 0.7)


def sample(seed, tokens):
    random = torch.Generator().manual_seed(seed)
    source_query = torch.randn(4, tokens, 1, generator=random)
    source_key = torch.randn(2, tokens, 1, generator=random)
    target_query = torch.zeros(4, tokens, 4)
    target_key = torch.zeros(2, tokens, 4)
    for source_head, target_head, gain in zip(SOURCE_HEADS, TARGET_HEADS, GAINS):
        target_query[target_head, :, 0] = source_query[source_head, :, 0] * gain
        target_query[target_head, :, 1] = torch.randn(tokens, generator=random) * 3
    target_key[..., 0] = source_key[..., 0]
    target_key[..., 1] = torch.randn(2, tokens, generator=random) * 3
    return QKSample(source_query, source_key, target_query, target_key)


def donor_logits(capture):
    query = capture.source_query[list(SOURCE_HEADS)]
    key = capture.source_key[[head // 2 for head in SOURCE_HEADS]]
    return query @ key.transpose(-1, -2)


def target_logits(capture):
    query = capture.target_query[list(TARGET_HEADS)]
    key = capture.target_key[[head // 2 for head in TARGET_HEADS]]
    return query @ key.transpose(-1, -2)


class ReuseCorrectionTests(unittest.TestCase):
    def fit(self, samples, *, steps=8):
        return fit_reuse_correction(
            samples,
            source_heads=SOURCE_HEADS,
            target_heads=TARGET_HEADS,
            rank=1,
            max_rows=12,
            max_keys=16,
            steps=steps,
            target_scale=1.0,
        )

    def test_fit_recovers_residual_and_donor_sign_on_held_out_context(self):
        correction = self.fit([sample(15, 32), sample(79, 19)], steps=60)
        self.assertEqual(correction.query_projection.shape, (2, 4, 1))
        self.assertEqual(correction.key_projection.shape, (2, 4, 1))
        torch.testing.assert_close(correction.donor_gain, torch.tensor(GAINS), rtol=0.12, atol=0.08)
        held_out = sample(913, 23)
        donor = donor_logits(held_out)
        result = correction.apply(donor, held_out.target_query, held_out.target_key, mask=False)
        expected = target_logits(held_out)
        allowed = torch.ones(23, 23, dtype=torch.bool).tril()
        energy = expected[:, allowed].square().sum()
        nmse = (result - expected)[:, allowed].square().sum() / energy
        donor_only = correction.donor_gain[:, None, None] * donor
        donor_nmse = (donor_only - expected)[:, allowed].square().sum() / energy
        self.assertLess(nmse.item(), 0.005)
        self.assertLess(nmse.item(), 0.05 * donor_nmse.item())

    def test_preserves_causal_support_for_already_masked_donor_logits(self):
        capture = sample(51, 20)
        correction = self.fit([capture])
        future = torch.ones(20, 20, dtype=torch.bool).triu(1)
        donor = donor_logits(capture).masked_fill(future, -torch.inf)
        actual = correction.apply(donor, capture.target_query, capture.target_key)
        self.assertTrue(torch.isneginf(actual[:, future]).all().item())
        self.assertTrue(torch.isfinite(actual[:, ~future]).all().item())

    def test_calibration_works_from_inference_tensors(self):
        with torch.inference_mode():
            capture = sample(18, 10)
            correction = self.fit([capture])
            result = correction.apply(donor_logits(capture), capture.target_query, capture.target_key)
        self.assertEqual(result.shape, (2, 10, 10))
        self.assertTrue(torch.isfinite(correction.calibration_nmse).all().item())

    def test_donor_free_control_does_not_depend_on_donor_scores(self):
        capture = sample(17, 16)
        correction = fit_reuse_correction(
            [capture], source_heads=SOURCE_HEADS, target_heads=TARGET_HEADS, rank=1, steps=8,
            use_donor=False,
        )
        donor = donor_logits(capture)
        q, k = capture.target_query, capture.target_key
        torch.testing.assert_close(correction.donor_gain, torch.zeros_like(correction.donor_gain))
        torch.testing.assert_close(correction.apply(donor, q, k), correction.apply(-donor, q, k))

    def test_rejects_unbounded_rows_and_incompatible_layouts(self):
        capture = sample(1, 20)
        with self.assertRaisesRegex(ValueError, "max_rows"):
            fit_reuse_correction(
                [capture], source_heads=SOURCE_HEADS, target_heads=TARGET_HEADS, rank=1, max_rows=129
            )
        with self.assertRaisesRegex(ValueError, "distinct target"):
            fit_reuse_correction([capture], source_heads=SOURCE_HEADS, target_heads=(3, 3), rank=1)
        correction = self.fit([capture])
        with self.assertRaisesRegex(ValueError, "one floating-point donor"):
            correction.apply(donor_logits(capture)[:1], capture.target_query, capture.target_key)
        with self.assertRaisesRegex(ValueError, "GQA layout"):
            correction.apply(donor_logits(capture), capture.target_query, capture.target_key[:1])


if __name__ == "__main__":
    unittest.main()
