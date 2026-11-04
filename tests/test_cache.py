from dataclasses import replace
import unittest

from rift.cache import (
    BufferSpec,
    CacheIdentity,
    CacheRecord,
    LayerKind,
    LayerSpec,
    PrefixCache,
    Representation,
    StateBuffer,
)


def hybrid_identity() -> CacheIdentity:
    return CacheIdentity(
        model="example-hybrid",
        model_revision="weights-a",
        tokenizer_revision="vocab-a",
        owner="tenant-a",
        position_signature="causal-text-rope-a",
        runtime_abi="test-runtime-little-endian-v1",
        layers=(
            LayerSpec(
                LayerKind.GATED_DELTA,
                (BufferSpec("conv", (2,), "f16"), BufferSpec("recurrent", (2, 3), "f32")),
            ),
            LayerSpec(
                LayerKind.ATTENTION,
                (BufferSpec("key", (2, None, 4), "f16"), BufferSpec("value", (2, None, 4), "f16")),
            ),
        ),
    )


def record(identity, tokens, *, generation=0, positions=None):
    if positions is None:
        positions = tuple(range(len(tokens)))
    state = tuple(
        tuple(
            StateBuffer(index, spec.component, len(tokens), bytes(spec.nbytes(len(tokens))))
            for spec in layer.buffers
        )
        for index, layer in enumerate(identity.layers)
    )
    return CacheRecord(identity, generation, tokens, positions, state)


class PrefixCacheTests(unittest.TestCase):
    def setUp(self):
        self.identity = hybrid_identity()
        self.cache = PrefixCache(2048)

    def lookup(self, tokens, *, identity=None, positions=None, generation=None):
        if positions is None:
            positions = tuple(range(len(tokens)))
        if generation is None:
            generation = self.cache.generation
        return self.cache.lookup(identity or self.identity, tokens, positions, generation=generation)

    def test_longest_exact_prefix_leaves_a_token_to_replay(self):
        one = record(self.identity, (5,))
        two = record(self.identity, (5, 6))
        self.assertTrue(self.cache.publish(two))
        self.assertTrue(self.cache.publish(one))
        self.assertIs(self.lookup((5, 6, 7)), two)
        self.assertIs(self.lookup((5, 6)), one)
        self.assertIsNone(self.lookup((5,)))
        self.assertIsNone(self.lookup((6, 7, 8)))

    def test_provenance_and_positions_do_not_share_state(self):
        self.cache.publish(record(self.identity, (5, 6)))
        self.assertIsNone(self.lookup((5, 6, 7), positions=(1, 2, 3)))
        for field in (
            "model", "model_revision", "tokenizer_revision", "owner",
            "position_signature", "runtime_abi",
        ):
            with self.subTest(field=field):
                changed = replace(self.identity, **{field: "different"})
                self.assertIsNone(self.lookup((5, 6, 7), identity=changed))
        changed_layout = replace(self.identity, layers=self.identity.layers[::-1])
        self.assertIsNone(self.lookup((5, 6, 7), identity=changed_layout))

    def test_only_dense_untransformed_checkpoints_are_admitted(self):
        for representation in Representation:
            if representation is Representation.DENSE:
                continue
            identity = replace(self.identity, representation=representation)
            with self.subTest(representation=representation):
                self.assertFalse(self.cache.publish(record(identity, (1, 2))))
        transformed = replace(self.identity, transforms=("position-repair",))
        self.assertFalse(self.cache.publish(record(transformed, (1, 2))))
        self.assertEqual(self.cache.used_bytes, 0)

    def test_hybrid_state_must_be_complete_labeled_and_aligned(self):
        checkpoint = record(self.identity, (1, 2))
        (conv, recurrent), (key, value) = checkpoint.state
        with self.assertRaisesRegex(ValueError, "incomplete checkpoint"):
            replace(checkpoint, state=((conv,), (key, value)))
        with self.assertRaisesRegex(ValueError, "different boundary"):
            replace(checkpoint, state=((conv, replace(recurrent, prefix_length=1)), (key, value)))
        with self.assertRaisesRegex(ValueError, "expected key"):
            replace(checkpoint, state=((conv, recurrent), (value, key)))
        with self.assertRaisesRegex(ValueError, "wrong byte length"):
            replace(checkpoint, state=((conv, recurrent), (key, replace(value, data=b""))))
        with self.assertRaisesRegex(ValueError, "immutable"):
            replace(key, data=bytearray(key.data))

    def test_lru_eviction_replacement_and_size_accounting(self):
        a = record(self.identity, (1,))
        b = record(self.identity, (2,))
        c = record(self.identity, (3,))
        self.cache = PrefixCache(a.nbytes + b.nbytes)
        self.assertTrue(self.cache.publish(a))
        self.assertTrue(self.cache.publish(b))
        self.assertIs(self.lookup((1, 0)), a)
        self.assertTrue(self.cache.publish(c))
        self.assertIsNone(self.lookup((2, 0)))
        self.assertEqual(self.cache.used_bytes, a.nbytes + c.nbytes)
        replacement = record(self.identity, (1,))
        self.assertTrue(self.cache.publish(replacement))
        self.assertIs(self.lookup((1, 0)), replacement)
        self.assertEqual(self.cache.used_bytes, replacement.nbytes + c.nbytes)
        self.assertFalse(self.cache.publish(record(self.identity, tuple(range(10)))))
        self.assertEqual(self.cache.used_bytes, replacement.nbytes + c.nbytes)

    def test_invalidated_generation_rejects_late_checkpoints(self):
        old = record(self.identity, (1, 2))
        self.cache.publish(old)
        generation = self.cache.invalidate()
        self.assertEqual(self.cache.used_bytes, 0)
        self.assertFalse(self.cache.publish(old))
        self.assertIsNone(self.lookup((1, 2, 3)))
        new = record(self.identity, (1, 2), generation=generation)
        self.assertTrue(self.cache.publish(new))
        self.assertIsNone(self.lookup((1, 2, 3), generation=old.generation))
        self.assertIs(self.lookup((1, 2, 3)), new)
