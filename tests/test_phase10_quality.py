import numpy as np
import pytest
import torch
from types import SimpleNamespace

from rift.phase10_quality import forced_batch, generated_batch


def test_heldout_authorization_rejects_changed_source_manifest_or_capacity(tmp_path):
    import json
    from rift.phase10_quality import authorize
    from rift.phase8_quantize import hash_file

    manifest = tmp_path/"manifest.json"
    source = tmp_path/"candidate.py"
    reservation = tmp_path/"reservation.json"
    manifest.write_text('{"heldout":["reserved"]}', encoding="utf-8")
    source.write_text("original = True\n", encoding="utf-8")
    policy = {"manifest_sha256": hash_file(manifest), "sources": {str(source): hash_file(source)},
              "quality_arms": [{"backend": "batch", "batch": 8, "graph": True, "attention": "ordinary"}]}
    reservation.write_text(json.dumps(policy), encoding="utf-8")
    args = SimpleNamespace(backend="batch", splits=["heldout"], reservation=reservation,
                           manifest=manifest, batch=8, eager=False, attention="ordinary")
    authorize(args)
    args.batch = 4
    with pytest.raises(ValueError, match="not reserved"):
        authorize(args)
    args.batch, args.eager = 8, True
    with pytest.raises(ValueError, match="not reserved"):
        authorize(args)
    args.eager = False
    args.attention = "compensated"
    with pytest.raises(ValueError, match="not reserved"):
        authorize(args)
    args.attention = "ordinary"
    source.write_text("changed = True\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed after freezing"):
        authorize(args)
    source.write_text("original = True\n", encoding="utf-8")
    manifest.write_text('{"heldout":["replacement"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="different manifest"):
        authorize(args)


@pytest.fixture(scope="module")
def model():
    if not torch.cuda.is_available():
        pytest.skip("batched qualification requires CUDA")
    pytest.importorskip("triton")
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=128, hidden_size=256, intermediate_size=256,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=1024)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(1071)
    return Qwen2ForCausalLM(cfg).eval().to("cuda", torch.bfloat16)


@torch.inference_mode()
@pytest.mark.parametrize("batch", [2, 4, 8])
def test_forced_lanes_are_causal_independent_and_placement_invariant(model, batch):
    from rift.phase8_graph import StaticDecoder
    decoder = StaticDecoder(model, 512, batch=batch)
    jobs = [([3, 7, 9, 5], [4, 6, 10, 2]), ([14]*275, [11, 12]), ([6, 5, 2], [7, 8, 3])]
    expected = [forced_batch(model, decoder, [job], poison=True)[0][0] for job in jobs]
    actual, states = forced_batch(model, decoder, jobs, poison=True)
    reversed_slots, _ = forced_batch(model, decoder, jobs, placements=list(reversed(range(batch))), poison=True)
    for reference, result, reversed_result in zip(expected, actual, reversed_slots, strict=True):
        assert np.isfinite(result).all()
        assert np.array_equal(reference, result)
        assert np.array_equal(reference, reversed_result)
    assert states and all(len(row["positions"]) == batch for row in states)
    # A label not yet consumed as input cannot alter any scored distribution.
    changed = [(jobs[0][0], [*jobs[0][1][:-1], 99]), jobs[1], jobs[2]]
    future, _ = forced_batch(model, decoder, changed, poison=True)
    assert np.array_equal(actual[0], future[0])
    changed = [(jobs[0][0], [101, *jobs[0][1][1:]]), jobs[1], jobs[2]]
    earlier, _ = forced_batch(model, decoder, changed, poison=True)
    assert np.array_equal(actual[0][0], earlier[0][0])
    assert not np.array_equal(actual[0][1], earlier[0][1])
    assert np.array_equal(actual[1], earlier[1])


@torch.inference_mode()
def test_forced_boundary_ids_and_no_future_label_leakage(model):
    from rift.phase8_graph import StaticDecoder
    decoder = StaticDecoder(model, 512, batch=2)
    for jobs in [[], [([], [3])], [([3], [])], [([128], [2])], [([3], [-1])], [([3]*511, [2, 3])]]:
        if not jobs:
            result, states = forced_batch(model, decoder, jobs)
            assert result == [] and states == []
        else:
            with pytest.raises(ValueError):
                forced_batch(model, decoder, jobs)
    result, _ = forced_batch(model, decoder, [([3]*511, [2])], poison=True)
    assert result[0].shape == (1, model.config.vocab_size)
    with pytest.raises(ValueError):
        forced_batch(model, decoder, [([3], [4])], placements=[0, 0])


@torch.inference_mode()
def test_batched_natural_eos_fixed_caps_and_slot_recycling(model):
    from rift.phase8_graph import StaticDecoder
    decoder = StaticDecoder(model, 512, batch=2)
    jobs = [([3, 7, 9], 7), ([5]*277, 4), ([12, 8, 6], 9)]
    references = [generated_batch(model, decoder, [job], poison=True)[0] for job in jobs]
    assert generated_batch(model, decoder, jobs, poison=True) == references
    original = model.generation_config.eos_token_id
    try:
        first = references[0][0]
        model.generation_config.eos_token_id = [first]
        result = generated_batch(model, decoder, jobs, poison=True)
        assert result[0] == [first]
        assert result[1:] == [generated_batch(model, decoder, [job])[0] for job in jobs[1:]]
        fixed = generated_batch(model, decoder, jobs, poison=True, fixed=True)
        assert [len(x) for x in fixed] == [cap for _, cap in jobs]
    finally:
        model.generation_config.eos_token_id = original
