import numpy as np
import pytest
import torch

from rift.phase8_benchmark import measured
from rift.phase8_quality import likelihood
from rift.phase8_schedule import allocate, verify_inventory
from rift.phase8_sensitivity import tensor_mapping


def test_likelihood_uses_teacher_distribution_and_reference_token():
    baseline = np.log([[0.8, 0.2], [0.6, 0.4]]).astype(np.float32)
    trial = np.log([[0.4, 0.6], [0.5, 0.5]]).astype(np.float32)
    result = likelihood(trial, baseline, [0, 1])
    assert result["token_nll_delta"] == pytest.approx([np.log(2), np.log(0.8)])
    assert result["first_kl"] == pytest.approx(.8 * np.log(2) + .2 * np.log(1 / 3))
    assert likelihood(baseline, baseline, [0, 1])["forced_kl"] == 0
    with pytest.raises(ValueError):
        likelihood(trial[:, :1], baseline, [0, 1])


def test_fixed_work_validates_output_and_cache_progress():
    request = lambda prompt, cap, stop: {"tokens": list(range(cap)), "cache_tokens": len(prompt) + cap - 1,
                                         "prefill_ms": 1, "request_ms": 2, "decode_ms": 1}
    report = measured(request, [("a", [10, 20], 3, False)], 2, 2)
    assert len(report["rows"][0]["trials"]) == 2
    assert report["rows"][0]["trials"][0]["decode_tok_s"] == 2000
    with pytest.raises(RuntimeError, match="requested token cap"):
        measured(lambda prompt, cap, stop: request(prompt, cap - 1, stop), [("a", [10], 3, False)], 1, 2)


def test_precision_budget_uses_analysis_and_exact_tensor_overrides():
    def row(scale):
        return {"family": "gate", "layer": scale,
                "relative_weight_mse": {"q4_k_m": .1, "q6_k": .03, "q8_0": .01},
                "bytes": {"q4_k_m": 10, "q6_k": 14, "q8_0": 20},
                "formats": {"q4_k_m": "Q4_K", "q6_k": "Q6_K", "q8_0": "Q8_0"},
                "interventions": {"analysis": {"case": {"forced_kl": scale, "nll_delta": 0}},
                                  "development": {"case": {"forced_kl": -scale, "nll_delta": 0}}}}
    selected, remain = allocate({"a": row(2), "b": row(4)}, "q4_k_m", 4)
    assert list(selected) == ["b"]
    assert selected["b"]["type"] == "Q6_K"
    assert remain == 0
    baseline = {"b": {"elements": 12, "bytes": 10, "type": "Q4_K"}}
    verify_inventory(baseline, {"b": {"elements": 12, "bytes": 14, "type": "Q6_K"}}, selected)
    with pytest.raises(ValueError, match="unexpected conversion"):
        verify_inventory(baseline, baseline, selected)


def test_qwen_tensor_mapping_covers_tied_head_and_projection_families():
    assert tensor_mapping("token_embd.weight") == ("embedding_head", None, "model.embed_tokens")
    assert tensor_mapping("blk.35.attn_k.weight") == ("attn_k", 35, "model.layers.35.self_attn.k_proj")
    assert tensor_mapping("blk.35.attn_k.bias") is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="static graph replay requires CUDA")
@torch.inference_mode()
def test_graph_replays_fresh_requests_and_masks_stale_cache():
    pytest.importorskip("triton")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from rift.phase8_graph import StaticDecoder, static_capacity
    from rift.phase7_quant import prefill

    assert static_capacity(257) == 512
    config = Qwen2Config(vocab_size=64, hidden_size=256, intermediate_size=256, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024)
    torch.manual_seed(40)
    model = Qwen2ForCausalLM(config).eval().to("cuda", torch.bfloat16)
    decoder = StaticDecoder(model, 520)
    short = torch.tensor([[4, 5, 6, 7]], device="cuda")
    long = torch.full((1, 258), 8, device="cuda", dtype=torch.long)
    first = decoder.request(short, 5, stop=False)
    decoder.request(long, 3, stop=False)
    for key, value in decoder.kv:
        key[:, :, 9:].fill_(float("nan"))
        value[:, :, 9:].fill_(float("nan"))
    repeated = decoder.request(short, 5, stop=False)
    assert first["tokens"] == repeated["tokens"]
    assert repeated["cache_tokens"] == 8
    fresh = prefill(model, short)
    token = fresh.logits[:, -1].argmax(dim=-1, keepdim=True)
    decoder.initialize(fresh.past_key_values, short.size(1), token)
    trial, _ = decoder.advance()
    native = model(input_ids=token, use_cache=True, past_key_values=fresh.past_key_values, logits_to_keep=1)
    torch.testing.assert_close(trial, native.logits, atol=.025, rtol=.025)
    model.generation_config.eos_token_id = [int(token.item())]
    assert decoder.request(short, 4, stop=True)["tokens"] == [token.item()]
