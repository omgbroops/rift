from pathlib import Path
import tempfile
import unittest

try:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    import torch
    from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig
except ModuleNotFoundError as exc:
    if exc.name not in {"tokenizers", "torch", "transformers"}:
        raise
    raise unittest.SkipTest("The transformers extra is needed for the model integration test") from exc

from rift.policy import ModelConfig, Policy
from rift.runtime import Engine


class TransformersRuntimeTests(unittest.TestCase):
    def test_sparse_prefill_runs_only_on_full_attention_layers_in_hybrid_model(self):
        vocabulary = {"<unk>": 0, **{f"v{i}": i + 1 for i in range(63)}}
        tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
        tokenizer.pre_tokenizer = Whitespace()
        config = Qwen3_5TextConfig(
            vocab_size=len(vocabulary), hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=4, linear_value_head_dim=4,
            layer_types=["linear_attention", "full_attention"], max_position_embeddings=64,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            torch.manual_seed(11)
            Qwen3_5ForCausalLM(config).save_pretrained(path)
            PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>").save_pretrained(path)
            model = ModelConfig("transformers", directory, context=32, device="cpu")
            engine = Engine(model, Policy(
                attention="sparse", sparse_min_context=4, sparse_block_size=2,
                sparse_max_blocks=2, sparse_local_blocks=1,
            ))
            short = engine.generate("v1 v2 v3", max_tokens=2)
            long = engine.generate("v1 v2 v3 v4 v5 v6 v7", max_tokens=2)

        self.assertEqual(short.sparse_prefill_calls, 0)
        self.assertEqual(long.sparse_prefill_calls, 1)
        self.assertEqual(long.output_tokens, 2)


if __name__ == "__main__":
    unittest.main()
