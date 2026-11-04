# Architecture and integration status

## Execution and ownership

1. The CLI or local HTTP endpoint constructs a model configuration and resolves the optimization policy. Unsupported opt-ins error by default. Set `on_unsupported = "fallback"` to accept the compatible configuration and see the reasons in the plan.
2. The adapter owns model loading and tokenization. Ollama resolves its installed tag. vLLM and Transformers accept a model identifier or path and an optional revision. Set the Ollama revision to an installed digest if the tag must match a particular artifact.
3. The backend owns tensors, allocation, cache positions, prefill, and decode. The Ollama and vLLM adapters leave the native attention and scheduling implementations in place. The Transformers adapter swaps only the full-attention operator for eligible fresh, unpadded single-sequence prefills.
4. Return generated text, token counts, cached prompt tokens where exposed, and elapsed time. Transformers reports the number of calls that actually used the sparse path.

### Attention and cache representations

- Dense and sparse tensor APIs use post-RoPE `Q[B,Hq,Tq,D]`, `K[B,Hkv,Tk,D]` and `V[B,Hkv,Tk,Dv]`. Grouped query heads map to their contiguous KV group. Sparse prefill scores previous key blocks by pooled K against the first query of the current block, retains recent blocks and runs causal SDPA on gathered tokens. Selection does not look at future queries. This gather reference still launches per query block, and its latency relative to fused dense attention is unknown.
- Qwen3.5-4B interleaves eight full-attention layers with 24 Gated DeltaNet layers. Transformers retains the existing Q/K normalization, rotary embeddings, output gate, and recurrent-state updates. Decode and masked requests call the original SDPA interface. A shorter prompt or a budget that already covers every block also selects dense attention.
- The external checkpoint store accepts immutable dense full-attention KV plus any hybrid convolution and recurrent payloads at the same valid prefix boundary. Cache identity includes the model and tokenizer revisions, position convention, backend layout, owner and generation. Lookup compares tokens and absolute positions, reserves a token for logits replay, and evicts LRU payloads under a byte budget. Runtime-native caches stay with their owning processes. No production runtime currently exports into this store.
- Layer logit alignment and cross-model probability translation use distinct APIs and require supplied calibrated weights plus matching token context, revision and layer metadata. The former combines a source logit map and target low-rank Q/K correction before normalization. The latter mixes causal probability maps before applying target V. The offline structural analyzer ranks only supplied candidate pairs using numerical probability error and position-aware overlap. These references do not alter the serving path.

## Compatibility

| Mechanism | Ollama | vLLM adapter | Transformers Qwen3.5 adapter |
| --- | --- | --- | --- |
| Full attention | Native, verified on Sonion | Native, GPU run pending | SDPA, verified in miniature hybrid model |
| Dynamic sparse prefill | No tensor hook | No registered Rift backend | Rift pooled-key selector, CPU integration verified |
| Exact prefix reuse | Native and measured, controlled by Ollama | Optional backend prefix cache with fixed owner namespace | Off |
| KV precision | Process-wide native formats, f16 and q8_0 measured | Optional native FP8, runtime checks kernel/model compatibility | Native model/cache dtype |
| Cache byte budget | No control through adapter | Delegated to `kv_cache_memory_bytes` | No control through adapter |
| Speculative decoding | Runner defaults | Optional MTP, requires a model and runtime that support it | Off |
| LiSA / MapFlow | Offline tensor references only | Offline tensor references only | Offline tensor references only |
| Cache reconstruction / external transfer | No tensor hook | No Rift connector | No Rift connector |

Exact reuse in a runtime with quantized KV reuses the state of that quantized execution. Cache entries from incompatible precisions, sparse schedules and model revisions are different domains. Combining approximate prefill with exact prefix reuse requires end-to-end tests for append and chunk-boundary invariance. Gated DeltaNet also needs a compatible recurrent checkpoint for every shared prefix boundary. The Transformers sparse configuration keeps cross-request reuse off.

Ollama controls prefix reuse within its own process and exposes no per-owner namespace in this adapter. For the vLLM embedding API, derive the owner from a trusted caller identity. The bundled local HTTP server uses a fixed owner namespace and serves one tenant.

## Integration boundaries

- Rift implements the inference policy, CLI and local HTTP entry point, sparse GQA prefill and dense tensor reference, immutable checkpoint store, and offline structural and calibrated-alignment reference operations.
- Ollama/llama.cpp provides model execution, native prefix caching and KV precision. The vLLM adapter delegates paging, batching, dense attention, and optional cache controls and MTP to vLLM. The vLLM adapter configuration has no measured Sonion result.
- Sparse prefill has a single original selector and a live Transformers hook. The reference runs selected tiles, with a fused sparse GPU kernel and a full-checkpoint quality gate still pending. LiSA and MapFlow have in-memory reference operators, with training, reusable artifact loading and live hooks pending.
- Direct Qwen3.5 ports of MInference, FlexPrefill and XAttention, KIVI's asymmetric codec, token eviction and clustering in live cache pages, CacheBlend or RelayCaching repair, and C2C or DroidSpeak transfer remain unsupported. The linked reviews identify the format and model constraints for each.

Rift references upstream methods and calls their runtime APIs where described. No upstream research implementation was vendored. [vLLM license](https://github.com/vllm-project/vllm/blob/main/LICENSE) · [FlashInfer license](https://github.com/flashinfer-ai/flashinfer/blob/main/LICENSE) · [Transformers license](https://github.com/huggingface/transformers/blob/main/LICENSE) · [Ollama license](https://github.com/ollama/ollama/blob/main/LICENSE)

## Qwen2.5 cross-layer experiment

The separate `rift.reuse_experiment` entry point runs an in-model Transformers attention replacement on Qwen2.5. Its inspector scores adjacent heads by weighted top-k overlap and error after applying donor probabilities to the receiver's V. The experiment freezes disjoint pairs using calibration data, tests direct probability reuse and a learned rank-limited logit correction, and times fresh prompt forwards against fused dense attention. Decode uses the native cache and attention operator. The request-local donor map is consumed at the adjacent receiver, and neither sparse attention nor cross-request caching participates in this experiment. [Method and reproduction](cross-layer-method.md)

Phase II uses a separate opt-in plan. The donor runs native SDPA and passes post-RoPE Q/K by reference to a nearby receiver. The Triton consumer reconstructs selected causal score tiles, computes an online softmax and applies the receiver's V. Selected heads write directly to the shared output, while the dense complement keeps native SDPA. [Phase II dataflow](phase2-replay.md) · [Measurements](phase2-results.md)
