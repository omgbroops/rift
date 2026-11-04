# Sonion experiment results

Run on November 4, 2026 Central time. Sonion used an RTX 5060 Ti (16,311 MiB reported), driver 610.88, Ollama 0.40.10 and the installed `qwen3.5:4b` GGUF with Q4_K_M weights. Ollama reported GPU-only residency. The model digest was `d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.

## Native prefix reuse

Three repetitions with an 8,192-token context. Prompts used a registry of 320 generated entries, with three target positions and a different answer for the changed query. Requests were sequential on a resident runner with thinking disabled and temperature zero.

| Long retrieval condition | Correct | Median cached prompt tokens | Median wall time |
| --- | ---: | ---: | ---: |
| Fresh prefix | 3/3 | 0 | 1,259 ms |
| Identical repeat | 3/3 | 6,062 | 155 ms |
| Shared registry, changed question | 3/3 | 5,042 | 353 ms |

Identical repeats achieved a median paired wall speedup of **8.36×** and a median paired prompt-processing speedup of **28.83×**. Changing the question still produced a cache hit. Fresh requests and repeats shared a runner, and the fixed miss-then-hit order means these timings characterize sequential reuse on this host. Short extraction was correct on all six requests. The 48-word decode-copy workload was correct on zero of six, including fresh prompts. The responses often copied the trial identifier, so this workload cannot support a quality-qualified decode claim. [Raw prefix observations](../experiments/sonion-qwen35-4b-prefix.json)

## Full-attention KV precision

Two isolated Ollama servers ran serially with the same model digest, Flash Attention, identical input prompts, one parallel slot, and a 16,384-token allocation. Both used the same generated prompt bytes and seed. Runner logs confirmed both K and V dtypes.

| Measurement | f16 | q8_0 |
| --- | ---: | ---: |
| Full-attention KV buffer | 512 MiB | 272 MiB |
| Recurrent-state buffer | 50.25 MiB | 50.25 MiB |
| Runner-reported resident VRAM | 3,481 MiB | 3,277 MiB |
| Fresh long retrieval median wall time | 1,272 ms | 1,273 ms |
| Fresh long retrieval median decode rate | 104.2 tok/s | 101.4 tok/s |
| Long retrieval, all cache conditions | 9/9 | 9/9 |

The full-attention KV allocation fell **46.9%**. Resident VRAM as reported by Ollama fell approximately **204 MiB**. Three repetitions in a fixed arm order support an allocation comparison and a narrow retrieval check. They provide limited evidence about latency and no general output-quality guarantee. The custom Rift sparse prefill and alignment references were outside this run. [Raw KV observations and allocation logs](../experiments/sonion-qwen35-4b-kv.json)
