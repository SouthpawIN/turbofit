# MTP (speculative decoding) at a million-token context

The claim "MTP cannot coexist with a top-rung context" was wrong. It is a memory-budget problem with a
misleading error message, and it is worth writing down because the error text sends you to the wrong
place.

## What the error actually means

```
loading draft model 'mtp-Qwen4-35B-A3B-Q8_0.gguf'
E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 2873.28 MiB on device 1: cudaMalloc failed
E ggml_backend_buft_alloc_buffer_n_default: failed to allocate CUDA1 buffer of size 3012851200
E llama_init_from_model: failed to initialize the context: failed to allocate compute pp buffers
E common_speculative_init_result: failed to create MTP context
E srv    load_model: failed to create MTP context
```

`failed to create MTP context` is the **last** line of a cudaMalloc failure chain. It reads like an
incompatibility between the draft head and the context size; it is the draft asking for memory the main
model has already taken.

## Two separate allocations bite, in this order

1. **Draft compute buffer** — the draft inherits the main model's batch size, so at `-b 2048` it demands
   a 2.8 GiB buffer. Fix: `--spec-draft-n-ubatch 64`.
2. **Draft KV cache** — f16 at 1,048,576 tokens is ~2.1 GiB. Fix: `-ctkd q8_0 -ctvd q8_0`.
3. **The main model's own batch buffers** — with `-b 2048 -ub 2048` the main model occupies ~44 GB of
   the 48 GB pair, leaving under 3 GB. Fix: `-b 512 -ub 512` at contexts above 262,144. This costs
   prefill (3,518 vs ~3,013 tok/s at 64K) and buys the lane its speculative head.

All three had to be right. Any two of them still fail.

## Measured, 2× RTX 3090, Qwen4-35B-A3B IQ3_XXS, ctx 1,048,576

| config | loads | decode |
|---|---|---|
| no MTP, `-ub 512` (sandbox baseline) | yes | 92.29 tok/s |
| no MTP, `-ub 2048` (pre-migration lane) | yes | 91.47 tok/s |
| **MTP, draft KV q8_0, draft ubatch 64, draft on GPU** | **yes** | **99.87 tok/s** |
| MTP, draft on CPU (`-ngld 0`) | yes | 28.48 tok/s |
| MTP, draft on CPU + q8 draft KV | yes | 39.97 tok/s |

The GPU-draft configuration is **+8.2%** over no-MTP at this context, and putting the draft on the CPU
destroys the gain — the draft has to run at token-rate latency, so a CPU draft is worse than no draft.

## Flag names that changed

`--draft-max` no longer exists in current llama.cpp; the server exits with a usage error at startup,
which looks like "the lane never became healthy" and nothing else. It is `--spec-draft-n-max` now.
Anything in a script still passing `--draft-max` is silently serving without a draft head.
