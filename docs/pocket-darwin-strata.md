# POCKET Darwin 180B on Strata

`FINAL-Bench/POCKET-Darwin-180B-GGUF` ships a single UD-Q4_K_XL GGUF split
into four shards and is published for llama.cpp with expert offload. The
same shards run under Strata unchanged — no re-quantization, no dense
conversion of the experts — because Strata reads the expert tensors straight
out of the GGUF (`iq_pack.py` index-only pack) and keeps them in an SSD-backed
expert cache. This is the smallest VRAM footprint of any Darwin build Turbofit
knows of: the whole 180B model at 111 GB on disk, 179 GB dequantized "POCKET"
spread, served from one 24 GB card.

Verified 2026-11-28 on Omarchy (2x RTX 3090 24 GB, 377 GB RAM), Strata engine
0.1.43, the checkout in ~/Strata here. The repo pin today is engine 0.1.67;
this run predates it and has not been re-measured on the newer engine.

## Model

| | |
|---|---|
| repo | `FINAL-Bench/POCKET-Darwin-180B-GGUF` |
| revision | `0a6fbf3e420801c827095c665996850137f9497e` |
| quant | UD-Q4_K_XL (unsloth dynamic), 4 shards, 110.9 GB |
| expert layout | 512 experts, native layout left as-is in the GGUF |

Shard sizes and hashes (sha256 = the Hub LFS oid, re-hashed locally, identical):

| shard | bytes | sha256 |
|---|---|---|
| `...-00001-of-00004.gguf` | 10946609 | `8dd7789f02ff62e07f3a4dbd546d21fa6dc45cdbaac367631571d80cac8206a5` |
| `...-00002-of-00004.gguf` | 49859583136 | `8d2a48cace8791b2655173f8b507eb985471834511908006da6b4166b2155794` |
| `...-00003-of-00004.gguf` | 49376141504 | `0adc56c67b89cbfcaa67780e78fc0a15666ef2a1ebf5cdc51611fc1198ae256f` |
| `...-00004-of-00004.gguf` | 12087983520 | `0f45b1445b2a4d032d44766936107031d2f503b6bc7eb7fcf80f35232477ab5b` |

Shard 1 is the 10 MB header; pass it as `--gguf` to the packer and as
`--native` to the engine. Shards 2-4 carry the expert blobs and the PLE table;
Strata finds them by the `-of-00004` numbering next to shard 1.

## Build the pack

The pack is index-only plus `compat-bf16` dequantization of the small
non-native projections (Q8_0/Q6_K router and norms into BF16 so the engine can
use its fused kernels). Experts are *not* copied out of the GGUF, so the pack
is 1.5 GB, not 111 GB, and the build is a few minutes rather than hours:

```bash
~/strata-venv/bin/python ~/Strata/tools/iq_pack.py \
  --gguf /models/POCKET-Darwin-180B-GGUF/POCKET-Darwin-180B-UD-Q4_K_XL-00001-of-00004.gguf \
  --out  ~/Strata-data-darwin/packs/pocket-darwin-ud-q4_k_xl \
  --compat-bf16
```

Resulting pack (for reference):

```
compat-bf16.json     21088 B    conversions applied
conversions.json     167871 B   per-tensor record
dense.bin            1485688320 B  shared float tensors
index.txt            93560 B    tensor index
native_experts.txt   5795 B     "# strata native experts v4" — 48 layers
tokenizer/                      from the GGUF
```

`native_experts.txt` is what makes the run work: every expert layer is listed
with its `gu_type d_type offset blob_bytes gate_off up_off down_off` into the
GGUF blob, so the engine reads experts natively and pages the cache from the
file instead of from a packed copy.

## Serve

```bash
~/Strata/engine/strata \
  --pack ~/Strata-data-darwin/packs/pocket-darwin-ud-q4_k_xl \
  --native ~/models/POCKET-Darwin-180B-GGUF/POCKET-Darwin-180B-UD-Q4_K_XL-00001-of-00004.gguf \
  --expert-profile ~/Strata/data/expert-profile.bin \
  --expert-cache auto --prefill 4096 --spec 4 --spec-min-p 0.5 \
  --max-context 32768 --kv int8   # context-floor-exempt: recorded config for a 180B model on 2x 3090, below the 64K minimum
```

> **Context note.** 32,768 was this run's recorded setting, kept because it is a measurement, not a
> recommendation. TurboFit's minimum is 65,536 tokens and the window climbs from there (128K, 256K, 1M)
> wherever the device holds it — see `references/context-requirements.json`.

`--expert-profile` is the 24576-pair profile built for 24576 slots
(`strata profile`); the engine logs `24576 ranked pairs, built for 24576
slots` on a match. A mismatched profile still runs, just colder.

The HTTP wrapper (`Strata/serve/server.py --engine strata --config <json>`)
takes the same args in a JSON file — see
`runtime-profiles/strata-pocket-darwin-ud-q4-k-xl.yaml` for the exact
file the verified run used, including `"gpu": [1]` and the tokenizer path
pointing at the pack's `tokenizer/`.

## Measured

`temperature 0`, thinking off, through the serving wrapper, 39-token prompt,
150-word answer. Warm means the expert set is already resident in RAM:

| run | completion | wall | decode |
|---|---|---|---|
| single, first | 193 tok | 9.7 s | 19.9 tok/s |
| single, second | 197 tok | 7.7 s | 25.4 tok/s |
| single, third | 198 tok | 7.2 s | 27.6 tok/s |
| 4 concurrent (per stream) | 194-216 tok | 8.1-29.1 s | 6.9-26.7 tok/s |
| 4 concurrent (aggregate) | 806 tok | 29.1 s | **27.7 tok/s** |

A cold expert cache costs roughly 2-3x on the first answer (5.8-7.5 tok/s
measured on a freshly started engine) before settling at the numbers above.

That is the UD-Q4_K_XL build on **one** 3090 with all 71.73 GiB of experts
resident in the host's 377 GB of RAM — the 0.72 GiB GPU cache is what a decode
step actually reads, and the SSD is only in the path when RAM is cold or a
different expert set was loaded. For comparison the same box runs
`Darwin-180B-RSI` IQ2_XS on the same engine with a smaller resident footprint but visibly worse answer quality;
POCKET Q4 is the quality-side option and this is its cost.

## Caveats

- **VRAM is the binding constraint.** With the model loaded, the card reports
  `139 MiB free with everything loaded` and Strata warns requests may stall.
  Keep the other card free, and do not co-locate the resident `turbofit-strata`
  engine on the same GPU.
- **32768 context** in the verified config. The experts are 111 GB of the
  model; KV at int8 fits, but there is no room left for a 128K window on 24 GB.
- **Thinking off by default** in the gateway path (`chat_template_kwargs
  {"enable_thinking": false}`); with thinking on, the first-token latency runs
  into tens of seconds because the reasoning block streams through the same
  cache.
- **`STRATA_ROUTE_TAIL_SKIP=7`** is on by default in 0.1.43 and applies here:
  answers differ slightly from a `=0` run. That is expected, not a
  compatibility problem.
- **Engine skew:** the numbers above come from engine 0.1.43, which is what
  `~/Strata` is checked out at here. The current TurboFit pin is 0.1.67
  (`references/engine-serve-matrix.json`); the pack format
  (`native_experts.txt` v4) loads either way, but re-run the two prompts after
  an engine upgrade before quoting these tok/s numbers again.
- The model card frames POCKET as llama.cpp-with-expert-offload; nothing in
  the GGUF is llama.cpp-specific, which is why the same shards load here. The
  one thing Strata needs that the card does not mention is a pack — hence the
  `iq_pack.py --compat-bf16` step above.
