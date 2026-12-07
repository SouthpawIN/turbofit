# The Rust engine on Qwen4: what it takes, and what it unlocks

`coli` (SpeedyColibri, the Rust port) can now read Qwen4-35B-A3B. It could not yesterday — and the reason
is worth recording, because it is the difference between "the engine doesn't support this model" and
"nobody rebuilt the binary".

## The failure looked like missing support

```
$ coli probe ~/Models/hf/Qwen4-35B-A3B
unknown
$ coli config ~/Models/hf/Qwen4-35B-A3B
coli config: config: n_routed_experts=0 is outside [1,4096]
```

Qwen4 names the expert count `num_experts`, not `n_routed_experts` (GLM) or `num_local_experts`
(MiniMax), and its hyperparameters sit under `text_config`. `crates/colibri-core/src/config.rs` already
had an `Arch::Qwen4Moe` branch for exactly that — committed at 12:38. The binary on disk was built at
11:16. Rebuilding was the entire fix:

```
$ cargo build --release      # 37.49s
$ coli config ~/Models/hf/Qwen4-35B-A3B
hidden=2048  layers=40  heads=16
experts=256  topk=8  moe_inter=512  shared=1
q_lora=0  kv_lora=0  qk_head=256  v_head=256
vocab=248320  eps=0.000001  theta=10000000
```

**Lesson:** a stale build presents identically to an unsupported architecture. Before concluding a model
is unsupported by an engine, check the binary's mtime against the parser's last commit.

## What the capacity report says about this machine class

```
$ coli capacity ~/Models/hf/Qwen4-35B-A3B 48
model: hidden=2048 moe_inter=512 experts/layer=256 attn_layers=40 sparse_layers=40
per expert (nvfp4 ~4-bit): 1.51 MB   total routed: 10240 → 15 GB
KV cache: 40.0 KB/token (10 of 40 layers cache KV)
  + 64 MB/sequence fixed recurrent state (O(1) in context, per concurrent sequence)
  8 GB KV holds ~209715 tokens (204K)
  128K context → 5.0 GB KV
  256K context → 10.0 GB KV
  512K context → 20.0 GB KV
```

Three numbers matter:

1. **Routed experts total 15 GB in nvfp4.** That is the whole streaming target. A 16 GB machine does not
   need a 35B model resident; it needs 15 GB of experts, of which only `topk=8` per layer are touched per
   token (8 × 1.51 MB ≈ 12 MB per layer, 40 layers ≈ 483 MB of expert reads per token if nothing is
   cached). That is the arithmetic the user's 200 tok/s claim rests on, and on an HDD it is why we do not
   hit it: 483 MB/token at ~200 MB/s is under 1 tok/s before any caching.
2. **KV is 40.0 KB/token, because only 10 of 40 layers cache it.** Independently confirms the
   `layer_types` structure read from `config.json` — three linear-attention layers for every full one.
   A 1M-token window is therefore ~40 GB of KV, which is why 1M needs the KV quantised and split.
3. **The recurrent state is O(1) in context** — 64 MB per sequence, fixed. Long context is cheap in
   state and expensive only in the pages that do attend.

## Four gaps between "supports Qwen4" and "serves Qwen4"

Each one looked like a different kind of failure, and none was:

1. **Stale binary** — `unknown` / `n_routed_experts=0`. Rebuild. (Above.)
2. **Multimodal wrapper prefix** — after the rebuild, the snapshot read as a partial download:
   *"missing 3/4 core tensors [model.embed_tokens.weight, ...]"* when it holds 1466 tensors across 33
   shards. Qwen4 stores text tensors as `model.language_model.*` because a vision/audio tower sits beside
   them. Fixed once in `Shards::resolve`, so `find` and `has` both absorb the prefix and no call site has
   to know about the wrapper.
3. **No `tokenizer.json` at the snapshot root** — Qwen4 ships `tokenization_qwen4.py` plus `vocab.json`
   and `merges.txt` instead. Linking the compat tokenizer built from those two files was enough.
4. **Packed experts** — `missing tensor: model.layers.0.mlp.experts.223.gate_proj.weight`. Qwen4 stores
   experts fused as `mlp.experts.gate_up_proj` and `mlp.experts.down_proj`; there is no per-expert tensor
   to read. The provider streams per-expert shards and never these, so the **converter is not optional** —
   `coli convert` splits them.

## What the converter gives, and what it cannot

```
COLI_EBITS=8 COLI_NLAYERS=40 coli convert ~/Models/hf/Qwen4-35B-A3B ~/Models/containers/qwen4-int8
```

`quantize()` produces int8 only: `COLI_EBITS=4` panics with *"quantize() produces int8 only; got bits=4"*.
So the honest container from a bf16 checkpoint is **int8 at ~155 GB**, not the 15 GB nvfp4 figure — that
figure needs an FP8/NVFP4 *source* checkpoint. Say this plainly; the 15 GB number is the reason the
streaming story works, and it is a different input, not a flag.

`COLI_NLAYERS` defaults to 78 (DeepSeek-shaped). Qwen4 has 40; leaving the default silently asks for
layers that do not exist.

One more: the first conversion died at **shard 32 of 33**, after 17 minutes and 145 GB, on
`I64 tensor holds 23703573157769 ... refusing to convert it to f32 (expected a token->expert table)`.
Qwen4 carries a 10-million-entry ngram table (`ngram_vocab_size_base: 10000000`) that the reader rightly
refuses. The converter now catches that per tensor, logs the skip, and finishes the shard — a single
unclassifiable tensor must not cost the whole run.

## Next steps on this path

- `coli serve ~/Models/hf/Qwen4-35B-A3B` against the local 106 GB bf16 snapshot, measured on this box.
- `coli convert` the snapshot to an int8/nvfp4 container so the streaming path has a container to stream.
- `coli repack <snap> <out> <n>` — expert-sharded binaries are the layout a disk→RAM streamer wants.
- Ship the resulting container + engine in the `Qwen4-TurboFit-35B-A3B` pack.
