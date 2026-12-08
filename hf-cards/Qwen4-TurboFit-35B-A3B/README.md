---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags:
- turbofit
- local-inference
- qwen
---

# TurboFit — Qwen4-35B-A3B

[TurboFit](https://github.com/SouthpawIN/turbofit) is the adaptive runtime this card is built for: it scans a
machine, picks the best model, context window and engine for that hardware, and applies the optimizations
without asking the user anything. This is the TurboFit build of Qwen4-35B-A3B — the engine, the adapters and a
one-command installer are included, instead of base weights you would have to assemble yourself.

**Download this one repo and run it.** The weights, the Hermes harness adapter, the optional loop
adapter, the engine and a one-command installer are all here — nothing to fetch, nothing to choose.

**What it is for:** The default main model on EVERY tier from a ~3 GiB card or ~5 GiB of usable RAM upward. Only displaced by Flash-Next or DeepSeek on hardware that can actually serve them.

## Run it

```bash
# the installer that ships in THIS repo: scan, fetch only what is missing, configure, then prove
./install.sh --dry-run    # print the plan for this machine, change nothing
./install.sh              # do it: 64K floor, the rung this hardware holds, real completion at the end

# arriving from GitHub instead? same policy, one command:
curl -fsSL https://raw.githubusercontent.com/SouthpawIN/turbofit/main/scripts/turbofit-up | bash
```

No prompts and no config editing: it prints what it detected, what it is fetching, and the endpoint.
It ends by **proving** the lane — `/v1/models` answers *and* one completion returns tokens — because a
health check is not proof. `--dry-run` shows the same decisions and changes nothing.

Prefer to drive it yourself? `scripts/turbofit-stack up` plans from detected hardware and changes
nothing. Full project: **[github.com/SouthpawIN/turbofit](https://github.com/SouthpawIN/turbofit)**

## What is in this repo

- `adapters/harness-lora.gguf` — the Hermes harness adapter (derived from `harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview`). peft LoRA r=32 on q/k/v/o_proj -> converted to GGUF (80 tensors = 10 full-attention layers x 4 projections x a/b). Attach with llama.cpp `--lora`.
- `adapters/loop-adapter.safetensors` — Optional recurrent-depth sidecar. Off by default; `turbofit-loop on [passes]`. The GGUF lane has no recurrent-depth implementation, so this is a vLLM/strata-lane artifact.
- `weights/IQ2_XXS/` — IQ2_XXS (2 shard(s), 23.4 GB), for RAM-only and ~2-3 GB VRAM. smallest; the RAM-only rung runs this.
- `weights/IQ3_XXS/` — IQ3_XXS (1 shard(s), 27.9 GB), for 4-8 GB VRAM. the quant every published measurement was produced with.
- `weights/UD-Q4_K_M/` — UD-Q4_K_M (2 shard(s), 35.2 GB), for 16 GB+ VRAM. quality headroom when the card allows it.

| quant | best for | size | shards | notes |
|---|---|---|---|---|
| `weights/IQ2_XXS/` | RAM-only and ~2-3 GB VRAM | 23.4 GB | 2 | smallest; the RAM-only rung runs this |
| `weights/IQ3_XXS/` | 4-8 GB VRAM | 27.9 GB | 1 | the quant every published measurement was produced with |
| `weights/UD-Q4_K_M/` | 16 GB+ VRAM | 35.2 GB | 2 | quality headroom when the card allows it |
- **No C engine ships in this pack yet, and this line is where you find that out.** The colibri C engine for this family loads up to the first attention weight and stops: it expects a fused `attn_qkv.weight` while this checkpoint ships `attn_qkv_a`/`attn_qkv_b` for its 30 Gated DeltaNet layers, so it exits with `attn_qkv.weight expected, found attn_qkv_a.weight` instead of serving. Shipping that binary would look complete and fail on first start, which is worse than an incomplete pack that says so. The engine that does ship is the Rust one below, and it is the one the disk→RAM lane runs.
- `engine/coli` — the colibri Rust engine binary (x86_64 Linux), and the disk→RAM path for machines with
  no GPU. Verified against this checkpoint: config parsing (`Arch::Qwen4Moe` — 40 layers, 30 Gated
  DeltaNet + 10 full attention, all asserted by test), KV accounting for the hybrid (10 layers charged,
  30 holding a fixed recurrent state), and conversion of the released snapshot into the per-expert
  container the provider streams. That conversion is not cosmetic: this checkpoint stores experts fused
  as `mlp.experts.gate_up_proj` / `mlp.experts.down_proj`, and the provider streams per-expert shards,
  never those. Measured: **33 shards, 156.6 GB int8, 735 s**, with 35 unclassifiable tensors (a
  10-million-entry ngram table) skipped instead of aborting the run.

  The expert bank is **15 GB at nvfp4 / 1.51 MB per expert**, of which only `topk=8` per layer are touched
  per token — that is the arithmetic that makes streaming viable on boxes with no GPU or 16 GB of RAM.
  `quantize()` in the converter emits int8 only; the 15 GB nvfp4 figure needs an FP8/NVFP4 source, not a
  flag.

**3 quantised builds are included**, so one download covers every tier from a 2 GB card to a 24 GB one — the adapters apply to all of them.

## Context: 64K is the floor, never the ceiling

TurboFit serves **at least 65,536 tokens** everywhere — a 4 GB card, a unified-memory Mac, or a RAM-only
box — and then climbs as far as the machine allows. The window is the product; the floor exists so no
device is told "no".

| hardware | context served | measured |
|---|---|---|
| 4 GB card | 65,536 | 18.36 tok/s at 3,659 MiB |
| 8 GB card | 65,536 | 21.56 tok/s |
| 16 GB card | 65,536 | 48.10 tok/s |
| 24 GB card | 262,144 | 102.33 tok/s |
| 48 GB (2×24) | 1,048,576 | 104.58 tok/s decode, 278.67 prefill |
| RAM only, no GPU (32 GB) | 65,536 | 4.46 tok/s |

The ladder is a measured property of the machine, not a marketing choice. On this model only **10 of 40
layers hold KV** — the other 30 are Gated DeltaNet linear attention with a fixed-size recurrent state — so
KV costs 25.28 KiB/token at q8 and a 1M-token window is 25.9 GiB of cache. Rungs below it cost
proportionally less, which is why 24 GB holds 262,144 and a 4 GB card still holds the floor.

Tight memory is absorbed by offloading experts and quantising the KV cache, never by shrinking the window
below the floor. Every number above is a median of three samples taken **after** the lane is warm: the
first request after a start runs at a fraction of these figures, because the weights are still arriving
from storage, and reporting that number would be dishonest in the other direction.

## Measured, not claimed

**Harness adapter** — 4-turn tool loop: 2029 -> 905 output tokens (-55.4%), 23.6s -> 9.5s wall (-60%), 0 malformed arguments either arm, reproduced exactly on a second run. Neutral on a single turn (107 vs 105).

**Also available:** strata-engine/Qwen4-35B-A3B-Strata publishes a 147 MB Qwen4-35B-A3B-Loop.safetensors and Balanced/Compact/Ultra .strata quants - a heavier alternative to this 3.0 MB sidecar.

Anything not measured is labelled as such. The auxiliary model (Maple 20B-A1B) is held at **0 MiB
VRAM** and streams from SSD into system RAM — verified by GPU mapping inspection, not by intent.

## Hashes

`HASHES.sha256` for every file; `manifest.json` for the build machine and exact recipe.

---

## The other TurboFit packs

TurboFit is one project with three model packs. This card is a backup and a pointer, not the project:

| pack | use it when |
|---|---|
| [`Qwen4-TurboFit-35B-A3B`](https://huggingface.co/sovthpaw/Qwen4-TurboFit-35B-A3B) | the default. Runs from 2 GB of VRAM up, or RAM only |
| [`Qwen3.8-TurboFit-Flash-Next`](https://huggingface.co/sovthpaw/Qwen3.8-TurboFit-Flash-Next) | you have the memory for the next tier up |
| [`DeepSeek-V4.1-TurboFit-Flash-1017`](https://huggingface.co/sovthpaw/DeepSeek-V4.1-TurboFit-Flash-1017) | the top tier |

**The project itself** — install, tiers, measurements, the engine: https://github.com/SouthpawIN/turbofit

---

## Support the work

TurboFit is free, MIT, and always will be — nothing is paywalled and no runtime path checks whether you donated. If it saved you a cloud bill or a weekend of picking quants, these keep the benchmarks running.

[![Ko-fi](https://img.shields.io/badge/Ko--fi-tip-FF5E5B?style=for-the-badge&logo=ko-fi&logoColor=white)](https://ko-fi.com/sovthpaw)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://www.buymeacoffee.com/sovthpaw)
[![Patreon](https://img.shields.io/badge/Patreon-join-F96854?style=for-the-badge&logo=patreon&logoColor=white)](https://www.patreon.com/sovthpaw)

- ☕ **Ko-fi** — one-off tip, no account needed, 0% platform fee
- 🧋 **Buy Me a Coffee** — one-off or monthly
- 🔧 **Patreon** — monthly support, and a one-on-one live call with me once a month

Star the repo if that's all you want to do — it genuinely helps other people find it.

MIT.

---
> _This README is generated from the [TurboFit wiki](https://github.com/SouthpawIN/bot-wiki/blob/wiki/wiki-topics/turbofit/README.md) — the single source of truth. To change it, edit the wiki hub and re-run `tools/sync-wiki-readme.sh`._
