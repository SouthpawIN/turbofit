---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
tags:
- turbofit
- local-inference
- deepseek
---

# TurboFit — DeepSeek-V4.1-Flash-1017

[TurboFit](https://github.com/SouthpawIN/turbofit) is the adaptive runtime this card is built for: it scans a
machine, picks the best model, context window and engine for that hardware, and applies the optimizations
without asking the user anything. This is the TurboFit build of DeepSeek-V4.1-Flash-1017 — the engine, the adapters and a
one-command installer are included, instead of base weights you would have to assemble yourself.

**Download this one repo and run it.** The engine and a one-command installer are here; the installer
fetches the DeepSeek weights at the quant your hardware can serve. This bundle carries **no harness
adapter and no loop adapter**, because none exists for this model family upstream — that is stated
plainly below rather than dressed up as a feature.

**What it is for:** The top of the ladder: displaces Flash-Next only where the hardware can serve it.
Measured on 2×RTX 3090 + 384 GB RAM from the IQ1_S build (217 GB on disk, every routed expert in system
RAM): **1.82 tok/s on the first request after load, 5.07 tok/s once warm** — 2.8x higher, which is the
difference between judging a model on its worst moment and on its actual behaviour. Usable for long single
conversations, not a daily driver. The
same box runs Qwen4 at 104.58 tok/s with a 1M window, which is why this model is offered as a rung and not
as the default. Numbers are medians taken after warmup, never first-request.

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

- `engine/colibri-deepseek_v41` — the colibri C engine for this model family (757,224 B), built with -march=x86-64-v2 so it starts on any x86-64 CPU rather than only on the machine it was built on.
- `engine/coli` — the colibri Rust engine binary (x86_64 Linux). State for this model: Served on the strata lane where quantised builds exist (ISTA-DASLab and unsloth both publish GGUF).
- **No harness adapter** — No upstream harness adapter exists for this family (56 harness-hub repos checked). Shipping none is the honest state; the trainer script is the fallback.

**Base weights are not included here** — 510 GB upstream at full precision. The installer fetches a verified quant (UD-IQ1_S is 217 GB and is the build measured above). The installer pulls a verified quant and applies the adapters below.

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

Not measured on this hardware yet. Stated as unknown rather than assumed.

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
