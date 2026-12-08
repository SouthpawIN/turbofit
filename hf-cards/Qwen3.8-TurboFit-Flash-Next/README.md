---
license: apache-2.0
base_model: Qwen/Qwen3.8-Flash-Next
tags:
- turbofit
- local-inference
- qwen
---

# TurboFit — Qwen3.8-Flash-Next

[TurboFit](https://github.com/SouthpawIN/turbofit) is the adaptive runtime this card is built for: it scans a
machine, picks the best model, context window and engine for that hardware, and applies the optimizations
without asking the user anything. This is the TurboFit build of Qwen3.8-Flash-Next — the engine, the adapters and a
one-command installer are included, instead of base weights you would have to assemble yourself.

**Download this one repo and run it.** The engine and a one-command installer are here; the installer
fetches the Flash-Next weights at the quant your hardware can serve. This bundle carries **no harness
adapter and no loop adapter**, because none exists for this model family upstream — that is stated
plainly below rather than dressed up as a feature.

**What it is for:** Displaces Qwen4-35B-A3B at higher tiers, where the hardware can serve it. Never downgraded onto a tier that cannot.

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

- **No C engine ships in this pack.** Only `engine/coli` (below) is here. This pack is the TurboFit layer for Flash-Next — the installer, the manifest and the engine wiring — and the C engine lane for this family is not in it. The card says so rather than pointing at a file that is not in the repo.
- `engine/coli` — the colibri Rust engine binary (x86_64 Linux). State for this model: Served on the strata lane. Third-party strata quants exist (e.g. Maximilian228/Qwen3.8-Flash-Next-NVFP4-Strata) - see the card for what is verified.
- **No harness adapter** — harness-hub publishes harness adapters for Inkling-2-Mini, LFM2.5/LFM3, Qwen3.8-27B and Qwen4-35B-A3B (56 repos checked). There is no Flash-Next harness adapter upstream, so this bundle ships none rather than a placeholder. Training one is the fallback path: scripts/harness-adapter/train-harness-lora.py.

**Base weights are not included here** - they are 360 GB upstream at full precision, so this repo ships the TurboFit layer and the installer fetches a verified quant. The installer pulls a verified quant and applies the adapters below.

## Context: 64K is the floor, never the ceiling

TurboFit serves **at least 65,536 tokens** everywhere — a 4 GB card, a unified-memory Mac, or a RAM-only
box — and then climbs as far as the machine allows. The window is the product; the floor exists so no
device is told "no".

| hardware | context served | measured **for this model** |
|---|---|---|
| RTX 3090 24 GB, EXL3 quant | 262,144 | 45.5 tok/s decode, **65.6** with MTP (`docs/model-engine-research.md`) |
| every other tier: 4 / 8 / 16 / 48 GB, unified memory, RAM-only | floor 65,536 | **not measured for Flash-Next** |

> **Correction, 2026-12-08.** This table previously showed 18.36 / 21.56 / 48.10 / 102.33 / 104.58 /
> 278.67 / 4.46 tok/s. Those are **Qwen4-35B-A3B's** measurements, copied onto this card by mistake.
> They are removed rather than relabelled: a number that came from another model is not an estimate for
> this one, it is a fabrication. Run `scripts/turbofit-audition` on your tier and it fills the row with
> a median of three warm samples.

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
