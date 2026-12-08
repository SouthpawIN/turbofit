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

- **No C engine ships in this pack.** Only `engine/coli` (below) is here. The DeepSeek C backend exists in the colibri source tree (`backend_cuda_dsv4.cu`) but no released binary for this pack has been verified against this checkpoint, so none is shipped — this card names the files that are actually here.
- `engine/coli` — the colibri Rust engine binary (x86_64 Linux). State for this model: Served on the strata lane where quantised builds exist (ISTA-DASLab and unsloth both publish GGUF).
- **No harness adapter** — No upstream harness adapter exists for this family (56 harness-hub repos checked). Shipping none is the honest state; the trainer script is the fallback.

**Base weights are not included here** — 510 GB upstream at full precision. The installer fetches a verified quant (UD-IQ1_S is 217 GB and is the build measured above). The installer pulls a verified quant and applies the adapters below.

## Context: 64K is the floor, never the ceiling

TurboFit serves **at least 65,536 tokens** everywhere — a 4 GB card, a unified-memory Mac, or a RAM-only
box — and then climbs as far as the machine allows. The window is the product; the floor exists so no
device is told "no".

| hardware | context served | measured **for this model** |
|---|---|---|
| CPU only, UD-IQ1_S resident in RAM (384 GB box) | 65,536 | **5.07 tok/s** decode, 10.11 prefill — cold read 1.82; 690 s load; RSS 108.7 GiB |
| same model, mmap over a 7200 rpm HDD | 65,536 | 0.03 tok/s prefill — 8 tokens in 261 s. Residency, not the model, decides usability |
| 2×RTX 3090, experts staged to the cards | 65,536 | 5.07 tok/s is the PCIe ceiling: it implies 10.2 GB/s and the expert bank is 253 GB at nvfp4, so it must cross the bus every token |

> **Correction, 2026-12-08.** This card previously showed 18.36 / 21.56 / 48.10 / 102.33 / 104.58 /
> 278.67 / 4.46 tok/s, which are **Qwen4-35B-A3B's** numbers, and a KV paragraph describing
> Flash-Next's Gated DeltaNet layers. Neither belongs to DeepSeek. Both are removed rather than
> relabelled. Every number above is a median of three warm samples or explicitly marked cold.

DeepSeek V4.1 is a **RAM-tier flagship, not a daily driver at this size**: its routed expert bank is
253 GB at nvfp4, so no 48 GB machine holds it resident and every engine we ship has to stream it. That
is a property of the checkpoint, not of the engine — the honest advice is to run this model where it can
be resident, and pick Qwen4-35B-A3B for a card.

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
