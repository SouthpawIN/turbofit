# TurboFit — what this project is actually for

A single statement of the goal, the rules that follow from it, and what is measured versus claimed.
Written because the repo grew a lot of parts and the larger picture kept getting lost in them.

## 1. The goal, in one paragraph

**Any machine a person owns should run the best local model that machine can hold, at the best context
window it can hold, at a usable speed — set up by scanning, with no decisions asked of the user.**
TurboFit is not a model server and not a llama.cpp wrapper: it is the policy and evidence layer that
decides *what* runs, *how much context* it gets, *which engine* serves it, and *when it gets out of the
way* so a game, a render or a compile can have the GPU back.

Everything below is a consequence of that paragraph. Where a part of the repo contradicts it, the
paragraph wins.

## 2. Rules that follow from it

1. **Zero decisions.** `install.sh` scans and serves. A new person should never choose a quant, a
   context window, an engine, or a port. If they must choose, that is a bug in the setup path.
2. **Two budgets, never one.** VRAM and system RAM together decide the rung. A machine with no GPU is a
   first-class target, not a degraded one — `ram_only` is a lane, not an error.
3. **Context is a floor plus a ladder.** 65,536 is the *minimum* on every device, never a target to
   shed down to. Above it: 64K → 128K → 256K → 1M, whichever the hardware holds at a usable speed.
   Serving a rung that fits but decodes at 0.64 tok/s is not serving; the rung must clear a measured
   speed floor.
4. **Audition engines, do not default to one.** llama.cpp, colibri/coli (C and Rust), MLX, vLLM,
   SGLang, TurboHaul. The engine that wins a tier is the one measured winning there, not the one that
   was easiest to wire.
5. **Every rung is reproducible.** A number in a document must be reproducible by a script in
   `scripts/` on the same tier. Unreproducible numbers get labelled, not published as fact.
6. **A pack carries four things** — the served quants, the portable C engine for the model's family,
   the loop adapter, and the Hermes harness adapter. Three of four is an incomplete pack, and the card
   must say so.
7. **Everything is portable.** No AVX-512-only builds, no CUDA-only assumptions. A stranger's Mac or
   AMD box must not `SIGILL` on an artifact we shipped.

## 3. What is measured (and how)

| claim | number | how it was measured |
|---|---|---|
| 262,144 ctx on one 24 GB card | **102.33 tok/s** | `scripts/turbofit-sandbox 24`, Qwen4 IQ3_XXS |
| 1,048,576 ctx on 2×3090 | **92.29 tok/s** decode, 76.5 prefill, 37,064 MiB | sandbox `48`, `-ctk/-ctv q8_0 -ts 1,1` |
| same 1M rung with KV in system RAM (`-nkvo`) | **0.64 tok/s** | 144× slower — offloading KV is not free |
| prompt prefill, ubatch sweep | 3,013 / 3,457 / **3,518** / fail at 512/1024/2048/4096 | `scripts/turbofit-kv prefill-sweep` |
| Maple 20B-A1B on CPU, llama.cpp | **26.98 tok/s** best (t=16); 0.47 at t=32 | thread sweep, 128 tokens |
| serving lane, harness LoRA + MTP, 1M | **105.09 tok/s** (27.16 prefill) | live `/v1/completions` on :8095 |
| MTP at 1M, sandbox variants | **99.87** GPU draft / 28.48 CPU draft | `docs/mtp-at-long-context.md` |

Hardware facts that bound the above: **Xeon E5-2620 v4** (8 cores, AVX2 only, no AVX-512, 2.1 GHz),
**2× RTX 3090** (49,152 MiB), **384 GB RAM**, and — importantly — **the only disk is a 16.4 TB
spinning HDD** (`WUH721818ALE6L4`). There is no NVMe in this box. Any disk→RAM streaming claim has to
survive that fact; a 200 tok/s card number measured on modern NVMe is not a number this machine can
reach by streaming.

## 4. What is not done

- **Three-model completeness is not met.** Qwen4 has 3 quant sets + engine + loop + harness.
  Flash-Next and DeepSeek have engines and cards but no weights and no adapters.
- **vLLM, SGLang, MLX and TurboHaul are not installed here**, so engine auditions on this box have
  only ever covered llama.cpp and colibri/coli. `Qwen/Qwen4-35B-A3B` is 114 GB of bf16 safetensors —
  that is what those engines would need, versus the 27 GB IQ3_XXS that runs today.
- **MTP at 1M** works and beats no-MTP (105.09 vs 92.29 tok/s), but only with draft ubatch 64, q8 draft
  KV, and -b/-ub 512 at large contexts. That combination is in the stack; a lane that predates it has no
  draft head and will not say so.
- **The MacBook is reachable but closed**: tailnet ping works, every service port refuses.
- **38 tests fail** on this tree, all pre-existing (candidate IDs left behind by the model rename),
  none caused by the chain/engine work.

## 5. Model cards

The Hugging Face repos (`sovthpaw/Qwen4-TurboFit-35B-A3B`, `-Qwen3.8-TurboFit-Flash-Next`,
`-DeepSeek-V4.1-TurboFit-Flash-1017`) are **backups and entry points to this repo**, not the product.
Each card carries the four-component manifest, the measured numbers for its tier, a link back to
TurboFit, and the donation links (`ko-fi`, `patreon`, `buymeacoffee` — all `sovthpaw`).

Naming: `sovthpaw/<Model>-TurboFit-<size>` — "TurboFit" goes after the model and before the size.
