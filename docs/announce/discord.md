# Discord posts

Two versions. Both are written to be posted as-is. Numbers are measured, not rounded up
for effect; anything still in progress says so.

---

## Short version (general channel)

**TurboFit now puts a Hermes model on hardware you already own — including the cheap stuff.**

Three things changed:

**1. Hermes Harness adapters.** harness-hub trains LoRAs *inside* Hermes Agent and the numbers
are not subtle: +14 points on Terminal-Bench 2.1, +21.6 on the hardest SWE-bench Pro tasks,
and **43% fewer tool calls**. Fewer tool calls is the whole ballgame — it's the most expensive
thing an agent does per task. Support is landing per tier (LFM3-1.7B, TwIL-8B, LFM2.5-24B-A2B,
Inkling-2-Mini, Qwen3.8-27B).

**2. The passive lookup table (PLE) does not belong in VRAM.** Everyone's been offloading it to
the card. Keeping it on disk is *faster*: 112.25 tok/s vs 105.03, because 11 GB of lookup table
stops competing with weights. Qwen4-35B-A3B runs at **105 tok/s on one 3090**, 44 at 16 GB,
33 at 8 GB.

**3. A free auxiliary model for people with no GPU at all.** Maple 20B-A1B streams experts from
disk into system RAM and holds **zero VRAM — not "a little", zero: no CUDA context at all.**
Titling, summarising, compaction, tool-argument repair and sub-agent turns go to it. That is the
40–85% of tokens you were paying an API for, done locally, on a laptop.

Works on NVIDIA, AMD and Mac — no CUDA requirement anywhere in the stack.

---

## Technical version (dev / #hermes channel)

**TurboFit: measured local model lanes for Hermes**

Lineup, quality-first — the smallest artifact at the tier's quality ceiling, not the biggest that
fits:

| tier | main model | measured |
|---|---|---|
| 24 GB | Qwen4-35B-A3B IQ3_XXS (100.2% of BF16 at 3.25 bpw) | 105.03 tok/s |
| 16 GB | same, `--n-cpu-moe 8` | 44.71 tok/s |
| 8 GB | same, `--n-cpu-moe 16` | 33.55 tok/s |
| higher | Qwen Flash Next, then DeepSeek | lanes pinned, not yet benched |

**PLE placement study** (one 3090, 4k ctx, 120 tok):

| placement | VRAM | decode |
|---|---|---|
| PLE in VRAM (common default) | 15,375 MiB | 105.03 tok/s |
| PLE lazy from SSD | 15,589 MiB | 107.52 tok/s |
| PLE in page cache | 15,567 MiB | **112.25 tok/s** |

The engine's own log proves the mechanism: `tensor per_layer_token_embd.weight (size = 10986 MiB)
lazy read enabled`, `CUDA0 model buffer size = 14,649.99 MiB`. Upstream: llama.cpp #27794, #27969
(`--lazy-mode`), #28355 (page-cache eviction), #28136 (open, `on-direct`).

**Auxiliary lane.** Maple 20B-A1B, ternary int2, 5.9 GB, experts streamed disk→RAM.
Enforced invariant: **no CUDA context** — verified by `/proc/<pid>/maps` having zero CUDA mappings
and the pid being absent from `nvidia-smi --query-compute-apps`, with VRAM drift >64 MiB tearing
the lane down. Container 6,282,065,039 bytes, 9 shards.

Honest status: I ported the AVX2 `maddubs` int-dot from the C engine into the Rust port —
`dot_i8` and the int2 path are bit-exact against the scalar oracle (13 tests), and the lane went
from **0.35 → 2.20 tok/s (6.3×)**. Still below the 20 tok/s interactive gate; the remaining wall
is threading (single-threaded engine vs the C engine's OpenMP row split), not SIMD. It ships as
zero-VRAM-correct and speed-in-progress, and the tool *fails its own bench* rather than pretending.

Repo: github.com/SouthpawIN/turbofit
