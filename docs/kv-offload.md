# KV off the GPU: what MFlashKV and the cross-model KV paper mean for TurboFit

Two sources, read 2026-12-08, and what each one changes here.

## 1. MiniMax MFlashKV (open-sourced 2026-12-06)

**What it is.** An NVMe I/O engine that keeps the KV cache on SSDs. Decoding offloads the majority of
KV to flash and keeps only *hot blocks and indices* in HBM. The load is hidden by a **lookahead**
mechanism that overlaps index computation and block reads with the **preceding layer's** compute, and
I/O bypasses the normal block-device path on a custom kernel path.

**What they claim.** In a 768-session MiniMax-M4 replay, SSD-backed KV matched all-HBM at **14.2 ms
median per output token** (~70 tok/s), with cost per GB: HBM $220, DRAM $10–34, SSD $1.25.

**Why the claim is plausible, not magic.** It succeeds only where the workload is many-session and
latency-tolerant: the reads are hidden behind compute that must happen anyway, and flash bandwidth is
spent on data nobody is currently decaying into idleness. It is *not* a statement that arbitrary
single-stream decode at 1M context runs at HBM speed — under a single stream there is no other work to
hide the read behind.

**What TurboFit adopts from it, in order of payoff:**

| piece | ours today | what we do |
|---|---|---|
| KV parked on disk and restored instead of re-prefilled | `--slot-save-path` + `/slots/{id}?action=save\|restore` exists in our llama.cpp build, unused | turn it on in `turbofit-up`, measure the round trip (`scripts/turbofit-kv disk-kv`) |
| hot/cold KV tiering | none | next: keep the last N tokens' KV resident and page the rest, driven by the same picker that chooses the rung |
| load hidden behind layer compute | none | this is engine work, not config: a prefetch of layer N+1's KV issued during layer N. Land on the Rust engine (`crates/colibri-engine`), not on llama.cpp |
| custom kernel path for I/O | none | out of scope: needs a kernel module per platform (CUDA/ROCm/Metal/Vulkan), which contradicts the portable-engine rule |

**The honest answer to "KV on the hard drive without slowing down".** For *resumed conversations and
agent sessions*, yes — and we can measure it today, because the KV is written once and read once, and
the read replaces a prefill that was going to cost far more. For *single-stream decode at maximum
context*, no — the read is on the critical path of every token and no lookahead creates that time.
Per-token disk reads at 256K context are ~0.4 MiB on this model (25.28 KiB/token × 16 tokens per
block), which is affordable at NVMe speed but not free.

## 2. arXiv 2608.03893 — cross-model KV transfer (Heo et al., Microsoft, Aug 2026)

**What it is.** When you switch between two models in the same family, the receiver normally redoes the
whole prefill. The paper shows cross-model KV has linear structure when KV head count and per-head
dimension match, and fits a **closed-form ridge mapper**: pick top-k predictive source layers, strip
RoPE so the fit is position-free, fit on 500 FineWeb-Edu sequences of 1,024 tokens. It retains 73–98%
of the receiver's standalone-prefill accuracy on four of six pairs, runs 2.7–25× faster than
re-prefill, and a small MLP recovers up to +37pp on the two pairs that degrade.

**Why this matters to TurboFit specifically.** Our ladder is exactly "the same family at different
sizes, switched mid-conversation":
* Qwen4-35B-A3B at 256K on a 24 GB card → the same conversation at 64K on a 4 GB card;
* Qwen4 → Maple 20B-A1B for the auxiliary lane;
* Flash-Next / DeepSeek at higher tiers.

Every one of those switches currently pays a full prefill.

**What we can and cannot do here.** Qwen4's KV comes from 10 full-attention layers; Maple is a
different family with different KV geometry, so the mapper is a research fit, not a config flag. The
*feasible* first step is narrower and useful: **same-model, different-tier transfer** — the KV is
identical (same weights), so no mapping is needed at all, only a save/restore with a geometry check.
That is the `disk-kv` path above, and it makes "drop from 256K to 64K and keep the conversation" free.

The cross-*model* mapper is worth a scoped experiment later: Qwen4 → Flash-Next share a family tongue
but not KV head geometry at 35B vs Flash, so it fails the paper's own precondition (matched KV pairs)
and I am not going to pretend otherwise until I have checked the head counts.

## The measurement that decides this

`scripts/turbofit-kv disk-kv` writes KV to SSD, erases it, restores it, and reports:
KV MiB on disk, cold prefill seconds, restore seconds, tokens recomputed after restore, and the
overall speedup. `scripts/turbofit-kv prefill-sweep` sweeps `-ub` to find the fastest prefill the card
can do. Both append to `references/kv-offload.json`. Numbers land there or they do not count.

### Measured 2026-12-08 — prefill sweep

2x RTX 3090, bartowski IQ3_XXS, `-c 65536`, 6,260-token prompt:

| `-ub` | prefill tok/s | note |
|---|---|---|
| 512 | 3,013.27 | llama.cpp default — what every lane was using |
| 1,024 | 3,457.50 | |
| **2,048** | **3,518.37** | best; shipped as the default |
| 4,096 | — | will not load |

That is **1.17× prefill for one flag**. It was not a tuning nicety: it was 17% of prompt processing
being thrown away on every lane TurboFit has ever shipped.

### The 1M rung: three failures, all environmental

Attempts to prove 1,048,576 tokens on 2x 3090 (16,753 MiB of weights at 64K):

1. `cudaMalloc` for a **4,067 MiB prefill compute buffer** on device 0 at `-b 2048` — the batch, not
   the KV.
2. Same, **3,136 MiB** at `-ub 256` — smaller batch, still no room, because 12.64 GiB of q8_0 KV was
   sitting on the card alongside it.
3. With `-nkvo` (KV in system RAM): **5,523.97 MiB on device 1** — and the reason was not the model.
   A base lane on :8095 was holding **15,554 MiB on GPU 1**. The probe was competing with TurboFit's
   own running server for the memory it needed.

Lesson recorded rather than buried: a fit probe must run against the stage it intends to fit. Measuring
1M while another lane occupies half a card measures the lane, not the tier. `turbofit-sandbox` cannot
detect that itself, so any probe of the top rung belongs in a quiet window — stated here so the next
person does not repeat it.

