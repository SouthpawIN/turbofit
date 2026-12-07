# Serve lanes — TurboFit is for every device, not this one

A *lane* is the pairing of a hardware gate, an engine, and an artifact shape. TurboFit never
picks a lane from a model's reputation; it picks from measured hardware and falls back up the
list until one fits. Machine-readable: `references/serve-lanes.json`.

Order of preference: `resident-nvfp4` → `resident-gguf` → `split-gguf` → `stream-gguf` → `unified`.

## Every number below was measured on this box

Qwen4-35B-A3B, `unsloth/Qwen4-35B-A3B-GGUF` @ `85a51187`. **Both shards verified** against HF's
LFS oids: shard 1 `514843cfeff9b3d6…`, shard 2 `419b93856e79a6f2…`. Verify every shard after a
multi-quant download — a stale shard in the same directory corrupted this model once. Prompt "Count from 1 to 60", 200 tokens, temperature 0.
GPU 0 held 23.5 GiB of strata throughout, so every run is single-card.

| Lane | Config | VRAM | decode tok/s | prefill tok/s | GPU util |
| --- | --- | --- | --- | --- | --- |
| resident-gguf | `-ngl 999 --fit off`, IQ2_XXS | 11.3 GB | **113.5 / 112.5** | 53.9 / 57.9 | 87-88 % |
| stream-gguf | `-ngl 999 --n-cpu-moe 12 --fit off` | **8.8 GB** | **46.5 / 43.1** | 47.2 / 35.8 | 33-40 % |
| stream-gguf (**bad config**) | `--n-cpu-moe 22` with default `--fit on`, Q4_K_M | 12.5 GB | 0.25 (prefill) | — | 0 % |

Two lessons that cost real time and must not be re-learned per device:

1. **`--fit off` is mandatory.** llama.cpp's `--fit on` default caps VRAM silently and quietly
   leaves layers on the CPU. It is the difference between 16 tok/s on an idle GPU and 113 tok/s
   on a busy one, and it is the sole reason the first streaming attempt measured 0.25 tok/s.
2. **The first request after idle is cold** (35 tok/s vs 113 warm). Throw a prompt away before
   timing, or the lane looks broken.

## What each lane means for other people's hardware

| Device class | Lane | Expected |
| --- | --- | --- |
| RTX 5090 / PRO 6000 (Blackwell, ≥32 GB) | resident-nvfp4 via qwengine | untested here; needs `sm_120a` |
| 2× card sum ≥ model + 2 GB | split-gguf | scales with the slowest card |
| 12-16 GB single card | resident-gguf, IQ2_XXS | 11.3 GB floor → ~113 tok/s |
| **8 GB card (3060 Ti, 4060, laptop 3070)** | **stream-gguf, `--n-cpu-moe 12`** | **8.8 GB → ~45 tok/s** |
| 4-6 GB card | stream-gguf, higher `--n-cpu-moe` | proportionally slower; capacity lane |
| Apple silicon / Strix Halo | unified | no PCIe wall; largest quant with headroom |
| CPU only | stream-gguf, `-ngl 0` | capacity lane only, not interactive |

The streaming lane is what makes TurboFit universal: a 35B-class MoE at 45 tok/s on an 8 GB
card is a machine that would otherwise run a 7B. The lane is not a fallback for weak boxes —
it is the default answer for most of them.

## Hitting the gate honestly

`qwengine` cannot be tested on this box, and that is a hardware fact rather than a gap in the
work: NVFP4 decode executes `cvt.rn.bf16x2.e2m1x2`, an instruction that exists only on
Blackwell (`sm_120a`, ≥32 GB VRAM, driver ≥580). Ampere has no FP4 tensor cores. The lane
entry exists so the moment someone runs TurboFit on a Blackwell card, the selector can pick it.

Same gate blocks the looping adapter (`sliderforthewin/Looped-Qwen4-35B-A3B`), which is a
qwengine `--loop` artifact only. On the GGUF lanes there is no recurrent-depth mechanism,
so looping is unavailable by construction, not by omission.

## Harness adapters per lane

| Lane | Adapter attach | Notes |
| --- | --- | --- |
| any GGUF lane | `llama-server --lora <adapter.gguf>` | `krisclarkdev/qwen4-35b-a3b-harness-lora` ships fused GGUF (Q8_0 58 MB); trained on opencode's tool schema |
| resident-nvfp4 | qwengine native LoRA merge | same adapter, NVFP4 build needed |
| Hermes-specific | **does not exist for Qwen4** | `harness-hub` publishes pi/Hermes adapters (Qwen3.8-27B: 45.1 % → 60.8 % SWE-bench Pro) but nothing for Qwen4 |

A Hermes Harness adapter for Qwen4 means GRPO over real Hermes sessions using the harness-hub
recipe (`harness-hub/harness-adapters`, `scale800-harbor`, `termgrade-train-harbor`). That is a
training job, not a config change, and it is the one item on this list TurboFit cannot buy.
