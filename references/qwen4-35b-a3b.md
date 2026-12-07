# Qwen4-35B-A3B — what actually runs on this hardware

Researched 2026-12-07. Every claim below is from the repo's own README, the HF API, or a
command run on this machine. Nothing here is inferred.

## The model

| Repo | What it is | Size |
| --- | --- | --- |
| `Qwen/Qwen4-35B-A3B` | upstream weights (`849378c8db0d4537b7c6731738147378729d8920`) | — |
| `unsloth/Qwen4-35B-A3B-GGUF` | GGUF quants, `85a51187d937d87d799be9a10fa30732ee31432c`, 61 files | UD-Q4_K_M 35.2 GB |
| `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated` | NVFP4 + FP8 dense, what qwengine reads | 46.1 GB |
| `Integral-Inference/Qwen4-35B-A3B-NVFP4` | original Hessian-calibrated NVFP4 quant | — |
| `sliderforthewin/Looped-Qwen4-35B-A3B` | **the looping adapter** — Open-Channel v4 loop bridge | 20 MB (`mlx/default_t2`, `default_t3`, `sushi/…`, `loop/`) |

Local GGUF: `~/Models/storage/gguf/Qwen4-35B-A3B/UD-Q4_K_M/` (23.66 GB + 11.52 GB shards).

## qwengine — real, and impossible on this box

`github.com/satellitedown/qwengine` — C++20/CUDA engine, Apache-2.0, 146 stars, pushed 2026-12-06.

It does exactly what was asked for: loads HF safetensors with no repack (~4 s cold), keeps all
40 layers × 256 routed experts in VRAM, and streams the **19.07 GiB FP8 PLE table** through a
parallel multi-threaded `mmap` with background page-cache pre-warming on 32 GB cards — that is
the SSD→RAM streaming design.

**It cannot run here.** From the README's own Requirements section:

> NVIDIA Blackwell GPU (`sm_120a`, e.g. RTX 5090 32 GB or RTX PRO 6000 96 GB, >= 32 GB VRAM,
> driver >= 580)

Dual RTX 3090 = Ampere, `sm_86`, 24 GB. The MoE decode path uses `cvt.rn.bf16x2.e2m1x2`, a
Blackwell FP4 instruction. Ampere has no FP4 tensor cores, so there is no build flag, patch or
compile target that makes this work — the ISA isn't there. The 32 GB VRAM floor is also above
one card, and GPU 0 is held by the live strata service anyway.

What would have to be true: one Blackwell card (RTX 5090 32 GB or RTX PRO 6000). Then
`curl -fsSL https://raw.githubusercontent.com/satellitedown/qwengine/main/get.sh | bash`
installs toolkit, engine and checkpoint.

## The looping adapter

`sliderforthewin/Looped-Qwen4-35B-A3B`, consumed by qwengine as `--loop`:

```bash
qwengine-serve --model-dir .../qwen4-nvfp4 --loop ~/models/Looped-Qwen4-35B-A3B/mlx/default_t3 ...
```

README numbers on a 5090: T=1 718 tok/s → T=2 672 → T=3 558, at +1.5 GiB (T=2) / +2.7 GiB
(T=3) VRAM. It is a **qwengine-only** format (`loop_adapter_mlx.safetensors`); llama.cpp has no
`--loop` equivalent, so the looping capability is blocked by the same hardware line as the engine.

## Harness adapters — a real artifact class, no Qwen4/Hermes one exists

A *harness* adapter is a LoRA trained with RL **inside a specific agent harness**, to make the
model call tools efficiently in that harness. Different from a capability adapter.

| Adapter | Harness | Notes |
| --- | --- | --- |
| `krisclarkdev/qwen4-35b-a3b-harness-lora` | **opencode** | rank 32, GRPO on real opencode sessions. −51% LLM calls, −75% prompt tokens, 5 looped/timeouts → 0. Ships fused GGUF (216 MB F32 / 58 MB Q8_0 / 30 MB Q4_0) so llama.cpp can load it via `--lora` |
| `harness-hub/Qwen3.8-27B-super-adapter` | pi / **Hermes Agent** / opencode | merges three RL adapters; under Hermes Agent SWE-bench Pro **45.1% → 60.8%**, 19–48% fewer tool calls |
| `harness-hub/*-pi-harness-adapter` variants | pi | other bases |

`harness-hub` publishes 44 adapters, **none for Qwen4** (checked the full author listing).

So a **Hermes Harness adapter for Qwen4-35B-A3B does not exist upstream.** Making one means
GRPO over real Hermes Agent sessions with a task test-suite as reward — the same recipe the
harness-hub card documents (datasets `harness-hub/harness-adapters`,
`harness-hub/scale800-harbor`, `harness-hub/termgrade-train-harbor`). The opencode Qwen4 LoRA
proves the recipe transfers to this base; it just needs re-running against Hermes rollouts.

Until that exists, the shipped Llama-format adapter can be attached to the GGUF with
`llama-server --lora <adapter_model_fused_q8_0.gguf>` — it was trained for opencode's tool
schema, so expect partial transfer at best.

## The path that works today

llama.cpp master (>= `5bc3f57`) added the `qwen4exp` architecture; every build in
`~/.local/share/turbofit/runtimes/` predates it and fails with
`unknown model architecture: 'qwen4exp'`. Local build: `~/Projects/llama.cpp-qwen4/build-cuda`.

SSD→RAM streaming in llama.cpp terms = mmap the GGUF (page cache holds it in 377 GB of RAM) and
keep the routed experts on the CPU side with `--n-cpu-moe N` while attention stays in VRAM.
That is the same idea as qwengine's PLE page-cache pre-warm, applied to the whole weight file
instead of one embedding table.

## Correction: streaming is not dead

An earlier note here reported 0.25 tok/s for CPU-resident experts and concluded the
disk/RAM streaming approach was unusable. That measurement was invalid: it ran with
llama.cpp's default `--fit on`, which caps VRAM and leaves layers on the CPU, and it used
the 35 GB Q4_K_M file.

Re-measured with `--fit off` on the lean IQ2_XXS build, experts on CPU via `--n-cpu-moe 12`:
**8.8 GB VRAM, 46.5 / 43.1 tok/s decode, 33-40 % GPU utilisation.** The streaming lane is
viable and is TurboFit's answer for 8 GB-class cards.

Full lane table: `references/hardware-lanes.md`.
