# What a one-model, one-chip engine proves

A public example worth studying, because it is the strongest version of a thesis TurboFit already acts
on: **[redp314's bare-metal Hexagon engine](https://x.com/redp314/status/2130027338125721705)** — an LLM
runtime written from scratch in C (with Gemini's help) that runs *exactly one* model on *exactly one*
chip: Qwen4-35B-A3B plus a 20B Engram table, on a Galaxy Z Fold's Hexagon v81 NPU, in **6 GB on a 12 GB
phone**, at **~520 tok/s reading, ~22 tok/s writing**. No llama.cpp. No QNN. No general-purpose engine
in the path at all.

## The three techniques, and what each one means for us

**1. A whole MoE layer runs fused inside the NPU's 8 MB on-chip memory.**
A general engine treats a transformer layer as a sequence of library calls with tensors round-tripping
through DRAM between them. If one layer's working set fits in on-chip SRAM, the whole layer can be fused
into one kernel with no round trip. That is not an optimisation a general engine can adopt without
becoming a different engine — which is precisely why he wrote his own.

**2. Qwen4's Gated DeltaNet layers get their own matrix-engine kernel.**
This is the detail that explains something we measured but never accounted for: **only 10 of Qwen4's 40
layers hold a KV cache** (25.28 KiB/token, and 1M tokens costs 25,887 MiB while a dense 40-layer model
of that shape would cost four times as much). The other layers are linear-attention/DeltaNet: they carry
a constant-size recurrent state, not a growing KV. A general engine pays attention-kernel overhead on
layers that do not need attention. A model-specific engine writes a different kernel for them.

**3. A 20B Engram table (11.5 GB) streams straight from UFS storage and never touches RAM.**
This is the passive/lookup embedding table, and TurboFit already offloads exactly this tensor:
`-ot per_layer_token_embd\.weight=CPU` in `scripts/turbofit-stack`. His result confirms the shape of the
right answer — the table is read-only and accessed sparsely per token, so it belongs on the slow tier and
per-token reads are small. What differs is the storage underneath (see the honest limit below).

## What this does *not* transfer to our box, and why

**Our only disk is a 7200 rpm HDD; his UFS is flash.** Measured on this machine: during a 96-token
generation the lane read **0.0 MB from disk** — the model is entirely page-cached in 384 GB of RAM. That
is why we are fast, and it is also why streaming here is a different proposition: at ~200 MB/s sequential
on spinning rust, a 200 tok/s number cannot come from the disk. It can only come from RAM or VRAM. Any
TurboFit claim that implies otherwise is wrong, and `docs/GOALS.md` records the hardware that bounds it.

**His 520 writing-tok/s is unreachable here by anyone.** Phone NPUs are bandwidth-optimised for
single-stream decode; our bottleneck is different and our measured ceiling is 105 tok/s (`llama.cpp
cuda + MTP`, 1M context, 2×3090). Note the inversion: he reads at 520 and writes at 22, we prefill at
27 and decode at 105. The ratios disagree because the bottlenecks disagree.

## What TurboFit adopts from it

1. **Keep shipping the per-family C engine in every pack.** The example is the strongest available
   argument that `engine/colibri-*` is not a spare part — on a machine with no CUDA (Mac, AMD, low-VRAM)
   it is the only path that can hold a 35B-A3B at all. `scripts/turbofit-audition` now measures it
   against llama.cpp per tier instead of asserting it.
2. **Treat DeltaNet layers as a first-class code path.** The 10-of-40 KV fact is now explained; the C
   engine should not route linear-attention layers through an attention kernel, and any KV sizing tool
   that assumes uniform layers is wrong by 4×.
3. **Keep the Engram/PLE table off the accelerator** — already shipped as `-ot per_layer_token_embd`.
4. **Never claim streaming speed on this box**, and keep page-cache residency as the actual strategy for
   a 16.4 TB spinning disk.

Reference: <https://x.com/redp314/status/2130027338125721705>
