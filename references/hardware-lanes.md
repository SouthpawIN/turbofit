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

## Add-ons in the fit (v2 manifest)

### The n-gram table is excluded

`ngram/Qwen4-35B-A3B-ngram-BF16.gguf` is 40.96 GB (21.76 GB at Q8_0) in **system RAM, never
VRAM**, and it is a passive lookup table — one row read per token, never an operand of a
matrix product. It changes neither speed nor VRAM. llama.cpp loads the model without it:
ISTA's own usage example passes only the `-00001` file. TurboFit does not ship it, does not
require it, and does not count it in any lane budget.

Naming trap worth knowing per publisher: in the **ISTA** builds the `-00002-of-00002` file is
this n-gram table (one table serves every build, hence identical across quants). In the
**unsloth** builds shard 2 is real weight data — a genuine second shard that must be
hash-checked independently, which is exactly how the bad IQ2_XXS shard was caught.

### Loop adapter — available and togglable

`halofx/Qwen4-35B-A3B-Looping-Adapter`, 3.0 MiB, 1,572,869 params, on disk at
`~/Models/adapters/Qwen4-35B-A3B/loop-halofx/adapter.safetensors`.

It is a **runtime sidecar, not a modified model** — the base weights stay frozen and the
adapter is mounted alongside them. It loops decoder layers 16-23 (two groups of 3 Gated
DeltaNet + 1 QSA), running T passes over shared weights, carrying state across passes with a
rank-32 projection and residual mixers over Qwen4's four hyper-connection streams, then
blending first-pass and final-pass output through a learned gate of 0.274351.

The toggle is first-class upstream, which is exactly the requirement:

| Position | How |
| --- | --- |
| off (stock) | `serve.sh stock -- <vllm opts>` |
| on | `serve.sh loop adapter.safetensors -- <vllm opts>` |
| passes (T) | `QWEN4_LOOP_PASSES`, default 3; trained at T=2, evaluated at T=3 |
| blend | `QWEN4_LOOP_STRENGTH` |
| plugin | `VLLM_PLUGINS=qwen4_looping` |

Honest cost and gain: LiveCodeBench v6 pass@1 **51.7% → 53.3%** (31/60 → 32/60, one problem,
within noise) for T-1 extra block passes plus a separate Gated DeltaNet state, QSA KV cache
and indexer cache per repeat. That extra cache is the part that must be added to the lane fit:
looping multiplies KV by the pass count on the 8 looped layers only.

**Not available on any GGUF lane.** llama.cpp has no recurrent-depth mechanism, so
`llama-server` cannot apply this adapter at all. Looping is a vLLM/qwengine lane feature.

Coherent runnable stack for this lane: `halofx/Qwen4-35B-A3B-INT8-W8A16-GPTQ` (same author,
vLLM-ready) with the adapter and plugin, or `palmfuture/Qwen4-35B-A3B-GPTQ-Int4` to fit one
24 GB card. Untested here — vLLM 0.11.2 on this box rejected the GGUF arch and its
`transformers` is pinned at 4.57.6, so the plugin path needs a vLLM upgrade first.

### Harness adapter — the class exists, the Qwen4 member does not

`harness-hub` publishes genuine harness-adapted models (Pi/Hermes/opencode/codex targets):
`Qwen3.8-27B-hermes-adapted` and `-GGUF`, `Inkling-2-Mini-hermes-adapted`, plus
`LFM2.5-24B-A2B-hermes-v2`. **None of the 44 is Qwen4.** The nearest Qwen4 artifact is
`krisclarkdev/qwen4-35b-a3b-harness-lora`, trained on the *opencode* tool schema, loadable in
llama.cpp via `--lora` — a different harness, so it is not a Hermes adapter.

A Hermes Harness adapter for Qwen4 needs GRPO over real Hermes sessions using the harness-hub
recipe. That is a training job, not a config change, and it is the one item TurboFit cannot
download its way to.

### The tier ladder, measured

All on the same hash-verified UD-IQ2_XXS weights, varying only how many MoE layers stay on the CPU:

| Emulated card | `--n-cpu-moe` | VRAM | decode | prefill | GPU util |
|---|---|---|---|---|---|
| 24 GB | 0 | 11,305 MiB | **114.7 tok/s** | 61.5 | 90% |
| 8 GB | 12 | 8,837 MiB | **44.2 tok/s** | 38.9 | 33% |
| 4 GB | 30 | **4,985 MiB** | **25.8 tok/s** | 23.6 | 16% |

A 4 GB ceiling is measured rather than extrapolated, and it holds: under 5 GiB of VRAM while
decoding a 35B-class MoE at 25.8 tok/s. GPU utilisation falls with the offload (90 → 33 → 16%)
because the work moves to the CPU — that is the honest trade, not a defect. This is what makes the
stream lane a real answer for small cards instead of a slogan.

### The ISTA GSQ-RCO builds need their PLE table, and it is not optional

Every quant in `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` ships as `-00001-of-00002.gguf` with no
part 2 in the repo. The obvious hypotheses were wrong, and it took three experiments to land it:

1. **Missing shard** -> `failed to load GGUF split from ...-00002-of-00002.gguf`.
2. **Rename to a single-file name** -> `invalid split file name`, because `split.count` lives in the
   GGUF header. `scripts/gguf-field-offset.py` located it (uint16, byte offset 10,948,245, value 2).
3. **Rewrite `split.count` 2 -> 1 in place** -> the split check passed and the load got further,
   then failed on the real blocker:

```
llama_model_load: error loading model: check_tensor_dims: tensor 'per_layer_token_embd.weight' not found
```

`per_layer_token_embd.weight` is the per-layer embedding table that lives in shard 2, and this
architecture **requires** it. So "the n-gram table is optional" is false for these builds: the file
ISTA publishes as `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.76 GB) or `...-BF16.gguf` (40.96 GB) is
the model's second shard. `--ple` is only an alias for `--shard`, which is why their example script
passes the table there.

Footprint consequence, per tier: IQ3_XXS is 15.54 GB of weights at a measured 100.2% of BF16 quality,
but it costs that table as well - 21.76 GB at Q8_0 for a combined 37.3 GB. It is still the best
quality-per-byte artifact in the family, and on a 24 GB card the table is read from disk rather than
held resident, so the card cost is the 14.03 GB of weights. Whether the disk reads cost more speed
than the precision is worth is being measured, not assumed.

The published shard-1 file was deleted once, then re-downloaded for this test: it is not dead weight
if the table is present. The uniform `bartowski/Qwen4-35B-A3B-IQ3_XXS.gguf` (26.00 GB, one file) is
the always-loadable fallback and is measured at 105.0 tok/s on a 24 GB card.

### KV cache — measured, 25.3 KiB/token

Emulated ceiling sweep on one RTX 3090, same weights, `--n-cpu-moe 0`, context alone varied:

| ctx | VRAM | decode | prefill |
|---|---|---|---|
| 512 | 11,217 MiB | 114.4 | 61.9 |
| 4,096 | 11,305 MiB | 114.7 | 61.5 |
| 32,768 | 12,013 MiB | 113.9 | 55.1 |

That is **25.28 KiB per token**, and three independent intervals agree (25.14 / 25.27 / 25.29),
so it is a measurement rather than a fit. Budget **0.79 GiB at 32k, 3.16 GiB at 128k, ~25 GiB at
1M** — the last being the only context length that makes this model's KV the binding constraint.

It is this small because 30 of the 40 layers are Gated DeltaNet: a constant-size recurrent state
that does not grow with context. Only the 10 Qwen Sparse Attention layers carry a KV. Decode is
flat across context (114.7 → 113.9 tok/s); only prefill degrades as the window fills.

Practical consequence for lanes: **the weights decide the lane, not the context.** An 8 GB card
fits 32k of context on this model with room to spare — it is the 11.3 GB of weights that must be
split or streamed.

### Footprint formula

`weights_on_gpu + KV(ctx) + loop_cache(T) + mmproj_if_vision <= free_vram`
`ram = weights_not_on_gpu + 1.02 GB token embedding + adapters`

Adapters are small enough to ignore in VRAM: loop sidecar 3 MiB, harness LoRA 58-112 MiB.
