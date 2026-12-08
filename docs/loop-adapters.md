# Loop adapters — a real artifact class that no engine we ship can consume

`docs/GOALS.md` §2 requires four components per pack: served quants, the family C engine, the **loop
adapter** and the Hermes harness adapter. The harness adapter is solved (§11.1). The loop adapter is
not, and the reason is not "we could not find one" — four exist. The reason is a format wall, and it is
worth stating plainly because it decides whether the loop component ships this round or not.

## What a loop adapter actually is

Not a LoRA. A LoRA is a low-rank delta on existing weight matrices and any runtime that supports
`--lora` can apply it. A loop adapter re-wires **depth**: a band of decoder layers runs more than once
per token, with a gated entry, a per-pass projection and a readout back into the frozen stack. The base
weights are untouched; the computation graph is not.

That difference is why `--lora` cannot load one, and the files prove it. Measured on the artifacts
themselves, not inferred from their names:

| artifact | size | container | tensor evidence | consumer |
|---|---|---|---|---|
| `Qwen4` loop sidecar (our pack) | 3.1 MB | safetensors | `format: qwen4-loop-v2`, hidden 2048, streams 4, layers 16–24, rank 32; tensors `carry`, `entry.down`, `entry.up`, `exit_logit` — **0** PEFT `lora_A/lora_B` pairs | `turbofit-loop` → vLLM/strata lane |
| `IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored` → `loop/dsv41-loop-r5a300.gguf` | 141.6 MB | GGUF | `general.architecture = deepseek41-loop`, 264 tensors, `loop.entry.pN.{at,bt,tgs,gm}` — **0** `.lora_a/.lora_b` | `ds41_generate --loop-adapter --loop-passes 2` |
| `WaveCut/Looped-Qwen3.8-Flash-Next-Adapter-NInfer-v3` | 277.1 MB | `.ninfer` + `conversion.json` + `SHA256SUMS` | NInfer v3 container, not GGUF | NInfer runtime |
| `WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-v3` | 141.7 MB ×2 (r5a steps 250, 300) | `.ninfer` | NInfer v3 | NInfer runtime |
| `sliderforthewin/Looped-DeepSeek-V4.1-Flash` | ~135 MiB FP32 / ~71 MB BF16 | safetensors | R5-A recurrent depth over L24–35 + coda L36–39, 35.4 M params (0.0064 % of 552 B) | vLLM, Apple Silicon `sushi` |

Five artifacts, **four incompatible containers**, and zero of them loadable as a llama.cpp LoRA. The
`.ninfer` family is internally consistent (Qwen4 51.3 MB, Flash-Next 277.1 MB, DeepSeek 141.7 MB) but
belongs to a runtime we do not ship.

## What this means for the four-component rule

- **The artifacts exist for every model in the fit contract**, including Flash-Next, which was the
  open question. So §5's "find it or make it" is satisfied by discovery, with no training required.
- **No engine TurboFit currently ships can apply one.** `~/Projects/colibri` — the Rust engine in every
  pack — contains **zero** references to loop, recurrent depth or loop passes. The honest state of the
  loop component is therefore *present in the pack, not executable by the pack's own engine*.
- The Qwen4 card already says this out loud ("The GGUF lane has no recurrent-depth implementation, so
  this is a vLLM/strata-lane artifact") and `scripts/turbofit-loop` refuses rather than pretending,
  writing `loop.env` that only the vLLM lane sources. That is the standard the other two cards must
  meet, and neither claims a loop it does not ship.

## The binding constraint, and the change that removes it

The constraint is **engine support, not artifact availability**. Removing it is one of:

1. **Implement `qwen4-loop-v2` in colibri** — a banded second pass over layers 16–24 with a gated entry
   (`entry.down`/`entry.up`), a carried state, and `exit_logit` readout, plus cache isolation per pass.
   The sidecar is 3.1 MB and its config is self-describing (`hidden_size`, `streams`, `start`, `stop`,
   `rank`), so this is a bounded engine feature, not a training job.
2. **Adopt `.ninfer`** — cheaper if that runtime is portable, but it is a third-party dependency in the
   hot path and §1.8 forbids vendor lock in shared code.
3. **Settle it by measurement first** — the sources disagree about whether looping even helps: one
   claims +9 pts LiveCodeBench and **+18.2 pts on 1.75-bit Apple Silicon** (accuracy bought back from
   quantization, which is exactly the low-tier thesis), while another states its own loop benefit is
   *not demonstrated* (held-out loss 0.8034 → 0.7861 nats/token). Given §7 and the harness-adapter
   precedent, option 1 is only worth building if our own A/B shows a gain on our lane.

Until one of those lands, the loop adapter is **shipped-but-inert** and every card must say so — which
is the §2 rule ("three of four is incomplete and the card must say so out loud") applied one level
lower: four of four present does not mean four of four *working*.
