# Tier placement: VRAM band *and* system RAM

A model that exceeds a VRAM band is not automatically unusable. On an MoE
checkpoint llama.cpp can hold the expert tensors in system RAM (`--n-cpu-moe`,
see `docs/expert-offload.md`) while attention, KV cache, dense weights and the
vision projector stay on the GPU. The launch path has known this since the
expert-offload work; tier placement did not, so it refused models the engine can
actually run on a large-RAM host.

Placement is therefore two-dimensional: **the tier's VRAM band** and **the
system RAM budget**. Every resolved configuration reports one of two placements:

| `placement` | meaning | what is reported |
|---|---|---|
| `gpu` | weights + KV fit the band | `vram_gib = total`, `ram_gib = 0` |
| `offload` | exceeds the band, fits with experts in RAM | `ram_gib` (experts actually moved to RAM), `vram_gib` (bytes still on GPUs), `n_cpu_moe`, `expert_layers`, `reason` |

`offload` rows carry `evidence: "measured-expert-footprint"`; `gpu` rows carry
`evidence: "weights-and-kv-fit-vram"`. The two are never merged into one list:
`references/hardware-tier-tournaments.json` has `candidates` (full-GPU) and
`offload_candidates` (offloaded), and the report has a matching split, so
"runs entirely on the GPU" and "runs with 67 GiB of experts in RAM" cannot be
mistaken for each other.

## The arithmetic is the launcher's, not a parallel model

The offload branch calls `turbofit_runtime.experts.plan_expert_offload` — the
same function the recipe resolver uses to emit `--n-cpu-moe` — with:

* `total_bytes` = weights + KV cache at the requested context,
* `expert_bytes` / `expert_layers` = measured from the artifact's GGUF tensor
  table (`references/model-footprints.json`, `expert_measurement`),
* `vram_bytes` = the tier's band plus the documented reporting tolerance,
* `ram_bytes` = the RAM budget below.

Its 1536 MiB VRAM and 2048 MiB RAM reserves apply unchanged, so a placement is
conservative in the same way a real launch is. A model is only offered as
`offload` when an *actual* measurement says how many expert bytes must move; a
MoE model whose header has not been measured is left out rather than guessed at
(the generator prints the unmeasured ids).

Regenerate the measurement with:

```
PYTHONPATH=src python scripts/generate-model-footprints --measure-experts
```

which reads each pinned artifact's GGUF header over HTTP Range (a few MiB per
shard, no weights) and records `expert_bytes`, `expert_layers` and the pinned
revision it came from.

## The RAM assumption

The committed artefacts cannot encode one machine's RAM, so they state a
budget:

* default: **128 GiB of available system RAM** (`DEFAULT_RAM_GIB` in
  `turbofit_runtime.tier_fit`), documented in
  `references/hardware-tier-tournaments.json → ram_assumption` and in
  `references/hardware-tier-report.json → ram_budget`;
* override for one run:
  `scripts/generate-hardware-tier-tournaments --ram-gb 377` or
  `scripts/turbofit-hardware-tiers --ram-gb 377`;
* override for every caller: `TURBOFIT_RAM_GIB=377`.

The number is an *available* budget — the same quantity
`experts.available_ram_bytes()` reads from `/proc/meminfo` `MemAvailable` — not
an installed total. `turbofit-hardware-tiers` with no `--ram-gb` uses the host's
real `MemAvailable`, so a user asking "what runs on this box?" gets their own
answer instead of the published assumption. Nothing in the repo contains a
specific owner's RAM figure.

## Where it shows up

* `references/hardware-tier-tournaments.json` — `candidates`,
  `offload_candidates`, `ram_assumption`.
* `references/hardware-tier-report.json` — `ram_budget`, per-tier
  `offload_candidates` with `expert_offload.{ram_gib,vram_gib,n_cpu_moe}`.
* `scripts/turbofit-hardware-tiers` — prints both lists per tier.
* `turbofit_runtime.tier_fit.select_placements()` — the shared selection used by
  the generators and the tests.

## Residency first, streaming last

The placement decision is not "what is fastest", it is **"does it fit, and only if
not, what is left"**. A model that fits VRAM keeps every weight in the fastest pool
and moves no bytes while decoding. A streaming lane moves the per-token working set
across a bus or a disk on every token, so its ceiling is that bus or disk, not the
arithmetic.

Measured on the same 48 GB box, same weights, same cards:

| lane | placement | decode |
|---|---|---|
| Qwen4-35B-A3B IQ3_XXS, llama.cpp | fully resident in VRAM | **104.58 tok/s** |
| Qwen4-35B-A3B FP8, colibri `cu_tier` | experts streamed from 7200 rpm HDD | **0.23-0.48 tok/s** |

Two orders of magnitude, decided entirely by whether the model fit. So disk->device
streaming is a capability for machines that would otherwise not run the model at
all - never a default for machines that could hold it.

### The ladder

`src/turbofit_runtime/placement.py` evaluates these in order and the first rung that
fits wins; `assert_residency_first()` fails loudly if a streaming rung is ever chosen
while a resident one would fit.

| # | rung | meaning | engine mapping |
|---|---|---|---|
| 1 | `resident_vram` | weights + KV + head all in VRAM | llama.cpp `-ngl 999`; colibri `COLI_CUDA=1`; MLX; vLLM |
| 2 | `resident_unified` | one pool (Apple silicon, APU): VRAM and RAM are the same silicon | any; there is no split to plan |
| 3 | `hybrid_ram` | trunk+cache in VRAM, overflow in RAM, **no disk in decode** | llama.cpp `-cmoe --moe-cache-mib N` (older builds: `--n-cpu-moe N`); dense: layer offload |
| 4 | `ram_only` | everything resident in RAM, **zero VRAM** | colibri CPU tier; the auxiliary model's lane |
| 5 | `stream_vram` | experts exceed the cards and stream from disk on demand | llama.cpp `-cmoe` with experts > 1.2× RAM (direct I/O, automatic); colibri `cu_tier` |
| 6 | `disk_cpu` | exceeds VRAM and RAM; streams from disk to CPU | colibri CPU tier with a small expert cache |

Rung 4 outranks rung 5 on purpose: resident RAM costs no disk reads, so a smaller
model that fits RAM beats a larger one that streams to a card.

### Storage class decides whether a streaming rung is usable

On a streaming rung throughput is storage bandwidth divided by the expert bytes each
token touches. The medium matters more than any flag, and `turbofit-placement` reads
it (`/sys`, `lsblk`, `rocm-smi`, `sysctl`) and warns when a plan asks a platter drive
to do work only solid-state storage can do.

| medium | approx GB/s | what it can stream |
|---|---|---|
| 7200 rpm HDD | 0.25 | almost nothing per-token; a preload only |
| SATA SSD | 0.6 | small expert working sets |
| NVMe | 6.0 | a full MoE expert bank at interactive rates |

### Accelerators travel with the plan

Each accelerator is only enabled when its own bytes can stay resident - a speculative
head that has to be paged in defeats itself.

| accelerator | where it lives | what it buys |
|---|---|---|
| `mtp` | resident with the trunk | multi-token prediction: several tokens per pass; already the difference between 94 and 104 tok/s on the 1M lane |
| `spec-draft` (DFlash2 and friends) | trunk-resident | draft-and-verify; wins on decode-bound lanes, free to skip when acceptance is low |
| `kv-quant` | resident | shrinks the cache, which is what moves a tier up a context rung |
| `ngram-lookup` | RAM or disk | huge tables touched rarely per token; keep them off the cards |
| `expert-prefetch` | reads ahead of the route | overlaps the next layer's expert I/O with this layer's maths; the biggest single lever on any streaming rung |

### llama.cpp's MoE cache — the same three tiers, one engine

llama.cpp now implements the ladder this planner describes (`llama.app/docs/moe-cache`, PRs
`ggml-org/llama.cpp#29887` and `#33698`), which makes it a streaming engine and not only a
resident one. `-cmoe` keeps the whole expert bank host-mapped; `--moe-cache-mib N` keeps the
hot experts on the card; the disk tier needs **no flag at all** — when the host experts exceed
1.2× free RAM it switches to direct I/O (8 threads, a ring of 32 pinned 2 MiB buffers per
device, each buffer uploaded as its read lands) instead of dying in page faults.

Measured here (Qwen4-35B-A3B IQ3_XXS, ctx 32768, experts in RAM, **no disk in decode**):

| `--moe-cache-mib` | decode | prefill | VRAM actually used | fits a |
|---|---|---|---|---|
| 600 | 23.47 tok/s | 29.35 | 5.7 GiB | 6 GB card |
| 2400 | **47.69 tok/s** | 47.42 | 7.5 GiB | 8 GB card |
| 4000 | **69.00 tok/s** | 60.47 | 9.1 GiB | 12 GB card |
| all resident | 104.58 tok/s | 278.67 | 44 GiB | 2×24 GB |

Two things follow, and they change the small-card story:

- **An 8 GB card is not a demo tier when the box has RAM for the experts.** 47.69 tok/s, not the
  0.23 tok/s a disk-bound lane gives. The tier only collapses when the experts cannot fit RAM
  either, which is the next rung down and a different product.
- **Size the cache by what the card can spare, not by a percentage.** The upstream guidance of
  ~10 % of expert bytes (2400 MiB on this shape) left 21 tok/s on the table — 4000 MiB still fit
  inside 9.1 GiB of VRAM. The planner's job is to spend the headroom, so `--moe-cache-mib` is
  computed from `usable_gpu - base`, not from a fraction.

Reproduce with `scripts/turbofit-moecache-audition --model <gguf> --cache-mib 600 2400 4000`;
add `--mem-max 16G` to force the disk tier under a memory cap. Linux and Windows get direct
I/O; macOS falls back to mmap, so a Mac lane's disk tier is a different (slower) number and must
be measured on the Mac.

### No vendor assumptions

`Device` covers CUDA, ROCm, Metal, Vulkan and plain CPUs. A unified-memory host is one
pool, because on those machines a VRAM/RAM split is a fiction. A host with no GPU at all
is a supported target (`ram_only`, `disk_cpu`), not a fallback path.

```
turbofit-placement --gguf model.gguf --ctx 131072
turbofit-placement --safetensors ~/Models/hf/Qwen4-35B-A3B-FP8 --kv-gib 2
turbofit-placement --total-gib 217 --expert-gib 200 --expert-layers 40 --layers 40
```
