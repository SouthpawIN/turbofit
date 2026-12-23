# TurboFit

![Turbofit — unified backend, amber and mint aesthetic](https://github.com/SouthpawIN/bot-wiki/blob/wiki/wiki-topics/turbofit/wiki/assets/turbofit-hero.png)

**One model provider. Every machine you own. The largest thing your hardware can actually hold — and it gets out of the way the moment something else needs the GPU.**

TurboFit is a first-class [Hermes Agent](https://github.com/NousResearch/hermes-agent) provider for local inference. Install it, pick `auto`, and stop thinking about local models. It scans your machine, downloads the model that fits, keeps it resident, and steps aside — context first, then model class, then the whole model — when a game, a render, or six browser tabs want the card. When the pressure is gone it climbs back on its own.

It is not a llama.cpp wrapper. TurboFit is a **multi-engine coordinator**: one catalog, one fit ladder, one gateway, and whichever runtime actually serves the checkpoint — llama.cpp, Strata, vLLM, or a media runtime for image, video, music and speech.

---

## Install

```bash
hermes plugins install --enable https://github.com/SouthpawIN/turbofit.git
```

Then, in a Hermes session:

```text
/turbofit setup
```

That is the whole path. Setup probes your hardware, picks the model, downloads it, starts the runtime, and points Hermes at it. Hermes scans a plugin's files the first time it installs it, so expect a couple of minutes with no output before `✓ Plugin turbofit enabled.` A script that gives up after 60 s will look like a hang; it is not.

**Other ways in**

| Path | Command | When |
|---|---|---|
| Let an agent do it | paste the prompt below into Hermes | you want it verified end to end |
| Plugin only | `hermes plugins install --enable …` then `hermes config set providers.turbofit.api http://127.0.0.1:8091/v1` | you already know your hardware |
| TurboSouth | `git clone https://github.com/SouthpawIN/turbosouth.git && cd turbosouth && scripts/install` | first local-model machine, or something is broken |
| From source | `git clone https://github.com/SouthpawIN/turbofit.git && cd turbofit && scripts/install.sh` | you are working on TurboFit itself |

```text
Install TurboFit from https://github.com/SouthpawIN/turbofit.git with
`hermes plugins install --enable`, then run `/turbofit setup`, then verify with
`/turbofit status` and a real completion through http://127.0.0.1:8091/v1/models.
Do not report success until /v1/models answers and one completion returns tokens.
```

## Use it

```bash
/turbofit setup                 # scan, recommend, download, configure, serve
/turbofit rescan                 # refresh hardware identity; active selection stays unchanged
/turbofit status                # the three dials and your fallback chain
/turbofit shift <model>         # change gear by hand
/turbofit intelligence          # re-rank by measured intelligence
/turbofit balanced | speed      # …or by the balance, or by tokens/second
```

From a shell, the same things:

```bash
scripts/turbofit-runtime status        # profile, rung, routes
scripts/turbofit-controller --once     # one bounded control tick
curl -s http://127.0.0.1:8091/v1/models
```

**The dashboard** is an instrument cluster: three round dials — memory pressure, context window against its native maximum, and measured tokens/second — above a **gear-shift tree** of your fallback chain. Each level is a numbered gate on a rail; the engaged one is lit, a level that cannot fit right now is dashed, and a level served by another machine carries a `tailnet` badge and costs no local VRAM. Every gear has a **shift** button. An unprobed host reads `—`, never a fake 0%.

**Your fallback chain is yours.** Put your own order in `~/.config/turbofit/fallback-chain.json` (or point `$TURBOFIT_CHAIN` at a file) and TurboFit serves that instead of the shipped default — no repo edit, and it survives updates. A level may name any smaller model on this machine, or any model served by another TurboFit node: give it an `endpoint` and optionally a `peer` name. That is how you keep working when your own GPUs are busy with something else.

**Serving on the tailnet is the default.** There is no separate "start sharing" step: setup publishes the provider and dashboard endpoints through Tailscale Serve and points Hermes at that tailnet URL, so any other TurboFit node can reach the model with no extra configuration. If Tailscale is missing or down, publication says why and the provider stays on its loopback URL — connected either way, never unconfigured. Opting out is one flag (`publish_tailnet: false`); the default is on, not forced.

## TurboSouth — when you want a hand

**TurboSouth is TurboFit's support profile: an agent that installs TurboFit for you and fixes it when it breaks.** It inventories your hardware, compares it against the current catalog, installs the model that fits, proves it with a real completion, and repairs what fails. When it finds a reusable bug it opens a tested PR against TurboFit.

```bash
git clone https://github.com/SouthpawIN/turbosouth.git
cd turbosouth && scripts/install
```

Talk to it in plain language:

```text
Install TurboFit and verify a real local completion.
Configure auto for this machine with no cloud fallback.
Auto keeps picking the wrong model for my card — fix it.
```

**Install TurboSouth** with `scripts/install` — it installs the plugin first and proves it with a real completion. TurboSouth installs TurboFit when it is missing, then verifies it with a real completion. TurboSouth is a *profile*, not a second product: one TurboFit implementation, one support surface, and the sovthpaw pet arrives with it. `hermes profile install https://github.com/SouthpawIN/turbosouth.git --name turbosouth --yes` also works — but Hermes does not act on a distribution's `dependencies:`, so run the plugin install **first**, or just use `scripts/install`, which does both and verifies the result.


---

## Lineup: which model serves which rung

`references/serve-lineup.json` is authoritative here; the lane numbers live in
`references/serve-lanes.json`.

| rung | main model | measured |
|---|---|---|
| every rung Qwen4 can run (4–48 GB) | **Qwen4-35B-A3B IQ3_XXS** (per-tensor, 100.2% of BF16) | 105.03 tok/s @ 15.4 GiB · 44.71 @ 12.7 GiB · 33.55 @ 10.2 GiB |
| higher tiers | **Qwen Flash Next** (71 GB lane, strata) | 20,554 + 22,534 MiB resident across two cards, 262k ctx |
| highest tiers | **DeepSeek V4.1 Flash** (strata) | 179 GB on disk across quants; per-quant totals not yet summed |

**Auxiliary, every rung:** Maple 20B-A1B (ternary int2, bit-exact), streamed by SpeedyColibri from
disk into system RAM, so it never competes with the main model for VRAM. The ternary GGUF route was
measured and rejected: `TQ1_0`/`TQ2_0` have no CUDA kernels in this build, so it ran at 0.53 tok/s
on CPU. Registered in `references/auxiliary-model.json`.

Maple costs **zero VRAM** — measured at 584 MiB / 85 MiB on the two cards while a 20B model
served 32k context from 3.74 GB of system RAM. The main model keeps every byte of the card.

**It is not a CUDA product.** `references/engine-platform-matrix.json` maps platform → engine:
llama.cpp CUDA / vLLM / SGLang / strata on NVIDIA, MLX and llama.cpp-Metal on Apple, llama.cpp-ROCm
and vLLM-ROCm on AMD, llama.cpp-CPU elsewhere. The auxiliary lane is the one component that is
byte-identical everywhere, because colibri is a CPU backend. Rows that have not been exercised on
this install are marked untested, not assumed working.

Two adapters ride the Qwen4 lane, both toggled per request rather than by restarting anything:

- **Looping adapter** — on wherever the engine has recurrent depth (vLLM), off on llama.cpp, which
  has no such path.
- **Hermes harness adapter** — converts to a valid 620-tensor LoRA but cannot bind: the adapter
  targets `blk.N.attn_gate` while every Qwen4 GGUF carries a fused `attn_qkv_gate`. Needs either an
  offline merge (loses the toggle) or a loader that can target a column slice (keeps it).

### The PLE is a passive table: keep it off the card

`per_layer_token_embd` is a lookup table, not weights. Measured on one RTX 3090, 4k ctx, 120 tokens:

| placement | flags | VRAM | decode |
|---|---|---|---|
| in VRAM (default) | `-ngl 999 --fit off` | 15,375 MiB | 105.03 tok/s |
| lazy from SSD | `-lzm auto -ot per_layer_token_embd\.weight=CPU` | 15,589 MiB | 107.52 tok/s |
| resident in page cache | `-lzm off -ot per_layer_token_embd\.weight=CPU` | 15,567 MiB | **112.25 tok/s** |

Every configuration that keeps the 10,986 MiB table off the card beats keeping it on. The lazy path
proves itself in the load log: `tensor per_layer_token_embd.weight (size = 10986 MiB) lazy read
enabled`, with `CUDA0 model buffer size = 14649.99 MiB` holding everything else.

Upstream: llama.cpp `#27794` added on-demand row reads, `#27969` added `--lazy-mode`/`-lzm`
(`on|auto|off`, auto lazy-reads marked tensors over 4 GiB), `#28355` documents that a lazy table
lives only in page cache so unrelated I/O evicts it, and `#28136` (open) adds `on-direct`, reading
rows at a file offset instead of faulting 4 KiB pages. This checkout accepts `on|auto|off` only.

Pick by memory: `-lzm off` when the box has RAM for the table (best decode), `-lzm auto` when it
does not. Either way the main model keeps the whole card.

## Qwen4-35B-A3B from 4 GB, measured at the 64K minimum

One model across every tier, and the flags are the whole difference. Expert offload (`--n-cpu-moe`)
moves untouched experts to system RAM; the PLE stays on SSD in every row.

**65,536 tokens is the minimum, not the setting.** The window is a ladder — 64K, 128K, 256K, 1M —
and each device is served the highest rung it can actually hold, proven by a measured run rather than
by arithmetic. `scripts/turbofit-context-ladder 24` walks the ladder top-down and records where a tier
stops. Most rows below are the 64K rung: the guaranteed floor every lane starts from, including
machines with no GPU at all. The 48 GB row is the top of the ladder.

Every number here is the **median of three samples taken after the lane is warm**, with two discarded
warmup requests first. This matters more than it sounds: the first request after a start runs at
**17.44 tok/s** on the same lane that settles at 104.58, because the weights are still arriving from
storage. A single-shot benchmark under-reports rotating-storage lanes by ~6×; `scripts/turbofit-audition`
records the cold value as `cold_tps` beside the warm median so the penalty stays visible instead of
being hidden or reported as the result.

| tier | `--n-cpu-moe` | peak VRAM | decode (warm) | proven window |
|---|---|---|---|---|
| **4 GB** | 40 (+`-ctk q8_0 -ctv q8_0`) | 3,659 MiB | **18.36 tok/s** @ 64K | 64K |
| 8 GB | 32 | 6,211 MiB | **19.51 tok/s** @ 64K | 64K+ |
| 16 GB | 8 | 13,383 MiB | **48.10 tok/s** @ 64K | 128K+ |
| **24 GB** | resident | 16,753 MiB | **109.59 tok/s** @ 64K | **256K measured** |
| **48 GB (2×24)** | resident + MTP head | 44 GB across both cards | **104.58 tok/s**, prefill 278.67 | **1,048,576 measured** |
| **RAM only (32 GB)** | all experts in RAM, `-ngl 0` | **0 MiB** | **4.46 tok/s** @ 64K | 64K |


**A 24 GB card serves 256K at 102.33 tok/s and 21,972 MiB** — four times the floor's window for 6.6%
less speed and +5,219 MiB. Serving it 64K would leave three quarters of the context on the table, which
is why the floor is a minimum and the ladder is the product.

The last row is the case that has to work: **a machine with no GPU at all** still serves 64K, using
5,775 MiB of system RAM and zero VRAM. It is slow, and it is exactly why the streaming engine
matters — on RAM-only and 4/8 GB rungs the bottleneck is expert traffic, not arithmetic.

**The floor is affordable.** Going from 4k to 64K the 4 GB tier moved 18.86 → 18.36 tok/s and the
24 GB tier 108.16 → 109.59 (within run-to-run noise). VRAM rose 3,028 → 3,659 MiB on the 4 GB card and
14,911 → 16,753 MiB on the 24 GB one: +1,842 MiB for the extra 32K of window, because Qwen4's KV is
25.28 KiB/token and only its 10 full-attention layers hold one — 30 of 40 carry fixed-size recurrent
state instead. A 4 GB card serves 64K with the KV cache quantised rather than the context cut.

Every row on that ladder is now measured at 65,536 tokens. Rows measured at 4,096 before the rule
existed are labelled *pre-floor* rather than deleted. They are kept and
labelled, not deleted, and are superseded in `references/tier-sandbox-results.json` where a floor run
exists — a number whose context is unknown is not comparable to one whose context is 32,768.


The 4 GB and 8 GB rows were produced by `scripts/turbofit-sandbox` and are stored in
`references/tier-sandbox-results.json` with the exact flags. The sweep behind them:

| `--n-cpu-moe` | 12 | 16 | 20 | 24 | 32 | 40 |
|---|---|---|---|---|---|---|
| peak MiB | 12,106 | 10,930 | 9,754 | 8,578 | 6,190 | 3,638 |
| tok/s | 22.03 | 27.54 | 26.52 | 23.95 | 19.89 | 16.21 |

A 4 GB machine runs the same model as a 24 GB one at about a sixth of the speed. That is the point
of the ladder: no one gets a different, worse model because their card is small.

## Speculative decoding: on, but only in the configuration that measured faster

Qwen4-35B-A3B ships an MTP (multi-token prediction) head. Adding it is worth **+16.6%** — and
adding it wrongly is worth **−17%**, which is why `scripts/spec-sweep` measures every arm instead
of trusting a flag.

| arm | decode | vs baseline | draft acceptance |
|---|---|---|---|
| baseline (no speculation) | 109.03 tok/s | — | — |
| **MTP, `--spec-draft-n-max 1`** | **127.11 tok/s** | **+16.6%** | **73.7%** |
| MTP, depth 2 | 116.68 tok/s | +7.0% | 46.1% |
| MTP, depth 3 | 122.24 tok/s | +12.1% | 44.9% |
| MTP, depth 4 | 113.21 tok/s | +3.8% | 36.4% |
| DFlash2, depth 3 | 103.49 tok/s | −5.1% | 28.2% |
| DFlash2, depth 7 | 90.24 tok/s | −17.2% | 15.4% |

The shipping default is:

```
-md <unsloth MTP head> --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-n-min 1
```

Two traps, both measured:

- **The head must come from the same base weights.** An MTP head lifted from an abliterated
  sibling model loads without complaint and simply accepts less (41% here). Acceptance is the only
  symptom.
- **Keep draft depth at 1.** Acceptance falls faster than a step gets cheaper (73.7% → 36.4% by
  depth 4), and a rejected draft still costs a full target pass. `llama.cpp` #33673 also reports a
  CUDA fault for depth ≥ 2 with two active slots.

Full evidence, including the arm-by-arm method: `references/speculative-decoding.json`.

### Where MTP pays and where it does not

| tier | without MTP | with MTP (depth 1) | ratio | acceptance |
|---|---|---|---|---|
| 24 GB, resident | 109.03 tok/s | **127.11 tok/s** | **+16.6%** | 73.7% |
| 8 GB, experts in RAM | 21.56 tok/s | 21.84 tok/s | +1.3% (neutral) | 66.4% |

It is the same head and the same 66–74% acceptance, and the gain still disappears at the low tier,
because that tier's decode is waiting on experts streaming out of system RAM, not on the GPU doing
token-by-token work. Drafting tokens faster does not move bytes faster.

So TurboFit enables speculative decoding on resident-GPU tiers and leaves it off on expert-offloaded
tiers. It is not a universal speed switch, and shipping it as one would make low-end users slower.



## What we stack on top of the base model (Hermes-specific)

A base model knows how to chat. Hermes needs a model that knows how to *be an agent*: call tools,
stop calling them, and hand back an answer. TurboFit ships three upgrades on top of any main model.

### 1. Hermes Harness adapters

LoRA weights trained with reinforcement learning **inside Hermes Agent's own prompts and tools**
(harness-hub, AsyncGRPO; rank 32, target modules vary by release). Measured upstream:

| base | gains | tool calls |
|---|---|---|
| Qwen3.8-27B | Terminal-Bench 2.1 44.7% → 58.8%; SWE-bench Pro hard-51 27.5% → 49.0% | **−43%** |
| Qwen3.8-27B (super) | under Hermes, SWE-bench Pro 45.1% → 60.8%; all-six 67 solved / 37 lost, p=0.004 | −19…−48% |
| Inkling-2-Mini | 72% → 84% pass@3; −37% output tokens, −27% wall time | −25% |
| LFM2.5-24B-A2B | 37 MB adapter shipped next to the weights | −20% |
| LFM3-1.7B, TwIL-8B | lowest-tier Hermes tuning (adapter-only GGUF) | — |

Tool calls are the expensive unit in an agent loop, which is why the adapter pays for itself in
latency and tokens, not just score.

**Qwen4-35B-A3B does have one, and we ship it.**
`harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview` declares base `Qwen/Qwen4-35B-A3B` — the
exact weights we serve — as a rank-32 LoRA on `q/k/v/o_proj`. It is converted to GGUF (80 tensors =
10 full-attention layers × 4 projections × a/b; a non-hybrid model would give 320, so that number is
the proof the mapping stayed on the FullAttention blocks) and attached with `--lora` alongside the
base, no rebuild and no base reload.

```bash
scripts/harness-adapter/fetch-harness-adapter   # fetch, verify lineage, convert to GGUF
curl -s localhost:8095/lora-adapters            # the ONLY proof it is attached
```

Two traps, both recorded in `references/hermes-harness-adapters.json`:

- **llama.cpp says nothing about LoRA at default verbosity.** An empty grep of the log is not
  evidence of failure; `/lora-adapters` is. Never report an adapter as attached from a log line.
- **A wrong-lineage LoRA loads silently.** The adapter previously on disk declared
  `MouseWurX/Qwen4-35B-A3B-Uncensored`, an abliterated sibling whose tensor shapes match exactly.
  Lineage is now diffed against the served base before the file is allowed near the stack, and
  `turbofit-stack` names the rejected base out loud instead of attaching it.

**Measured here, not quoted from upstream.** Across a 4-turn tool loop (same base, same 6 tool
schemas, same scripted observations, `temperature 0`):

| arm | output tokens | tool calls | wall time |
|---|---|---|---|
| base | 2029 | 4 | 23.6 s |
| **+ harness adapter** | **905** | 3 | **9.5 s** |

**−55.4% output tokens, −60% wall time, zero malformed arguments on either arm** — and a second
identical run reproduced 2029 vs 905 exactly. On a *single* turn the adapter is neutral (107 vs 105
tokens): the saving is the reasoning it does not emit across turns, which is where an agent loop
actually spends money. Two caveats kept honest: it targets attention in the 10 FullAttention layers
only, leaving 30 DeltaNet layers and every expert untouched; and it is not a licence to imagine
capabilities — with no tools in the request both variants correctly refused to claim filesystem
access.

One method note worth keeping: the first attempt at this A/B capped output at 220 tokens, truncated
both arms, and "measured" a meaningless −6.5%. A turn that ends on `finish_reason=length` is not a
data point, so the harness now records finish reasons and refuses to present a comparison while any
arm is truncated (`scripts/harness-adapter/loop-ab.py`).

### 2. The loop adapter

A runtime sidecar that lets a model revisit depth without new weights. Togglable, on by default
where it fits. GGUF lanes are exempt until a vLLM-loadable Qwen4 is up — llama.cpp has no
recurrent-depth path.

### 3. The auxiliary model, including for people with no local main model

Maple 20B-A1B runs **only in system RAM** and handles titling, summarisation, compaction,
tool-argument repair and sub-agent turns. Two consequences:

- A local main model gets faster and cheaper — the expensive card is spent on the answer, not on
  housekeeping.
- **A user with no GPU at all can run an API main model plus a local auxiliary model** and keep a
  large share of the tokens that would otherwise be billed. That is the 40–85% saving, on a laptop.

## The auxiliary lane is a fleet-wide default

Maple 20B-A1B is the default auxiliary model on **every** rung and **every** platform — not a
per-model choice and not a main-model setting. Its contract is one line: **it reserves no VRAM.**
Experts stream from the container on disk into system RAM, so the main model keeps the whole card.

Provision it with `scripts/turbofit-aux`:

```
turbofit-aux up       # detect an engine, start, then verify VRAM did not move
turbofit-aux status   # health, VRAM baseline vs now, resident RAM
turbofit-aux bench    # tok/s, and a PASS/FAIL against the interactive gate (20 tok/s)
turbofit-aux down
```

`up` measures VRAM before and after and **tears the lane down if it took more than 64 MiB**; a lane
that steals VRAM from the main model is a defect, not a configuration. `bench` fails below 20 tok/s,
so "the aux default works" is a measured claim, never an assumption.

Current status on this host: contract **met** (delta 0 MiB, 5.87 GiB RAM), speed **not met** (0.38
tok/s). Cause is engine coverage, not configuration — the C engine has no Maple architecture at all
(`grep -ri maple c/` → 0 hits; its families are glm/qwen) and the Rust port ships scalar reference
kernels. The fix is porting the `maddubs` int-dot from `c/idot.h` into `colibri-kernels`, which is
the port's own tracked follow-up.

## Lanes — one codebase, every device

TurboFit is not tuned for one workstation. A **lane** is the pairing of a hardware gate, an
engine, and an artifact shape; TurboFit picks a lane from measured free VRAM and falls back up
the list until one fits. Machine-readable in [`references/serve-lanes.json`](references/serve-lanes.json),
with the measured evidence in [`references/hardware-lanes.md`](references/hardware-lanes.md).

| Lane | Gate | Engine | Artifact |
|---|---|---|---|
| `resident-nvfp4` | Blackwell `sm_120a`, ≥32 GB, driver ≥580 | qwengine | NVFP4 safetensors |
| `resident-gguf` | free VRAM ≥ weights + 1.5 GB | llama.cpp ≥ 5bc3f57 | any GGUF quant that fits whole |
| `split-gguf` | 2+ cards, sum ≥ weights + 2 GB | llama.cpp | larger quant across cards |
| `stream-gguf` | any card ≥ 4 GB, RAM ≥ weights + 4 GB | llama.cpp | quant larger than VRAM, experts from page cache |
| `unified` | shared memory (Apple silicon, Strix Halo) | mlx / Metal / ROCm | largest quant with headroom |

Measured on one RTX 3090 with Qwen4-35B-A3B, varying only how many MoE layers stay on the CPU:

| Emulated card | Config | VRAM | decode |
|---|---|---|---|
| 24 GB | `-ngl 999 --fit off` | 11.3 GB | **114.7 tok/s** |
| 8 GB | `--n-cpu-moe 12 --fit off` | 8.8 GB | **44.2 tok/s** |
| 4 GB | `--n-cpu-moe 30 --fit off` | **5.0 GB** | **25.8 tok/s** |

Under 5 GiB of VRAM decoding a 35B-class MoE at 25.8 tok/s is the whole argument for the stream
lane. GPU utilisation falls with the offload (90 → 33 → 16%) because the work moves to the CPU —
the honest trade, not a defect.

One artifact is **known-loadable-blocked**: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` ships every
quant as part 1 of 2 with no part 2 published, and llama.cpp refuses both the missing split and a
rename (`invalid split file name` — `split.count=2` is in the GGUF header). Per that repo's README
the n-gram table *is* file 2 of 2, so on llama.cpp it is required, not optional. Use a complete
single-file build instead: `bartowski/Qwen4-35B-A3B-IQ3_XXS.gguf`, 26.00 GB, no split.

An 8 GB card running a 35B-class MoE is the point of the stream lane. Two rules are load-bearing
and both cost real time to learn: `--fit off` is mandatory — llama.cpp's `--fit on` default caps
VRAM silently and leaves layers on the CPU — and the first request after idle is ~3× slower, so
discard one prompt before timing anything.

### Best for the tier, not the biggest that fits

Ranking candidates by size picks the wrong file. Qwen4 has 256 routed experts per layer that compress
cheaply and a dense path (attention, output head, shared experts) where bits actually buy accuracy, so
ISTA's GSQ-RCO allocates precision per tensor by gradient search — 161 choices per build. Result:

| build | bits/weight | total | task average | of BF16 |
|---|---|---|---|---|
| **IQ3_XXS** | 3.25 | **15.54 GB** | **76.08** | **100.2%** |
| IQ3_S | 3.50 | 16.61 GB | 74.67 | 98.4% |
| Q2_K_XL | 3.00 | 14.46 GB | 72.88 | 96.0% |
| IQ2_S | 2.75 | 13.39 GB | 72.31 | 95.3% |
| BF16 | 16.0 | 69.06 GB | 75.91 | 100.0% |

A 3.25 bpw build matches BF16 and beats every larger uniform quant — **53.5 GB smaller than BF16**.
So the winner is the *smallest* artifact at the quality ceiling a tier can hold, and a uniform Q4_K_M
19 GB larger buys nothing. Gaps under ~2 points are noise on this benchmark (AIME25 and GPQA carry
~2 point standard errors; two tasks ran one seed), so ties break on size and speed.

One catch, proven rather than assumed: ISTA's files ship as part 1 of 2 and the second part is the
**PLE table** (`per_layer_token_embd.weight`) the architecture requires — `--ple` is just an alias for
`--shard`. So that 100.2% build needs `ngram/…-Q8_0.gguf` (21.76 GB) alongside it. It runs — weights
resident at 14,293 MiB, exactly the published 14.03 GB — but the table cannot share a 24 GB card with
the weights, so it streams from disk per token and costs **20.83 tok/s against 105.03** for the
uniform single-file build. A 0.2% edge over BF16 does not pay for a 5× latency loss, so:

- **24 GB and below:** `bartowski/Qwen4-35B-A3B-IQ3_XXS.gguf` — one file, 26.00 GB, **105.0 tok/s at
  15.4 GB VRAM**.
- **48 GB and up:** ISTA's IQ3_XXS *with the PLE table resident*, where the disk read disappears.
  Marked a hypothesis until measured — GPU 0 currently holds the live strata.

Full per-tier policy: `references/quant-selection.json`.

**KV cache: 25.3 KiB per token, measured** (context swept 512 → 32k at fixed offload; three
intervals agree within 1%). That is 0.79 GiB at 32k and 3.16 GiB at 128k, because 30 of these 40
layers are Gated DeltaNet with a constant-size state and only the 10 Qwen Sparse Attention layers
grow a KV. Decode stays flat across context (114.7 → 113.9 tok/s). **The weights pick the lane,
not the context** — an 8 GB card can hold 32k of context on this model; it cannot hold the weights.

**Add-ons, per lane.** `scripts/lane-sandbox.py` emulates any VRAM ceiling and measures KV per
token from a context sweep, so a tier is measured rather than extrapolated.

- **Loop adapter — togglable.** [`halofx/Qwen4-35B-A3B-Looping-Adapter`](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter)
  (3 MiB, runtime sidecar; base weights stay frozen). `serve.sh stock` / `serve.sh loop`,
  `QWEN4_LOOP_PASSES`, `QWEN4_LOOP_STRENGTH`, `VLLM_PLUGINS=qwen4_looping`. vLLM and qwengine
  lanes only — llama.cpp has no recurrent-depth path, so no GGUF lane can loop.
- **Harness adapter.** `harness-hub` publishes Hermes-adapted models (`Qwen3.8-27B-hermes-adapted`
  and others) but **none for Qwen4**; the nearest is an opencode-target LoRA that loads via `--lora`.
  A Hermes adapter for Qwen4 is a GRPO training job, not a download.
- **N-gram table — excluded.** 40.96 GB BF16 / 21.76 GB Q8_0 of system RAM for a passive lookup
  table that changes neither speed nor VRAM. Not shipped, not required, not in any budget.
- **Vision.** `mmproj-Qwen4-35B-A3B-BF16.gguf` (861 MiB) via `--mmproj`.

---

## What it does at runtime

| Dial | Meaning |
|---|---|
| **Memory pressure** | used ÷ total per card; external apps are counted as untouchable, never as reclaimable |
| **Context** | current window vs native max, and the shed steps (262k → 131k → 65k), never below the **64K floor** |
| **Fallback chain** | context first → smaller model → release residency; heal back up when the pressure clears |

Every rung is a Turbofile entry bound to an evidence digest. `external_gpu_priority: absolute` is enforced: a contended card with no cheaper rung makes TurboFit **yield** the model, and it will not reload while the pressure persists. Pressure can only lower the effective rung — never raise the ceiling your hardware was measured for.

```
hermes → Turbofit gateway :8091 → route state → local runtime
                                    ↑            (llama.cpp / Strata / vLLM)
              adaptive controller ┘  probe → policy → reconcile → publish
```

## One command, no decisions

```bash
curl -fsSL https://raw.githubusercontent.com/SouthpawIN/turbofit/main/scripts/turbofit-up | bash
```

`turbofit-up` scans the device, chooses the rung from **VRAM and RAM together** (RAM-only machines
are a first-class rung), fetches only the artifacts that rung needs, and starts the main model plus
the zero-VRAM auxiliary. It decides nothing itself — it composes `turbofit-stack` (probe + launch),
`turbofit-onboard` (what to fetch) and `turbofit-aux` (the auxiliary lane), so this command and the
policy can never disagree. `--dry-run` prints every decision and changes nothing.

Then, if you want the shell shims: `scripts/install.sh`.

### Make it a service, not a session

A lane started by hand dies with the terminal — and, on a machine where another tool launched it, it
inherits that tool's memory limit. On this fleet those worker cgroups cap at 4 GiB, so a model read into
RAM is killed by the kernel with nothing in the log but exit code `-9`. The lane belongs in its own unit:

```bash
scripts/turbofit-unit install     # ~/.config/systemd/user/turbofit.service, MemoryMax=infinity
scripts/turbofit-unit enable      # comes up at login: no decisions, no terminal left open
scripts/turbofit-unit status      # or: logs
```

`Restart=on-failure` with a 15 s backoff means a lane that trips over a driver hiccup returns by itself,
and `ExecStop` brings main and auxiliary down together so no orphaned process keeps 20 GB of VRAM.

## Context floor: 64K, on every device, permanently

**TurboFit serves at least 65,536 tokens (64K) of context on every lane, every tier, every engine — discrete
GPU, unified memory, and RAM-only alike.** Context is a requirement of the product, not a fit knob.
When a device cannot hold 64K the answer is to free memory, offload experts, quantise the KV cache, or
stream the expert bank from SSD to RAM. It is never to shrink the window.

That is a rule with teeth, not a slogan: `references/context-requirements.json` holds the floor,
`scripts/turbofit-check-context` scans the lanes, the rungs, the served commands and these examples,
and `scripts/release-check` runs it on **every** release — not only the measured ones. It ships with
the reasons the rule exists, because a rule whose rationale is lost gets negotiated away:

- An agent's working set is not a chat turn. System prompt, tool schemas, file contents and tool
  results accumulate across a loop, so a 4–8k window truncates the thing that makes the agent useful.
- A shrunk context is invisible in a benchmark and obvious in use — it reads as a model that "forgot"
  rather than a lane that was misconfigured, which is how it survives review without a hard floor.
- The floor is what makes tiers comparable: a 4 GB card and a 48 GB box run the *same* conversation,
  just slower.

It is affordable because of arithmetic, not optimism. Qwen4's KV is 25.28 KiB/token measured, and only
on its 10 full-attention layers (the 30 DeltaNet layers hold fixed-size recurrent state): 65,536 tokens
is **1.58 GiB**, or about 0.79 GiB with a quantised cache — measured at +1,842 MiB on a 24 GB card going
from 32K to 64K. Where a card is tight, the cache is quantised (`-ctk q8_0 -ctv q8_0`) and the experts
are offloaded — the context stays at the floor. Maple proves the principle at the hard end: it serves
64K with **zero VRAM**, streaming from SSD into system RAM.

## Publishing the bundles

`scripts/publish/publish-bundles.py` builds one Hub repo per rung of the model ladder. A TurboFit
bundle is **not** new weights — base weights stay with their authors. It is the serving setup that
makes a base run on hardware from a 4 GB card down to a RAM-only box: the harness LoRA, the optional
loop sidecar, the `coli` Rust engine binary, the per-tier recipe, and `HASHES.sha256` for every file.

| bundle | ships | harness adapter |
|---|---|---|
| `Qwen4-TurboFit-35B-A3B` | IQ3_XXS weights (27.9 GB), harness LoRA, loop sidecar, `coli`, hashes | **yes** (measured −55.4% loop tokens) |
| `Qwen3.8-TurboFit-Flash-Next` | `coli` + recipe (360 GB base fetched by the installer) | no — none exists upstream |
| `DeepSeek-V4.1-TurboFit-Flash-1017` | `coli` + recipe (510 GB base fetched by the installer) | no — none exists upstream |

**Live now:**
[`sovthpaw/Qwen4-TurboFit-35B-A3B`](https://huggingface.co/sovthpaw/Qwen4-TurboFit-35B-A3B) ·
[`Qwen3.8-TurboFit-Flash-Next`](https://huggingface.co/sovthpaw/Qwen3.8-TurboFit-Flash-Next) ·
[`DeepSeek-V4.1-TurboFit-Flash-1017`](https://huggingface.co/sovthpaw/DeepSeek-V4.1-TurboFit-Flash-1017).
Every artifact in them was re-downloaded and re-hashed after upload, and the Qwen4 GGUF was pulled
back **without authentication** to prove the bytes a stranger gets are the bytes that were benchmarked.

`harness-hub` publishes adapters for Inkling-2-Mini, LFM2.5/LFM3, Qwen3.8-27B and Qwen4-35B-A3B —
six Qwen4 variants across 56 repositories. Flash-Next and DeepSeek-V4.1-Flash have none, and their
cards say so instead of shipping a placeholder; `scripts/harness-adapter/train-harness-lora.py` is
the documented fallback. Licenses follow the bases: Qwen4 and Flash-Next Apache-2.0, DeepSeek MIT.

Note what the Rust engine is *not*: `coli` is a runtime, so it ships as a binary plus a manifest
beside the weights, never baked into them. The Qwen4 port has its **config tier done**: `Arch::Qwen4Moe` parses the released checkpoint and a
test asserts the real 30 `linear_attention` / 10 `full_attention` split (colibri-core: 46 tests green).
Qwen4 is **parsed, not servable** — the forward path, the n-gram embedding and PLE are still to come,
and we do not call it shipped until it emits tokens bit-identical to llama.cpp on a fixed prompt.

## Engines

Serving paths are dispatched per model by `runtime_flavor` in its recipe. A model names its engine once; the ladder, the pressure policy and the gateway do not care which one answers.

| Engine | `runtime_flavor` | Serves | Why it exists |
|---|---|---|---|
| **llama.cpp** (mainline) | `mainline` | GGUF quantizations | the default for every quantized build |
| **llama.cpp** (Prism fork) | `prism` | ternary GGUF | mainline cannot load ternary weights |
| **Strata** | `strata` | large MoE on small VRAM | streams experts from RAM/SSD, so a 68 GB model runs on a 12–24 GB card. Shape engines: `strata-engine`, `strata-inkling`, `strata-hy4` |
| **vLLM** | `vllm` | raw HF / NVFP4 checkpoints | models with no GGUF, and **~10× faster cold prefill** on long prompts |
| **Basalt** | `basalt` | Qwen3.8 Flash Next IQ3_S | tuned speculative decoding; `--mmap-experts` and `--vram-elastic` |
| **media runtimes** | per-model `runtime` | image, video, music, TTS, STT | diffusers, ACE-Step, faster-whisper, PersonaPlex |

**Strata needs AVX2, not AVX-512.** AVX-512 is an accelerator, never a requirement — the engine says so itself: *"this CPU has no AVX-512: the expert kernels run on AVX-2"*. Any modern desktop qualifies. Its documented floor is 12 GB of VRAM, with 8 GB admitted as a slow lane.

**Pinned: Strata app 0.2.21, engines 0.1.67.** That release fixes Qwen *"layer 0 never rang"* on RTX 30-series and newer, fixes the long-conversation crash, and stops infinite engine restarts after three tries. It also makes Inkling dramatically faster after a long prompt — vendor-reported, versus 0.2.20 on the same machines:

| Card | Before → after |
|---|---|
| RTX 3060 Ti 8 GB, SQ-10 | 11 → **43 tok/s** |
| RTX 5070 12 GB, SQ-10 | 12.5 → **68 tok/s** |
| RTX 4090, SQ-20 after a 32K prompt | 20 → **92 tok/s** |
| RX 7900 XT, UD-IQ3_XXS | 4.9 → **66 tok/s** |

Agent sessions now reuse their prompt on every backend, Apple Silicon included, so a long session no longer re-reads the whole prompt each turn.

**Engine choice is workload-shaped, not one winner.** On the same 96 GB rig, vLLM reads a cold 22K prompt at ~21.8K tok/s against ~1.5K for Strata/Basalt — about 10×, which is ~3–4 s to first token instead of ~50 s on a cold 80K agentic prompt. Strata wins the warm multi-turn case through prompt reuse. Verified external profiles for both live in [`runtime-profiles/`](runtime-profiles/), each with its sweep receipts:

- **vLLM · Inkling 2 Mini · 1×96** — DSpark spec 7, FP8 KV, prefix caching: **246 tok/s** C1 mean, 429 tok/s at 8 users, tool calls 5/5. FP8 KV is what makes 262K fit on one card.
- **Basalt · Qwen3.8 Flash Next IQ3_S · 1×96** — spec 6 + relaxed drafting: **425 tok/s** C1, 583 tok/s at 8 users, **35.8 ms** cached-turn TTFT.

Two Basalt flags are worth knowing beyond the speed: `--mmap-experts` cuts resident memory from ~50 GB to ~13 GB with no decode penalty, and `--vram-elastic` lets the engine shrink its VRAM so another workload can use the card — the same yield-and-heal behaviour the pressure ladder implements.

*All figures above are vendor-reported or verified-external on the hardware named. They are not measurements on your machine; `/turbofit status` reports what your own host actually does.*

## Two budgets, not one: VRAM *and* RAM

TurboFit used to select by VRAM alone, which quietly wrote off the largest group of users: **machines with plenty of RAM and no discrete card at all.** A 64 GB-RAM laptop is not a broken 4 GB GPU — it is its own rung, and on this stack it is a good one. Qwen4-35B-A3B keeps its expert bank in system RAM and streams it from SSD, so the card stops being the gate.

**A GPU user still has RAM.** The two budgets are spent together, not chosen between: VRAM holds what fits, RAM holds the rest of the expert bank, and the SSD holds what RAM cannot. The rung is picked by fitting both ledgers at once, with reserves for the OS and for the aux (Maple lives in RAM by design, ~5.87 GiB measured — planning without that reserve is how a box gets planned into memory the aux is about to take).

**Nothing here requires NVIDIA.** Detection walks Apple unified memory → NVIDIA (`nvidia-smi`) → AMD (`rocm-smi`, `amd-smi`) → Vulkan (any vendor, Intel Arc included) → plain CPU. A missing tool produces a stated unknown, never a crash, and `TV_FORCE_VENDOR` / `TV_FORCE_VRAM_MIB` / `TV_FORCE_RAM_MIB` let you test a lane you do not own. Simulated and verified against eight profiles including a 32 GB RAM-only box, a 32 GB Mac and an 8 GB AMD card.

A box that cannot hold the expert bank **pinned** does not get an error: it gets the **stream** rung, where the mmap'd experts are read from SSD on demand. That is a different and slower performance class, so it is its own rung and says so instead of borrowing the pinned numbers.

So a tier is a pair of budgets used together, and every rung is testable on one workstation:

```bash
scripts/turbofit-sandbox 24        # 24 GB VRAM, resident
scripts/turbofit-sandbox 8         # 8 GB VRAM, experts to RAM
scripts/turbofit-sandbox ram:32    # NO GPU, 32 GB system RAM
scripts/turbofit-sandbox 24:64     # both budgets declared
```

`scripts/turbofit-stack plan` prints the whole decision for the machine it is on — device, both usable budgets, the rung, and the exact command — without changing anything.

The RAM-only path sets `CUDA_VISIBLE_DEVICES` to the **empty string**, never leaves it unset: unset lets CUDA default to device 0, and the "no GPU" test then silently measures a GPU. Verified — a `ram:16` smoke run records `vram_peak 0 MiB`.

One honesty note that belongs in the table itself: llama.cpp mmaps the GGUF, so a smoke run's RSS counts only touched pages (4.5 GiB of a 17.8 GB file). **Those RAM figures are a floor, not a peak.** Real peaks need a generation run on a quiet disk; `references/aux-io-profile.json` explains why a number taken during a large download is not evidence.

The rung table, with what has actually been measured on each, is `references/tier-matrix.json`.

## Models and hardware tiers

**87 catalog models, 302 configuration rows, four contexts (64K / 128K / 262K / 1M).** Every entry pins a Hugging Face revision and a sha256, and `tools/check-artifact-existence` fails the build if a pinned artifact stops resolving upstream.

**64K is the floor.** Nothing below 65,536 tokens is ever recommended. A tier that cannot hold 64K with anything says so instead of offering a smaller window.

**Ladder 1 — dedicated VRAM** (AVX2 host; `auto` takes the first column)

**Inkling 2 Mini is the preferred model at every tier where it fits, with Qwen 3.8 Flash Next next in the chain.** It is a 26.4B MoE with 5.4B effective active parameters — smaller than the 35B-A3B class — that matches the 27B on the AA Index and beats it on DeepSWE, SWEBench Verified and BrowseComp. Its SQ-20 pack is **bit-exact lossless**, not a lossy quant.

| Band | System RAM | Default | Next in the chain | Context |
|---|---|---|---|---|
| 8–11 GB | 32 GiB | Maple Preview 20B-A1B | Cyber-Tiel Coder 35B-A3B · **Inkling SQ-10** | 64k |
| 12–15 GB | 64 GiB | **Inkling 2 Mini SQ-10** | **Qwen 3.8 Flash Next** | 64k / 256k |
| 16–23 GB | 64 GiB | **Inkling 2 Mini SQ-15** | **Qwen 3.8 Flash Next** · Qwen 3.8 27B GSQ-RCO | 128k / 256k |
| 24–63 GB | 64 GiB | **Inkling 2 Mini SQ-20 (lossless)** | **Qwen 3.8 Flash Next** · GLM 5.3 Flash Maya-XS | 256k |
| 64–95 GB | 128 GiB | **Inkling 2 Mini SQ-20 (lossless)** | **Qwen 3.8 Flash Next** · GLM 5.3 Flash Maya | 256k |
| 96 GB+ | 128 GiB | **Inkling 2 Mini SQ-20 (lossless)** | **Qwen 3.8 Flash Next** · Darwin 180B RSI | 256k |

**System RAM is part of the recommendation, not an afterthought.** A Strata MoE keeps its experts in host memory, so a band is only real when the RAM column is satisfied too. At 8 GB of VRAM with 32 GiB of RAM, Inkling SQ-10 runs hybrid; the same card with less RAM falls back to Maple. Rows that cannot get the RAM are refused *by name*, naming RAM as the constraint, never silently dropped.

**Ladder 2 — unified / CPU / Apple Silicon** (one shared pool)

| Pool | Default | Also offered |
|---|---|---|
| 8–15 GB | Maple Preview 20B-A1B | — |
| 16–23 GB | Cyber-Tiel Coder 35B-A3B UD-IQ3_XXS | Arete 27B Q3 |
| 24–31 GB | Qwen 3.8 27B GSQ-RCO IQ3_S | Arete 27B Q4 |
| 32–63 GB | **Inkling 2 Mini SQ-20 (lossless)** | Qwen 3.8 27B GSQ-RCO · Arete 27B Q4 |
| 64 GB+ | **Inkling 2 Mini SQ-20 (lossless)** | **Qwen 3.8 Flash Next** · GLM 5.3 Flash Maya-XS |

Strata ships a signed, notarised macOS arm64 Metal engine, so unified memory is a first-class Strata target rather than a llama.cpp-only path. SQ-20 is documented for 32 GiB+ of unified memory, which is where Inkling takes the lead on this ladder too.

**Small MoEs reach small cards.** Flint 40B-A2.5B and LFM2.5 24B-A2B Uncensored offload measured expert layers to the host, so they are placed at 8–16 GB instead of being excluded: LFM2.5 carries a 1.03 GiB dense core and 13.27 GiB of experts across 38 layers, so at 8 GB the experts stream from RAM while the core stays on the card; Flint sends 38 of 47. The tier table and the launcher use the same arithmetic, so a band that is advertised is a band that actually starts. (The plain `LiquidAI/LFM2.5-24B-A2B-GGUF` build is retired: its pinned revision 404s upstream, so nothing could be fetched or measured. The uncensored build of the same family is pinned and measured.)

**The auxiliary keeps your VRAM.** Maple Preview 20B-A1B is the default auxiliary everywhere, and it runs with `-ngl 0`: weights stay memory-mapped on disk and the active experts stream into system RAM (32 GB+) or straight off the SSD below that. Since 40–85% of Hermes tokens go through the auxiliary, that placement is what leaves the whole card for the main model. Ask for GPU layers explicitly and it will take them; the default never claims a card.

**Quantisation policy.** Q4 is a ceiling, not a target: low quants (IQ2/IQ3/GSQ-RCO/UD-) are first-class, `Q8_0`/`F16` are allowed exceptions with a printed reason, and Q5/Q6 need a catalog justification. **IQ3_S is lossless**, so 32 GB and 48 GB stay on it rather than paying for a heavier quant. MTP is on wherever the model supports it; DFlash2 drafters belong to Qwen only, Bonsai keeps its own Prism DSpark sidecar.

**Multimodal — 17 entries, each with the runtime that serves it**

| Modality | Models |
|---|---|
| image | MiniMax H3 Image (diffusers) |
| video | MiniMax H3 (diffusers) |
| music | MiniMax Music 3, ACE-Step 1.5 2B / 4B |
| tts | Qwen3 TTS CustomVoice, Darwin TTS 1.7B, Soprano TTS, PersonaPlex (duplex), Edge TTS |
| stt | NVIDIA Parakeet TDT 0.6B v3, Nemotron ASR 0.6B, faster-whisper, PersonaPlex (duplex) |

`recommend_multimodal()` ranks every modality against the detected hardware and returns `fit`, an action and the reason.

## Tailscale: use any model from any of your devices

Every TurboFit gateway serves its own models **and** advertises its peers'. That is how a phone runs Qwen Flash Next that lives on the machine with the GPU.

```bash
# published automatically at setup; to do it by hand on the node that has the model:
tailscale serve --bg --https=443 http://127.0.0.1:8091
# on any other device on the tailnet:
provider: custom:turbofit   base_url: https://<node>.your-tailnet.ts.net/v1   model: auto
```

Start the local endpoint with `/turbofit serve` if it is not already running (background: `scripts/turbofit-gateway.py`), and prove it from the other device with `/turbofit smoke`. TurboFit never uses Funnel — nothing here needs public ingress, and a peer is only ever reachable across your own tailnet.

- `auto` on a node with no GPU delegates to a healthy peer instead of failing.
- A peer's model is addressable as `peer.ts.net/model-name`; a bare `model-name` resolves to whichever peer serves it.
- A model you name explicitly is **never** silently answered by a hosted API — you get a retryable `503` naming it. Substitution is legal only for `auto`/`active`, and only when `TURBOFIT_ALLOW_API=true`.
- Plain HTTP is honoured only on loopback and Tailscale addresses; anything else needs HTTPS.

## Built on Hermes' own runtime

TurboFit is a plugin *on top of* Hermes, not a parallel stack. Hermes already ships a managed llama.cpp runtime — PM-pinned engines, one supervised router-mode server, a context ladder with growth, a hardware budget with physics checks, MTP launch flags, idle unload. Those are adopted rather than re-implemented:

```bash
scripts/turbofit-hermes-bridge        # 10 of 10 primitives adopted from Hermes
```

What TurboFit adds, because Hermes has no equivalent: external pressure sensing, residency yield and restore, the evidence-gated ladders, the federated gateway, and the benchmark campaigns. Hermes keeps deciding *how* a server lives; TurboFit decides *what* runs and *when it steps aside*.

<!-- turbofit:generated:hermes-index:begin -->

## Intelligence — what actually runs, and how fast

The **Hermes Index** is the mean pass@1 across the four suites Hermes Agent runs — Hermes Bench, TerminalBench 4, TerminalBench Science and SkillsBench — reported with the cost of a task. Local inference has no dollar cost, so the cost column is **seconds per task** at a 1,000-token task, and the suite column always reads *measured / total*: a partial run is never a full index.

| Model | Tier | Context | Aux | Index | Suites | tok/s | s/task @1k | Measurement |
|---|---|---|---|---|---|---|---|---|
| `nanbeige-33b-iq3xs` IQ3_XS | 48 GB | 65,536 | — · `maple-preview-tq2` | 0.0 | 1/4 | 40.74 | 24.55 | screening |
| — | 8 GB, 12 GB, 16 GB, 24 GB, 32 GB, 64 GB, 96 GB, 128 GB, 192 GB, 256 GB, 384 GB | — | — | **no measurements yet** | 0/4 | — | — | — |

A suite that cannot be run here is reported as **unavailable** with its reason rather than as a zero, so `suites` shows exactly how much of the index a row carries. Hermes Bench is run by Nous and is not publicly reproducible; TerminalBench 4, TerminalBench Science and SkillsBench are wired through their own harnesses against a TurboFit-served local endpoint. `s/task @1k` is `1,000 ÷ tok/s`. The `no measurements yet` row lists every tier the campaign has not reached — those tiers stay visible instead of being dropped.

Superseded and not published: `qwen3-8-27b-gsq-rco-iq3s--auto--262k` — scored under the retired `deep-swe`/`agentic-pair` definition, which no longer contributes to any index.

Source: `references/intelligence-scores.json`; regenerate with `tools/turbofit-intel-leaderboard`. Do not hand-edit between the markers.

<!-- turbofit:generated:hermes-index:end -->

## Keeping it current

```bash
scripts/install-self-update            # fast-forward + restart on change, hourly
scripts/install-self-update --dry-run  # print the units first
```

Engine binaries are PM-pinned and never downloaded at boot. TurboFit tracks upstream llama.cpp (stock and atomic forks), Strata, MLX, Prism/DSpark and DFlash2 by version; `references/binary-selection.md` decides stock-vs-fork per model, not per machine.

## Troubleshooting

- **`WinError 10061` on Windows** — connection refused on `127.0.0.1:8091`: nothing is listening there. That port belongs to the **TurboFit gateway**, not the Hermes messaging gateway. Start it (`/turbofit setup`, or `scripts/turbofit-gateway.py`) and confirm with `curl http://127.0.0.1:8091/health`.
- **"no evidence-backed configuration fits"** — your topology has no measured rung yet. Run `scripts/turbofit-catalog-campaign`, or pick from `compatible_lanes` in the `/turbofit` report.
- **A model answers from the cloud** — only `auto`/`active` may cross to an API backend, and only with `TURBOFIT_ALLOW_API=true`. Naming a local model returns a retryable `503` instead of a substituted answer.
- **`vllm flavor needs a checkpoint directory`** — that family is served by vLLM and expects the HF checkpoint directory, not a `.gguf`. Check `references/artifact-manifest.json` for the snapshot digest.
- **The fit chain will not stop** — the streaming engine is supervised, ignores SIGTERM and is
  usually root-owned, so killing the engine alone looks like it came back. Stop the supervisor too:
  `scripts/turbofit-fit-chain off` (then `status` to confirm VRAM is released, `on` to restart).
  The script never holds a password: it tries `sudo -n` and tells you when it needs a shell.
- **Strata refuses to start** — run `scripts/turbofit-strata`. It needs AVX2 (not AVX-512), 12 GB VRAM recommended, and system RAM for the experts; the refusal names which of those is short.
- **Windows specifics** — [`docs/windows-native-install.md`](docs/windows-native-install.md) covers the native install, the 8091 port check and the WinError 10061 path.
- **Still stuck** — install TurboSouth (above) and describe the symptom; it diagnoses and fixes on the machine.

## Docs

- Architecture, authority chain, honest debt list — [`docs/PROJECT-OVERVIEW.md`](docs/PROJECT-OVERVIEW.md)
- How TurboFit maps onto Hermes' built-in local runtime — [`docs/hermes-local-runtime-adapter.md`](docs/hermes-local-runtime-adapter.md)
- Chain data — [`references/fallback-chain.json`](references/fallback-chain.json) · ladders — [`references/fit-lists.json`](references/fit-lists.json) · catalog — [`references/model-catalog.json`](references/model-catalog.json)
- Binary selection — [`references/binary-selection.md`](references/binary-selection.md) · troubleshooting — [`docs/turbofit-check.md`](docs/turbofit-check.md)
- Tailnet peer federation — [`docs/tailnet-federation.md`](docs/tailnet-federation.md)
- Changelog — [`CHANGELOG.md`](CHANGELOG.md) · roadmap — [`ROADMAP.md`](ROADMAP.md) · full wiki topic — [bot-wiki](https://github.com/SouthpawIN/bot-wiki/blob/wiki/wiki-topics/turbofit/index.md)

## Contributors

TurboFit is built by more people than its maintainer. Every merged contribution is named in
[CONTRIBUTORS.md](CONTRIBUTORS.md), generated from the merge history — if your work is here
and you are not listed, that is a defect in the file, not a judgement about your work.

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
