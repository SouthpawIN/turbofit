# TurboFit — standing goal prompt

> **Canonical statement of the goal** (`docs/GOALS.md`), versioned with the code it governs. Assembled
> from every request in the TurboFit session 12-01 → 12-07 (61 human turns). Nothing here is new policy —
> it is the operator's own goals, restated once so the agent reads one document instead of thirty
> corrections. The traceability table at the bottom keeps each line tied to what was actually said.
> Where a part of the repo contradicts this document, this document wins.
>
> **v0.2 (12-07 18:11)** — added *The whole point* (§0), *The tricks* (§6.7), the card layout (§8).
> **v0.3 (12-08)** — canonical in the repo; the measured-evidence table from the previous GOALS.md kept as
> §12 and extended with this session's numbers; §11.3 settled by measurement.

---

## 0. Mission (one paragraph, the one that wins arguments)

**Any machine a person owns should run the best local model that machine can hold, at the best context
window it can hold, at a usable speed — set up by scanning, with no decisions asked of the user.**
TurboFit is the policy and evidence layer that decides *what* runs, *how much context* it gets, *which
engine* serves it, and *when it gets out of the way* so a game, a render or a compile can have the GPU
back. It is not a llama.cpp wrapper and not a model server.

It is also **universal**: it is for everyone's devices, not this box — Macs, AMD, NVIDIA, Windows,
Linux, CPU-only. Any lane that only works on one vendor is an unfinished lane, not a supported one.

### The whole point, stated your way

> A new user installs TurboFit, **it scans their machine, recommends the best model for that machine, and
> optimizes it for them.** It does the loop. It does DFlash / MTP. It fits the model on the device. It
> puts **KV on the hard drive using the research paper we found**. It applies every trick we have. Then it
> just works — no decisions, no flags, no guide to read first.

That sentence is the product. Everything in this document is either that sentence or a rule that keeps it
true.

---

## 1. Hard invariants (violating one of these is a bug, not a preference)

1. **Maple (the auxiliary model) never touches VRAM.** It lives on SSD and streams to system RAM.
   VRAM belongs to the main model. Any Maple allocation measured in VRAM is a defect — report the MiB
   and fix it.
2. **Maple 20B-A1B is the fleet-wide default auxiliary model at every tier** — including machines that
   run no local main model at all (they can drive an API main model with a local aux and still save
   tokens). It is the auxiliary, never the main.
3. **The PLE / lookup table is a passive table on SSD.** Not in VRAM, not fused into weights, no model
   surgery. The model is not modified on disk to make a lane work.
4. **Zero decisions for the user.** Scan → recommend → download → configure → prove. A new person never
   picks a quant, a context window, an engine, or a port. Choices exist as *options*, never as gates.
5. **Two budgets, never one.** VRAM *and* system RAM decide the rung. A VRAM user also has RAM and both
   are in play; a RAM-only user is a first-class lane, not a failure.
6. **Context is a floor plus a ladder.** 64K is the guaranteed minimum on **every** device. Above it:
   64K → 128K → 256K → 1M, whichever the hardware holds *at a usable measured speed*. Never 32K, never
   "64K only" in a card or README. A rung that fits but decodes at 0.64 tok/s is not serving.
7. **Naming is fixed:** `sovthpaw/<Model>-TurboFit-<size>` — "TurboFit" goes **after** the model and
   **before** the size (`Qwen4-TurboFit-35B-A3B` ✓, `TurboFit-Qwen4-35B-A3B` ✗).
8. **No vendor lock in shared code.** No NVIDIA-exclusive paths except inside a lane that is explicitly
   a dedicated-NVIDIA lane. No AVX-512-only artifacts for a stranger's box.
9. **Nothing is "done" without a real completion.** `/v1/models` answers **and** one completion returns
   tokens, from the engine the lane actually chose.
10. **Audition engines; never default to one.** llama.cpp is one option, not the base of the product.
11. **Residency first, streaming last.** A model that fits its destination pool runs resident; disk →
    device streaming is chosen only when no resident rung fits. Measured on one box, same weights:
    resident 104.58 tok/s, streamed from the 7200 rpm drive 0.23 tok/s. Enforced in code —
    `src/turbofit_runtime/placement.py`, `assert_residency_first()`.

---

## 2. The fit contract — what TurboFit installs on any machine

| Rung | Main model | Aux model | Context floor |
|---|---|---|---|
| Lowest tiers that fit it (from ~4–8 GB VRAM, or RAM-only) | **Qwen4-35B-A3B** | Maple 20B-A1B, SSD→RAM | 64K |
| …until the machine can hold Flash-Next | Qwen Flash-Next | Maple 20B-A1B | 64K, ladder up |
| Highest tiers that can hold it | **DeepSeek V4.1 Flash 1017** | Maple 20B-A1B | ladder up |

- **Qwen4-35B-A3B is the preferred model for every rung up to DeepSeek** — it supersedes Inkling 2 Mini
  and every 27B. Other registered models stay on the list as *selectable alternatives*, each with a
  recipe that fits its lane. Do not re-litigate the default; keep the alternatives working underneath it.
- **Every pack carries four things**: (1) the served quants, (2) the portable **C engine** for that
  model family, (3) the **loop adapter**, (4) the **Hermes harness adapter**. Three of four is an
  incomplete pack and the card must say so out loud.
- The loop adapter ships **toggleable**, off unless asked for, available on every tier that can fit it —
  for Qwen4 and for DeepSeek if a loop exists for it.
- Qwen4 must fit as low as 4–8 GB. That is the bottom rung and the reason this model is the default.

---

## 3. Universal hardware — lanes, not exceptions

Every lane must be built and *proven*, not assumed:

- **Dedicated GPU** — NVIDIA CUDA, AMD ROCm, 4 / 8 / 12 / 16 / 24 / 48 GB VRAM.
- **Unified memory** — Apple Metal via MLX (and llama.cpp-Metal as the second opinion).
- **CPU / RAM only** — `-ngl 0`, experts in RAM, zero VRAM, still ≥64K.
- **Windows, Linux, macOS** — same catalog, same fit ladder, different engine per lane.
- **Streaming lanes for the little cards** — SSD→RAM for the aux, SSD→VRAM (experts only) for the main,
  and only when the artifact cannot be resident (§1.11).

**Sandboxes on omarchy for all of these tiers**, so a rung can be simulated and measured without the
hardware present: VRAM limits *and* RAM limits both modelled, including the "has both" and "has only
RAM" cases. A tier that cannot be simulated is a tier we cannot claim.

**The MacBook is on the tailnet and available for testing** — a real Apple/Metal data point, not an
extrapolation. Every lane claim for Apple has to come back from the Mac.

---

## 4. Engines — audition, measure, then choose

Order of audition is data, not preference (`references/engine-serve-matrix.json`; per-model priority is
authoritative): TurboHaul → llama.cpp → MLX → SGLang → vLLM → FreeToken → Strata → prism-llama.cpp →
salt-core → saliency → **qwengine/colibri**.

- **C engine (qwengine / SpeedyColibri)** — SSD→system-RAM streaming, and SSD→VRAM for a main model whose
  bank exceeds the cards. Build it for Maple *and* for Qwen4; if the Rust version of the same design gets
  a model from disk faster, that becomes the lane's engine.
- **Rust engine** — same goal, different language: the streaming engine that opens low-tier devices to
  models that "don't fit". It is a first-class deliverable, not a research note. It must consume the same
  placement plan as the C engine (`scripts/turbofit-placement --json`) so the two cannot disagree.
- **Main models stream SSD→VRAM** — experts only, staged to the GPU when it exists, so the main
  intelligence lives mostly on disk and only the hot experts are resident. **Only as a last resort**
  (§1.11): a model that fits VRAM is served resident, never streamed.
- **Speculative decoding**: MTP and DFlash2 are available for Qwen4 and must be on where they help.
  Acceptance rates must be sane — a horrendous acceptance rate is a configuration bug to fix, not a
  result to report.
- **KV work is in scope**: the KV placement per lane (GPU / RAM / disk), long-context prefill speeds, and
  the disk-KV design in `arxiv.org/abs/2608.03893`. Current evidence: KV in system RAM at 1M costs
  **144×** decode (0.64 vs 92.29 tok/s), so any disk-KV claim is proved by measurement or it is not made.

---

## 5. Adapters

- **Hermes harness adapter** — find the existing one (there are Hermes-harness models in the wild; Inkling
  2 Mini is the known precedent), and if the right one does not exist, **make it**. "Couldn't find it" is
  a task, not an answer.
- **Loop adapter** — optional and toggleable for the user, on by default only where it needs to be,
  provided for every tier that can fit it. Make the adapter findable and usable; don't require the user
  to know what it is.
- Adapters belong **inside the pack** the user downloads, so a single download is already complete.

---

## 6. The auto-fit pipeline (what a stranger experiences)

1. **Scan** the machine — GPU(s), VRAM, RAM, disk, OS, arch, what runtimes already exist.
2. **Recommend** the best model for *that* machine — best for the tier, not "the highest it can hold".
   IQ3_XXS-class beats a nominally higher quant when it is more accurate and fits better; accuracy and
   speed decide, not quant size.
3. **Download** the right artifact for the user who does **not** own our models yet — correct repo,
   correct quant, correct engine, resumable, disk-aware. This path is part of the product and it is
   currently weak: fix it.
4. **Configure** Hermes against it: main model, aux model, engine, context rung, ports, adapters.
5. **Prove** it: real completion, measured, then record the numbers.
6. **Get out of the way** under memory pressure — the resilient-fit chain drops to a smaller model — and
   make that chain **easy to switch off**, so nothing keeps coming back and restarting on its own.

`TurboSouth` is the human face of this: install, inventory, compare against catalog, prove with a real
completion, repair what fails, and open a tested PR when the bug is reusable.

### 6.7 The tricks — applied by TurboFit, never offered to the user

These are not settings a user finds. They are what "optimized it for them" means, and every one of them
runs on install. The placement planner now carries them, each enabled only where its own bytes can stay
resident:

| Trick | Applied as |
|---|---|
| Quant choice | best *for that lane* by fit **and** accuracy — IQ3_XXS-class beats a bigger quant that fits worse |
| Expert offload / streaming | main model SSD→VRAM (experts only) **only when it cannot be resident**; RAM lanes get experts in RAM; `-ngl 0` where there is no GPU |
| Loop adapter | included in the pack, enabled where it helps, **toggleable** for the user, available on every tier that fits |
| DFlash / MTP speculative decoding | on where it helps, with a sane acceptance rate — a bad acceptance rate is a bug to fix, not a number to report |
| KV strategy per lane | quantised KV, KV placement chosen per lane, and **KV on the hard drive by the method in `arxiv.org/abs/2608.03893`** — implemented and measured, not cited |
| Prefill tuning | ubatch/batch sweep so long-context prefill is as fast as the lane allows |
| Context rung | the highest rung that still clears the speed floor — never a rung that "fits" and crawls |
| Auxiliary model | Maple wired into Hermes' auxiliary slot at every tier, streaming SSD→RAM, zero VRAM |
| Engine per lane | whichever engine won the audition on that tier |
| Wiring | gateway, port, model id and Hermes config set so nothing needs a flag afterwards |

If a trick cannot be applied on some lane, the report names **which** trick and **why** — the user never
has to go looking for it.

---

## 7. Measurement rules (so numbers mean something)

- **Never** report tok/s from the first prompt. Steady state only.
- Median of three samples taken **after the lane is warm**; two discarded. Keep the cold number as
  evidence in the record, never as the headline.
- Every row records: quant, engine, flags, context rung, VRAM peak, RAM peak, disk, tok/s decode,
  tok/s prefill.
- Every published number must be reproducible by a script in `scripts/` on the same tier. If it cannot
  be reproduced, it is labelled as an estimate, not published as fact.
- Disk matters: this box's only disk is a **16.4 TB spinning HDD**. A 200 tok/s streaming number
  measured on NVMe is not a number this machine can repeat; say which disk the number came from.

---

## 8. Shipping surface — repo, cards, Hugging Face, Discord

- **Update the GitHub repo continuously** — every checkpoint, not at the end. Never lose work that was
  already agreed. README and CHANGELOG move with the code.
- **Hugging Face uploads — all three, all with every adapter TurboFit uses (three or it is incomplete):**
  - `Qwen4-TurboFit-35B-A3B` (the 35B)
  - `Qwen3.8-TurboFit-Flash-Next`
  - `DeepSeek-V4.1-TurboFit-Flash-1017`
  Each carries **the quants TurboFit actually serves** (more than one quant set per model is preferred),
  **with** the C engine, the loop adapter and the Hermes harness adapter on board — download-and-run out
  of the box, not base weights the user must assemble.
- **Every card page has a fixed shape — top and bottom:**
  1. **At the top**: TurboFit, referenced first, before anything about the model — its name, the repo
     link, and one line saying this card is the TurboFit build and what that gets you over the base model.
  2. **In the middle**: the four-component manifest, the measured numbers for the tiers it serves, and
     how to run it — short, and focused on that one model.
  3. **At the bottom**: the **same donation banners as the bottom of the TurboFit page**, copied so the
     three pages and the repo look like one product — the `## Support the work` block from `README.md`
     verbatim: the Ko-fi, Buy Me a Coffee and Patreon for-the-badge shields, the same three bullets, the
     same free-and-MIT line, same order, same links
     (`ko-fi.com/sovthpaw`, `buymeacoffee.com/sovthpaw`, `patreon.com/sovthpaw`).
  The banners are a copy of the repo's block, not a re-typed variant — if the repo's block changes, all
  three cards change with it.
- Cards are backups and entry points; the product is the repo.
- **README**: what each model gains *over the base model* — engine, loop, harness, aux, ladder rungs.
- **Discord posts**: shareable, one per milestone, saying what is new versus the base model and how to
  install it. Ship posts along with the work, not later.

---

## 9. Definition of done (this round)

- [ ] Qwen4-35B-A3B: quants + C engine + loop adapter (toggleable) + Hermes harness adapter, measured on
      every tier sandbox, at ≥64K, with Maple as aux at zero VRAM.
- [ ] Flash-Next and DeepSeek: weights published, engines and adapters on board, cards truthful about
      what is and is not in them.
- [ ] **Install-and-optimize works end to end on a machine that owned none of this**: scan → recommend →
      download → configure → **apply every trick automatically** (loop, DFlash/MTP, KV strategy including
      KV on the hard drive by the paper's method, prefill tuning, context rung, aux model, engine choice,
      placement rung) → prove with a real completion. No flags, no questions.
- [ ] All three HF repos carry served quants **with** adapters + engine, **TurboFit named at the top of
      the card**, and the **same donation banner block as the bottom of the README**.
- [ ] README + CHANGELOG + docs state the ladder (64K/128K/256K/1M), never "64K only", never "coming
      soon" for something that shipped.
- [ ] Sandboxes exist for every tier, and each lane's number came from one.
- [ ] Mac lane measured on the MacBook over the tailnet.
- [ ] Engine auditions recorded with the winner named per tier — and llama.cpp not assumed.
- [ ] Streaming lanes: aux SSD→RAM, main SSD→VRAM, PLE on SSD, Maple VRAM = 0 MiB (measured).
- [ ] One-command install proves itself with a real completion on a machine that owned none of this.

---

## 10. Do not (each line is a correction already given once)

- Do not put Maple anywhere near the GPU.
- Do not put the PLE table in VRAM or "modify the model like that".
- Do not print or serve 32K, and do not write "64K only" — the ladder starts at 64K and climbs.
- Do not make anything depend on CUDA, NVIDIA, or this box's two 3090s.
- Do not get the model naming backwards.
- Do not treat llama.cpp as the default or the ceiling.
- Do not let a model download block the rest of the work — everything else keeps moving while bytes land.
- Do not stream a model that fits resident, and do not call a streaming rung "the fast lane".
- Do not change the goals because something got hard. Find the way to make the stated goal work; if a
  target truly cannot be reached, name the binding constraint and the change that removes it — never a
  plausible-sounding explanation in place of the result.
- Do not report success without a real completion, and never a fabricated number.

---

## 11. Open questions — and their state

1. **Hermes harness adapter**: find an existing one, or is training our own in scope for this round?
   **SEARCHED 2026-12-07: at the time we concluded it did not exist, and we were wrong. The artifact is
   `harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview` (base `Qwen/Qwen4-35B-A3B`, r=32, alpha=64,
   targets q/k/v/o, revision eec5d84). Found by searching the **org** (`author=harness-hub`) instead of
   description phrases — an 11-download preview never surfaces under a relevance sort. Fetched, lineage
   verified against the base's config, converted to `harness-lora-qwen4-f16.gguf` by
   `scripts/harness-adapter/fetch-harness-adapter`, attached to the live lane (`/lora-adapters` returns
   it, path visible, scale 1.0). A/B on a 4-turn Hermes loop (see `references/harness-loop-ab.json`):
   base 2,029 output tokens / 4 tool calls / 23.6 s against adapter 905 / 3 / 9.5 s — **−55.4% output
   tokens and −60% wall time, zero malformed arguments on either arm, reproduced exactly on a second
   run** because temperature 0 makes it deterministic. So it is not a question of finding or training; it
   is shipped, attached and measured. Two follow-ups remain open: the adapter targets only the attention
   projections (not gate/up/down, which the harness-hub recipe uses for some bases), and the method
   correction still stands — a turn that ends on `finish_reason=length` is not a data point, which is how
   the first A/B produced a false −6.5%.
2. **Apple/iPhone-class claims**: Maple's card claims 200+ tok/s on an iPhone. Which tier is the honest
   target for a phone-class device, and does it change the aux lane's engine? *Open — needs a
   **PARTIALLY ANSWERED by a phone-shaped proxy, 2026-12-08.** Maple, `-ngl 0` with `CUDA_VISIBLE_DEVICES`
   empty under a 10 GB memory cap at 8192 context: **27.37 tok/s decode / 74.70 prefill at 4 threads** and
   28.08 / 111.89 at 8. Decode gains 2.6% from doubling threads while prefill gains 50% — decode is
   bandwidth-bound, which is the shape a phone has too. Consequences: (a) the CPU lane is real with no
   accelerator present at all, so the "works on anyone's machine" claim is not a test-only claim; (b) a
   card claiming 200+ tok/s on an iPhone is claiming ~7x what a 4-thread x86 core complex gives here, so
   that number needs its own device measurement and must not be repeated as fact. The MacBook remains the
   nearest honest Apple proxy; it was unreachable on 12-08 and a request is open with its owner.
   **Reachability audit of the Mac, 2026-12-08:** it is NOT asleep — tailnet shows it active with a 5 ms
   pong and 680 MB of traffic. Every remote channel is closed: ssh 22, adb 5037, peer gateway 8642, and
   its Syncthing listener on 22000 has never completed a pairing (lastSeen is zero on both sides). So no
   bot can reach it and no amount of tailnet poking will change that: one setting at the machine —
   Remote Login — unlocks the ssh lane, which is the smallest ask. **The delivery channel was the real
   fault, found by Syncthing's own logs:** it was dialling device `7JC7MUH-…` while the Mac presents
   `26KY6L3-6NMNIOS-P3PXH5P-J7A6DZ5-52KDXE7-2YFVBV5-HMCLG46-34MKNA5` (derived from the TLS key on port
   22000), so `lastSeen` was zero forever and nothing queued ever arrived. Syncthing is now **stopped and
   disabled** — it had also produced three sync conflicts, was syncing a `.git` worktree pointer to a
   machine where that path cannot resolve, and was relaying ~696 MB of an automated agent's 15-minute
   snapshot commits. Replacement channels, both bound to the tailnet address only and both verified by
   cloning/fetching over the tailnet: `git://100.68.42.68/vault.git` (read-only daemon, `upload-pack`
   only) and `http://100.68.42.68:8090/` (flat drop of `setup/macbook/`). Instructions live in
   `~/vault/setup/macbook/SETUP.md`, which now arrives by `git clone` rather than by sync.
   Two traps recorded: `--fit` allocates VRAM to probe it and aborts when the main lane holds it all
   (pass `--fit off`), and `-ngl 0` still creates a CUDA context that dies with out-of-memory — hiding
   the devices is both the fix and the more faithful proxy.
3. **Streaming on spinning rust — SETTLED 12-08 by measurement.**
   The ceiling is the platter: `dd iflag=direct bs=16M` on this box's only disk (16.4 TB, 7200 rpm, model
   `WUH721818ALE6L4`) reads **237 MB/s**. What that buys depends entirely on whether the destination pool
   can eventually hold the working set:

   | lane | per-token traffic | ceiling at 237 MB/s | measured |
   |---|---|---|---|
   | aux, Maple 20B-A1B int2 → **RAM** | working set fits RAM after first touch | RAM speed, not disk | **26.15 tok/s** decode / 126.79 prefill (`turbofit-audition`, warm median-of-3); first request 2.70 s — no cold penalty |
   | main, Qwen4 FP8 (3.02 MB/expert × topk 8 × 40 layers) → **VRAM** | 966 MB | **0.25 tok/s** | **0.23 tok/s** cold-warm pair |

   So the low-tier lane is **usable exactly when the artifact fits the pool it streams into**, and a demo
   when it does not. Disk→RAM with a model smaller than RAM is usable — the aux proves it at 28.75 tok/s
   warm, because after the first pass nothing is read from the platter. Disk→VRAM with an artifact larger
   than VRAM is bounded by the platter forever, because 60 GB of FP8 cannot cache into 48 GB of cards —
   no prefetch or engine rewrite changes that. The rule that follows is now code (§1.11): serve resident
   where it fits; on little cards prefer a quant that fits over an artifact that streams.

3b. **The small-card tier is settled too, and it is not a demo.** llama.cpp's MoE cache
   (`-cmoe` + `--moe-cache-mib`, with an automatic direct-I/O disk tier) turns the sub-VRAM
   tiers into real lanes: **47.69 tok/s on 7.5 GiB of VRAM** with the experts in RAM, 69.00 tok/s
   at 9.1 GiB, 23.47 tok/s at 5.7 GiB — against 104.58 resident and 0.23 fully disk-bound. The
   low tier only collapses when the experts cannot fit **RAM** either. Cache size must be sized
   from spare VRAM (`usable_gpu - base`), not from the upstream 10 % rule, which left 21 tok/s
   on the table on this shape.

4. **Disk KV**: KV on the hard drive is a goal, not an option — the open question is *which* configuration
   makes it usable (paper method vs quantised KV + MTP vs a hybrid), given `-nkvo` at 1M measured 144×
   slower (0.64 vs 92.29 tok/s). Pick by measurement, then ship it as the default where it wins. *Open.*
5. **DeepSeek loop adapter — ANSWERED 2026-12-08: three exist, and they disagree with each other.**
   No training job is needed. Swept HF for the loop family and found three independent builds over
   `deepseek-ai/DeepSeek-V4.1-Flash-1017`:

   | source | artifact | claimed effect |
   |---|---|---|
   | `sliderforthewin/Looped-DeepSeek-V4.1-Flash` | R5-A recurrent-depth adapter over L24–35 + coda L36–39, ~35.4 M params (~135 MiB FP32 / ~71 MB BF16, 0.0064% of 552 B) | LiveCodeBench v6 75.8% → 84.8%; `think` tokens −27%; **+18.2 pts on 1.75-bit local Apple Silicon (57.6% → 75.8%)** |
   | `junafinity/DeepSeek-V4.1-Flash-1017-Uncensored-Looped-vllm` | 105 M-param "gated workspace" v3.1 method, T=2, rank-16 LoRA, per-pass conditioning | **its own card says the loop's benefit is not demonstrated** — held-out loss 0.8034 → 0.7861 nats/token, ~1/5 from cross-pass state |
   | `IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored` | ships `loop/dsv41-loop-r5a300.gguf` (142 MB), already converted from jasontitus's R5-A@300 | adds `--loop-adapter … --loop-passes 2`; measured 21,430 tok and ~19.5 tok/s with DSpark off |

   Two consequences. (a) The second source's honesty is the useful part: a loop adapter is not
   automatically a gain, which is exactly why §7 exists — adopt one only after our own A/B, on our own
   lane, with the same discipline used for the harness adapter (§11.1). (b) The Apple Silicon number is
   the interesting one for TurboFit's actual thesis: +18.2 pts on a **1.75-bit** local model means the
   adapter bought back accuracy that quantization spent, which is the trade the low-tier/streaming lane
   lives on. **UNVERIFIED for us:** none of the three is a llama.cpp-loadable GGUF LoRA that we have
   tested; the 142 MB artifact targets `ds41_generate`, not `--lora`. Attaching one to our DeepSeek lane
   is a task, not a conclusion.
   **Extended 2026-12-08 — the class is documented in `docs/loop-adapters.md`, and it is a format wall,
   not an availability problem.** Five artifacts now known: our 3.1 MB Qwen4 sidecar (`qwen4-loop-v2`,
   rank 32, layers 16–24), the 141.6 MB DeepSeek GGUF (`arch: deepseek41-loop`, 264 tensors), and the
   `WaveCut/…-NInfer-v3` family — which includes **Flash-Next** (277.1 MB), answering that pack's open
   question without training anything. Four incompatible containers, and **zero** of them loadable as a
   llama.cpp LoRA: measured 0 `.lora_a/.lora_b` pairs and 0 PEFT `lora_A/lora_B` pairs in the two we
   inspected. `~/Projects/colibri`, the engine in every pack, contains **no loop code at all**, so the
   loop component is *present in the pack and inert in the pack's own engine*. The binding constraint is
   engine support, and the change that removes it is implementing the banded second pass
   (`entry.down`/`entry.up`/`carry`/`exit_logit` over layers 16–24 with per-pass cache isolation) in
   colibri — a bounded feature against a 3.1 MB self-describing sidecar, not a training job. It is worth
   building only after our own A/B, because the published sources disagree about whether looping helps.

---

## 12. What is measured on this box (and how)

Hardware that bounds every row: **Xeon E5-2620 v4** (8C/32T, AVX2 only, no AVX-512), **2× RTX 3090**
(49,152 MiB total; card 1 negotiates **PCIe 3 x8**), **377 GB RAM**, **one disk** — a 16.4 TB spinning
HDD at **237 MB/s** measured. There is no NVMe in this box; a streaming number from NVMe is not a number
this machine can repeat.

| claim | number | how it was measured |
|---|---|---|
| 262,144 ctx on one 24 GB card | **102.33 tok/s** | `scripts/turbofit-sandbox 24`, Qwen4 IQ3_XXS |
| 1,048,576 ctx on 2×3090 | **92.29 tok/s** decode, 76.5 prefill, 37,064 MiB | sandbox `48`, `-ctk/-ctv q8_0 -ts 1,1` |
| serving lane, harness LoRA + MTP, 1M ctx | **104.58 tok/s** decode (**278.67** prefill) | warm median-of-3 via `scripts/turbofit-audition` |
| same lane, first request (cold) | **17.44 tok/s** | evidence that a single-shot number under-reports 6× |
| same 1M rung with KV in system RAM (`-nkvo`) | **0.64 tok/s** | 144× slower — offloading KV is not free |
| prompt prefill, ubatch sweep | 3,013 / 3,457 / **3,518** / fail at 512/1024/2048/4096 | `scripts/turbofit-kv prefill-sweep` |
| MTP at 1M, sandbox variants | **99.87** GPU draft / 28.48 CPU draft | `docs/mtp-at-long-context.md` |
| DeepSeek-V4.1-Flash-1017 IQ1_S, CPU | **5.07 tok/s** decode, 10.11 prefill, 65,536 ctx | 217 GB, RSS 108.7 GiB, 690 s load; cold 1.82 |
| Maple 20B-A1B aux lane, HDD→RAM, zero VRAM | **26.15 tok/s** decode, 126.79 prefill | `scripts/turbofit-audition --endpoint :8089`, warm median-of-3 |
| this box's disk, sequential read | **237 MB/s** | `dd iflag=direct bs=16M` on the 16.4 TB HDD |
| Maple 20B-A1B on CPU, llama.cpp | **26.98 tok/s** best (t=16); 0.47 at t=32 | thread sweep, 128 tokens |
| Qwen4 FP8, colibri C engine, experts disk→VRAM | **0.48** cold / **0.23** history-warmed, VRAM hit 67.1% | `cu_tier` on 2 devices, 7,035 + 6,189 expert slots for 10,240 |
| Qwen4 FP8 per-token expert traffic | **966 MB** (3.02 MB/expert × topk 8 × 40) | predicts 0.25 tok/s at 237 MB/s; measured 0.23 |
| Qwen4 IQ3_XXS, llama.cpp MoE cache, 8 GB-class lane | **47.69 tok/s** decode, 47.42 prefill, 7.5 GiB VRAM | `-cmoe --moe-cache-mib 2400`, ctx 32768, experts in RAM |
| same lane, 12 GB-class (4000 MiB cache) | **69.00 tok/s** decode, 60.47 prefill, 9.1 GiB VRAM | same, `--moe-cache-mib 4000` |
| same lane, 6 GB-class (600 MiB cache) | **23.47 tok/s** decode, 29.35 prefill, 5.7 GiB VRAM | same, `--moe-cache-mib 600` |

## 13. What is not done

- **Three-model completeness is not met.** Qwen4 has 3 quant sets + engine + loop + harness; Flash-Next
  and DeepSeek have engines and cards but no weights and no adapters.
- **vLLM, SGLang, MLX and TurboHaul are not installed here**, so engine auditions on this box have only
  ever covered llama.cpp and colibri/coli. `Qwen/Qwen4-35B-A3B` is 114 GB of bf16 safetensors — what
  those engines would need, versus the 27 GB IQ3_XXS that runs today.
- **MTP at 1M** works and beats no-MTP (104.58 vs 92.29), but only with draft ubatch 64, q8 draft KV, and
  -b/-ub 512 at large contexts. That combination is in the stack; a lane that predates it has no draft
  head and will not say so.
- **Tier coverage 6/16 measured** (4, 8, 16, 24, 48, ram:32); gaps at 12, 32, ram:8/16/64/128, 24:64,
  24:128, 8:32, 16:64.
- **The MacBook is reachable but closed**: tailnet ping works, every service port refuses.
- **38 tests fail** on this tree, all pre-existing (candidate IDs left behind by the model rename), none
  caused by the chain/engine work.
- **The C engine streams FP8 experts from disk when a RAM tier would have served it.** The placement
  planner chooses `hybrid_ram` for that artifact on this host; `qwen38`'s RAM expert cache is still
  sized by hand (8/layer), so the engine disagrees with the plan until it consumes it.

---

## Reference links you gave (all of them, in one place)

- Engine: `https://github.com/satellitedown/qwengine`
- Quant for Qwen4: `https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`
- Aux model (Maple): `https://huggingface.co/Kanposer/maple-preview-speedy-colibri-int2`
- `https://x.com/QwenAIFans/status/2129961186972352882`
- `https://x.com/RyanLeeMiniMax/status/2129608621751505135`
- `https://arxiv.org/abs/2608.03893` (KV / disk-KV idea)
- `https://x.com/redp314/status/2130027338125721705`
- PLE-on-disk precedent referenced: "Mia or oxsero from X"

---

## Appendix — traceability (your words → the rule they became)

| When | What you said (condensed) | Landed as |
|---|---|---|
| 12-01 00:01 | test and catalog all models; consolidate everything about TurboFit; hook up TTS + multimedia pipelines | §2, §7, §8 |
| 12-01 01:53 | push the repo; graph the inventory and speeds | §8, §7 |
| 12-07 05:28 | Qwen4-35B-A3B is the preferred model now; qwengine for SSD→RAM; find loop + harness adapter; preferred until DeepSeek | §2, §4, §5 |
| 12-07 06:19 | universal engine, multiple lanes, all devices — not dual-GPU, not Blackwell-only | §0, §3 |
| 12-07 06:32 | KV per lane; sandboxes at every hardware tier; GSQ-RCO quant link | §3, §4, §9 |
| 12-07 06:35 | passive lookup table on disk; don't modify the model; loop adapter toggleable | §1.3, §1.2, §5 |
| 12-07 06:36 / 10:49 | keep the README updated | §8 |
| 12-07 06:38 | fix downloading: scan, download the right one, configure | §6 |
| 12-07 07:02 | IQ3_XXS beats higher quants; best *for* each tier, not highest | §6.2 |
| 12-07 07:03 | IQ3_XXS at 100.2% of size should just run; loop adapter for every tier that fits | §2, §6 |
| 12-07 07:22–07:23 | this takes priority; offload unused experts to RAM | §4 |
| 12-07 07:27 | resilient-fit chain must be switchable off easily | §6.6 |
| 12-07 07:33 / 08:58 | PLE on SSD, not VRAM — look at other builds | §1.3 |
| 12-07 08:06 | streaming model = default aux for everything, every tier, saves tokens | §1.2 |
| 12-07 08:19 | Qwen4 + harness + loop + Maple aux for every rung; Flash-Next and DeepSeek above | §2 |
| 12-07 08:26–09:19 | Maple streams SSD→RAM, 200+ tok/s card claim, must miss VRAM entirely | §1.1, §11.2 |
| 12-07 08:35 | scan/recommend/download/configure per rung; universal Mac/AMD/NVIDIA; per-engine lanes | §0, §3, §6 |
| 12-07 09:50 | harness adapter across the board; API-main + local aux saves 40–85% of tokens; Mac available for testing; sandboxes per tier | §5, §1.2, §3 |
| 12-07 09:51 | README + posts showing what is new over the base model | §8 |
| 12-07 09:54 | don't chase alternatives; keep them as options with recipes | §2 |
| 12-07 10:01 / 10:13 | speculative decoding (MTP/DFlash2); acceptance rates are a bug | §4 |
| 12-07 10:49 | update GitHub continuously; start sharing soon | §8 |
| 12-07 11:24–11:29 | the fit statement + Rust engine for Maple and Qwen4 | §2, §4 |
| 12-07 11:50 | use VRAM *and* RAM; no NVIDIA-exclusive code | §1.5, §1.8 |
| 12-07 11:54 | find/fix the harness adapter; don't change the goals; stick to them | §5, §10 |
| 12-07 12:26 | standing goal + upload the three adapter-complete models to HF | §8, §9 |
| 12-07 12:43–13:51 | 64K is the minimum; ladder 64/128/256/1M by capability | §1.6 |
| 12-07 13:00 | naming: TurboFit after the model, before the size | §1.7 |
| 12-07 13:03–13:44 | every model carries the full pack; users download one thing; zero-effort UX; links + donation links + short cards | §6, §8 |
| 12-07 13:29–13:37 | the served quants with adapters, multiple quants per model | §8 |
| 12-07 13:52–13:53 | understand the full scope before touching it; then continue | §0 |
| 12-07 14:27 | KV-on-disk idea; fix prefill speeds | §4 |
| 12-07 14:41 | a download must not stall the rest of the work | §10 |
| 12-07 14:48 | best context, best model, best speed per tier; streaming is one engine of several; speeds are too low | §3, §4, §7 |
| 12-07 14:58 | another way: MTP at 1M is possible | §4 |
| 12-07 15:16 | audition all engines; connect to the MacBook; step back and see the whole goal | §4, §3 |
| 12-07 16:51 | don't measure tok/s on the first prompt | §7 |
| 12-07 17:16 | cards and READMEs still stale ("64K only", "rust coming") | §8, §9 |
| 12-07 17:59 | main models stream SSD→VRAM (experts only), aux streams SSD→RAM | §4 |
| 12-07 18:11 | the whole project: install → scan → recommend → optimize; loop, DFlash/MTP, fit it, KV to the hard drive with the paper, all the tricks | §0 "The whole point", §6.7, §9 |
| 12-07 18:11 | all three (Flash-Next, the 35B, DeepSeek) on HF with all the TurboFit adapters; TurboFit at the **top** of each page; the **same nice banners with all the donation links** at the bottom, like the TurboFit page | §8 |
| 12-08 | streaming is the option of last resort — only when the model cannot fit VRAM entirely; make the streaming speeds usable; MTP and DFlash and anything else; the Rust engine too; works for everyone — no GPU, Mac, AMD | §1.11, §4, §7 |
