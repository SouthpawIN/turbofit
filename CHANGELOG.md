# Changelog

## Unreleased — placement is a policy now, and the goal is one document

- **Eighteen GSQ-RCO, best-GGUF and abliterated variants joined the roster, each quant picked
  from its model card.** Qwen4-35B-A3B adds ISTA-DASLab's GSQ-RCO **Q3_K** (the card's
  recommendation, 15.47 GiB) and SC117's abliterated GSQ-RCO **IQ3_S**; Inkling 2 Mini adds
  ISTA-DASLab's GSQ-RCO **IQ3_S** ("Recommended; closest to the base model", 10.64 GiB) and
  huihui-ai's abliterated GSQ-RCO **IQ3_S**; GLM 5.3 Flash adds pfeifferj's GSQ-RCO **3.5bit**
  (the better-perplexity build, 127.66 GiB) and huihui-ai's abliterated **UD-Q4_K_XL**; DeepSeek
  V4.1 Flash 1017 adds ISTA-DASLab's Coder GSQ-RCO **IQ2_XXS**, huihui-ai's abliterated
  **UD-IQ1_M** and AtomicChat's uncensored GSQ-RCO **IQ2_XXS**; plus Qwen 3.8 27B abliterated
  GSQ-RCO **IQ3_S** (+MTP), Arete 27B GSQ-RCO **IQ3_S** (the card's ⭐ pick), Nanbeige 4.3 33B
  Heretic GSQ-RCO **IQ3_M** (the card's "Recommended Flagship"), LFM2.5 24B-A2B Uncensored
  GSQ-RCO **IQ3_XS** (the card's recommendation), LFM3 Omni 2B abliterated **Q4_K_M**, Qwen 3.5
  35B-A3B abliterated **Q4_K_M**, Laguna S2.1 abliterated **Q4_K**, GLM 5.2 abliterated
  **UD-IQ1_M**, and Ternary Bonsai 2 27B Abliterated v2 **PQ2_0 (MTP)**. Families with no
  GSQ-RCO repo keep their GGUF entries (Flint, Qwen 3.6/3.5, MiniMax M3, Nemotron Bolt 74B,
  GLM 5.2, Cyber-Tiel, Maple); Darwin 180B's only GSQ-RCO is a different R3 checkpoint, so it
  was not conflated with the RSI entry. All eighteen are selectable alternatives in
  `ALLOWED_MAIN`; no band default and no ladder rung changed. Catalog is 104 variants / 354
  matrix rows; artifact manifest, footprints and tier tournaments regenerated at pinned
  revisions. The manifest rebuild also restored three projector links the older file had
  dropped (`qwen3-8-27b-gsq-rco-iq2s`, `qwen3-8-27b-gsq-rco-iq2xs`,
  `ternary-bonsai-2-27b-f16`), each adding its mmproj to `weight_bytes` — the previous
  figures understated those three by one projector.

- **TurboFit Check no longer mistakes arbitrary Vulkan devices for a Strata backend.** Strata uses
  CUDA/ROCm on Linux and Windows, SYCL on Linux, and Metal on Apple Silicon. Windows/Linux AMD
  inventory may surface only as Vulkan even though Strata uses HIP there, so that proxy is now
  vendor-gated; Windows Intel Vulkan is correctly rejected. This is a platform/backend screen, not
  exact GPU-package validation or a performance claim.

- **Windows AMD/Vulkan Auto no longer drops a reported 8 GiB card below its hardware band.** Strata's VRAM tier lookup now uses the same documented reporting allowance as hardware-profile matching, so an RX 6600 reporting 8,176 MiB can receive 8 GiB candidates; 8,175 MiB remains below the boundary. This fixes candidate discovery, not a performance claim.

- **Windows AMD/Vulkan Auto pressure is now observable without guessing ownership.** Use the
  hardware inventory for physical capacity and Windows dedicated-memory counters for aggregate
  usage; because WMI has no reliable PID attribution, external processes remain read-only and the
  multi-adapter case fails closed until per-adapter identity is available. Saturated 32-bit
  `AdapterRAM` values no longer masquerade as 4 GiB when authoritative capacity is available.

- **Fourteen catalog entries could not be downloaded at all.** Auditing every `source` against the Hub
  found 72 of 86 healthy and 14 unfetchable, in three shapes. Twelve Ternary Bonsai entries were pinned
  at `839bd570`, a revision the repo no longer serves — the repo is live at `86e89f34` and every file
  the footprints describe is there at the same size, so the pin moved, not the data. Cyber-Tiel was
  pinned at Flash-Next's `0669b986` (copy-paste between entries), while its own repo runs at
  `e59f05c5`. And `qwen3-8-flash-next-strata` pointed at `Qwen/Qwen3.8-Flash-Next-GGUF`, a repository
  that was never created — Qwen publishes FP8 and FP4, never GGUF for this model — while its recorded
  68.03 GB footprint is ISTA-DASLab's GSQ-RCO IQ2_XS to the byte (39.226 + 28.800 GB), so the entry now
  names the provider that actually holds those weights.
- **The repair is proven by regenerating the footprints, not by reading the diff.** After repointing,
  all 86 models reproduce with **0 weight_bytes and 0 expert_bytes changed**: the new pins serve
  byte-identical artifacts, which is what makes moving a pin safe and what would have caught a
  repoint to the wrong quant.
- **`scripts/audit-catalog-sources` separates "repo is gone" from "the pin is gone".** The two need
  different repairs — retire versus repoint — and one entry looked identical to the other in the
  failure. Run against the previous catalog it reports 14 unfetchable (13 dead pins, 1 gated); against
  the fixed one, 86 of 86 healthy.
- **All three cards advertised a C engine that exists nowhere.** Every pack named a colibri binary as
  on board — `engine/colibri-qwen38` on the Qwen4 and Flash-Next cards, `engine/colibri-deepseek_v41`
  on DeepSeek — and no repo served either file, no copy existed on disk, and the only built binary is
  `colibri` at 1,576,736 B, which stops at load on Qwen4 (`attn_qkv.weight expected, found
  attn_qkv_a.weight`) because the checkpoint splits its 30 Gated DeltaNet layers. A path that 404s
  reads as "the pack is broken, not the card". Each card now states the gap out loud, which is what
  the fit contract asks of an incomplete pack, and the live pages were read back by sha256
  (`8503bdab`, `2a3c8589`, `c04a5c1b`).
- **`scripts/audit-hf-cards` checks a card against what the Hub actually serves** — claimed paths,
  undocumented quants, the support block, the ladder, and whether an incomplete pack admits it. It
  writes `hf-cards/inventory.json` with `--refresh` so `tests/test_card_honesty.py` enforces the same
  rules offline. Proven by re-injecting the phantom `engine/colibri-qwen38` into the Qwen4 card: two
  assertions went red, then green on restore.
- **The three cards are the same product as the repo, and a test now says so.** All three Hugging
  Face pages were still model-first, with a hand-typed donation line and zero shields, while §8 said
  the banner is a copy of the README block and TurboFit is named first. A rule that lives only in a
  document loses to whoever edits the card next. Each card now opens `# TurboFit — <Model>` with the
  repo link in its first lines and ends with the README's `## Support the work` block verbatim
  (block sha `2f6455c92614`); uploads were read back from the live pages, not assumed
  (`4719563`, `968a0035`, `f5c61ce1`). Cards are versioned under `hf-cards/` so
  `tests/test_card_banners.py` can fail when they drift at all — 10 assertions, no HF credentials.
- **§11.5 answered: three DeepSeek loop adapters exist, and they contradict each other.** An R5-A
  recurrent-depth adapter (35.4 M params, 0.0064% of the base) claims LiveCodeBench 75.8 → 84.8 and
  **+18.2 pts on 1.75-bit Apple Silicon**; a 105 M-parameter "gated workspace" build states that its
  own loop benefit is *not demonstrated* (held-out loss 0.8034 → 0.7861); a 142 MB
  `dsv41-loop-r5a300.gguf` already ships converted for `--loop-adapter`. Recorded in `docs/GOALS.md`
  with the two consequences that matter: a loop adapter is not automatically a gain and needs our own
  A/B, and the 1.75-bit result is the one relevant to the streaming lane, because it buys back
  accuracy that quantization spent.
- **The Mac's delivery channel was broken, not the Mac.** Syncthing was dialling a device identity
  that no longer exists, so `lastSeen` stayed at zero and nothing queued ever arrived; it had also
  produced three sync conflicts and was syncing a `.git` worktree pointer to a machine where that
  path cannot resolve. Stopped and disabled, replaced by tailnet-bound `git://…:9418` (read-only) and
  an HTTP drop on `:8090`, both proven by cloning over the tailnet.

- **Residency first, streaming last — enforced, not described.**
  `src/turbofit_runtime/placement.py` picks the first rung that fits
  (`resident_vram > resident_unified > hybrid_ram > ram_only > stream_vram > disk_cpu`)
  and `assert_residency_first()` raises if a streaming rung is ever chosen while a
  resident one would fit. `ram_only` outranks `stream_vram` on purpose: resident RAM
  costs no disk reads. Vendor-neutral by construction — CUDA, ROCm, Metal (one unified
  pool), Vulkan and CPU-only hosts; dense models larger than the cards get whole-layer
  offload instead of being declared unfittable. `scripts/turbofit-placement` exposes it
  for any host and reads the storage medium, because on a streaming rung throughput is
  disk bandwidth over per-token expert bytes. 16 tests, including "same capacity on
  CUDA, ROCm and Vulkan must produce an identical plan".
- **The spinning-rust question is settled by measurement.** This box's only disk reads
  **237 MB/s** (`dd iflag=direct bs=16M`). Qwen4 FP8 needs **966 MB** of expert traffic
  per token (3.02 MB/expert × topk 8 × 40 layers), which predicts 0.25 tok/s and measured
  **0.23**. The Maple aux lane on the same platter does **26.15 tok/s** decode / 126.79
  prefill with a cold sample of 26.95 — no cold penalty — because its working set fits RAM
  after the first pass. A streaming lane is therefore usable exactly when the artifact fits
  the pool it streams into, and a demo when it does not.
- **`docs/GOALS.md` is the standing goal** (v0.3): mission, invariants, fit contract,
  hardware lanes, engine audition order, adapters, the auto-fit pipeline, the tricks,
  measurement rules, shipping surface, definition of done, the do-not list — with the
  measured-evidence table kept as §12 and the traceability appendix tying each line to the
  request that produced it.

## Previous — the index is the four Hermes suites, and nothing else

- **POCKET Darwin 180B runs on Strata — 180B UD-Q4_K_XL on one 24 GB card**
  (`FINAL-Bench/POCKET-Darwin-180B-GGUF` @ `0a6fbf3`, 4 shards, 110.9 GB).
  The shards go in untouched: `iq_pack.py --compat-bf16` writes a 1.5 GB
  index-only pack (48 native expert layers, experts stay in the GGUF) and the
  SSD expert cache streams them into 24 GB while the engine holds 32768
  context at int8 KV. Measured 19.9-27.6 tok/s decode warm (5.8-7.5 tok/s on
  a cold expert cache) and 27.7 tok/s aggregate at 4-way concurrency.
  Recorded as `runtime-profiles/strata-pocket-darwin-ud-q4-k-xl.yaml`
  with the full recipe in `docs/pocket-darwin-strata.md`; shard hashes and
  sizes are in the artifact manifest. Placement-table wiring is deliberately
  unclaimed — that needs a catalog main entry and a footprint record, and at
  warm 27 tok/s it would reposition the 24 GB recommendation.

- **The gateway serves catalogue aliases for external runtimes.** A model that
  only exists in `models.yaml` (Strata, vLLM) was advertised by `/v1/models`
  and then rejected with 400 by `/v1/chat/completions`. Resolution now falls
  back to the catalogue after runtime-state, for an exact alias only (`auto`
  is never rewritten), and probes the port first so a stopped profile still
  returns a clean unknown-model error instead of a 502.

- **Inkling 2 Mini joins the catalog as a first-class Strata family**
  (`strata-inkling` 0.1.65, app 0.2.19): three packs pinned at
  `strata-engine/Inkling-2-Mini-Strata` — SQ-10 (10.47 GB, hybrid RAM+VRAM on
  small cards, fully resident from 12 GB), SQ-15 (14.35 GB, 16 GB cards,
  96.68% top-1 agreement) and SQ-20 (19.35 GB, **bit-exact native SF4+MX8
  lossless**, 24 GB+ cards) — plus the 0.64 GB lossless BF16 vision pack.
  Placement holds the 64K floor at every tier; SQ-20 is a native precision,
  not a post-hoc quant, and carries no fabricated quant justification.
  Launch commands resolve to `strata --serve` with the pinned pack; a live
  load test on the target GPUs is still pending.

- **`intelligence_score` is now the Hermes Index**: the equal-weight mean pass@1
  across `hermes-bench`, `terminal-bench-4`, `terminal-bench-science` and
  `skills-bench` — the same four suites Nous Research averages — over the suites
  actually measured, with `suite_coverage` reporting `N of 4` on every record.
- **`deep-swe` and `agentic-pair` are retired as scores.** They remain harnesses
  (`scripts/turbofit-deepswe` is untouched), but a measurement carrying either
  name is rejected by validation, so no DeepSWE number can become an index. The
  one committed record scored that way is archived as `superseded` with its
  provenance intact, and the README renders `no measurements yet` for it.
- **New `scripts/turbofit-hermes-suite`** prepares, runs and summarizes one suite
  against a TurboFit-served local OpenAI-compatible endpoint, pinned by harness
  version and dataset revision: Harbor `0.26.0` for
  `terminal-bench/terminal-bench@4.1.0` and
  `terminal-bench-science/terminal-bench-science@0.1.0`, benchflow `0.6.3` for
  `skillsbench@1.1` (`b63b7b2`, all 87 task digests re-verified).
- **Hermes Bench is recorded as `unavailable: nous-internal`** with the reason and
  the fix, never as a zero, so a local index always states 3/4 coverage honestly.
- **The campaign runs the suites per level** (screening = one task per suite;
  release = 66/70/87) and refuses to score a suite whose trials lack a verifier
  reward: that is an infrastructure failure with `status: invalid`, not a model
  scoring zero.
- `docs/hermes-index.md` documents the definition, pins, commands and evidence
  format; `docs/hermes-index-results.md` carries the first real local run.

## Unreleased — first run scans, recommends one model, downloads only that

- **`scripts/turbofit-onboard`** is the first-run entry point: it detects the
  host, takes the capacity band from `tier_report.native_tier`, recommends the
  measured winner for that band (or, where nothing is measured, the first
  fallback-chain rung that fits, labelled `portable-fit`), and prints exactly
  what it would fetch — each artifact with its byte size, which files are
  already verified on disk, the optional fallback-chain rungs with their own
  sizes, and the total. Dry run by default; `--download` fetches that same
  list; `--include-fallback N|all` opts into rungs.
- **It never downloads the library**: the plan is the recommendation plus the
  rungs the user accepted, and `--all` is refused on this path. Presence is
  never assumed — complete files are skipped and counted, stubs are replaced,
  absent files are sized — and a model whose recipe resolves a file the pinned
  manifest cannot fetch is reported as un-fetchable instead of silently
  skipped.
- **The dashboard Fit card shows the plan**: `/fit` now carries an `onboard`
  block (`download_bytes`, rungs, placement, message), `GET /onboard` returns
  the full plan, and `POST /onboard/download` runs exactly it. The card renders
  "This run would download N GiB" and a `Download N GiB` button, with a toggle
  for the fallback rungs.
- **Offload is labelled where it is shown**: fit-view recommendations now carry
  `placement` (`kind`, `n_cpu_moe`, `ram_requirement`, label), so an
  expert-offload row states the system RAM it needs instead of only failing
  later.

## Unreleased — a missing engine binary waits, it does not fail

- **`waiting-runtime` row status**: the catalog campaign resolves each
  recipe's engine binary before selecting a row. If the build is not installed
  (`~/.local/share/turbofit/runtimes/<engine>/build-<backend>/bin/…` missing,
  or a bare command absent from `PATH`), the row is recorded as
  `waiting-runtime` with the binary path and the install hint, excluded from
  `pending`/`runnable`, and counted next to `waiting_download` and
  `waiting_memory` in `scripts/turbofit-catalog-campaign status`, so a
  one-command prerequisite is no longer reported as a model failure.
  `pending + resolved + deferred + waiting_download + waiting_memory +
  waiting_runtime` still equals all active rows. The launch-time
  `engine binary not found` error is unchanged.
## Unreleased — the local video pipeline actually runs

- **`animatediff` runtime with a real receipt**: `turbofit_runtime.media_pipeline`
  declares every catalog runtime, probes it (`waiting-runtime`,
  `waiting-download`, `waiting-memory`, `ready`) and builds the exact
  invocation; `turbofit_runtime.animatediff_worker` is the only module that
  imports torch and runs as a subprocess. `scripts/generate-local-video` renders
  a prompt manifest into shots and assembles them with ffmpeg. First verified
  output: `promo/local-video/`, two 16-frame shots, 640x384, 3.5 s, 5.6 GB peak
  VRAM, 1 min 50 s wall clock on one RTX 3090.
- **A missing engine or missing weights is an actionable error, not an
  `ImportError`**: the raised `MediaRuntimeError` names the runtime, the status
  and the `uv pip install` / pinned `hf download` line that fixes it. A worker
  that exits 0 without writing its output is reported as a failure instead of a
  silent no-op.
- **`recommend_multimodal` can no longer overclaim**: it accepts probed runtime
  states and downgrades any entry whose engine or weights are absent to
  `install-adapter` with `blocked_by` and `fix_command`. `minimax-h3` is now a
  `candidate` (its 498 GB weights were never materialized and no clip was ever
  produced) instead of advertising `run-turbofit-local` on memory fit alone.
- **Catalog entries can pin multiple components** (`components: [{role, source,
  revision}]`), so a video model that needs a base plus a motion adapter is
  reproducible rather than half-specified.

## Unreleased — Q4 is a quantization ceiling, not a target

- **Nothing above the Q4 class is a default answer**: one policy module
  (`turbofit_runtime/quant_policy.py`) classifies every catalog quant as
  `allowed` (everything at or below Q4 — Q1/Q2/Q3/IQ2/IQ3/IQ4 and native
  sub-24GB builds are first-class), `allowed-exception` (Q8_0 and
  F16/BF16/FP16), or `excluded-by-default` (Q5/Q6 and equivalents). Low quants
  are never ranked below, warned on, or scored against higher ones.
- **Applied once, consumed everywhere**: tournament candidacy/placement
  (`tier_fit.plan_candidates`), tournament validation, recommendation
  (`recommend.recommend`, `intel_leaderboard`, `tier_report`, `allowed_lineup`),
  and catalog-campaign row selection (`catalog_campaign.quant_policy_rows`).
- **Exceptions state their reason**: a Q8/full-precision entry is offered only
  when it fits the band (`fits-fully-in-vram`) or is marked `accuracy_tier`; the
  tournament file records it in `quant_exceptions`. A Q5/Q6 entry is only ever
  a candidate when its catalog entry carries a `quantization_justification`,
  and the text is echoed in the output.
- **Visible, not silent**: held-out families appear in each tier's
  `quant_excluded` list with the reason; `turbofit-catalog-campaign status`
  reports excluded campaign rows; leaderboard tiers record `quant_skipped`.
- **Ladders stop escalating the quant with memory**: the unified ladder's
  32–63 GB rungs are gone; 24–63 GB stays on Cyber-Tiel `UD-Q4_K_XL`, because
  more RAM buys context headroom, not a wider build. Catalog entries and
  artifacts for Q5/Q6 builds are untouched and remain explicitly runnable.
- Tournaments are schema v2 (`quant_exceptions`, `quant_excluded`), regenerated
  by `scripts/generate-hardware-tier-tournaments`; the tier report is
  regenerated by `scripts/turbofit-hardware-tiers`.

## Unreleased — downloads fetch every shard and survive a bad family

- **Missing shards are downloaded, not fatal**: `scripts/download-artifacts`
  no longer aborts with `ShardSetError` when a repo listing does not carry a
  shard of a known set. The shard becomes a work item, is probed before the
  rest of the set (so a genuinely removed shard fails fast instead of after
  hundreds of GiB), and is verified against the weights floor when the repo
  pins no size or hash for it. A shard the listing omits but upstream still
  serves is now installed instead of ending the run.
- **`--all` isolates per-family failures**: each family is attempted
  independently; a gated/404/truncated artifact marks that family failed with
  its reason and remaining bytes, and every remaining family still runs. The
  exit status is non-zero only after the whole run, with a
  `N families failed: …` summary.
- **`check-artifact-existence --local`** now judges shard sets by filename, so
  one shard of six on disk is reported as `incomplete-shard-set` rather than
  complete because the pinned row matched.
## Unreleased — tier placement is VRAM *and* system RAM

- **Placement is two-dimensional.** A catalog main no longer has to fit the
  tier's VRAM band to be offered: if it is MoE and its measured expert bytes fit
  alongside the band in a stated RAM budget, it is published as an
  **offload option** (`placement: "offload"`) with the GiB in RAM, the GiB left
  on the GPU and the `--n-cpu-moe N/L` it needs. Full-GPU and offloaded
  configurations are separate lists (`candidates` vs `offload_candidates`), so
  "runs entirely on the GPU" can never be confused with "runs with 67 GiB of
  experts in RAM". The arithmetic is `experts.plan_expert_offload` — the same
  function the launcher uses — not a second fit model.
- **RAM is a stated assumption, not a machine.** The committed tournaments and
  report carry `ram_assumption`/`ram_budget` (default **128 GiB of available
  system RAM**), overridable per run with `--ram-gb` or globally with
  `TURBOFIT_RAM_GIB`; `scripts/turbofit-hardware-tiers` with no flag reads the
  host's real `MemAvailable`. No personal RAM figure is committed.
- **Expert bytes are measured.** `scripts/generate-model-footprints
  --measure-experts` reads each pinned MoE artifact's GGUF header over HTTP
  Range (no weights downloaded) and records `expert_bytes`/`expert_layers`
  against the pinned revision; 29 of 30 MoE mains are measured, Inkling 2 Small
  is unmeasured (repo unavailable) and is therefore never advertised as
  offloadable. DeepSeek V4.1 Flash 1017, GLM 5.3 Flash (XS/S24/M/L) and Qwen 3.8
  Flash Next become placeable at 48 GB and below for the first time.
  See `docs/tier-placement.md`.

## Unreleased — expert offload measured per host

- **Models bigger than VRAM now run**: `auto_cpu_moe: true` on a recipe
  measures the GGUF's real expert footprint (tensor table, not a size guess) and
  this host's free VRAM/`MemAvailable`, then passes llama.cpp `--n-cpu-moe N`.
  Models that fit still plan zero offload; an infeasible plan refuses to launch
  with the planner's reason instead of an OOM. Strata/vLLM recipes never receive
  the flag. Laguna S2.1, MiniMax M3 and Qwen 3.8 Flash Next Abliterated use it.
  See `docs/expert-offload.md`.

## Unreleased — one MoE family, one 64K floor

- **`GET /api/plugins/turbofit/fit`**: one answer per hardware tier — the
  configuration the intelligence leaderboard measured, its engine, whether every
  artifact that configuration actually opens is present and complete, and the
  Maple auxiliary. Tiers with no measurement say `no-measurements` instead of
  borrowing a neighbour's recommendation, and a tier that cannot run states why
  in one sentence (missing GiB, AVX-512 the engine needs, no measurements), not
  a status code. `?tier=<gb>` narrows to one tier. The dashboard renders it as
  "Fit · what to run on this machine".

- **Catalog**: the retired 35B-A3B MoE family is gone. **Maple Preview TQ2_0
  (`maple-preview-tq2`) is the only auxiliary** — `auxiliary_options` names one
  concrete model, the sweep generates 290 rows (84 mains × Maple × their own
  contexts), and Carwin Nano's two aux-only entries are retired. `auto` stays a
  runtime routing mode (share the main process) and is never a matrix column.
- **64K floor**: `context_floor` defaults to 65536 in `chain.py`,
  `fallback-chain.json`, the Strata installer and every runtime profile; nothing
  plans or ships a window below 64K. `context_steps()` raises a sub-floor window
  to 64K rather than shedding below it.
- **Data**: measurements, tournaments, tier reports, campaign state and download
  groups for the retired family were removed rather than relabelled, so no
  benchmark row is attributed to a model that never ran.
- **`scripts/download-artifacts`**: imports the HuggingFace client lazily, so the
  module loads (and tests run) without the network client installed.
- **README**: a generated Hermes-Index table (`src/turbofit_runtime/intelligence_readme.py`)
  now shows every measured configuration per memory tier — interim suite mean as
  `index`, `suites measured / total`, tok/s, and `s/task @1k` in place of a dollar
  cost. Unmeasured tiers stay listed as `no measurements yet`. `tools/sync-wiki-readme.sh`
  re-renders it after the wiki copy, so the table survives a README sync.
- **Tailnet federation**: the gateway now binds `0.0.0.0` by default (a loopback
  gateway is invisible to every peer) and admits loopback/LAN/tailnet clients
  only. Peer probes run concurrently under a deadline and classify `open` /
  `refused` (peer up, gateway down) / `unreachable` / `unresolved` instead of
  collapsing every failure into "no peers"; `TURBOFIT_TAILSCALE_SOCKET` is
  honoured so rootless daemons are not reported as unavailable. `/v1/models`
  advertises the node's RAM/VRAM bands, and remote entries are no longer
  overwritten with local role metadata. Verified inventory and probe commands:
  `docs/tailnet-federation.md`.

## 2.4.1 — pressure yield, external-unit rungs, naming

- **Yield under external GPU pressure**: when a card is contended and no cheaper
  rung fits, policy returns `release` and residency is unloaded instead of
  squatting on the card (`external_gpu_priority: absolute` finally enforced on
  single-rung and top-rung profiles). Residency is restored on the same rung
  once the pressure clears; a yielded rung is never reloaded while contended.
- **Unavailable rungs no longer wedge the controller**: startup prunes rungs
  whose artifacts are missing and logs one `skipped_rung` line each. Previously
  one missing model file made every tick fail before pressure was measured.
- **Optional vision**: a missing projector GGUF serves the text model instead of
  failing the rung.
- **Externally managed rungs**: a portable rung may declare
  `launcher: systemd-unit` + `unit: <name>`. Lifecycle is
  `systemctl --user start|stop`, never a signal to a PID TurboFit did not
  launch. Strata can therefore be a real ladder rung that pressure can release.
- **Controller observability**: last tick published to
  `controller-status.json` (`degraded`, `last_error`, `error_count`); an
  identical tick error is logged once a minute instead of every interval.
- **Recipe aliases**: declared `aliases` plus alphanumeric normalization resolve
  hand-written spellings; unknown names fail with the closest candidates
  instead of a bare `unknown model family`.
- **Fit reporting**: a requirement recorded against a device index this box does
  not have is reported as host spill, not as a phantom card.
- **`/turbofit` on unmeasured hardware**: falls back to the best portable-fit
  lane and says so, instead of reporting "no evidence-backed configuration fits"
  while listing lanes that do.
- **TurboSouth rename**: the support profile and its repository are TurboSouth
  (`SouthpawIN/sirvir` → `SouthpawIN/turbosouth`; the old URL redirects). The
  profile id is now `turbosouth` (distribution 2.3.0), and every `sirvir`
  reference is gone from both repos. `TURBOSOUTH_DISTRIBUTION` stays overridable
  with `TURBOFIT_TURBOSOUTH_SOURCE`, and an unreachable distribution fails with
  one actionable sentence before `git clone`.

## 2.4.0 — Two-ladder TurboFit List, Strata engine, federated gateway

- Version surfaces are `2.4.0`.
- **Two-ladder fit doctrine**: dedicated-VRAM (dense) and unified/CPU (MoE) ladders converge on Qwen 3.8 Flash Next. Bonsai 2 27B PTQ1_0/PQ2_0 is the 8 GB rung; 24 GB reaches 262K; DeepSeek V4.1 (1017) is the top rung on the unified ladder (native engine + fit data pending). MTP on at every rung; IQ3_S is lossless, so no heavier quant past it (power bill). Canonical data in `references/fit-lists.json`, `references/fit-ladder.md`, and `references/model-lineup.md`.
- **Strata engine**: systemd user unit installed from the runtime installer; GSQ-RCO recipes and remote backend with pipeline tests.
- **Gateway federation**: local-alias routing plus automatic Tailscale peer discovery (10 s timeout); Tailscale auto-configure at install; gateway installed as a service on macOS and bound for tailnet reachability.
- **SALT-core engine integration**: machine-readable G1–G5 qualification gate with a committed gate report from a real checkout (36 tests).
- **Benchmark leaderboard**: deterministic best model + serve engines per tier from committed references; `/leaderboard` endpoint and dashboard card.
- **Engine registry**: data-driven engine-serve matrix with native-identity checks.
- **`hermes_fit` bridge**: built-in Hermes local-model recommendation — non-blocking, physics-predicted (no live model call, ~40 ms), deterministic, degrades to the allowlist + ladders.
- **hermes_cli discovery** wired (runtime + tests) with the physics-predicted TurboFit List.
- **sovthpaw mascot** bundled into the TurboSouth install (idempotent `hermes pets install s0uthpaw --select`).
- Auxiliary model streams from the hard drive at every tier.
- Cross-OS test suite made deterministic and fresh-install complete.
- Dependency floors aligned to Hermes pins: `fastapi>=0.133.1`, `huggingface_hub>=1.24.0`.
- Privilege auto-escalation removed — plugin security scan verdict is `safe`.
- `after-install.md` deterministic install + verify + recovery path for `not a command: turbofit`.
- Phase G: systemd linger enabled on Linux so user units survive logout/reboot (best-effort).

## 2.3.1 — Windows campaign gate fixes + remote-Mac docs

- Version surfaces are `2.3.1` (the Maple Fit List line stays 2.3; 2.4 is held).
- Windows GPU clear gate is baseline-relative: pre-existing driver residency no longer reads as a leaked Turbofit allocation (absolute safety floor preserved).
- Windows process-tree stop via `taskkill /T`, PowerShell GPU probing, AMD driver inventory via CIM.
- Maple Preview TQ2_0 added to the catalog as the 8 GB Fit List candidate (native 64K/128K).
- Documented the remote-Mac model-server topology (Turbofit on the Mac, Hermes in a Proxmox LXC).

## 2.3 — Maple small-device Fit List

- Version surfaces are `2.3.0`.
- Dedicated VRAM and integrated/RAM-only total memory are separate Fit List dimensions. 8 GB of VRAM is not 8 GB of RAM.
- Dedicated 8 GB main candidate is Maple Preview 20B-A1B TQ2_0. Cyber-Tiel Coder remains the alternative when host RAM can hold offloaded experts. Bonsai stays in the catalog but is no longer the 8 GB default.
- Shared total memory: Maple at 8–15 GB, Cyber-Tiel Coder 35B-A3B at 16–23 GB, Unleashed UD-Q3_K_XL at 24 GB+.
- Maple is native 64K/128K only and needs the Maple llama.cpp fork. Auto on 8 GB is Maple 128K → 64K.
- README is the whole-product 2.4 surface: Check, List, Desktop, slash, TurboSouth, Tailscale, engines, multimodal. Campaign depth stays in `docs/`.
- Posters use the existing gold/mint starfield language.
- Desktop shows a gold **New model recommended** card when Check suggests a replacement and the old weights are still installed: Keep both, Archive old model, or Delete old model.
- Auto on `hardware-8gb` is Maple TQ2_0 at 128K, contracting to Maple 64K. Bonsai is no longer the 8 GB Auto floor.
- Check now auditions llama.cpp, MLX, SGLang, vLLM, FreeToken, and Turbohaul Manager against the selected model pair. Maple GGUF is fork-only; vLLM/SGLang stay HF/FP8/NVFP4.
- Compatible lanes are Fit List mains only. 8 GB VRAM + any host RAM is Maple or Cyber-Tiel Coder. Host-spill of a dense 27B is not a recommendation.
- Default aux is Cyber-Tiel Coder UD-Q4_K_XL at 40 GB+ total VRAM and UD-Q5_K_XL at 64 GB+. Speed preference ranks Cyber-Tiel Coder over dense Qwen 27B. Unleashed stays the intelligence pick on 16/24 GB.
- Unleashed Qwen 27B now serves with DFlash2 (`n_max=7`) on the pinned z-lab fork. Cyber-Tiel Coder UD-Q is MTP. Spec decode is the default where a draft exists.
- Desktop opens with speed/VRAM/RAM graphs, the live scale-down/up ladder, subscriptions, and Nous keyless free models instead of fallback JSON.

## 2.3 — Unleashed / Cyber-Tiel Coder / Nous free fallback

### Setup / troubleshooting

- `/turbofit` now enables itself in every Hermes profile home (including TurboSouth). Desktop was reporting `not a quick/plugin/bundle/skill command: turbofit` because standalone plugins are opt-in and profile sessions do not see `~/.hermes/plugins`.
- `/turbofit update` pulls the plugin and TurboSouth onto the current device and refreshes the Desktop surface.
- `/turbofit shift up|down|<model>|intelligence|balanced|speed` walks the same measured ladder the healer uses.
- `/turbofit serve` publishes `:8091` on Tailscale Serve so other tailnet devices can use the same local model server. Funnel is never used.
- Setup downloads the Auto-chain artifacts for this machine if they are missing. TurboSouth owns install and setup, with a bootstrap fallback only until `:8091` answers.
- Private-LAN HTTP (`192.168.x`) is a valid Turbofit provider URL. Windows scheduled tasks accept Vulkan and `-GatewayHost 0.0.0.0` for remote Hermes.


- Documented the three gateways: Hermes messaging vs Turbofit `:8091` vs native model server. Plugin install and messaging-gateway restart do not start `:8091`.
- `/turbofit setup` refreshes Hermes Desktop. Headless Windows path is linked from README to `docs/windows-native-install.md`.
- TurboSouth GitHub install now uses `https://github.com/SouthpawIN/turbosouth.git` so Hermes 0.20.0 on Windows can resolve it.
- Support text now forbids diagnosing a dead `:8091` from inside TurboSouth.

### Recommendations

- Auto/Check will never recommend a 9B. Low-VRAM dedicated devices get Bonsai 27B and/or Cyber-Tiel Coder 35B-A3B. Cyber-Tiel Coder experts mmap from disk when host RAM is under 32 GB. Apple Silicon uses OrcaRouter Uncensored MLX 4/6/8-bit (never 2-bit). Integrated/unified non-Apple uses Cyber-Tiel Coder 35B-A3B.

### Model runtime

- Re-ran the canonical Qwen 3.8 Q4 baseline/DFlash2 pair on the same dual-RTX-3090 fingerprint: 35.79 versus 45.60 tok/s, 1.273993× speedup, 70% draft acceptance, and 2,839 MiB additional aggregate peak GPU residency. Added a deterministic exporter that refuses mismatched hardware, context, prompt shape, raw hashes, or invalid acceptance counters before emitting self-hashed A/B evidence.
- Added a separate evidence record for the reported Spark/SGLang Qwen 3.8 27B NVFP4 + DFlash2 lane: 116 aggregate output tok/s at concurrency 10 and 262K configured context. It remains non-promotable until raw harness, exact topology, immutable image digest, workload/latency details, acceptance statistics, and a same-runtime baseline are attached.
- Added an evidence-gated Qwen 3.8 27B DFlash2 candidate: pinned Inco Q4_K_M draft artifact, pinned z-lab llama.cpp PR runtime, 64K/128K/262K/1M recipes, and a hard no-cross-family guard preserving Bonsai's own DSpark sidecar.
- Removed DeepSeek V4 Flash 0731 from the active catalog, recipes, downloads, and hardware-tier candidates.
- Main Auto chain is now Bonsai 27B at 8GB, Qwen 3.8 27B Unleashed UD-IQ3_XXS at 16GB, UD-Q3_K_XL at 24–95GB, and the existing Qwen 3.8 27B 16-bit recipe at 96GB+ until an Unleashed FP16 GGUF is published.
- Auxiliary authority is Cyber-Tiel Coder 35B-A3B, optional Carwin Nano, or auto. Cyber-Tiel Coder is MoE: scale-down offloads experts, then lowers context, then switches aux to auto, then a listed Unleashed quant, then Bonsai.
- Replaced the API fallback chain with the five looked-up Nous free/keyless models from the current Hermes-Agent catalog: `stealth/ox-alpha` (Ox Alpha, $0/$0 curated), `stepfun/step-3.7-flash:free`, `tencent/hy3:free`, `poolside/laguna-s-2.1:free`, `poolside/laguna-xs-2.1:free`. No Hermes-branded models. No NVIDIA NIM.

### Hermes plugin install

- Repaired the discovery/benchmark/List pipeline: current-hardware tournament priority, non-collapsing real-suite intelligence composites, model-call/token/route evidence gates, discovery-to-onboarding queue, exact-tier winner promotion, generated TurboFit List, and TurboFit Check scan-to-configuration terminology.
- Added pinned FreeToken 0.1.2 (`0ab982f…`) as an optional Linux x86_64 / NVIDIA driver 580+ / CUDA toolkit 13+ text-only MoE candidate, with setup controls, loopback command/client contracts, compatibility gating, and no Auto promotion before exact physical evidence.
- Turbofit's TurboSouth setup option now installs or updates the canonical `SouthpawIN/turbosouth` GitHub profile instead of copying a bundled snapshot; TurboSouth's bootstrap reciprocally installs Turbofit first when it is missing.
- Slimmed `distribution.yaml` so plugin install no longer ships benchmark result dumps as payload.

## 2.2 — Qwen 3.8 27B day-zero release

### Model runtime

- Replaced all six active GRM 2.6 27B variants with Qwen 3.8 27B Q4, Q8, and BF16 variants, each available with or without MTP.
- Pinned the official `Qwen/Qwen3.8-27B` upstream at `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` and the canonical `ggml-org/Qwen3.8-27B-GGUF` conversion at `0669b98607d47046c7c2b3f801011d54a08cfccf`.
- Added SHA-256-pinned main GGUFs, Q8/BF16 vision projectors, and Q4/Q8/BF16 MTP sidecars.
- Fixed the MTP compiler to emit `--model-draft` for separately published MTP artifacts; regression tests now verify draft and projector wiring.
- Added the executable DeepSeek V4 Flash 0731 `UD-Q2_K_XL` DwarfStar variant and expanded the exhaustive matrix to 1,620 rows.
- Made native allocation portable across dedicated VRAM + host RAM, unified-memory accelerators, Vulkan/ROCm/Metal, and CPU-only hosts. Large contexts explicitly place KV cache in usable host RAM when needed; shared pools are counted once; CPU/shared pressure no longer requires an NVIDIA inventory.
- Physically validated Qwen 3.8 27B Q4+MTP at a 1,048,576-token configured context on dual RTX 3090 plus host RAM: 0.51 tok/s, 81.82% MTP acceptance, 23,471/23,253 MiB peak VRAM.

### Catalog and release surfaces

- Removed GRM from active recipes, downloads, runtime profiles, successful-profile promotion state, campaign deferrals, and tier candidates while preserving historical result evidence as retired records.
- Added Qwen 3.8 27B to the 24, 48, 64, 96, and 200 GB physical tournament bands without inventing winners or inheriting stale GRM evidence.
- Added pinned MiniMax Music 3, Soprano TTS, and Parakeet TDT 0.6B v3 multimodal candidates with honest candidate status.
- Updated plugin, Dashboard, distribution, root skill, bundled skill, README, and changelog surfaces to 2.2.0.
- Generated a purpose-built Qwen 3.8 27B release commercial with grounded release statistics.

## 2.1 — DeepSeek 0731 and adaptive multimodal release

### Model runtime

- Replaced preview-era DeepSeek references with the official `deepseek-ai/DeepSeek-V4-Flash-0731` upstream checkpoint, pinned at commit `7872f01b1d1fe23eabc4c98b48bffcef5a386062`.
- Pinned the matching Unsloth `UD-Q8_K_XL` and `UD-Q4_K_XL` GGUFs and the extracted 0731 DSpark sidecar at commit `fbbb5b93fb787c21338159b0af3318bb3f4d9768`.
- Upgraded the native runtime to llama.cpp b10269, avoiding the documented b10259–b10268 DSpark loader regression window.
- Added SHA-pinned PrismML and ik_llama.cpp runtimes for custom Bonsai/Ternary and GLM 5.2 quantization/architecture support; production recipes now select the artifact-compatible runtime instead of misclassifying custom GGUFs as corrupt.
- Added explicit `draft-dspark`, three-token speculative depth, safe draft placement, bounded batch/u-batch prefill, Jinja tool calling, expert offload, and 64K/128K/262K/1M recipes.
- Generated all 1,584 valid main/add-on/auxiliary/context research combinations.

### Adaptation and recommendations

- Recommendations now fit against safely usable total memory, including host-memory spill, CPU-only systems, and unified-memory systems without double counting.
- Added intelligence, balanced, and speed preference modes.
- Standardized the promotion ladder: 128K → 30 tok/s → 262K → 50 tok/s → 1M → fastest.
- Added role-specific ports and strict readiness checks to prevent main/auxiliary false positives.
- Consolidated runtime classification to the exact eight required tiers: 8, 16, 24, 48, 64, 96, 200, and 300+ GB. Removed superseded 128/256/512 GB duplicates and marked every ladder evidence-gated until its current production/validation recipe SHA-256 is physically revalidated.

### Hermes integration

- Added first-class Hermes plugin tools and `/turbofit` plus `/turbofit setup` behavior.
- Added guided Dashboard and native Hermes Desktop management.
- Added primary provider, ordered credential-free fallback-chain, private Tailscale Serve, TurboSouth, native runtime, Lemonade, and multimodal setup controls.
- Rewrote TurboSouth as Turbofit customer service and PR-suggestion support.

### Multimodal

- Added hardware-aware image, video, music, TTS, and STT recommendations.
- Added MiniMax H3, ACE-Step 1.5, Parakeet, Nemotron ASR, Darwin TTS, Soprano, and Hermes-native options.
- Physically generated the six-style 2.1 promo locally through pinned MiniMax H3 INT8 streamed host offload and preserved prompts, seeds, clips, timings, narration, media probes, and checksums.
- Candidate adapters are labeled honestly and are never represented as built-in Hermes providers.

### Research integrity

- Artifact destinations are revision/SHA pinned and path-confined.
- Archived GLM, MiniMax M3, and Laguna configurations remain benchmarkable but cannot be promoted as current recommended winners.
- Physical evidence is retained only when its evidence file exists and the exact runtime/model checks pass.
- Added immutable per-attempt failure evidence, canonical production-recipe hashes, and automatic stale-evidence requeue when any runtime, artifact, context, topology, or launch argument changes.
- The exhaustive campaign is resumable and remains explicitly in progress until every valid row has current evidence.
- Added a separately resumable 1,584-configuration intelligence campaign with screening, promotion, and release levels.
- Pinned DeepSWE to commit `435ee89ec2f2e2289f33b0da4f992f0b7b7266b9` and added a joint main/auxiliary agentic production harness.
- Replaced catalog-derived capability points with evidence-only DeepSWE/agentic geometric intelligence scores; missing scores remain pending.
- Invalidated four zero-call DeepSWE records caused by PIER container-to-host loopback routing; infrastructure-invalid trials can no longer become zero intelligence scores, and PIER now receives a container-reachable production endpoint.
- Added all-tier CLI, plugin, and Dashboard surfaces separating artifact storage, host RAM status, aggregate/per-device accelerator memory, topology, quantization/offload, inferred fit, physical fit, intelligence, and TPS.
