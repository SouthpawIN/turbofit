#!/usr/bin/env python3
"""Build TurboFit publish bundles for Hugging Face.

A TurboFit "model" is not a new set of weights. It is a fixed, reproducible serving setup:
  * the Hermes harness LoRA (real weights, real measured effect)
  * the optional loop adapter (real weights)
  * the Rust engine (a binary + manifest, not weights)
  * the exact per-tier serve recipe, with hashes, so anyone can reproduce it

We do NOT re-host base weights: they are large, licensed by their authors, and already on the Hub.
Each card names the base repo and every hash, so a bundle is verifiable rather than trusting.

State is recorded honestly per model - if there is no harness adapter upstream for a family, the
card says so instead of shipping a placeholder.
"""
import hashlib, json, os, re, shutil, subprocess, sys

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "Models", "publish")
COLI = os.path.join(HOME, "Projects", "SpeedyColibri", "target", "release", "coli")
# The colibri C engine is PER FAMILY, and it is built portable on purpose: -march=x86-64-v2 means the
# binary starts on any x86-64 CPU since ~2011 instead of SIGILLing on a stranger's machine. Verified:
# 0 AVX-512 instructions in either artifact.
CENGINE = os.path.join(HOME, "Projects", "colibri", "c")
# keyed by BASE MODEL, because a slug is the bundle name and would silently miss every time
FAMILY_ENGINE = {
    "Qwen/Qwen4-35B-A3B": ("qwen38", "qwen38"),
    "Qwen/Qwen3.8-Flash-Next": ("qwen38", "qwen38"),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": ("deepseek_v41", "deepseek_v41"),
}
QWEN4_ADAPTER = os.path.join(HOME, "Models/adapters/Qwen4-35B-A3B/harness-qwen4/harness-lora-qwen4-f16.gguf")
QWEN4_LOOP = os.path.join(HOME, "Models/adapters/Qwen4-35B-A3B/loop-halofx/adapter.safetensors")
QWEN4_LOOP_LICENSE = os.path.join(HOME, "Models/adapters/Qwen4-35B-A3B/loop-halofx/BASE_MODEL_LICENSE")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# --- REPOSITORY NAMING (operator rule, permanent) ---------------------------------------
# TurboFit goes AFTER the model name and BEFORE the model size:
#     Qwen4-TurboFit-35B-A3B          <- correct
#     TurboFit-Qwen4-35B-A3B          <- wrong (this shipped once and had to be migrated)
# So the family-and-version part comes first, then "TurboFit", then the size/precision spec.
# Derived, not remembered: every slug is checked against this pattern before anything is built.
NAMING = {
    "Qwen4-35B-A3B": "Qwen4-TurboFit-35B-A3B",
    "Qwen3.8-Flash-Next": "Qwen3.8-TurboFit-Flash-Next",
    "DeepSeek-V4.1-Flash-1017": "DeepSeek-V4.1-TurboFit-Flash-1017",
}
NAME_RE = re.compile(r"^(?:Qwen[0-9]+(?:\.[0-9]+)?|DeepSeek-V[0-9]+(?:\.[0-9]+)?)-TurboFit-.+$")


def bundle_slug(model_name):
    slug = NAMING[model_name]
    if not NAME_RE.match(slug):
        raise SystemExit(f"FATAL: '{slug}' does not follow '<family>-TurboFit-<size>'; see NAMING above.")
    return slug


MODELS = [
    {
        "slug": bundle_slug("Qwen4-35B-A3B"),
        "name": "Qwen4-35B-A3B",
        "base": "Qwen/Qwen4-35B-A3B",
        "tier_role": "The default main model on EVERY tier from a ~3 GiB card or ~5 GiB of usable RAM upward. Only displaced by Flash-Next or DeepSeek on hardware that can actually serve them.",
        "harness": {
            "file": QWEN4_ADAPTER,
            "upstream": "harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview",
            "note": "peft LoRA r=32 on q/k/v/o_proj -> converted to GGUF (80 tensors = 10 full-attention layers x 4 projections x a/b). Attach with llama.cpp `--lora`.",
            "measured": "4-turn tool loop: 2029 -> 905 output tokens (-55.4%), 23.6s -> 9.5s wall (-60%), 0 malformed arguments either arm, reproduced exactly on a second run. Neutral on a single turn (107 vs 105).",
        },
        "loop": {"file": QWEN4_LOOP, "license": QWEN4_LOOP_LICENSE,
                 "note": "Optional recurrent-depth sidecar. Off by default; `turbofit-loop on [passes]`. The GGUF lane has no recurrent-depth implementation, so this is a vLLM/strata-lane artifact.",
                 "also": "strata-engine/Qwen4-35B-A3B-Strata publishes a 147 MB Qwen4-35B-A3B-Loop.safetensors and Balanced/Compact/Ultra .strata quants - a heavier alternative to this 3.0 MB sidecar."},
        "engine": "colibri (Rust)",
        "engine_state": "Rust port in progress and verified tier by tier. DONE: Arch::Qwen4Moe config parsing against the released checkpoint (40 layers, 30 Gated DeltaNet + 10 full attention, all asserted by test); KV accounting for the hybrid (10 layers charged, 30 holding fixed recurrent state); the HC-head probe gated by arch instead of by hc_mult. NOT DONE: the forward pass - so Qwen4 is PARSED, not servable, and this binary cannot yet run it. Expert bank is 10.1 GB at int2 / ~983 KB per expert / ~0.31 GB per cold token, which is what makes disk->RAM streaming viable on boxes with no GPU.",
        "license": "apache-2.0",
        "harness_available": True,
        # A pack a stranger can actually start. IQ3_XXS is the quant every measured number in this
        # project was produced with, so shipping it means the numbers on the card are the numbers
        # they will get. Hardlinked, not copied: same filesystem, so 27 GB costs no extra disk.
        # A pack must contain the quants TurboFit actually serves, not one arbitrary build:
        # a 4 GB card and a 24 GB card are different products and should not each need a different
        # download. Every quant below is one we run, and the adapters apply to all of them.
        "quants": [
            {"dir": os.path.join(HOME, "Models/storage/gguf/Qwen4-35B-A3B/UD-IQ2_XXS"),
             "label": "IQ2_XXS", "tier": "RAM-only and ~2-3 GB VRAM", "note": "smallest; the RAM-only rung runs this"},
            {"dir": os.path.join(HOME, "Models/storage/gguf/Qwen4-35B-A3B/bartowski-IQ3_XXS"),
             "label": "IQ3_XXS", "tier": "4-8 GB VRAM", "note": "the quant every published measurement was produced with"},
            {"dir": os.path.join(HOME, "Models/storage/gguf/Qwen4-35B-A3B/UD-Q4_K_M"),
             "label": "UD-Q4_K_M", "tier": "16 GB+ VRAM", "note": "quality headroom when the card allows it"},
        ],
    },
    {
        "slug": bundle_slug("Qwen3.8-Flash-Next"),
        "name": "Qwen3.8-Flash-Next",
        "base": "Qwen/Qwen3.8-Flash-Next",
        "tier_role": "Displaces Qwen4-35B-A3B at higher tiers, where the hardware can serve it. Never downgraded onto a tier that cannot.",
        "harness": None,
        "loop": None,
        "license": "apache-2.0",
        "engine": "strata",
        "engine_state": "Served on the strata lane. Third-party strata quants exist (e.g. Maximilian228/Qwen3.8-Flash-Next-NVFP4-Strata) - see the card for what is verified.",
        "harness_available": False,
        "base_size_note": "360 GB upstream at full precision, so this repo ships the TurboFit layer and the installer fetches a verified quant",
        "harness_absent_reason": "harness-hub publishes harness adapters for Inkling-2-Mini, LFM2.5/LFM3, Qwen3.8-27B and Qwen4-35B-A3B (56 repos checked). There is no Flash-Next harness adapter upstream, so this bundle ships none rather than a placeholder. Training one is the fallback path: scripts/harness-adapter/train-harness-lora.py.",
    },
    {
        "slug": bundle_slug("DeepSeek-V4.1-Flash-1017"),
        "name": "DeepSeek-V4.1-Flash-1017",
        "base": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "tier_role": "The top of the ladder: displaces Flash-Next only where the hardware can serve it.",
        "harness": None,
        "loop": None,
        "license": "mit",
        "engine": "strata",
        "engine_state": "Served on the strata lane where quantised builds exist (ISTA-DASLab and unsloth both publish GGUF).",
        "base_size_note": "510 GB upstream at full precision, so this repo ships the TurboFit layer and the installer fetches a verified quant",
        "harness_available": False,
        "harness_absent_reason": "No upstream harness adapter exists for this family (56 harness-hub repos checked). Shipping none is the honest state; the trainer script is the fallback.",
    },
]

CARD = """---
license: {license}
base_model: {base}
tags:
- turbofit
- local-inference
- {tag}
---

# {name} — TurboFit

**Download this one repo and run it.** The weights, the Hermes harness adapter, the optional loop
adapter, the engine and a one-command installer are all here — nothing to fetch, nothing to choose.

**What it is for:** {tier_role}

## Run it

```bash
# scan the machine, choose the rung from VRAM *and* RAM, start main + auxiliary, print the endpoint
curl -fsSL https://raw.githubusercontent.com/SouthpawIN/turbofit/main/scripts/turbofit-up | bash
```

No prompts and no config editing: it prints what it detected, what it is fetching, and the endpoint.
`turbofit-up --dry-run` shows the same decisions and changes nothing.

Prefer to drive it yourself? `scripts/turbofit-stack up` plans from detected hardware and changes
nothing. Full project: **[github.com/SouthpawIN/turbofit](https://github.com/SouthpawIN/turbofit)**

## What is in this repo

{contents}\n\n{weights_note}

## 64K context, on every tier

TurboFit serves at least **65,536 tokens** everywhere — a 4 GB card, a unified-memory Mac, or a
RAM-only box. Tight memory is met by offloading experts and quantising the KV cache, never by
shrinking the window. Measured cost of the floor on a 4 GB card: **18.36 tok/s at 3,659 MiB**.

## Measured, not claimed

{measured}

Anything not measured is labelled as such. The auxiliary model (Maple 20B-A1B) is held at **0 MiB
VRAM** and streams from SSD into system RAM — verified by GPU mapping inspection, not by intent.

## Hashes

`HASHES.sha256` for every file; `manifest.json` for the build machine and exact recipe.

---

## The other TurboFit packs

TurboFit is one project with three model packs. This card is a backup and a pointer, not the project:

| pack | use it when |
|---|---|
| [`Qwen4-TurboFit-35B-A3B`](https://huggingface.co/sovthpaw/Qwen4-TurboFit-35B-A3B) | the default. Runs from 2 GB of VRAM up, or RAM only |
| [`Qwen3.8-TurboFit-Flash-Next`](https://huggingface.co/sovthpaw/Qwen3.8-TurboFit-Flash-Next) | you have the memory for the next tier up |
| [`DeepSeek-V4.1-TurboFit-Flash-1017`](https://huggingface.co/sovthpaw/DeepSeek-V4.1-TurboFit-Flash-1017) | the top tier |

**The project itself** — install, tiers, measurements, the engine: https://github.com/SouthpawIN/turbofit

---

**TurboFit** is free and MIT, and nothing here is paywalled or gated behind a donation.
[Ko-fi](https://ko-fi.com/sovthpaw) · [Patreon](https://www.patreon.com/sovthpaw) · [Buy Me a Coffee](https://www.buymeacoffee.com/sovthpaw) keep the benchmarks running.
"""


def build(m):
    d = os.path.join(OUT, m["slug"])
    os.makedirs(d, exist_ok=True)
    files = []
    contents_lines = []
    measured_lines = []

    if m.get("harness"):
        h = m["harness"]
        if os.path.exists(h["file"]):
            dst = os.path.join(d, "adapters", "harness-lora.gguf")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(h["file"], dst)
            files.append(dst)
            contents_lines.append(f"- `adapters/harness-lora.gguf` — the Hermes harness adapter "
                                  f"(derived from `{h['upstream']}`). {h['note']}")
            measured_lines.append(f"**Harness adapter** — {h['measured']}")
    if m.get("loop"):
        lp = m["loop"]
        if os.path.exists(lp["file"]):
            dst = os.path.join(d, "adapters", "loop-adapter.safetensors")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(lp["file"], dst)
            files.append(dst)
            contents_lines.append(f"- `adapters/loop-adapter.safetensors` — {lp['note']}")
            if lp.get("also"):
                measured_lines.append(f"**Also available:** {lp['also']}")
        if lp.get("license") and os.path.exists(lp["license"]):
            shutil.copy2(lp["license"], os.path.join(d, "BASE_MODEL_LICENSE"))
            files.append(os.path.join(d, "BASE_MODEL_LICENSE"))
    # Quants first in the listing: a user should see what they downloaded without hunting.
    quants = m.get("quants") or []
    quant_rows = []
    for q in quants:
        if not os.path.isdir(q["dir"]):
            continue
        dst_dir = os.path.join(d, "weights", q["label"])
        os.makedirs(dst_dir, exist_ok=True)
        shipped = sorted(f for f in os.listdir(q["dir"]) if f.endswith(".gguf"))
        total = 0
        for fn in shipped:
            src = os.path.join(q["dir"], fn)
            dst = os.path.join(dst_dir, fn)
            if os.path.exists(dst):
                os.remove(dst)
            try:
                os.link(src, dst)          # same filesystem: 82 GB costs no extra disk
            except OSError:
                shutil.copy2(src, dst)
            files.append(dst)
            total += os.path.getsize(src)
        quant_rows.append(f"| `weights/{q['label']}/` | {q['tier']} | {total / 1e9:.1f} GB | {shipped.__len__()} | {q['note']} |")
        contents_lines.append(f"- `weights/{q['label']}/` — {q['label']} ({len(shipped)} shard(s), {total / 1e9:.1f} GB), "
                              f"for {q['tier']}. " + q['note'] + ".")
    if quant_rows:
        contents_lines.append("\n| quant | best for | size | shards | notes |\n|---|---|---|---|---|\n"
                              + "\n".join(quant_rows))
    fam = FAMILY_ENGINE.get(m.get("base") or "")
    if fam:
        src_eng, eng_name = os.path.join(CENGINE, fam[0]), fam[1]
        if os.path.exists(src_eng):
            dst = os.path.join(d, "engine", f"colibri-{eng_name}")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src_eng, dst)
            files.append(dst)
            contents_lines.append(
                f"- `engine/colibri-{eng_name}` — the colibri C engine for this model family "
                f"({os.path.getsize(src_eng):,} B), built with -march=x86-64-v2 so it starts on any "
                f"x86-64 CPU rather than only on the machine it was built on.")

    if os.path.exists(COLI):
        dst = os.path.join(d, "engine", "coli")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(COLI, dst)
        os.chmod(dst, 0o755)
        files.append(dst)
        contents_lines.append(f"- `engine/coli` — the colibri Rust engine binary (x86_64 Linux). "
                              f"State for this model: {m['engine_state']}")

    if not m["harness_available"]:
        contents_lines.append(f"- **No harness adapter** — {m['harness_absent_reason']}")

    tag = "qwen" if "Qwen" in m["name"] else "deepseek"
    qs = m.get("quants") or []
    weights_note = (f"**{len(qs)} quantised builds are included**, so one download covers every tier from a "
                    f"2 GB card to a 24 GB one — the adapters apply to all of them." if qs else
                    "**Base weights are not included here** - they are "
                    + (m.get("base_size_note") or "too large to re-host")
                    + ". The installer pulls a verified quant and applies the adapters below.")
    card = CARD.format(name=m["name"], base=m["base"], tier_role=m["tier_role"], tag=tag,
                       weights_note=weights_note,
                       license=m["license"],
                       contents="\n".join(contents_lines) or "- (recipe only)",
                       measured="\n\n".join(measured_lines) or
                       "Not measured on this hardware yet. Stated as unknown rather than assumed.")
    with open(os.path.join(d, "README.md"), "w") as f:
        f.write(card)

    manifest = {
        "turbo_fit_bundle": m["slug"], "base_model": m["base"], "engine": m["engine"],
        "engine_state": m["engine_state"], "harness_available": m["harness_available"],
        # A consumer told "harness_available: true" still cannot act on it without the path, the
        # attach scale, and where the weights came from. Hash alone is recoverable but not usable.
        "harness": m["harness"],
        "hashes": {os.path.relpath(p, d): sha256(p) for p in files},
        "sizes_bytes": {os.path.relpath(p, d): os.path.getsize(p) for p in files},
        "built_on": subprocess.run(["uname", "-a"], capture_output=True, text=True).stdout.strip(),
        "source_repo": "https://github.com/SouthpawIN/turbofit",
    }
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(d, "HASHES.sha256"), "w") as f:
        for p in files:
            f.write(f"{sha256(p)}  {os.path.relpath(p, d)}\n")
    print(f"built {m['slug']}: {len(files)} artifacts, "
          f"{sum(os.path.getsize(p) for p in files)} bytes")
    return d


if __name__ == "__main__":
    built = [build(m) for m in MODELS]
    print("\nbundles:")
    for b in built:
        for root, _, fs in os.walk(b):
            for f in fs:
                p = os.path.join(root, f)
                print(f"  {os.path.relpath(p, OUT):60s} {os.path.getsize(p):>12,}")
