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
import hashlib, json, os, shutil, subprocess, sys

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "Models", "publish")
COLI = os.path.join(HOME, "Projects", "SpeedyColibri", "target", "release", "coli")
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


MODELS = [
    {
        "slug": "TurboFit-Qwen4-35B-A3B",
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
        "engine_state": "Port assessed, not implemented: 5 of 9 blocks Qwen4 needs already exist in colibri under other names (MoE router, GQA, hyper-connections, DSA indexer, MTP). New work: Gated DeltaNet (30 of 40 layers), n-gram embedding, PLE. Expert bank is 10.1 GB at int2 / ~983 KB per expert / ~0.31 GB per cold token - which is what makes disk->RAM streaming viable on small boxes.",
        "license": "apache-2.0",
        "harness_available": True,
    },
    {
        "slug": "TurboFit-Qwen3.8-Flash-Next",
        "name": "Qwen3.8-Flash-Next",
        "base": "Qwen/Qwen3.8-Flash-Next",
        "tier_role": "Displaces Qwen4-35B-A3B at higher tiers, where the hardware can serve it. Never downgraded onto a tier that cannot.",
        "harness": None,
        "loop": None,
        "license": "apache-2.0",
        "engine": "strata",
        "engine_state": "Served on the strata lane. Third-party strata quants exist (e.g. Maximilian228/Qwen3.8-Flash-Next-NVFP4-Strata) - see the card for what is verified.",
        "harness_available": False,
        "harness_absent_reason": "harness-hub publishes harness adapters for Inkling-2-Mini, LFM2.5/LFM3, Qwen3.8-27B and Qwen4-35B-A3B (56 repos checked). There is no Flash-Next harness adapter upstream, so this bundle ships none rather than a placeholder. Training one is the fallback path: scripts/harness-adapter/train-harness-lora.py.",
    },
    {
        "slug": "TurboFit-DeepSeek-V4.1-Flash-1017",
        "name": "DeepSeek-V4.1-Flash-1017",
        "base": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "tier_role": "The top of the ladder: displaces Flash-Next only where the hardware can serve it.",
        "harness": None,
        "loop": None,
        "license": "mit",
        "engine": "strata",
        "engine_state": "Served on the strata lane where quantised builds exist (ISTA-DASLab and unsloth both publish GGUF).",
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

# TurboFit bundle: {name}

**This repo contains no base weights.** It is the TurboFit serving bundle for
[`{base}`](https://huggingface.co/{base}) — adapters, the Rust engine binary, and the exact recipe
that makes that base run on hardware from a 4 GB card down to a RAM-only machine. Get the base from
its own repo; everything here is additive and hash-verified.

## Where this model sits in TurboFit

{tier_role}

Every tier spends **VRAM *and* RAM together** — VRAM holds what fits, RAM holds the rest of the
expert bank, SSD holds what RAM cannot. RAM-only machines are a first-class rung, not an error.
Detection is not NVIDIA-only: Apple unified → NVIDIA → AMD (ROCm) → Vulkan (Intel Arc and others) →
plain CPU.

## What is in this repo

{contents}

## Serve it

```bash
# the whole decision for your machine - device, both budgets, rung, exact command - changes nothing
scripts/turbofit-stack plan
# bring up main + auxiliary (Maple 20B-A1B, streamed SSD->RAM, zero VRAM) and verify both
scripts/turbofit-stack up
```

Full project: https://github.com/SouthpawIN/turbofit

## Measured, not claimed

{measured}

Anything not measured on this page is labelled as such. The auxiliary model (Maple 20B-A1B) is
deliberately held at **0 MiB VRAM** and streams from SSD into system RAM — verified by GPU mapping
inspection and compute-apps absence, not by intent.

## Hashes

See `HASHES.sha256` in this repo, and `manifest.json` for the machine this bundle was built on.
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
    card = CARD.format(name=m["name"], base=m["base"], tier_role=m["tier_role"], tag=tag,
                       license=m["license"],
                       contents="\n".join(contents_lines) or "- (recipe only)",
                       measured="\n\n".join(measured_lines) or
                       "Not measured on this hardware yet. Stated as unknown rather than assumed.")
    with open(os.path.join(d, "README.md"), "w") as f:
        f.write(card)

    manifest = {
        "turbo_fit_bundle": m["slug"], "base_model": m["base"], "engine": m["engine"],
        "engine_state": m["engine_state"], "harness_available": m["harness_available"],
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
