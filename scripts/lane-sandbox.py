#!/usr/bin/env python3
"""Measure Qwen4-35B-A3B across hardware tiers on one machine.

TurboFit has to serve 8 GB laptops and 48 GB workstations from one codebase, so the
tier numbers have to be *measured*, not extrapolated. This harness emulates a VRAM
ceiling by controlling how many MoE layers stay on the CPU (`--n-cpu-moe`), then
records the three numbers a lane actually needs:

  * steady-state VRAM  (does this tier fit?)
  * decode / prefill tok/s  (is it usable?)
  * KV cache cost per token  (what breaks when context grows?)

KV is derived from a context sweep at a fixed offload: (vram(ctx_hi) - vram(ctx_lo))
/ (ctx_hi - ctx_lo). This model uses hybrid attention — 30 Gated DeltaNet layers with a
constant-size state and only 10 full/sparse-attention layers whose KV grows — so the
per-token cost is far below a dense 40-layer model. Never assume; measure.

Usage:
  python3 scripts/lane-sandbox.py --model <shard1.gguf> --out results.json \
      --runs tier6g:4096:30 tier8g:4096:12 resident:4096:0 kv_lo:512:0 kv_hi:32768:0

  name:ctx:n_cpu_moe

Every run is one server start, so budget ~90 s each. Exit code 0 always; failures are
recorded in the JSON so a partial sweep is still evidence.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

PROMPT = "Count from 1 to 60, one number per line."
MAX_TOKENS = 200


def sh(cmd: list[str], timeout: int = 30) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ""


def gpu_vram_mib(index: int) -> int | None:
    out = sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(index)])
    try:
        return int(out.splitlines()[0])
    except Exception:
        return None


def gpu_util(index: int) -> int | None:
    out = sh(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-i", str(index)])
    try:
        return int(out.splitlines()[0])
    except Exception:
        return None


def wait_health(port: int, deadline_s: int = 240) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    end = time.time() + deadline_s
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def complete(port: int) -> dict:
    body = json.dumps({
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read().decode())


def run_one(binary: str, model: str, gpu: int, port: int, ctx: int, ncmoe: int) -> dict:
    args = [binary, "-m", model, "-c", str(ctx), "-ngl", "999", "--fit", "off",
            "--host", "127.0.0.1", "--port", str(port), "-np", "1", "--jinja"]
    if ncmoe > 0:
        # No --mlock: llama-server in this build rejects it ("invalid argument"), and
        # the stream lane wants the OS free to reclaim expert pages under pressure anyway.
        args += ["--n-cpu-moe", str(ncmoe)]

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    t0 = time.time()
    proc = subprocess.Popen(args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    rec: dict = {"ctx": ctx, "n_cpu_moe": ncmoe}
    try:
        if not wait_health(port):
            err = ""
            try:
                proc.kill()
                err = (proc.stderr.read() if proc.stderr else "") or ""
                err = err[-400:]
            except Exception:
                pass
            rec.update(status="failed", error=err or "health timeout")
            return rec
        rec["load_s"] = round(time.time() - t0, 1)
        rec["vram_idle_mib"] = gpu_vram_mib(gpu)

        complete(port)                       # discard: first request after idle is cold
        peak = gpu_vram_mib(gpu) or 0
        t = complete(port)
        peak = max(peak, gpu_vram_mib(gpu) or 0)
        timings = t.get("timings", {})
        rec.update(
            status="ok",
            vram_peak_mib=peak,
            decode_tps=round(timings.get("predicted_per_second", 0), 2),
            prefill_tps=round(timings.get("prompt_per_second", 0), 2),
            tokens=t.get("usage", {}).get("completion_tokens"),
            gpu_util_pct=gpu_util(gpu),
        )
    finally:
        try:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
        time.sleep(3)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="lane-sandbox.json")
    ap.add_argument("--binary", default=os.path.expanduser("~/Projects/llama.cpp-qwen4/build-cuda/bin/llama-server"))
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--port", type=int, default=8087)
    ap.add_argument("--runs", nargs="+", required=True, help="name:ctx:n_cpu_moe")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        print(f"missing model: {args.model}", file=sys.stderr)
        return 1

    results: list[dict] = []
    for spec in args.runs:
        name, ctx, ncmoe = spec.split(":")
        print(f"[{name}] ctx={ctx} ncmoe={ncmoe} ...", flush=True)
        rec = run_one(args.binary, args.model, args.gpu, args.port, int(ctx), int(ncmoe))
        rec["name"] = name
        results.append(rec)
        print(f"[{name}] {json.dumps(rec)}", flush=True)

    # KV cost per token from any two successful runs at the same offload setting
    kv = []
    ok = [r for r in results if r.get("status") == "ok" and r.get("vram_idle_mib")]
    for a in ok:
        for b in ok:
            if a is b or a["n_cpu_moe"] != b["n_cpu_moe"] or a["ctx"] >= b["ctx"]:
                continue
            mib_per_token = (b["vram_idle_mib"] - a["vram_idle_mib"]) / (b["ctx"] - a["ctx"])
            kv.append({
                "n_cpu_moe": a["n_cpu_moe"],
                "ctx_lo": a["ctx"], "ctx_hi": b["ctx"],
                "kib_per_token": round(mib_per_token * 1024, 2),
                "for_32k_gib": round(mib_per_token * 32768 / 1024, 2),
                "for_128k_gib": round(mib_per_token * 131072 / 1024, 2),
            })

    payload = {
        "model": os.path.basename(args.model),
        "gpu": args.gpu,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "runs": results,
        "kv_estimates": kv,
        "method": "vram_idle difference across a context sweep at fixed --n-cpu-moe",
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nwrote {args.out}")
    if kv:
        for k in kv:
            print(f"KV @ ncmoe={k['n_cpu_moe']}: {k['kib_per_token']} KiB/token "
                  f"-> {k['for_32k_gib']} GiB @32k, {k['for_128k_gib']} GiB @128k")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
