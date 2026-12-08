# External swarm evidence — DGX Spark (GB10, 128 GB), Qwen4-35B-A3B: TurboFit bundle vs vLLM NVFP4

Measured 2026-12-07/08 on one DGX Spark. The goal was a coding-agent swarm: 8-16 parallel sessions, each with
256K (262,144-token) context. We compared the TurboFit bundle (`sovthpaw/Qwen4-TurboFit-35B-A3B`) with the vLLM
NVFP4 recipe in `runtime-profiles/vllm-qwen4-35b-a3b-nvfp4-dgx-spark.yaml`. Both are Qwen4-35B-A3B at about
4 bits, and both ran on the same box, the same harness and the same prompts.

**Result:** quality is a tie. With 8-16 agents the vLLM NVFP4 recipe is 1.3-1.8x faster at decode and 3-6x faster
at finishing whole agent jobs, mainly because it reads long prompts about 4x faster. For multi-agent serving on a
128 GB unified-memory box, TurboFit should recommend the vLLM profile over the llama.cpp bundle.

## Setups

**vLLM NVFP4 (recommended):**
- Model: `HisyamN/Qwen4-35B-A3B-NVFP4@a240cd47`.
- Engine: `vllm/vllm-openai@sha256:d835af2c…`.
- Flags: LowKey88 DGX Spark `start.sh` @ f79e760 defaults: native MTP, dynamic (k=2 at 1-4 streams, k=1 at 5-16);
  FP8 KV; prefix caching; async scheduling depth 3; 8192-token prefill chunks; Engram offloaded to SSD; 16 seqs x
  262,144.
- Full args are in the runtime profile.

**TurboFit (tested as shipped):**
- Bundle: `sovthpaw/Qwen4-TurboFit-35B-A3B@dacadc73`, all files sha256-checked against `HASHES.sha256`.
- Weights and adapter: `weights/UD-Q4_K_M` (2 parts), plus `adapters/harness-lora.gguf` where noted.
- Engine: llama.cpp `e07f2c6c` (CUDA, `-DCMAKE_CUDA_ARCHITECTURES=121`).
- Serve command:

```
llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -ngl 99 --split-mode none \
  --parallel 8 -c 2097152 -ctk q8_0 -ctv q8_0 -fa on --cache-reuse 256 --jinja \
  -b 2048 -ub 512 --threads 20 --spec-type draft-mtp --spec-draft-n-max 1 [--lora harness-lora.gguf]
```

- The 16-agent run used `--parallel 16 -c 4194304`.
- Every slot gets the full 262,144 tokens (`n_ctx_slot=262144`, `kv_unified=false`).

## Table 1 — Quality

**What:**
- 164 HumanEval problems, executed in a network-less sandbox.
- 250 GSM8K problems (seed 7).
- Both suites run twice at 8 in parallel, with sampling at the server defaults.
- 40 multi-step agent tasks (coding, data and tool use) at 8 in parallel.
- 3 codes hidden in a 191,730-token document.

| Test | vLLM NVFP4 | TurboFit + harness LoRA | TurboFit, no LoRA |
|---|---|---|---|
| HumanEval (164), run 1 / run 2 | 149 / 149 (90.9%) | 149 / 153 (90.9 / 93.3%) | 152 / 150 (92.7 / 91.5%) |
| GSM8K (250), run 1 / run 2 | 239 / 244 (95.6 / 97.6%) | 247 / 246 (98.8 / 98.4%) | 246 / 243 (98.4 / 97.2%) |
| 40 agent tasks | 38/40; 39/40 on the live re-run | 39/40 | 40/40 |
| 191K hidden codes | 3/3 | 3/3 | 3/3 (not re-run) |

The gaps are 1-4 questions, within run-to-run spread.

## Table 2 — Speed, 1 and 8 agents

**What:** CALM coding-agent latency-monitor workloads ([tonyd2wild/2Wild-Coding-Agent-Latency-Monitor](https://github.com/tonyd2wild/2Wild-Coding-Agent-Latency-Monitor) @ 5c9dda1).
- "Total speed" is the aggregate output tok/s across all users.
- A job is a multi-turn tool session, using CALM's Standard (~12K-token prompt) and Heavy (~46K) profiles.
- Job times are the median felt end-to-end time.

| Test | vLLM NVFP4 | TurboFit + LoRA |
|---|---|---|
| 1 agent, decode | 78.8 tok/s | 71.1 tok/s |
| 8 agents, total | 297.4 tok/s | 223.2 tok/s |
| 8 agents, coding total | 253.1 tok/s | 143.7 tok/s |
| 8 agents, time to first token (median) | 0.28-0.34 s | ~1.3 s |
| Read a 191,730-token prompt | 32.8 s | 142.2 s |
| 40 agent tasks at 8 parallel, wall | 139.8-158.5 s | 235.5 s |
| 8 Standard jobs (~12K) | 43.1 s | 138.3 s |
| 8 Heavy jobs (~46K) | 48.9 s | 248.5 s |

## Table 3 — 16 agents (swarm)

| Test | vLLM NVFP4 | TurboFit + LoRA, `--parallel 16` |
|---|---|---|
| 16 x 256K fits? | yes: KV pool 4,633,672 tokens = 17.68 sessions | yes: 16 fixed slots |
| 16 agents, total | 425.0 tok/s | 241.2 tok/s |
| 16 agents, coding total | 370.8 tok/s | 168.1 tok/s |
| 16 agents, time to first token (median) | ~0.5 s | ~3.8-4.5 s |
| 16 Standard jobs | 57.5 s | 227.8 s |
| 16 Heavy jobs | 66.8 s, 0 failures | 421.1 s, 1 empty turn |
| 16 x ~100K unique prompts at once | 0 errors, 0 preemptions, 5,454 tok/s prefill | not run |

## Harness LoRA

On the 40 agent tasks, the LoRA cut output tokens by 10% (30,279 vs 33,669). Wall time was unchanged (235.5 vs
238.8 s), and quality was unchanged (Table 1). That supports the bundle's "fewer words" claim, at a smaller
size than the 55% in the card, and with no speed gain at swarm scale.

## Why the gap

- Decode on Spark is bandwidth-bound (~273 GB/s), so single-stream speed is close (79 vs 71 tok/s).
- The difference is batching and prefill. vLLM's chunked prefill and continuous batching keep 16 sessions moving.
- llama.cpp's per-slot prefill (`-b 2048 -ub 512`) reads 191K tokens about 4x slower, and time to first token grows
  with every busy slot.
- Raising llama.cpp batch to `-b 4096 -ub 2048` on a comparable GGUF (ISTA-DASLab IQ3_XXS) did not move prefill
  on this box: 129.3 s vs 129.1 s.

## Suggested change for TurboFit

On machines with 128 GB or more where `parallel >= 4` is requested, recommend the vLLM NVFP4 profile. Keep the
llama.cpp bundle as the small-machine and single-user default, which matches its 64K design target.

## Caveats

- One box and one night, with server-default sampling. Quality numbers come from 2 runs, so treat ±2 points as noise.
- The NVFP4 checkpoint is a community quant. Against BF16 on the same harness it keeps 98.1% (HumanEval) and 98.2%
  (GSM8K) of the scores. If those ~2 points matter, the official FP8 checkpoint with the same flags fits 15.25 x 256K.
- The TurboFit 16-slot run had one empty response in the Heavy profile. The no-LoRA arm was run at 8 slots only.

## Evidence

- `research/qwen4-35b-a3b-dgx-spark-20261207.jsonl` (49 rows, generated from the raw run files).
- Raw per-question logs are available on request.
