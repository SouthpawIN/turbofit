#!/usr/bin/env bash
# Serve Qwen4-35B-A3B fully on one GPU — the config that actually reaches ~110 tok/s.
#
# Measured 2026-12-07 on dual RTX 3090 (Ampere sm_86), CUDA 13.4:
#   UD-IQ2_XXS, -c 4096, --fit off  ->  110.6 / 109.1 tok/s decode, 90 % GPU util, 11.3 GB VRAM
#   same file with llama.cpp's default --fit on  ->  16.3 tok/s, 0-18 % GPU util
#
# --fit off is NOT optional. Newer llama.cpp auto-caps VRAM and silently leaves layers
# on the CPU; the symptom is a slow model with an idle GPU.
#
# Requires a llama.cpp build that knows the qwen4exp architecture (>= 5bc3f57). Every
# runtime Turbofit shipped before that fails with "unknown model architecture: 'qwen4exp'".
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-$HOME/Models/storage/gguf/Qwen4-35B-A3B}"
QUANT="${QUANT:-UD-IQ2_XXS}"
GPU="${GPU:-1}"                       # GPU 0 is held by the live strata service
PORT="${PORT:-8081}"
CTX="${CTX:-4096}"
LLAMA_SERVER="${LLAMA_SERVER:-$HOME/Projects/llama.cpp-qwen4/build-cuda/bin/llama-server}"

shard="$MODEL_DIR/$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf"
[ -x "$LLAMA_SERVER" ] || { echo "missing llama-server: $LLAMA_SERVER" >&2; exit 1; }
[ -f "$shard" ] || { echo "missing weights: $shard" >&2
  echo "fetch: hf download unsloth/Qwen4-35B-A3B-GGUF --include '$QUANT/*' --local-dir $MODEL_DIR" >&2
  exit 1; }

exec env CUDA_VISIBLE_DEVICES="$GPU" "$LLAMA_SERVER" \
  -m "$shard" \
  -c "$CTX" -ngl 999 --fit off \
  --host 127.0.0.1 --port "$PORT" -np 1 \
  --jinja --no-reasoning-preserve
