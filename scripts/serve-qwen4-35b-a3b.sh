#!/usr/bin/env bash
# Serve Qwen4-35B-A3B through the right lane for THIS machine.
#
# TurboFit is device-agnostic: the lane is chosen from measured free VRAM, never assumed.
# Measured 2026-12-07 on one RTX 3090 (sm_86), CUDA 13.4, Qwen4-35B-A3B UD-IQ2_XXS:
#   resident-gguf  -ngl 999 --fit off                 11.3 GB  113.5 / 112.5 tok/s  (87-88% GPU)
#   stream-gguf    -ngl 999 --n-cpu-moe 12 --fit off    8.8 GB   46.5 / 43.1  tok/s  (33-40% GPU)
# Both figures are warm; the first request after idle is ~3x slower. Discard one prompt first.
#
# --fit off is NOT optional. llama.cpp's --fit on default silently caps VRAM and leaves
# layers on the CPU; the symptom is a slow model sitting on an idle GPU.
#
# Requires llama.cpp >= 5bc3f57 (qwen4exp architecture). Blackwell cards belong on lane
# resident-nvfp4 (qwengine) instead; see references/serve-lanes.json.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-$HOME/Models/storage/gguf/Qwen4-35B-A3B}"
QUANT="${QUANT:-UD-IQ2_XXS}"
PORT="${PORT:-8081}"
CTX="${CTX:-4096}"
LANE="${LANE:-auto}"
NCMOE="${NCMOE:-}"
GPU="${GPU:-}"
LLAMA_SERVER="${LLAMA_SERVER:-$HOME/Projects/llama.cpp-qwen4/build-cuda/bin/llama-server}"

if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
  echo "unified lane (Apple silicon): use mlx_lm.server; --n-cpu-moe does not apply" >&2
  exit 2
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "no nvidia-smi: cpu lane (-ngl 0). Capacity only, not interactive." >&2
  LANE="stream"; NCMOE="${NCMOE:-32}"
else
  # free GPU with the most free VRAM — never compete with a live service for a card
  GPU="${GPU:-$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')}"
  VRAM="${VRAM:-$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')}"
  [ "${VRAM:-0}" -gt 0 ] || { echo "no free VRAM on GPU $GPU" >&2; exit 1; }
  if [ "$LANE" = "auto" ]; then
    if   [ "$VRAM" -ge 12288 ]; then LANE="resident"; NCMOE="${NCMOE:-0}"
    elif [ "$VRAM" -ge 8192 ];  then LANE="stream";   NCMOE="${NCMOE:-12}"
    elif [ "$VRAM" -ge 6144 ];  then LANE="stream";   NCMOE="${NCMOE:-20}"
    else                             LANE="stream";   NCMOE="${NCMOE:-30}"
    fi
  fi
fi
NCMOE="${NCMOE:-0}"

shard="$MODEL_DIR/$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf"
echo "lane=$LANE gpu=${GPU:-cpu} n_cpu_moe=$NCMOE ctx=$CTX port=$PORT" >&2
[ -x "$LLAMA_SERVER" ] || { echo "missing llama-server: $LLAMA_SERVER" >&2; exit 1; }
[ -f "$shard" ] || { echo "missing weights: $shard" >&2
  echo "fetch: hf download unsloth/Qwen4-35B-A3B-GGUF --include '$QUANT/*' --local-dir $MODEL_DIR" >&2
  exit 1; }

echo "lane=$LANE gpu=${GPU:-cpu} n_cpu_moe=$NCMOE ctx=$CTX port=$PORT" >&2

args=(-m "$shard" -c "$CTX" -ngl 999 --fit off --host 127.0.0.1 --port "$PORT" -np 1
      --jinja --no-reasoning-preserve)
if [ "$NCMOE" -gt 0 ]; then
  # stream lane: experts page from page cache; mlock keeps the file resident in RAM after
  # the first pass instead of re-reading it from disk.
  args+=(--n-cpu-moe "$NCMOE" --mlock)
fi

exec env CUDA_VISIBLE_DEVICES="${GPU:-0}" "$LLAMA_SERVER" "${args[@]}"
