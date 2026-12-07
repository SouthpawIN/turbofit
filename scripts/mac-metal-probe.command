#!/bin/bash
# tf-capability.command — TurboFit probe for the Mac.
#
# Stage 1 (always): report ONLY what is already on this machine. No downloads, no installs.
# Stage 2 (only if a Qwen4 GGUF is already present): measure it, because that is the number the
#         Metal row needs. Never fetches a 28 GB artifact on its own.
#
# Right-click -> Open if Gatekeeper complains. Writes RESULT-tf.txt beside itself; Syncthing
# carries it back to omarchy.
#
# Merged from two drafts so there is one artifact, not two: this file keeps the macOS specifics
# (otool Metal link, brew cellar, lsof) and adds the offload sweep, the MTP arm and a free-port
# check. Replaces scripts/mac-metal-probe.sh; that script no longer exists separately.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
RESULT="$HERE/RESULT-tf.txt"
gib() { awk -v b="$1" 'BEGIN{printf "%.1f", b/1073741824}'; }
free_port() { local p; for p in 8081 8082 8083 8084 8085 8091; do lsof -nP -iTCP:"$p" -sTCP:LISTEN >/dev/null 2>&1 || { echo "$p"; return; }; done; echo ""; }

{
  echo "=== STAGE 1: capability (nothing downloaded, nothing started) ==="
  echo "host: $(hostname)"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "macos: $(sw_vers -productVersion 2>&1)  arch: $(uname -m)"
  echo "hw.memsize: $(sysctl -n hw.memsize 2>&1)  = $(gib "$(sysctl -n hw.memsize 2>/dev/null || echo 0)") GiB"
  echo "machdep.cpu.brand_string: $(sysctl -n machdep.cpu.brand_string 2>&1)"
  echo "metal_device: $(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Chipset Model/{print $2; exit}')"
  echo "--- binaries ---"
  for c in llama-server llama-cli llama-bench; do
    p="$(command -v "$c" 2>/dev/null || true)"
    echo "$c: ${p:-not on PATH}"
  done
  echo "brew_cellar_llama.cpp: $(ls -d /opt/homebrew/Cellar/llama.cpp/* /usr/local/Cellar/llama.cpp/* 2>/dev/null | tr '\n' ' ' || true)"
  echo "--- llama-server --version ---"
  command -v llama-server >/dev/null 2>&1 && llama-server --version 2>&1 | head -6 || echo "(llama-server not installed)"
  echo "--- metal in build? ---"
  command -v llama-server >/dev/null 2>&1 && { otool -L "$(command -v llama-server)" 2>/dev/null | grep -i -m2 -E "metal|Metal" || echo "no Metal.framework link found"; } || echo "(n/a)"
  echo "--- speculative decoding available? ---"
  command -v llama-server >/dev/null 2>&1 && { llama-server --help 2>&1 | grep -qi "spec-type" && echo "spec-type: present (draft-mtp / draft-dflash2 possible)" || echo "spec-type: ABSENT (older build)"; }
  echo "--- disk ---"
  df -h / | tail -1
  echo "--- existing Qwen4-35B-A3B GGUF (no download) ---"
  find "$HOME" -maxdepth 6 -iname '*qwen4*35b*a3b*.gguf' 2>/dev/null | head -5
  echo "(end of gguf search)"
  echo "--- existing MTP draft head (no download) ---"
  find "$HOME" -maxdepth 6 -iname '*mtp*.gguf' 2>/dev/null | head -3
  echo "(end of mtp search)"

  M="$(find "$HOME" -maxdepth 6 -iname '*qwen4*35b*a3b*.gguf' 2>/dev/null | grep -viE 'mtp|dflash' | grep -vE -- '-0000[2-9]-of-' | head -1)"
  D="$(find "$HOME" -maxdepth 6 -iname '*mtp*.gguf' 2>/dev/null | head -1)"
  LL="$(command -v llama-server 2>/dev/null || true)"

  echo
  if [ -z "$M" ] || [ -z "$LL" ]; then
    WHY=""
    [ -z "$M" ] && WHY="no Qwen4 GGUF present"
    [ -z "$LL" ] && WHY="${WHY:+$WHY; }llama-server not installed"
    echo "=== STAGE 2: skipped — $WHY ==="
    echo "Nothing was run. Free disk above is the input to the download decision."
  else
    echo "=== STAGE 2: measuring $M ($(du -h "$M" | cut -f1)) ==="
    for MC in 8 16 32; do
      PORT="$(free_port)"
      [ -n "$PORT" ] || { echo "mc=$MC: no free port, stopping"; break; }
      "$LL" -m "$M" -ngl 999 --fit off -c 4096 --n-cpu-moe "$MC" \
            -ot "per_layer_token_embd\.weight=CPU" --host 127.0.0.1 --port "$PORT" --jinja \
            > "/tmp/tf_mc$MC.log" 2>&1 &
      SRV=$!
      H=000
      for _ in $(seq 1 40); do sleep 5; H=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health"); [ "$H" = "200" ] && break; done
      if [ "$H" != "200" ]; then
        echo "mc=$MC: FAILED to start (health=$H) $(grep -m1 -iE 'error|failed|what' "/tmp/tf_mc$MC.log" | cut -c1-160)"
        kill -9 "$SRV" 2>/dev/null; continue
      fi
      python3 - "$PORT" "$MC" 2>/dev/null <<'PY' || echo "mc=$MC: request failed"
import json,sys,urllib.request
port,mc=sys.argv[1],sys.argv[2]
body=json.dumps({"messages":[{"role":"user","content":"Explain in one paragraph why speculative decoding speeds up autoregressive generation, then give a Python function that merges two sorted lists."}],"max_tokens":200,"temperature":0,"top_k":1,"stream":False}).encode()
t=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",body,{"Content-Type":"application/json"}),timeout=900)).get("timings",{})
print(f"mc={mc}: decode {t.get('predicted_per_second',0):.2f} tok/s | prefill {t.get('prompt_per_second',0):.2f} | tokens {t.get('predicted_n')}")
PY
      kill -9 "$SRV" 2>/dev/null
      for _ in $(seq 1 10); do lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || break; sleep 1; done
    done

    if [ -n "$D" ]; then
      PORT="$(free_port)"
      if [ -n "$PORT" ]; then
        echo "--- MTP depth 1 (matched head: $D) ---"
        "$LL" -m "$M" -md "$D" --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-n-min 1 \
              -ngl 999 --fit off -c 4096 --n-cpu-moe 8 \
              -ot "per_layer_token_embd\.weight=CPU" --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
              -np 1 --host 127.0.0.1 --port "$PORT" --jinja > /tmp/tf_mtp.log 2>&1 &
        SRV=$!
        H=000
        for _ in $(seq 1 40); do sleep 5; H=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health"); [ "$H" = "200" ] && break; done
        if [ "$H" = "200" ]; then
          python3 - "$PORT" 2>/dev/null <<'PY' || echo "mtp: request failed"
import json,sys,urllib.request
port=sys.argv[1]
body=json.dumps({"messages":[{"role":"user","content":"Explain in one paragraph why speculative decoding speeds up autoregressive generation, then give a Python function that merges two sorted lists."}],"max_tokens":200,"temperature":0,"top_k":1,"stream":False}).encode()
t=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",body,{"Content-Type":"application/json"}),timeout=900)).get("timings",{})
print(f"mtp-n1: decode {t.get('predicted_per_second',0):.2f} tok/s | tokens {t.get('predicted_n')}")
PY
          sleep 3; echo "mtp acceptance: $(grep -oE 'draft acceptance = [0-9.]+' /tmp/tf_mtp.log | tail -1)"
        else
          echo "mtp: FAILED to start (health=$H)"
        fi
        kill -9 "$SRV" 2>/dev/null
      fi
    else
      echo "--- MTP arm skipped: no MTP head on this machine ---"
    fi
  fi
} > "$RESULT" 2>&1

cat "$RESULT"
echo
echo "RESULT-tf.txt written beside this script — it syncs back to omarchy on its own."
