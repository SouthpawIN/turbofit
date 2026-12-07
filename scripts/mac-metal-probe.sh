#!/usr/bin/env bash
# mac-metal-probe — answer "how fast is Qwen4 on Apple Metal" without guessing.
#
# Runs on macOS. Reads the machine first (tier 0), then runs the model only if a GGUF is already
# present. It never downloads: a 28 GB artifact is a decision, not a side effect.
#
#   bash mac-metal-probe.sh            # capability + run if a model exists
#   QWEN4=/path/to/model.gguf bash mac-metal-probe.sh
#
# Writes ~/turbofit-metal-probe.json so the result can be copied back verbatim.
set -uo pipefail
OUT="$HOME/turbofit-metal-probe.json"
say() { printf '%s\n' "$*"; }

say "== machine =="
say "macOS      : $(sw_vers -productVersion 2>/dev/null) ($(uname -m))"
say "RAM        : $(sysctl -n hw.memsize 2>/dev/null | awk '{printf "%.1f GiB", $1/1073741824}')"
say "CPU        : $(sysctl -n machdep.cpu.brand_string 2>/dev/null || sysctl -n hw.model)"
say "GPU        : $(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Chipset Model/{print $2; exit}')"
say "free disk  : $(df -h "$HOME" | awk 'NR==2{print $4}')"

say
say "== llama.cpp =="
LL=$(command -v llama-server 2>/dev/null)
if [ -z "$LL" ]; then
  for c in /opt/homebrew/bin/llama-server /usr/local/bin/llama-server "$HOME"/Projects/llama.cpp*/build/bin/llama-server; do
    [ -x "$c" ] && { LL="$c"; break; }
  done
fi
if [ -z "$LL" ]; then
  say "llama-server: NOT FOUND (install: brew install llama.cpp)"
else
  say "llama-server: $LL"
  say "version     : $("$LL" --version 2>&1 | head -1)"
  "$LL" --help 2>&1 | grep -qi "spec-type" && say "spec-types  : yes (draft-mtp available)" || say "spec-types  : no"
fi

say
say "== model =="
M="${QWEN4:-}"
if [ -z "$M" ]; then
  M=$(find "$HOME/Models" "$HOME/.cache" -maxdepth 4 -iname "*Qwen4-35B-A3B*.gguf" 2>/dev/null | head -1)
fi
if [ -z "$M" ]; then
  say "Qwen4 GGUF  : NOT PRESENT - not downloading without an explicit decision"
  say "result      : capability only"
  printf '{"stage":"capability_only","llama_server":"%s"}\n' "$LL" > "$OUT"
  say "wrote $OUT"
  exit 0
fi
say "Qwen4 GGUF  : $M ($(du -h "$M" | cut -f1))"

say
say "== offload sweep (-ngl 999 --fit off, PLE off the GPU) =="
PORT=8231
for MC in 8 16 32; do
  [ -n "$(lsof -ti tcp:$PORT 2>/dev/null)" ] && { say "port $PORT busy - aborting"; exit 1; }
  "$LL" -m "$M" -ngl 999 --fit off -c 4096 --n-cpu-moe "$MC" \
        -ot "per_layer_token_embd\.weight=CPU" \
        --host 127.0.0.1 --port "$PORT" --jinja > "/tmp/mac_mc$MC.log" 2>&1 &
  SRV=$!
  H=000
  for _ in $(seq 1 40); do sleep 5; H=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health"); [ "$H" = "200" ] && break; done
  if [ "$H" != "200" ]; then
    say "mc=$MC: FAILED to start (health=$H) - $(grep -m1 -iE 'error|failed' "/tmp/mac_mc$MC.log")"
    kill -9 $SRV 2>/dev/null; continue
  fi
  python3 - "$PORT" "$MC" 2>/dev/null <<'PY' || say "mc=$MC: benchmark failed"
import json,sys,urllib.request
port,mc=sys.argv[1],sys.argv[2]
body=json.dumps({"messages":[{"role":"user","content":"Explain in one paragraph why speculative decoding speeds up autoregressive generation, then give a Python function that merges two sorted lists."}],"max_tokens":200,"temperature":0,"top_k":1,"stream":False}).encode()
t=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",body,{"Content-Type":"application/json"}),timeout=900)).get("timings",{})
print(f"mc={mc}: decode {t.get('predicted_per_second',0):.2f} tok/s | prefill {t.get('prompt_per_second',0):.2f} | tokens {t.get('predicted_n')}")
PY
  grep -m1 -oE "n_gpu_layers|Metal" "/tmp/mac_mc$MC.log" >/dev/null 2>&1
  kill -9 $SRV 2>/dev/null
  for _ in $(seq 1 10); do [ -z "$(lsof -ti tcp:$PORT 2>/dev/null)" ] && break; sleep 1; done
done

python3 - "$OUT" <<'PY'
import json,os,subprocess,sys
out=sys.argv[1]
d={"stage":"ran","ram_gib":round(int(subprocess.run(["sysctl","-n","hw.memsize"],capture_output=True,text=True).stdout.strip() or 0)/1073741824,1)}
json.dump(d,open(out,"w"),indent=2); print("wrote",out)
PY
