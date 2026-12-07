#!/usr/bin/env bash
# turbofit-probe — vendor-agnostic memory and accelerator probing.
#
# The whole point of TurboFit is that it runs on Macs, AMD, Windows, Linux, NVIDIA, Intel and
# plain CPUs. So nothing here may assume nvidia-smi exists. Each probe degrades to a stated
# "unknown" instead of failing the run.
#
# Two budgets are ALWAYS reported, because a GPU user still has RAM:
#     TV_VRAM_MIB / TV_VRAM_SRC   what the accelerator can address (-1 = unknown)
#     TV_RAM_TOTAL_MIB / TV_RAM_AVAIL_MIB / TV_RAM_SRC
# and on unified-memory machines (Apple silicon) TV_UNIFIED=1, because there the VRAM budget IS a
# slice of RAM and adding the two together would double-count it.
#
# Overrides for testing a lane you do not own:
#     TV_FORCE_VENDOR=cpu|amd|apple|nvidia|windows
#     TV_FORCE_VRAM_MIB=8192   TV_FORCE_RAM_MIB=32768

tv_probe_accel() {
  TV_VENDOR="${TV_FORCE_VENDOR:-unknown}"; TV_ENGINE=cpu; TV_VRAM_MIB=-1; TV_VRAM_SRC=none; TV_UNIFIED=0
  local os; os=$(uname -s 2>/dev/null || echo unknown)

  # --- unified memory first: on Apple silicon the accelerator shares system RAM ----------
  if [ "${TV_FORCE_VENDOR:-}" = "apple" ] || { [ "$TV_VENDOR" = "unknown" ] && { [ "$os" = "Darwin" ] || command -v system_profiler >/dev/null 2>&1; }; }; then
    TV_VENDOR=apple; TV_ENGINE=metal; TV_UNIFIED=1; TV_VRAM_SRC=unified
    TV_VRAM_MIB=-1   # resolved from RAM below - never added to it
    return 0
  fi

  # --- NVIDIA ---------------------------------------------------------------------------
  if [ "${TV_FORCE_VENDOR:-nvidia}" = "nvidia" ] && command -v nvidia-smi >/dev/null 2>&1; then
    local v; v=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END{print s+0}')
    if [ "${v:-0}" -gt 0 ]; then TV_VENDOR=nvidia; TV_ENGINE=cuda; TV_VRAM_MIB=$v; TV_VRAM_SRC=nvidia-smi; return 0; fi
  fi

  # --- AMD: rocm-smi first, then amd-smi (newer), then a Vulkan fallback -----------------
  if [ "${TV_FORCE_VENDOR:-amd}" = "amd" ]; then
    if command -v rocm-smi >/dev/null 2>&1; then
      local v; v=$(rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, 'NR>1 && $2 ~ /[0-9]/ {s+=$2} END{printf "%d", s/1024/1024}')
      [ "${v:-0}" -gt 0 ] && { TV_VENDOR=amd; TV_ENGINE=rocm; TV_VRAM_MIB=$v; TV_VRAM_SRC=rocm-smi; return 0; }
    fi
    if command -v amd-smi >/dev/null 2>&1; then
      local v; v=$(amd-smi metric -vram 2>/dev/null | awk '/TOTAL/{gsub(/[^0-9]/,"",$2); s+=$2} END{printf "%d", s/1024/1024}')
      [ "${v:-0}" -gt 0 ] && { TV_VENDOR=amd; TV_ENGINE=rocm; TV_VRAM_MIB=$v; TV_VRAM_SRC=amd-smi; return 0; }
    fi
    if command -v vulkaninfo >/dev/null 2>&1; then
      # Vulkan works on all three vendors, so it is the portable fallback, not an AMD-only path.
      local v; v=$(vulkaninfo --summary 2>/dev/null | awk -F'= ' '/deviceMemory|heapSize/ {gsub(/[^0-9]/,"",$2); if ($2+0>m) m=$2+0} END{printf "%d", m/1024/1024}')
      [ "${v:-0}" -gt 0 ] && { TV_VENDOR=amd; TV_ENGINE=vulkan; TV_VRAM_MIB=$v; TV_VRAM_SRC=vulkaninfo; return 0; }
    fi
  fi

  # --- generic Vulkan (Intel Arc, anyone else with a Vulkan driver) ----------------------
  if [ "${TV_VENDOR}" = "unknown" ] && command -v vulkaninfo >/dev/null 2>&1 && [ -z "${TV_FORCE_VENDOR:-}" ]; then
    local v; v=$(vulkaninfo --summary 2>/dev/null | awk -F'= ' '/deviceMemory|heapSize/ {gsub(/[^0-9]/,"",$2); if ($2+0>m) m=$2+0} END{printf "%d", m/1024/1024}')
    [ "${v:-0}" -gt 0 ] && { TV_VENDOR=intel; TV_ENGINE=vulkan; TV_VRAM_MIB=$v; TV_VRAM_SRC=vulkaninfo; return 0; }
  fi

  # --- CPU only: not a failure. This is a supported rung. -------------------------------
  if [ -n "${TV_FORCE_VENDOR:-}" ] && [ "${TV_FORCE_VENDOR}" != "cpu" ]; then
    TV_VENDOR="$TV_FORCE_VENDOR"
    case "$TV_VENDOR" in
      nvidia) TV_ENGINE=cuda;;
      amd)    TV_ENGINE=rocm;;     # rocm when tools exist, otherwise llama.cpp's Vulkan build
      apple)  TV_ENGINE=metal;;
      *)      TV_ENGINE=vulkan;;
    esac
    TV_VRAM_MIB=0; TV_VRAM_SRC=forced-no-tool; return 0
  fi
  TV_VENDOR=cpu; TV_ENGINE=cpu; TV_VRAM_MIB=0; TV_VRAM_SRC=none
}

tv_probe_ram() {
  TV_RAM_TOTAL_MIB=0; TV_RAM_AVAIL_MIB=0
  if [ -n "${TV_FORCE_RAM_MIB:-}" ]; then
    TV_RAM_TOTAL_MIB="$TV_FORCE_RAM_MIB"; TV_RAM_AVAIL_MIB="$TV_FORCE_RAM_MIB"; TV_RAM_SRC=forced; return 0
  fi
  if [ -r /proc/meminfo ]; then
    TV_RAM_TOTAL_MIB=$(awk '/MemTotal/{printf "%d", $2/1024}' /proc/meminfo)
    TV_RAM_AVAIL_MIB=$(awk '/MemAvailable/{printf "%d", $2/1024}' /proc/meminfo)
    TV_RAM_SRC=/proc/meminfo
  elif command -v sysctl >/dev/null 2>&1; then
    local b; b=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
    TV_RAM_TOTAL_MIB=$(( b / 1024 / 1024 ))
    # macOS has no MemAvailable; free+inactive is the closest honest approximation.
    TV_RAM_AVAIL_MIB=$(vm_stat 2>/dev/null | awk '/Pages free|Pages inactive/{gsub(/\./,"",$3); s+=$3} END{printf "%d", s*4096/1024/1024}')
    TV_RAM_SRC=sysctl+vm_stat
  else
    TV_RAM_SRC=unknown
  fi
}

tv_probe() { tv_probe_accel; tv_probe_ram; [ -n "${TV_FORCE_VRAM_MIB:-}" ] && { TV_VRAM_MIB="$TV_FORCE_VRAM_MIB"; TV_VRAM_SRC=forced; }; }

# One-line summary for humans and for records.
tv_summary() {
  local vram="$TV_VRAM_MIB"; [ "$TV_VRAM_MIB" -lt 0 ] && vram="unified"
  printf 'vendor=%s engine=%s vram=%sMiB(%s) unified=%s ram_total=%sMiB ram_avail=%sMiB ram_src=%s\n' \
    "$TV_VENDOR" "$TV_ENGINE" "$vram" "$TV_VRAM_SRC" "$TV_UNIFIED" "$TV_RAM_TOTAL_MIB" "$TV_RAM_AVAIL_MIB" "$TV_RAM_SRC"
}

# --- the model-fitting maths, derived from the measured sweep ---------------------------
# Qwen4-35B-A3B IQ3_XXS, 24 GB card, measured: mc=0 -> 14,914 MiB VRAM; mc=8 -> 12,732;
# mc=32 -> 5,582; mc=40 -> 3,028. Linear fit: vram_mib(mc) ~= 15,500 - 310*mc.
# Each mc layer's experts moved to RAM costs ~372 MiB of RAM (14.9 GB over 40 layers).
tv_vram_need_mib() { echo $(( 15500 - 310 * $1 )); }
tv_ram_need_mib()  { echo $(( 372 * $1 + 700 )); }

# Pick the smallest expert-offload that fits BOTH budgets. Higher mc = less VRAM, more RAM.
# Returns 0 and sets TV_MC, or 1 when the model cannot fit this device at all.
# CPU-only: there is no card, so only the RAM side of the ledger applies. Testing the VRAM side
# here was the bug that made a 32 GB RAM-only machine "unable to run" a model it can run.
tv_pick_offload_cpu() {
  if [ "$(tv_ram_need_mib 40)" -le "$1" ]; then TV_MC=40; return 0; fi
  return 1
}

tv_pick_offload() {
  local vram_usable=$1 ram_usable=$2 mc
  for mc in 0 4 8 12 16 20 24 28 32 36 40; do
    if [ "$(tv_vram_need_mib $mc)" -le "$vram_usable" ] && [ "$(tv_ram_need_mib $mc)" -le "$ram_usable" ]; then
      TV_MC=$mc; return 0
    fi
  done
  return 1
}
