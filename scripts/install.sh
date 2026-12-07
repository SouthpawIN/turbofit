#!/usr/bin/env bash
# install.sh — wire turbofit into your shell
set -e
SHELL_RC="${SHELL_RC:-${HOME}/.bashrc}"

# Resolve the skill directory relative to where THIS file lives
_turbofit_this_file="${BASH_SOURCE[0]:-$0}"
_turbofit_this_dir=""
if [ -n "${_turbofit_this_file}" ]; then
    _turbofit_this_dir="$(cd "$(dirname "${_turbofit_this_file}")" 2>/dev/null && pwd)"
fi

if [ -n "${_turbofit_this_dir}" ] && [ -f "${_turbofit_this_dir}/serve" ]; then
    SKILL_DIR="$(dirname "${_turbofit_this_dir}")"
elif [ -n "${HERMES_HOME:-}" ] && [ -f "${HERMES_HOME}/skills/turbofit/scripts/serve" ]; then
    SKILL_DIR="${HERMES_HOME}/skills/turbofit"
elif [ -f "${HOME}/.hermes/skills/turbofit/scripts/serve" ]; then
    SKILL_DIR="${HOME}/.hermes/skills/turbofit"
else
    # Walk profiles
    SKILL_DIR=""
    for _turbofit_profile in "${HOME}/.hermes/profiles/"*; do
        if [ -f "${_turbofit_profile}/skills/turbofit/scripts/serve" ]; then
            SKILL_DIR="${_turbofit_profile}/skills/turbofit"
            break
        fi
    done
fi

if [ -z "${SKILL_DIR}" ]; then
    echo "ERROR: could not locate turbofit skill directory."
    echo "Set HERMES_HOME or reinstall with 'hermes skills install turbofit'."
    exit 1
fi

# Source the shim (which resolves SKILL_DIR dynamically via BASH_SOURCE)
SNIPPET="
# turbofit — added by turbofit skill (auto-generated)
[ -f \"${SKILL_DIR}/scripts/turbofit.sharco\" ] && source \"${SKILL_DIR}/scripts/turbofit.sharco\"
"

if ! grep -q "turbofit.sharco" "${SHELL_RC}" 2>/dev/null; then
    echo "" >> "${SHELL_RC}"
    echo "${SNIPPET}" >> "${SHELL_RC}"
    echo "✓ Wired serve/name functions into ${SHELL_RC}"
    echo "  Run 'source ~/.bashrc' or open a new shell to use them."
else
    # Update the path in case the install location changed
    sed -i '/# turbofit — added by turbofit skill/,/source.*turbofit\.sharco/d' "${SHELL_RC}" 2>/dev/null || true
    echo "" >> "${SHELL_RC}"
    echo "${SNIPPET}" >> "${SHELL_RC}"
    echo "✓ Updated serve/name path in ${SHELL_RC}"
fi

# Bootstrap config directory with catalog and curated slots if missing
TURBOFIT_CONFIG_DIR="${HOME}/.config/turbofit"
mkdir -p "${TURBOFIT_CONFIG_DIR}"

if [ ! -f "${TURBOFIT_CONFIG_DIR}/models.yaml" ]; then
    cat > "${TURBOFIT_CONFIG_DIR}/models.yaml" <<'YAML'
# turbofit model catalog
# Register models with: serve register <alias> <path> [--launcher llama-cpp] [--port N]
# Or edit this file directly.
# Schema: https://github.com/SouthpawIN/turbofit#catalog-schema
models: {}
YAML
    echo "✓ Created empty catalog at ${TURBOFIT_CONFIG_DIR}/models.yaml"
fi

if [ ! -f "${TURBOFIT_CONFIG_DIR}/curated.yaml" ]; then
    cat > "${TURBOFIT_CONFIG_DIR}/curated.yaml" <<'YAML'
# turbofit curated slots — used by `serve auto` to pick models
# Each slot has tier keys (s/sf/sd/f/c) with lists of entries.
# Edit to match your local models and API preferences.
slots:
  # LOCAL MAIN — your GPU models, ranked by tier
  main_local:
    description: Local main — runs on your GPU. Register models with `serve register`.
    # Uncomment and set to your models:
    # s:
    # - alias: my-27b-model
    #   why: Smartest model I have
    #   tok_s_target: 38
    #   ctx_target: 262144
    #   vision: true
    #   vram_gb: 17

  # LOCAL AUX — secondary model for vision/aux tasks
  aux_local:
    description: Local aux — secondary model (vision, compression, etc.)
    # sd:
    # - alias: my-35b-moe
    #   why: MoE 35B/3B-active, vision, 1M ctx
    #   tok_s_target: 110
    #   ctx_target: 262144
    #   vision: true
    #   vram_gb: 11

  # API MAIN — used when no local GPU or --api flag
  main_api:
    description: API main picks — keyless Nous free models first.
    s:
    - alias: ox-alpha
      provider: nous
      model_id: stealth/ox-alpha
      why: Official Nous Ox Alpha. $0/$0 curated. Same as OpenCode x-preview-f-free.
      vision: false
      free: true
    sf:
    - alias: step-37-flash-free
      provider: nous
      model_id: stepfun/step-3.7-flash:free
      why: Official StepFun free. Portal vision + compaction recommendation.
      vision: true
      free: true
    f:
    - alias: hy3-free
      provider: nous
      model_id: tencent/hy3:free
      why: Nous keyless free model.
      vision: false
      free: true
    c:
    - alias: laguna-s-21-free
      provider: nous
      model_id: poolside/laguna-s-2.1:free
      why: Nous keyless free model.
      vision: false
      free: true
    xs:
    - alias: laguna-xs-21-free
      provider: nous
      model_id: poolside/laguna-xs-2.1:free
      why: Nous keyless free model.
      vision: false
      free: true

  # API AUX — vision-capable, keyless Nous first
  aux_api:
    description: API aux picks — Nous keyless free models, vision first.
    sf:
    - alias: step-37-flash-free
      provider: nous
      model_id: stepfun/step-3.7-flash:free
      why: Nous keyless free vision/compaction model.
      vision: true
      free: true
    s:
    - alias: ox-alpha
      provider: nous
      model_id: stealth/ox-alpha
      why: Official Nous Ox Alpha. $0/$0 curated.
      vision: false
      free: true
YAML
    echo "✓ Created curated slots at ${TURBOFIT_CONFIG_DIR}/curated.yaml"
    echo "  Edit this file to add your local models."
fi

# Zero decisions from here on. The whole point of this project is that a new person should not have to
# choose a quant, a context window, a lane or an engine: scan the machine, pick the highest rung it holds,
# and start serving. install.sh previously stopped at writing a config and told the user to run things
# themselves, which is not an install.
if [ "${TURBOFIT_INSTALL_NO_UP:-0}" != "1" ]; then
  echo ""
  echo "=== starting the best lane this machine can hold ==="
  if [ -x "$(dirname "$0")/turbofit-up" ]; then
    if "$(dirname "$0")/turbofit-up"; then
      echo "✓ serving. The context window above is the highest rung this hardware holds;"
      echo "  65,536 is the floor, not the setting."
    else
      echo "! turbofit-up did not complete - run it directly to see which step failed." >&2
      echo "  Nothing was left running half-configured." >&2
    fi
  else
    echo "! turbofit-up is missing next to install.sh; the install is incomplete." >&2
  fi
fi

echo ""
echo "turbofit is ready. Key commands:"
echo "  serve auto main    # detect hardware, pick best model, launch"
echo "  serve catalog       # browse registered models"
echo "  serve vram          # check GPU VRAM"
echo "  serve help          # full command reference"
