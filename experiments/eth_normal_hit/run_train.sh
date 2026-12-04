#!/usr/bin/env bash
set -euo pipefail

# Launch Mocap-Driven ETH Normal Badminton Hitting Training (PPO/N-P3O + SuperMimic WM + EMA + DEV_VAL)
# Usage:
#   ./run_train.sh [preset] [run_name] [extra args...]
# Presets: go2_mocap_ppo_wm (default) | eth_mocap_np3o | go2_mocap_ppo_only

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRESET="${1:-go2_mocap_ppo_wm}"
RUN_NAME="${2:-${PRESET}_$(date +%Y%m%d_%H%M%S)}"
shift $(( $# >= 2 ? 2 : $# ))

ISAAC_PY="${ISAAC_PY:-/home/autodrive/Isaac/env_isaaclab/bin/python}"
G07_ROOT="${QUADSMASH_G07_EXECUTION_ROOT:-/home/autodrive/LZQW/unitree_smash}"
OUT_DIR="${SCRIPT_DIR}/runs/${RUN_NAME}"
ISO_TMP="/home/autodrive/Isaac/tmp/eth_normal_hit_isolated"
mkdir -p "${ISO_TMP}/data" "${ISO_TMP}/config" "${ISO_TMP}/tmp" "${OUT_DIR}"

export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=0
export QUADSMASH_G07_EXECUTION_ROOT="${G07_ROOT}"
export QUADSMASH_DISABLE_APP_SHUTDOWN=1
export QUADSMASH_SKIP_KIT_CLOSE=1
export XDG_CACHE_HOME="/home/autodrive/Isaac/cache"
export XDG_DATA_HOME="${ISO_TMP}/data"
export XDG_CONFIG_HOME="${ISO_TMP}/config"
export TMPDIR="${ISO_TMP}/tmp"

echo "[run_train.sh] preset=${PRESET} output=${OUT_DIR}"
exec nice -n 10 "${ISAAC_PY}" -u "${SCRIPT_DIR}/train_eth_normal_hit.py" \
    --preset "${PRESET}" \
    --output "${OUT_DIR}" \
    --headless --kit_args=--renderer/multiGpu/enabled=false \
    "$@"
