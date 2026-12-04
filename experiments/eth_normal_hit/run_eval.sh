#!/usr/bin/env bash
set -euo pipefail

# Evaluate a trained Mocap ETH Normal-Hit policy checkpoint
# Usage:
#   ./run_eval.sh <checkpoint.pt> [court_grid|gait_sweep|physx16khz] [output_dir] [extra args...]

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <checkpoint.pt> [court_grid|gait_sweep|physx16khz] [output_dir] [extra args...]"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CKPT="$1"
MODE="${2:-court_grid}"
OUT_DIR="${3:-$(dirname "${CKPT}")/eval_${MODE}}"
shift $(( $# >= 3 ? 3 : $# ))

ISAAC_PY="${ISAAC_PY:-/home/autodrive/Isaac/env_isaaclab/bin/python}"
G07_ROOT="${QUADSMASH_G07_EXECUTION_ROOT:-/home/autodrive/LZQW/unitree_smash}"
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

echo "[run_eval.sh] ckpt=${CKPT} mode=${MODE} output=${OUT_DIR}"
exec "${ISAAC_PY}" -u "${SCRIPT_DIR}/eval_eth_normal_hit.py" \
    --checkpoint "${CKPT}" \
    --mode "${MODE}" \
    --output "${OUT_DIR}" \
    --headless --kit_args=--renderer/multiGpu/enabled=false \
    "$@"
