#!/usr/bin/env bash
set -euo pipefail

# QuadSmash (Unitree Go2 + AgileX PiPER + Racket) Sim-to-Real Test Pipeline
# Runs:
#   1) CPU unit & contract verification tests (zero GPU)
#   2) Tail-of-queue GPU wait (respecting active training/evaluation locks & nvidia-smi)
#   3) Native Isaac Lab PhysX Sim-to-Real 4-stage stress test + USD export (zero training)
#   4) Headed Isaac Sim 6.0.1 GUI playback + RTX MP4 effect video recording

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ISAACLAB_PY="/home/autodrive/Isaac/env_isaaclab/bin/python"
ISAACGUI_PY="/home/autodrive/Isaac/env_isaacsim_gui/bin/python"

PRESET="${PRESET:-ppo01_full_cycle}"
NUM_CASES="${NUM_CASES:-8}"
PROFILES="${PROFILES:-nominal,real_sensors_latency,real_dynamics_mismatch,real_combined_sim2real}"
VIDEO_PROFILES="${VIDEO_PROFILES:-nominal,real_combined_sim2real}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORKTREE_ROOT}/sim2real_runs/$(date +%Y%m%d_%H%M%S)_${PRESET}}"
WAIT_GPU="${WAIT_GPU:-1}"
KEEP_OPEN_S="${KEEP_OPEN_S:-3.0}"

export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=0
export XDG_CACHE_HOME=/home/autodrive/Isaac/cache
export XDG_DATA_HOME=/home/autodrive/Isaac/data
export XDG_CONFIG_HOME=/home/autodrive/Isaac/config
export TMPDIR=/home/autodrive/Isaac/tmp
export DISPLAY="${DISPLAY:-:0}"

echo "[PIPELINE] Worktree   : ${WORKTREE_ROOT}"
echo "[PIPELINE] Preset     : ${PRESET}"
echo "[PIPELINE] Output Dir : ${OUTPUT_DIR}"
echo "[PIPELINE] DISPLAY    : ${DISPLAY}"

mkdir -p "${OUTPUT_DIR}"

echo "[PIPELINE] Step 1/4: Running CPU unit & hardware contract tests..."
PYTHONPATH="${WORKTREE_ROOT}" "${ISAACLAB_PY}" -m pytest -q "${SCRIPT_DIR}/tests"

if [[ "${WAIT_GPU}" == "1" ]]; then
  echo "[PIPELINE] Step 2/4: Queueing at GPU 0 tail (waiting for active jobs & locks to clear)..."
  PYTHONPATH="${WORKTREE_ROOT}" "${ISAACLAB_PY}" -u -m sim2real_test.gpu_queue_guard \
    --wait --max-util 35 --min-free-mib 7500 --poll-s 30 --consecutive 2 \
    --status-file "${OUTPUT_DIR}/gpu_queue_status.json"
else
  echo "[PIPELINE] Step 2/4: Skipping GPU queue wait (WAIT_GPU=0)."
fi

echo "[PIPELINE] Step 3/4: Running Isaac Lab PhysX Sim-to-Real evaluation suite (no training)..."
PYTHONPATH="${WORKTREE_ROOT}" "${ISAACLAB_PY}" -u "${SCRIPT_DIR}/run_sim2real_suite.py" \
  --headless \
  --physics-device cuda:0 \
  --device cuda:0 \
  --kit_args=--renderer/multiGpu/enabled=false \
  --preset "${PRESET}" \
  --num-cases "${NUM_CASES}" \
  --profiles "${PROFILES}" \
  --output "${OUTPUT_DIR}"

echo "[PIPELINE] Step 4/4: Opening Isaac Sim 6.0.1 HEADED GUI and recording RTX effect videos..."
PYTHONPATH="${WORKTREE_ROOT}" "${ISAACGUI_PY}" -u "${SCRIPT_DIR}/record_headed_isaac_sim.py" \
  --manifest "${OUTPUT_DIR}/recording_manifest.json" \
  --output-dir "${OUTPUT_DIR}/videos" \
  --profiles "${VIDEO_PROFILES}" \
  --width 1280 \
  --height 720 \
  --fps 30 \
  --keep-open-s "${KEEP_OPEN_S}"

echo "[PIPELINE] DONE!"
echo "  Report : ${OUTPUT_DIR}/REPORT.md"
echo "  Video  : ${OUTPUT_DIR}/videos/quadsmash_sim2real_showcase.mp4"
