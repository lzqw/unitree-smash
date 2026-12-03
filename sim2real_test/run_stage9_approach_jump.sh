#!/usr/bin/env bash
# Test Engineering 4 (Stage 9A / 9B): Pure-NumPy Onboard-Sensor Small-Area Walk + High-Jump + Overhead Smash
# for 20.71 kg Loaded Unitree Go2 EDU + AgileX PiPER + Racket (Zero Training, Zero Mocap, BMS-Safe).
#
# Chains today's two real-robot-accepted 20.71 kg controllers via a causal Decel -> Stance Re-Center ->
# Onboard Pre-Jump Safety Gate (auto-aborts jump into calm stand if robot is still rocking or tilted > 7.5 deg):
#   - Walk: 100% L/R-symmetric diagonal-trot CPG+IK (`SmallAreaWalkController`, optional `--walk-gait-mode mlp`)
#   - Jump: BMS-safe real-robot-verified Stage 6A (37.0 cm) / Stage 6B (43.6 cm) V33d RL + 0g overhead smash
#
# Defaults to `stage9a_walk_jump_safe` (Rung 1: +0.65 m approach -> gated plant -> ~37 cm Stage 6A jump & smash, 8.8 s).
# Pass `--stage stage9b_omni_jump_smash` AFTER Stage 9A succeeds cleanly for Rung 2:
#   Forward (+0.48 m) -> Strafe Left (+0.56, +0.30 m) -> Arc Yaw Align (+0.66, +0.30 m, +15 deg) ->
#   Gated Plant -> ~43.6 cm Stage 6B max jump & overhead smash -> Calm 4-foot recovery (12.0 s).
#
# Prerequisites:
#   1. Clear >= 2.5 m x 2.5 m high-friction rubber/gym mat with slack overhead safety tether able to
#      follow the robot +0.7 m forward (and +0.4 m left for 9B) right over the jump landing zone!
#   2. PiPER powered ON, CAN `can0` UP at 1 Mbps, racket securely fastened and clear.
#   3. Battery >= 70%, motor temps < 50C.
# Controls:
#   - Gentle sit    : Keyboard [ENTER] | Go2 Remote [L2+A]
#   - Instant E-STOP: Go2 Remote [L2+B / L1+L2 / Start] | Keyboard [SPACE / ESC / Ctrl+C]
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"
export CYCLONEDDS_HOME="$ROOT/cyclonedds_0102"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
IFACE="${GO2_IFACE:-enx9c69d36ff46a}"
CAN_IF="${PIPER_CAN:-can0}"
STAGE="stage9a_walk_jump_safe"
DURATION_OVERRIDE=""
USE_PIPER="1"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--stage" && $# -ge 2 ]]; then
    STAGE="$2"
    shift 2
  elif [[ "$1" == "--duration-s" && $# -ge 2 ]]; then
    DURATION_OVERRIDE="$2"
    shift 2
  elif [[ "$1" == "--no-piper" ]]; then
    USE_PIPER="0"
    shift
  else
    EXTRA_ARGS+=("$1")
    shift
  fi
done
if [[ -z "$DURATION_OVERRIDE" ]]; then
  if [[ "$STAGE" == "stage9b_omni_jump_smash" ]]; then
    DURATION_OVERRIDE="10.2"
  else
    DURATION_OVERRIDE="7.4"
  fi
fi
PIPER_ARGS=()
if [[ "$USE_PIPER" == "1" ]]; then
  PIPER_ARGS=(--piper-can "$CAN_IF")
fi
exec env PYTHONPATH=. .venv/bin/python sim2real_test/real_robot_test_runner.py \
  --mode live --stage "$STAGE" \
  --go2-iface "$IFACE" "${PIPER_ARGS[@]}" \
  --pre-move-s 4.0 --duration-s "$DURATION_OVERRIDE" \
  --release-high-level --i-understand-hardware-risk "${EXTRA_ARGS[@]}"
