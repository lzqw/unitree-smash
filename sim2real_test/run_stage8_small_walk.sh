#!/usr/bin/env bash
# Test Engineering 3 (Stage 8A / 8B): Pure-NumPy Onboard-Sensor Small-Area Locomotion
# for 20.71 kg Loaded Unitree Go2 EDU + AgileX PiPER + Racket (Zero Training, Zero Mocap).
# Reuses frozen `go2_flat_baryn20251217/policy.pt` (bit-accurate NumPy MLP, <0.4 ms/tick at 100 Hz)
# paired with causal Go2 leg-kinematics velocity/odometry estimation and spine-centered PiPER carry pose.
#
# Defaults to `stage8a_walk_approach_safe` (Rung 1: +0.85 m straight approach & calm halt, 6.8 s,
# using 100% L/R-symmetric clock-driven diagonal-trot CPG+IK for 20.71 kg real hardware).
# Pass `--stage stage8_trot_inplace` FIRST for Rung 0 (3.8 s symmetric in-place stepping check).
# Pass `--stage stage8b_walk_omni_maneuver` AFTER Stage 8A succeeds cleanly for Rung 2:
#   Forward (+0.58 m) -> Lateral Strafe Left (+0.34 m) -> Forward-Arc Yaw Align (+22 deg) ->
#   Yaw Recenter (+0.84 m, +0.34 m, 0 deg) -> Calm 4-foot upright halt (11.0 s, inside 2 m x 2 m mat).
# Pass `--walk-gait-mode mlp` to test the original frozen bare-Go2 MLP fallback.
#
# Prerequisites:
#   1. Clear >= 2.5 m x 2.5 m high-friction rubber/gym mat with slack overhead safety tether
#      (leave >= 1.2 m clear space in front and >= 0.8 m to the left of robot start!).
#   2. PiPER powered ON, CAN `can0` UP at 1 Mbps (or pass `--no-piper` for Go2-only walk test).
#   3. Battery >= 60%, motor temps < 50C.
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
STAGE="stage8a_walk_approach_safe"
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
  if [[ "$STAGE" == "stage8_trot_inplace" ]]; then
    DURATION_OVERRIDE="3.8"
  elif [[ "$STAGE" == "stage8b_walk_omni_maneuver" ]]; then
    DURATION_OVERRIDE="11.0"
  else
    DURATION_OVERRIDE="6.8"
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
