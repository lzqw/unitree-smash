#!/usr/bin/env bash
# Plan B (Stage 6A / 6B): Frozen Champion V33d BacklineGuard RL Jump + Real-Robot Zero-Fall Recovery Hybrid.
# Pure-NumPy 100 Hz execution (zero PyTorch, zero mocap dependency, <0.4 ms/tick).
# Defaults to `stage6a_rl_v33d_safe` (Rung 1: 72% V33d stroke, ~36-38 cm 4-foot clearance, <0.85x PiPER torque).
# Pass `--stage stage6b_rl_v33d_max` after 6A succeeds cleanly for Rung 2 (80% stroke, ~43 cm clearance, 1.65 m racket).
# Prerequisites:
#   1. Overhead safety tether attached (ESSENTIAL for 40+ cm vertical jumps!), flat rubber/mat, temps < 55C.
#   2. PiPER powered ON, USB-CAN `can0` UP at 1 Mbps, racket securely fastened and clear.
# Controls:
#   - Gentle sit   : Keyboard [ENTER] | Go2 Remote [L2+A]
#   - Instant E-STOP: Go2 Remote [L2+B / L1+L2 / Start] | Keyboard [SPACE / ESC / Ctrl+C]
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"
export CYCLONEDDS_HOME="$ROOT/cyclonedds_0102"
IFACE="${GO2_IFACE:-enx9c69d36ff46a}"
CAN_IF="${PIPER_CAN:-can0}"
STAGE="stage6a_rl_v33d_safe"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--stage" && $# -ge 2 ]]; then
    STAGE="$2"
    shift 2
  else
    EXTRA_ARGS+=("$1")
    shift
  fi
done
exec env PYTHONPATH=. .venv/bin/python sim2real_test/real_robot_test_runner.py \
  --mode live --stage "$STAGE" \
  --go2-iface "$IFACE" --piper-can "$CAN_IF" \
  --pre-move-s 4.0 --duration-s 4.5 \
  --release-high-level --i-understand-hardware-risk "${EXTRA_ARGS[@]}"
