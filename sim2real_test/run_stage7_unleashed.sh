#!/usr/bin/env bash
# Test Engineering 2 (Stage 7A / 7B): Unleashed 20.71 kg Full-Load Go2 EDU + PiPER Physical-Limit High Jump.
# Pure-NumPy 100 Hz execution (zero PyTorch, zero mocap dependency, <0.5 ms/tick) with front-lead,
# encoder-gated & IMU-trimmed Go2 LowCmd feedforward torque (`m.tau`) + zero-bounce parkour landing catch.
# Defaults to `stage7a_unleashed_safe` (Rung 1: ~52 cm 4-foot clearance, ~1.66 m racket center, <=0.85x PiPER).
# Pass `--stage stage7b_limit_max` ONLY AFTER Stage 7A succeeds cleanly for Rung 2 (20.71 kg physical ceiling:
# ~58-61 cm 4-foot clearance, ~1.72 m racket center / ~1.84 m top rim, <=0.92x PiPER).
# Prerequisites:
#   1. HEAVY-DUTY OVERHEAD SAFETY TETHER ATTACHED (ESSENTIAL for 50-61 cm 4-foot jumps!),
#      high-friction rubber/gym mat (>=2.5m x 2.5m), battery >= 70%, motor temps < 50C.
#   2. Complete Stage 6A -> Stage 6B cleanly FIRST before attempting Stage 7A -> Stage 7B!
#   3. PiPER powered ON, USB-CAN `can0` UP at 1 Mbps, racket securely fastened and clear.
# Controls:
#   - Gentle sit   : Keyboard [ENTER] | Go2 Remote [L2+A]
#   - Instant E-STOP: Go2 Remote [L2+B / L1+L2 / Start] | Keyboard [SPACE / ESC / Ctrl+C]
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"
export CYCLONEDDS_HOME="$ROOT/cyclonedds_0102"
IFACE="${GO2_IFACE:-enx9c69d36ff46a}"
CAN_IF="${PIPER_CAN:-can0}"
STAGE="stage7a_unleashed_safe"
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
  --pre-move-s 4.0 --duration-s 4.8 \
  --release-high-level --i-understand-hardware-risk "${EXTRA_ARGS[@]}"
