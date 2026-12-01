#!/usr/bin/env bash
# Plan A (Stage 5A / 5B): Athletic High-Jump Ladder built on verified Stage 3/4 controller.
# Defaults to `stage5a_high_jump` (Rung 1: ~28-30 cm 4-foot clearance, 0g overhead smash).
# Pass `--stage stage5b_max_jump` after 5A succeeds cleanly for Rung 2 (~31-34 cm clearance).
# Prerequisites:
#   1. Overhead safety tether attached, Go2 lying calmly on flat rubber/mat, motor temps < 55C.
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
STAGE="stage5a_high_jump"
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
