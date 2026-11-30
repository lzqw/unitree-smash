#!/usr/bin/env bash
# Stage 0.5A: PiPER-only slow pre-position verification (Go2 stays untouched / lying down).
# Moves PiPER slowly (15% speed, <=0.6 rad/s) to arm_ready_deg so operator can verify
# joint polarity, S-V1.9-0 offset, and racket clearance.
# Press SPACE / ESC / Ctrl+C at any moment to immediately lock PiPER in place.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"
CAN="${PIPER_CAN:-can0}"
exec env PYTHONPATH=. .venv/bin/python sim2real_test/real_robot_test_runner.py \
  --mode piper-test --piper-can "$CAN" --duration-s 5.0 --i-understand-hardware-risk "$@"
