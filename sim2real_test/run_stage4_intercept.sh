#!/usr/bin/env bash
# Stage 4 (Route B1): Externally-Triggered & 3D Target-Adaptive Overhead Interception (Go2 + PiPER).
# Prerequisites:
#   1. Overhead safety tether attached, Go2 lying calmly on flat rubber/mat, motor temps < 55C.
#   2. PiPER powered ON, USB-CAN `can0` UP at 1 Mbps, racket securely fastened and clear.
# Controls while armed:
#   - Trigger shot : Keyboard [t/T] | Go2 Remote [R1 or L1+A] | UDP JSON port 15555 | --auto-trigger-s
#   - Gentle sit   : Keyboard [ENTER] | Go2 Remote [L2+A]
#   - Instant E-STOP: Go2 Remote [L2+B / L1+L2 / Start] | Keyboard [SPACE / ESC / Ctrl+C] | UDP {"cmd":"estop"}
# Tip: Add `--stage stage1_arm_only` first to verify triggered target-adaptive arm pre-aim + swing WITHOUT jumping!
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"
export CYCLONEDDS_HOME="$ROOT/cyclonedds_0102"
IFACE="${GO2_IFACE:-enx9c69d36ff46a}"
CAN_IF="${PIPER_CAN:-can0}"
UDP_PORT="${INTERCEPT_UDP_PORT:-15555}"
exec env PYTHONPATH=. .venv/bin/python sim2real_test/real_robot_test_runner.py \
  --mode intercept --stage stage4_triggered_intercept \
  --go2-iface "$IFACE" --piper-can "$CAN_IF" \
  --udp-port "$UDP_PORT" --pre-move-s 4.0 --duration-s 4.2 \
  --release-high-level --i-understand-hardware-risk "$@"
