#!/usr/bin/env bash
# Standalone Emergency Stop for QuadSmash (Unitree Go2 + AgileX PiPER).
# 1. Sends SIGINT to any running live test runner so motion commands stop immediately.
# 2. Forces Go2 into damping mode (LowCmd pure damping or high-level SportClient Damp).
# 3. Locks PiPER at its current measured joint position without disabling/dropping the arm
#    (pass --piper-hard-estop to send PiPER CAN EmergencyStop(0x01) instead).
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"
export CYCLONEDDS_HOME="$ROOT/cyclonedds_0102"
IFACE="${GO2_IFACE:-enx9c69d36ff46a}"
CAN="${PIPER_CAN:-can0}"

if pgrep -f "real_robot_test_runner\.py.*--mode[= ]live" >/dev/null 2>&1; then
  echo "[ESTOP] Signaling active live runner (SIGINT) to halt motion immediately..."
  pkill -INT -f "real_robot_test_runner\.py.*--mode[= ]live" || true
  sleep 0.25
fi

if ip link show "$CAN" >/dev/null 2>&1; then
  CAN_ARGS=(--piper-can "$CAN")
else
  CAN_ARGS=()
fi

exec env PYTHONPATH=. .venv/bin/python sim2real_test/real_robot_test_runner.py \
  --mode estop --go2-iface "$IFACE" "${CAN_ARGS[@]}" "$@"
