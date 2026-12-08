#!/usr/bin/env bash
# Test Engineering 6B & 6C-Part1: Static CoM / Sensor Noise / Clock Sync + Go2 Leg Actuator SysID.
#
# Usage:
#   bash sim2real_test/run_test_eng6b_static_and_leg_sysid.sh static-live        # 6B: 3 postures x 45s + UDP clock check
#   bash sim2real_test/run_test_eng6b_static_and_leg_sysid.sh leg-suspended      # 6C-1: Suspended leg SysID (recommended first!)
#   bash sim2real_test/run_test_eng6b_static_and_leg_sysid.sh leg-grounded       # 6C-1: Grounded squat + eth_normal_hit Kp=42 check
#   bash sim2real_test/run_test_eng6b_static_and_leg_sysid.sh dry-run            # Offline verification of both 6B & 6C-1
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"
export CYCLONEDDS_HOME="$ROOT/cyclonedds_0102"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$PY" ]]; then PY="$(command -v python3)"; fi
IFACE="${GO2_IFACE:-enx9c69d36ff46a}"
CAN="${PIPER_CAN:-can0}"
ACTION="${1:-dry-run}"
shift || true

case "$ACTION" in
  static-live)
    exec env PYTHONPATH=. "$PY" sim2real_test/sim2real_field_diag_runner.py \
      --suite static_com_sensor_clock --mode live \
      --go2-iface "$IFACE" --piper-can "$CAN" --hold-s 45.0 \
      --release-high-level --i-understand-hardware-risk "$@"
    ;;
  leg-suspended)
    exec env PYTHONPATH=. "$PY" sim2real_test/sim2real_field_diag_runner.py \
      --suite go2_leg_sysid --leg-setup suspended --mode live \
      --go2-iface "$IFACE" --release-high-level --i-understand-hardware-risk "$@"
    ;;
  leg-grounded)
    exec env PYTHONPATH=. "$PY" sim2real_test/sim2real_field_diag_runner.py \
      --suite go2_leg_sysid --leg-setup grounded --mode live \
      --go2-iface "$IFACE" --release-high-level --i-understand-hardware-risk "$@"
    ;;
  dry-run)
    env PYTHONPATH=. "$PY" sim2real_test/sim2real_field_diag_runner.py \
      --suite static_com_sensor_clock --mode dry-run --hold-s 3.0 "$@"
    exec env PYTHONPATH=. "$PY" sim2real_test/sim2real_field_diag_runner.py \
      --suite go2_leg_sysid --leg-setup grounded --mode dry-run "$@"
    ;;
  *)
    echo "Usage: $0 {static-live|leg-suspended|leg-grounded|dry-run} [extra args...]" >&2
    exit 2
    ;;
esac
