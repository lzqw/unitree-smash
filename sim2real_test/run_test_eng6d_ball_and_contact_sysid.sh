#!/usr/bin/env bash
# Test Engineering 6D: Shuttlecock Free-Flight Aerodynamic Drag & Racket-Shuttle Contact/Whip SysID.
#
# Usage:
#   bash sim2real_test/run_test_eng6d_ball_and_contact_sysid.sh ball-live [shuttle_batch_tag]
#   bash sim2real_test/run_test_eng6d_ball_and_contact_sysid.sh contact-stationary-live
#   bash sim2real_test/run_test_eng6d_ball_and_contact_sysid.sh analyze-contact <npz_files...>
#   bash sim2real_test/run_test_eng6d_ball_and_contact_sysid.sh dry-run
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
UDP_PORT="${BALL_UDP_PORT:-15001}"
ACTION="${1:-dry-run}"
shift || true

case "$ACTION" in
  ball-live)
    BATCH="${1:-yonex_as50_new}"
    shift || true
    exec env PYTHONPATH=. "$PY" sim2real_test/sim2real_field_diag_runner.py \
      --suite ball_flight_sysid --mode live \
      --udp-port "$UDP_PORT" --target-flights 35 --shuttle-batch "$BATCH" "$@"
    ;;
  contact-stationary-live)
    # Stationary arm-only UDP intercept hits (ZERO jump risk!) logging full v3 FK + ball telemetry
    exec env PYTHONPATH=. "$PY" sim2real_test/real_robot_test_runner.py \
      --mode intercept --stage stage1_arm_only \
      --go2-iface "$IFACE" --piper-can "$CAN" --udp-port "$UDP_PORT" \
      --release-high-level --i-understand-hardware-risk "$@"
    ;;
  analyze-contact)
    exec env PYTHONPATH=. "$PY" sim2real_test/sim2real_field_diag_runner.py \
      --suite analyze_contact_logs --npz "$@"
    ;;
  dry-run)
    env PYTHONPATH=. "$PY" sim2real_test/sim2real_field_diag_runner.py \
      --suite ball_flight_sysid --mode dry-run --target-flights 10 "$@"
    exec env PYTHONPATH=. "$PY" sim2real_test/sim2real_field_diag_runner.py \
      --suite racket_contact_sysid --mode dry-run "$@"
    ;;
  *)
    echo "Usage: $0 {ball-live|contact-stationary-live|analyze-contact|dry-run} [extra args...]" >&2
    exit 2
    ;;
esac
