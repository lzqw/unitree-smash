#!/usr/bin/env bash
# Test Engineering 6E: Stage A0 Virtual-Target Gate + Real-Ball Interleaved A-B-A + BO Calib + FIXED128 Registration.
#
# Usage:
#   bash sim2real_test/run_test_eng6e_virtual_and_real_ball.sh stage-a0-live 0.20
#   bash sim2real_test/run_test_eng6e_virtual_and_real_ball.sh stage-a0-live 0.11 --piper-high-follow
#   bash sim2real_test/run_test_eng6e_virtual_and_real_ball.sh check-a0 <5_npz_files...>
#   bash sim2real_test/run_test_eng6e_virtual_and_real_ball.sh ball-live <ZoneA|ZoneB|ZoneC1> <track_b_calib|track_a> [extra...]
#   bash sim2real_test/run_test_eng6e_virtual_and_real_ball.sh dry-run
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
  stage-a0-live)
    LEAD_S="${1:-0.20}"
    shift || true
    exec env PYTHONPATH=. "$PY" sim2real_test/real_robot_test_runner.py \
      --mode live --track track_b_calib --stage stage10a_adv_highz_smash \
      --piper-lead-s "$LEAD_S" --zone-id StageA0 \
      --go2-iface "$IFACE" --piper-can "$CAN" \
      --pre-move-s 4.0 --duration-s 4.8 \
      --release-high-level --i-understand-hardware-risk "$@"
    ;;
  check-a0)
    exec env PYTHONPATH=. "$PY" sim2real_test/real_calib_and_registration.py check-a0 --npz "$@"
    ;;
  ball-live)
    ZONE="${1:-ZoneA}"
    TRACK="${2:-track_b_calib}"
    shift 2 || true
    exec env PYTHONPATH=. "$PY" sim2real_test/real_robot_test_runner.py \
      --mode intercept --track "$TRACK" --stage stage10a_adv_highz_smash \
      --zone-id "$ZONE" --udp-port "$UDP_PORT" \
      --go2-iface "$IFACE" --piper-can "$CAN" \
      --release-high-level --i-understand-hardware-risk "$@"
    ;;
  dry-run)
    exec env PYTHONPATH=. "$PY" sim2real_test/real_calib_and_registration.py dry-run "$@"
    ;;
  *)
    echo "Usage: $0 {stage-a0-live|check-a0|ball-live|dry-run} [args...]" >&2
    exit 2
    ;;
esac
