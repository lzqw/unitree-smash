#!/usr/bin/env bash
# Test Engineering 6C-Part2: Track-B Calibrated Jump Verification
#   - 210 ms PiPER servo lead (update --piper-lead-s from Test Eng 6A report!)
#   - 25 ms soft takeoff push ramp (suppresses <15 ms 8-motor stall current trip!)
#   - Foot-force-gated retraction tuck (eliminates -38.7 Nm pre-liftoff brake!)
#   - Full v3 identification-grade telemetry + automated post-jump apex & BMS verifier!
#
# Usage:
#   bash sim2real_test/run_test_eng6c_takeoff_and_piper_lead.sh stage10a_adv_highz_smash 0.20
#   bash sim2real_test/run_test_eng6c_takeoff_and_piper_lead.sh stage10a_adv_highz_smash 0.11 --piper-high-follow
#   bash sim2real_test/run_test_eng6c_takeoff_and_piper_lead.sh stage10b_oblique_left_smash 0.20
#   bash sim2real_test/run_test_eng6c_takeoff_and_piper_lead.sh stage10c_oblique_back_highz 0.20
#   bash sim2real_test/run_test_eng6c_takeoff_and_piper_lead.sh dry-run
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
STAGE="${1:-stage10a_adv_highz_smash}"
LEAD_S="${2:-0.20}"
shift || true
shift || true

if [[ "$STAGE" == "dry-run" ]]; then
  exec env PYTHONPATH=. "$PY" sim2real_test/real_robot_test_runner.py \
    --mode dry-run --track track_b_calib --stage stage10a_adv_highz_smash \
    --piper-lead-s "$LEAD_S" --duration-s 4.8 "$@"
fi

DUR="5.0"
if [[ "$STAGE" == "stage10a_adv_highz_smash" ]]; then DUR="4.8"; fi

LOG_DIR="sim2real_test/live_logs"
env PYTHONPATH=. "$PY" sim2real_test/real_robot_test_runner.py \
  --mode live --track track_b_calib --stage "$STAGE" \
  --piper-lead-s "$LEAD_S" \
  --go2-iface "$IFACE" --piper-can "$CAN" \
  --pre-move-s 4.0 --duration-s "$DUR" \
  --log-dir "$LOG_DIR" \
  --release-high-level --i-understand-hardware-risk "$@"

LATEST_NPZ="$(ls -t "$LOG_DIR"/*_"$STAGE".npz 2>/dev/null | head -n 1 || true)"
if [[ -n "$LATEST_NPZ" ]]; then
  echo "=== Automated 6C-Part2 Takeoff / BMS / Apex Alignment Audit ==="
  exec env PYTHONPATH=. "$PY" sim2real_test/sim2real_field_diag_runner.py \
    --suite verify_takeoff_log --npz "$LATEST_NPZ"
fi
