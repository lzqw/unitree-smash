#!/usr/bin/env bash
# Test Engineering 6A: AgileX PiPER (S-V1.9-0) Latency Root-Cause Diagnostic Launcher.
#
# Go2 stays COMPLETELY UNTOUCHED / POWERED OFF during this test!
# Decomposes the real-robot ~211-230 ms PiPER swing lag across 6 subtests (L1-L6):
#   L1: Read-only CAN RX freshness + firmware EEPROM max_spd (0x473) / max_acc (0x47C) audit
#   L2: MotionCtrl_2 (0x151) every-tick vs once vs single-shot JointCtrl overhead
#   L3: Step-amplitude nonlinearity (2/5/10/20/36 deg) -> deadtime vs kinematic planner cap
#   L4: Host smoothstep (50/100/200 Hz) vs single-shot vs +150ms lookahead double-planning
#   L5: speed_pct sweep (35/60/80/100%) + opt-in canary-guarded 0xAD high-follow & MOVE_CPV (0x05)
#   L6: Gravity-load asymmetry + Stage 10A/10B 4-joint coordinated smash (+ optional no-racket compare)
#
# Usage:
#   bash sim2real_test/run_test_eng6a_piper_latency.sh probe          # ZERO motion: EEPROM + CAN RX audit
#   bash sim2real_test/run_test_eng6a_piper_latency.sh live           # Safe bench test (L1-L6, standard MOVE_J)
#   bash sim2real_test/run_test_eng6a_piper_latency.sh live-advanced  # Also probes 0xAD & MOVE_CPV (5-deg canary first!)
#   bash sim2real_test/run_test_eng6a_piper_latency.sh dry-run        # Offline simulated verification
#
# Press SPACE / ESC / Ctrl+C at ANY moment to actively lock PiPER in place (15% speed, never limp).
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3)"
fi
CAN="${PIPER_CAN:-can0}"
ACTION="${1:-probe}"
shift || true

OUT_DIR="${OUT_DIR_OVERRIDE:-sim2real_test/live_logs/piper_latency_diag}"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--output-dir" && $# -ge 2 ]]; then
    OUT_DIR="$2"
    shift 2
  else
    EXTRA_ARGS+=("$1")
    shift
  fi
done
mkdir -p "$OUT_DIR"

case "$ACTION" in
  probe)
    exec env PYTHONPATH=. "$PY" sim2real_test/piper_latency_diag_runner.py \
      --mode probe --piper-can "$CAN" --output-dir "$OUT_DIR" "${EXTRA_ARGS[@]}"
    ;;
  dry-run)
    env PYTHONPATH=. "$PY" sim2real_test/piper_latency_diag_runner.py \
      --mode dry-run --enable-advanced-modes --output-dir "$OUT_DIR" "${EXTRA_ARGS[@]}"
    LATEST_NPZ="$(ls -t "$OUT_DIR"/*_piper_latency_diag_dry-run_*.npz | head -n 1)"
    exec env PYTHONPATH=. "$PY" sim2real_test/analyze_piper_latency_diag.py --npz "$LATEST_NPZ"
    ;;
  live)
    env PYTHONPATH=. "$PY" sim2real_test/piper_latency_diag_runner.py \
      --mode live --piper-can "$CAN" --i-understand-hardware-risk --output-dir "$OUT_DIR" "${EXTRA_ARGS[@]}"
    LATEST_NPZ="$(ls -t "$OUT_DIR"/*_piper_latency_diag_live_*.npz | head -n 1)"
    exec env PYTHONPATH=. "$PY" sim2real_test/analyze_piper_latency_diag.py --npz "$LATEST_NPZ"
    ;;
  live-advanced)
    env PYTHONPATH=. "$PY" sim2real_test/piper_latency_diag_runner.py \
      --mode live --piper-can "$CAN" --enable-advanced-modes --i-understand-hardware-risk --output-dir "$OUT_DIR" "${EXTRA_ARGS[@]}"
    LATEST_NPZ="$(ls -t "$OUT_DIR"/*_piper_latency_diag_live_*.npz | head -n 1)"
    exec env PYTHONPATH=. "$PY" sim2real_test/analyze_piper_latency_diag.py --npz "$LATEST_NPZ"
    ;;
  *)
    echo "Usage: $0 {probe|live|live-advanced|dry-run} [extra args...]" >&2
    exit 2
    ;;
esac
