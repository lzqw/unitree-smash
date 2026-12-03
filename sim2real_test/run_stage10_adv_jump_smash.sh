#!/usr/bin/env bash
# Test Engineering 5 (Stage 10A / 10B / 10C): Pure-NumPy Real-Robot Port of Newly Trained
# `E2_clean_move_highjump_c5` Step 22b Grand Champion (`step22b_grand_champion.pt`, STR_c5=93/128,
# REL_c5=102/128, BMS 69%-SoC 128/128 safe) — Zero Training, Zero PyTorch, Zero Mocap.
#
# Brings 5 Step 22b upgrades safely onto real 20.71 kg Unitree Go2 EDU + AgileX PiPER + Racket:
#   1. Tri-Band High-Z specialist RL jump profiles (`nominal`, `highz`, `ext_highz`)
#   2. Causal Directed Oblique Jump Vectoring (Left/Right ±Y lateral leap & High-Z -X backward leap)
#   3. Live 100 Hz Go2 69%-SoC BMS I^2*t pulse guard (`sum(|tau_est|) > 225 Nm` smooth Kp taper, tau_ff=0)
#   4. Causal post-hit landing catch & upright standing `settle_kd=1.45` (zero bounce & micro-jitter)
#   5. Real-PiPER-clean (<0.95x real torque envelope) 3D target-adaptive 0g overhead smash!
#
# Progressive testing ladder (ALWAYS start with 10A before oblique 10B/10C!):
#   - Default (`stage10a_adv_highz_smash`, 4.8s): Vertical Extreme High-Z jump-smash + live BMS guard
#   - `--stage stage10b_oblique_left_smash` (5.0s): Directed Left-Wide (+Y) oblique jump + J1=+28deg smash
#   - `--stage stage10c_oblique_back_highz` (5.0s): Directed Backward-Upward (-X) High-Z jump-smash
#   - `--mode intercept` (optional): Live UDP / Remote R1 / Keyboard [t] / sim-ball 3D oblique interception!
#
# Prerequisites:
#   1. Clear >= 2.5 m x 2.5 m high-friction rubber mat with slack overhead safety tether
#      (leave >= 0.6 m clearance left for 10B and >= 0.6 m behind for 10C!).
#   2. PiPER powered ON, CAN `can0` UP at 1 Mbps, racket securely fastened and clear.
#   3. Battery >= 70%, motor temps < 50C.
# Controls:
#   - Gentle sit    : Keyboard [ENTER] | Go2 Remote [L2+A]
#   - Instant E-STOP: Go2 Remote [L2+B / L1+L2 / Start] | Keyboard [SPACE / ESC / Ctrl+C]
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"
export CYCLONEDDS_HOME="$ROOT/cyclonedds_0102"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
IFACE="${GO2_IFACE:-enx9c69d36ff46a}"
CAN_IF="${PIPER_CAN:-can0}"
STAGE="stage10a_adv_highz_smash"
DURATION_OVERRIDE=""
MODE_OVERRIDE="live"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--stage" && $# -ge 2 ]]; then
    STAGE="$2"
    shift 2
  elif [[ "$1" == "--duration-s" && $# -ge 2 ]]; then
    DURATION_OVERRIDE="$2"
    shift 2
  elif [[ "$1" == "--mode" && $# -ge 2 ]]; then
    MODE_OVERRIDE="$2"
    shift 2
  else
    EXTRA_ARGS+=("$1")
    shift
  fi
done
if [[ -z "$DURATION_OVERRIDE" ]]; then
  if [[ "$STAGE" == "stage10a_adv_highz_smash" ]]; then
    DURATION_OVERRIDE="4.8"
  else
    DURATION_OVERRIDE="5.0"
  fi
fi
exec env PYTHONPATH=. .venv/bin/python sim2real_test/real_robot_test_runner.py \
  --mode "$MODE_OVERRIDE" --stage "$STAGE" \
  --go2-iface "$IFACE" --piper-can "$CAN_IF" \
  --pre-move-s 4.0 --duration-s "$DURATION_OVERRIDE" \
  --release-high-level --i-understand-hardware-risk "${EXTRA_ARGS[@]}"
