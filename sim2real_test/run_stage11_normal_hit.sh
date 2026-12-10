#!/usr/bin/env bash
# Test Engineering 7 (Stage 11_0 & Stage 11A..11I): Complete Achievable Normal Badminton Hitting
# Motion Feasibility Test Launcher (`eth_normal_hit` `champion_physx_v2`, 21.47 kg, pure-NumPy 100 Hz).
#
# Progressive 10-motion commissioning order (ALWAYS attach overhead safety tether & start with 11-0!):
#   stage11_0_standby                  (4.0s) : 站立待机与 21.47kg 静站力矩/BMS 体检基准
#   stage11a_mid_center_clear          (4.2s) : 中位正手高远回中 (z=1.08m -> deep_center)
#   stage11b_low_lift                  (4.2s) : 低球屈膝挑后场 (z=0.82m -> deep_center)
#   stage11c_high_clear                (4.2s) : 高球重叠带原地伸腿高击 (z=1.40m -> deep_center)
#   stage11d_forehand_left_crosscourt  (4.5s) : 左侧移正手斜线回左后场 (Δy=+0.42m -> deep_left)
#   stage11e_backhand_right_crosscourt (4.5s) : 右侧移反手斜线回右后场 (Δy=-0.42m -> deep_right)
#   stage11f_front_net_drop            (4.5s) : 上网前移缓冲搓放网前小球 (Δx=+0.55m -> front_drop)
#   stage11g_backcourt_retreat_clear   (4.5s) : 后撤步底线深球回击 (Δx=-0.38m -> deep_center)
#   stage11h_wide_lunge_left_right     (7.0s) : 宽幅左右双侧跨步大变线救球 (2 拍连击)
#   stage11i_rally_4shot_medley       (10.8s) : 全场 4 拍连续拉锯综合检验 (中位→网前→左斜→高球)
#
# Usage:
#   ./run_stage11_normal_hit.sh                                           # Defaults to stage11_0_standby (live)
#   ./run_stage11_normal_hit.sh --stage stage11a_mid_center_clear         # Single live hitting motion
#   ./run_stage11_normal_hit.sh --stage stage11d_forehand_left_crosscourt --piper-high-follow
#   ./run_stage11_normal_hit.sh --all-dry-run                             # Zero-actuation dry-run of all 10 motions
#   ./run_stage11_normal_hit.sh --mode dry-run --stage stage11i_rally_4shot_medley
#   ./run_stage11_normal_hit.sh --no-piper --stage stage11a_mid_center_clear
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

IFACE="${GO2_IFACE:-enx9c69d36ff46a}"
CAN="${PIPER_CAN:-can0}"
STAGE="stage11_0_standby"
MODE="live"
DURATION_OVERRIDE=""
NO_PIPER=0
PIPER_HIGH_FOLLOW=1
ALL_DRY_RUN=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --duration-s) DURATION_OVERRIDE="$2"; shift 2 ;;
    --go2-iface) IFACE="$2"; shift 2 ;;
    --piper-can) CAN="$2"; shift 2 ;;
    --no-piper) NO_PIPER=1; shift ;;
    --piper-high-follow) PIPER_HIGH_FOLLOW=1; shift ;;
    --no-piper-high-follow) PIPER_HIGH_FOLLOW=0; shift ;;
    --all-dry-run) ALL_DRY_RUN=1; shift ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

_default_dur() {
  case "$1" in
    stage11_0_standby) echo "4.0" ;;
    stage11a_mid_center_clear|stage11b_low_lift|stage11c_high_clear) echo "4.2" ;;
    stage11d_forehand_left_crosscourt|stage11e_backhand_right_crosscourt|stage11f_front_net_drop|stage11g_backcourt_retreat_clear) echo "4.5" ;;
    stage11h_wide_lunge_left_right) echo "7.0" ;;
    stage11i_rally_4shot_medley) echo "10.8" ;;
    *) echo "4.5" ;;
  esac
}

if [[ "$ALL_DRY_RUN" -eq 1 ]]; then
  echo "=== Test Engineering 7: All 10 Normal-Hit Motions Offline Dry-Run (ZERO motor actuation) ==="
  for st in \
    stage11_0_standby \
    stage11a_mid_center_clear \
    stage11b_low_lift \
    stage11c_high_clear \
    stage11d_forehand_left_crosscourt \
    stage11e_backhand_right_crosscourt \
    stage11f_front_net_drop \
    stage11g_backcourt_retreat_clear \
    stage11h_wide_lunge_left_right \
    stage11i_rally_4shot_medley; do
    dur="$(_default_dur "$st")"
    PYTHONPATH=. "$PY" sim2real_test/real_robot_test_runner.py \
      --mode dry-run --stage "$st" --duration-s "$dur"
  done
  echo "=== ALL 10 NORMAL-HIT MOTIONS DRY-RUN PASSED ==="
  exit 0
fi

if [[ -z "$DURATION_OVERRIDE" ]]; then
  DURATION_OVERRIDE="$(_default_dur "$STAGE")"
fi

if [[ "$MODE" == "dry-run" ]]; then
  exec env PYTHONPATH=. "$PY" sim2real_test/real_robot_test_runner.py \
    --mode dry-run --stage "$STAGE" --duration-s "$DURATION_OVERRIDE" "${EXTRA_ARGS[@]}"
fi

PIPER_ARGS=()
if [[ "$NO_PIPER" -eq 0 ]]; then
  PIPER_ARGS=(--piper-can "$CAN")
  if [[ "$PIPER_HIGH_FOLLOW" -eq 1 ]]; then
    PIPER_ARGS+=(--piper-high-follow)
  fi
fi

echo "================================================================================"
echo "  QuadSmash Test Engineering 7 — ETH Normal-Hit Whole-Body Motion Test"
echo "  Stage       : $STAGE (duration ${DURATION_OVERRIDE}s, mode=$MODE)"
echo "  Policy      : champion_physx_v2 (100 Hz pure-NumPy, Kp=38, Kd=1.45, tau_ff=0)"
echo "  Hardware    : Go2=$IFACE | PiPER=${CAN} (high_follow_0xAD=${PIPER_HIGH_FOLLOW})"
echo "  E-STOP      : Go2 Remote [L2+B / L1+L2 / Start] | Keyboard [SPACE / ESC / Ctrl+C]"
echo "  SAFETY      : >= 2.5m x 2.5m mat | Overhead tether | Go2 SoC >= 65% | Temp < 50C"
echo "================================================================================"

exec env PYTHONPATH=. "$PY" sim2real_test/real_robot_test_runner.py \
  --mode "$MODE" \
  --stage "$STAGE" \
  --go2-iface "$IFACE" \
  "${PIPER_ARGS[@]}" \
  --duration-s "$DURATION_OVERRIDE" \
  --release-high-level \
  --i-understand-hardware-risk \
  "${EXTRA_ARGS[@]}"
