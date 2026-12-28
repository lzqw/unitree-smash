#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# Combined 28-shot (20 prior + 8 Dec-28) verified wrapped-shuttle v_term = 6.41 m/s (k = 0.2388 /m)
DRAG_VTERM="${DRAG_VTERM:-6.41}"
# Dec-28 5-shot digital-twin optimal stand pose: (-2.18, +0.40) centers the entire ±10cm arrival band [-2.16, -2.28]
# directly inside the 5/5 sweet-spot hit envelope (mean 3D error = 4.3-5.3 cm, max = 6.1-6.8 cm!)
GO2_X="${GO2_X:--2.18}"
GO2_Y="${GO2_Y:-0.40}"
GO2_YAW="${GO2_YAW:-1.0}"
# SysID-calibrated against 164131 & 165753 full-0xAD telemetry (40ms delay + 60ms tau, collinear J2/J3/J5 slew):
# LEAD_TIME_S=0.70 + PIPER_LEAD_S=0.02 aligns physical sweet-spot whip with ball arrival across all 5 real shots!
LEAD_TIME_S="${LEAD_TIME_S:-0.70}"
PIPER_LEAD_S="${PIPER_LEAD_S:-0.02}"
MAX_SHOTS="${MAX_SHOTS:-3}"

preflight_piper() {
  ./bringup_can0.sh >/dev/null
  PYTHONPATH=. .venv/bin/python -c '
import time, json
from piper_sdk import C_PiperInterface_V2
p = C_PiperInterface_V2("can0")
p.ConnectPort()
time.sleep(0.12)
st = p.GetArmStatus().arm_status
j = p.GetArmJointMsgs().joint_state
lo = p.GetArmLowSpdInfoMsgs()
vols = [round(getattr(lo, f"motor_{i}").vol * 0.1, 1) for i in range(1, 7)]
j_deg = [round(getattr(j, f"joint_{i}") * 1e-3, 2) for i in range(1, 7)]
print("[PREFLIGHT-PIPER]", json.dumps({"ctrl_mode": int(st.ctrl_mode), "teach_status": int(st.teach_status), "err_code": int(st.err_code), "vols_v": vols, "j_sdk_deg": j_deg}))
assert int(st.teach_status) != 1, f"PiPER stuck in teach_status={st.teach_status}; power-cycle PiPER!"
assert min(vols) >= 20.0, f"PiPER 24V rail low: {vols} V!"
assert -55.0 <= j_deg[5] <= 185.0, f"PiPER J6={j_deg[5]} deg near -67.4 deg hard stop; rotate J6 > 0 deg first!"
'
}

usage() {
  cat <<EOF
Usage: ./run_real_ball_field.sh <cmd> [args...]

Commands:
  mocap           Terminal 1: Start 677Hz FZMotion fzm_world UDP bridge (127.0.0.1:15556)
  check           Bring up PiPER can0 and run read-only Go2+PiPER hardware probe (zero actuation)
  dry             Run offline zero-actuation dry-runs for Rung 1 / Rung 2 / Rung 3
  rung1           LIVE Rung 1: Option A upgraded +29-31cm oblique jump-smash + airborne re-aim
  rung2 [scale]   LIVE Rung 2: Zero-PyTorch online RL jump-smash (track_a_numpy, default scale=0.50)
  rung3           LIVE Rung 3: Option B Stage 11A 18-DoF online stepping RL catch/clear

Environment overrides (optional):
  GO2_X=-2.18 ./run_real_ball_field.sh rung1   # Dec-28 5-shot digital-twin optimal mark for 16.6 m/s launcher
  GO2_X_S11=-2.32 ./run_real_ball_field.sh rung3 # Stage 11A z=1.15m sweet-spot mark (x_local ~ +0.30m)
  DRAG_VTERM=6.41                              # Verified 28-shot wrapped-ball terminal velocity (m/s)
  MAX_SHOTS=3                                  # Shots per session
EOF
}

cmd="${1:-help}"
case "$cmd" in
  mocap)
    exec /home/lzqw/mocap_probe_venv/bin/python /home/lzqw/mocap_raw_receiver.py | \
      .venv/bin/python sim2real_test/fzmotion_wholebody_calibrator.py track-stdin \
        --frame-mode fzm_world \
        --net-mask-json sim2real_test/weights/net_mask_v1.json \
        --min-ball-speed-mps 2.2 \
        --mocap-udp-out 127.0.0.1:15556
    ;;
  check)
    ./bringup_can0.sh
    exec ./run_probe.sh
    ;;
  dry)
    echo "--- Dry-Run Rung 1 (Track-B Calib) ---"
    .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode dry-run \
      --stage stage10a_adv_highz_smash --track track_b_calib \
      --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v1.json \
      --drag-vterm "$DRAG_VTERM" --lead-time-s "$LEAD_TIME_S" --piper-lead-s "$PIPER_LEAD_S" --piper-high-follow
    echo "--- Dry-Run Rung 2 (Track-A NumPy RL, scale=0.50) ---"
    .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode dry-run \
      --stage stage10a_adv_highz_smash --track track_a_numpy --rl-residual-scale 0.50 \
      --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v1.json \
      --drag-vterm "$DRAG_VTERM" --lead-time-s "$LEAD_TIME_S" --piper-lead-s "$PIPER_LEAD_S" --piper-high-follow
    echo "--- Dry-Run Rung 3 (Stage 11A Normal Hit RL) ---"
    .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode dry-run \
      --stage stage11a_mid_center_clear \
      --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v1.json \
      --drag-vterm "$DRAG_VTERM" --lead-time-s 0.85 --piper-high-follow --piper-lead-s 0.04
    ;;
  rung1)
    preflight_piper
    exec .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode intercept \
      --stage stage10a_adv_highz_smash --track track_b_calib \
      --go2-iface enx9c69d36ff46a --piper-can can0 \
      --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v1.json \
      --ball-report-json auto \
      --target-go2-x "$GO2_X" --target-go2-y "$GO2_Y" --target-go2-yaw-deg "$GO2_YAW" \
      --auto-position --auto-reposition \
      --mocap-port 15556 \
      --drag-vterm "$DRAG_VTERM" \
      --lead-time-s "$LEAD_TIME_S" --max-ball-age-ms 90 \
      --piper-high-follow --piper-lead-s "$PIPER_LEAD_S" \
      --max-shots "$MAX_SHOTS" --no-hold-after-motion \
      --release-high-level --i-understand-hardware-risk
    ;;
  rung2)
    preflight_piper
    RL_SCALE="${2:-0.50}"
    exec .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode intercept \
      --stage stage10a_adv_highz_smash --track track_a_numpy \
      --rl-residual-scale "$RL_SCALE" \
      --go2-iface enx9c69d36ff46a --piper-can can0 \
      --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v1.json \
      --ball-report-json auto \
      --target-go2-x "$GO2_X" --target-go2-y "$GO2_Y" --target-go2-yaw-deg "$GO2_YAW" \
      --auto-position --auto-reposition \
      --mocap-port 15556 \
      --drag-vterm "$DRAG_VTERM" \
      --lead-time-s "$LEAD_TIME_S" --max-ball-age-ms 90 \
      --piper-high-follow --piper-lead-s "$PIPER_LEAD_S" \
      --max-shots "$MAX_SHOTS" --no-hold-after-motion \
      --release-high-level --i-understand-hardware-risk
    ;;
  rung3)
    preflight_piper
    GO2_X_S11="${GO2_X_S11:--2.32}"
    exec .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode intercept \
      --stage stage11a_mid_center_clear \
      --go2-iface enx9c69d36ff46a --piper-can can0 \
      --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v1.json \
      --ball-report-json auto \
      --target-go2-x "$GO2_X_S11" --target-go2-y "$GO2_Y" --target-go2-yaw-deg "$GO2_YAW" \
      --auto-position --auto-reposition \
      --mocap-port 15556 \
      --drag-vterm "$DRAG_VTERM" \
      --lead-time-s 0.85 --max-ball-age-ms 90 \
      --piper-high-follow --piper-lead-s 0.04 \
      --max-shots "$MAX_SHOTS" --no-hold-after-motion \
      --release-high-level --i-understand-hardware-risk
    ;;
  *)
    usage
    ;;
esac
