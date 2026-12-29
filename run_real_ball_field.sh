#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# Pin single-threaded BLAS so 100 Hz real-time LowCmd + CAN control loop never stalls on thread locks
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Combined verified wrapped-shuttle v_term = 6.41 m/s (k = 0.2388 /m)
DRAG_VTERM="${DRAG_VTERM:-6.41}"
# Dec-29 V3 post-remount straightened-racket 6-DoF calibration (J3=2.2mm, J5=1.9mm, 14/14 clean evening runs!)
JOINT_CALIB_JSON="${JOINT_CALIB_JSON:-sim2real_test/weights/fzmotion_joint_calib_v3_dec29_postremount.json}"
# Dec-29 77-shot V3 evening SysID optimal marks (Holdout X@1.48m=-1.74m, Y@1.48m=+0.194..+0.26m; AUTO-POS settles ~10cm behind GO2_X):
#   - Jump-smash (Stage 2 / Rung 1 / Rung MDM / Rung 2): GO2_X=-2.06, GO2_Y=+0.18 -> puts balls right in V3's centered sweetspot
#     (fixes 213842's +10.6cm lateral bias & -17.7cm high-racket bias together with 55-jump SysID apex_z=0.596m + 0xAD per-joint caps!)
GO2_X="${GO2_X:--2.06}"
GO2_X_STAND="${GO2_X_STAND:--2.12}"
GO2_Y="${GO2_Y:-0.18}"
GO2_YAW="${GO2_YAW:-1.0}"
# Exact 55-jump real 0xAD SysID timing: LEAD_TIME_S=0.71 aligns ball arrival with Go2 apex (fixes 213842 +80..+163ms early-jump retract!);
# PIPER_LEAD_S=0.015 (+ 0.105s SysID base = 120ms matching measured J2=114ms / J5=110ms / J3=96ms!)
LEAD_TIME_S="${LEAD_TIME_S:-0.71}"
LEAD_TIME_STAND_S="${LEAD_TIME_STAND_S:-0.48}"
PIPER_LEAD_S="${PIPER_LEAD_S:-0.015}"
MAX_SHOTS="${MAX_SHOTS:-5}"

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
  dry             Run offline zero-actuation dry-runs across all 4 progressive validation stages
  stage1_arm      LIVE Stage 1: Fixed Go2 calm stand + 6-DoF closed-loop arm smash (verify arm timing & face first!)
  stage2_jump     LIVE Stage 2: In-place Go2 jump + 6-DoF closed-loop smash (no auto-walk; place Go2 at mark)
  rung1           LIVE Stage 3 (Rung 1): Auto-position + oblique jump + 6-DoF closed-loop Hermite smash
  rung2 [scale]   LIVE Stage 4a (Rung 2): Zero-PyTorch 794D online RL jump-smash (default scale=0.50)
  rung_mdm [s]    LIVE Stage 4m (Recommended RL): Transformer-MDM + Soft-Replay + Full-Gap DR jump-smash (default scale=1.0)
  rung3           LIVE Stage 4b (Rung 3): Stage 11A 18-DoF online stepping RL catch/clear

Environment overrides (optional):
  AUTO_POS=1 ./run_real_ball_field.sh stage1_arm # Optional auto-walk to (GO2_X_STAND=-2.34, GO2_Y=+0.45) before fixed-Go2 strike
  GO2_X=-2.16 GO2_Y=0.45 ./run_real_ball_field.sh rung1
  GO2_X_S11=-2.32 ./run_real_ball_field.sh rung3
  DRAG_VTERM=6.41                                # Verified 28-shot wrapped-ball terminal velocity (m/s)
  MAX_SHOTS=3                                    # Shots per session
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
    echo "--- Dry-Run Stage 1 (Fixed Go2 + 6-DoF Closed-Loop Arm Smash) ---"
    .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode dry-run \
      --stage stage10_standing_arm_smash --track track_b_calib \
      --joint-calib-json "$JOINT_CALIB_JSON" \
      --drag-vterm "$DRAG_VTERM" --lead-time-s "$LEAD_TIME_STAND_S" --piper-lead-s "$PIPER_LEAD_S" --piper-high-follow
    echo "--- Dry-Run Stage 2 / Rung 1 (6-DoF Closed-Loop Jump-Smash, Track-B Calib) ---"
    .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode dry-run \
      --stage stage10a_adv_highz_smash --track track_b_calib \
      --joint-calib-json "$JOINT_CALIB_JSON" \
      --drag-vterm "$DRAG_VTERM" --lead-time-s "$LEAD_TIME_S" --piper-lead-s "$PIPER_LEAD_S" --piper-high-follow
    echo "--- Dry-Run Rung 2 (Track-A NumPy RL, scale=0.50) ---"
    .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode dry-run \
      --stage stage10a_adv_highz_smash --track track_a_numpy --rl-residual-scale 0.50 \
      --joint-calib-json "$JOINT_CALIB_JSON" \
      --drag-vterm "$DRAG_VTERM" --lead-time-s "$LEAD_TIME_S" --piper-lead-s "$PIPER_LEAD_S" --piper-high-follow
    echo "--- Dry-Run Rung MDM (Transformer-MDM + Soft-Replay + Full-Gap DR, scale=1.0) ---"
    .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode dry-run \
      --stage stage10a_adv_highz_smash --track track_mdm_soft_replay --rl-residual-scale 1.0 \
      --joint-calib-json "$JOINT_CALIB_JSON" \
      --drag-vterm "$DRAG_VTERM" --lead-time-s "$LEAD_TIME_S" --piper-lead-s "$PIPER_LEAD_S" --piper-high-follow
    echo "--- Dry-Run Rung 3 (Stage 11A Normal Hit RL) ---"
    .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode dry-run \
      --stage stage11a_mid_center_clear \
      --joint-calib-json "$JOINT_CALIB_JSON" \
      --drag-vterm "$DRAG_VTERM" --lead-time-s 0.85 --piper-high-follow --piper-lead-s 0.04
    ;;
  stage1_arm)
    preflight_piper
    EXTRA_POS_ARGS=()
    if [[ "${AUTO_POS:-0}" == "1" ]]; then
      EXTRA_POS_ARGS=(--auto-position)
    fi
    exec .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode intercept \
      --stage stage10_standing_arm_smash --track track_b_calib \
      --go2-iface enx9c69d36ff46a --piper-can can0 \
      --joint-calib-json "$JOINT_CALIB_JSON" \
      --ball-report-json auto \
      --target-go2-x "$GO2_X_STAND" --target-go2-y "$GO2_Y" --target-go2-yaw-deg "$GO2_YAW" \
      "${EXTRA_POS_ARGS[@]}" \
      --mocap-port 15556 \
      --drag-vterm "$DRAG_VTERM" \
      --lead-time-s "$LEAD_TIME_STAND_S" --max-ball-age-ms 90 \
      --piper-high-follow --piper-lead-s "$PIPER_LEAD_S" \
      --max-shots "$MAX_SHOTS" --no-hold-after-motion \
      --release-high-level --i-understand-hardware-risk
    ;;
  stage2_jump)
    preflight_piper
    exec .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode intercept \
      --stage stage10a_adv_highz_smash --track track_b_calib \
      --go2-iface enx9c69d36ff46a --piper-can can0 \
      --joint-calib-json "$JOINT_CALIB_JSON" \
      --ball-report-json auto \
      --target-go2-x "$GO2_X" --target-go2-y "$GO2_Y" --target-go2-yaw-deg "$GO2_YAW" \
      --mocap-port 15556 \
      --drag-vterm "$DRAG_VTERM" \
      --lead-time-s "$LEAD_TIME_S" --max-ball-age-ms 90 \
      --piper-high-follow --piper-lead-s "$PIPER_LEAD_S" \
      --max-shots "$MAX_SHOTS" --no-hold-after-motion \
      --release-high-level --i-understand-hardware-risk
    ;;
  rung1)
    preflight_piper
    exec .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode intercept \
      --stage stage10a_adv_highz_smash --track track_b_calib \
      --go2-iface enx9c69d36ff46a --piper-can can0 \
      --joint-calib-json "$JOINT_CALIB_JSON" \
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
      --joint-calib-json "$JOINT_CALIB_JSON" \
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
  rung_mdm)
    preflight_piper
    RL_SCALE="${2:-1.0}"
    exec .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode intercept \
      --stage stage10a_adv_highz_smash --track track_mdm_soft_replay \
      --rl-residual-scale "$RL_SCALE" \
      --go2-iface enx9c69d36ff46a --piper-can can0 \
      --joint-calib-json "$JOINT_CALIB_JSON" \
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
    GO2_X_S11="${GO2_X_S11:--2.36}"
    exec .venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode intercept \
      --stage stage11a_mid_center_clear \
      --go2-iface enx9c69d36ff46a --piper-can can0 \
      --joint-calib-json "$JOINT_CALIB_JSON" \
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
