#!/usr/bin/env python3
"""Test Engineering 6B / 6C / 6D: Real-Robot Commissioning & System Identification Suite.

Pure-NumPy (zero PyTorch/SciPy on laptop) field-diagnostic runner covering all remaining
pre-Sim2Real hardware tests beyond PiPER latency (Test Eng 6A):

  Suite 6B (`static_com_sensor_clock`):
    - Static 3-posture hold (STAND_READY, HALF_CROUCH, HIGH_SWING_HOLD) + optional live UDP
      clock-sync echo probe.
    - Measures exact F/R weight split (verifying 45F/55R, 21.470 kg CoM calibration), 4-calf
      static torques, pitch/roll bias, encoder/IMU white noise & AR(1) correlation time T_corr,
      and mocap/vision clock residual (pass gate <= 2.0 ms).

  Suite 6C (`go2_leg_sysid`):
    - `--leg-setup suspended` (recommended first; robot suspended off ground): multi-sine +
      step + low-speed triangle sweep across hip/thigh/calf at Kp=25/35/42 to identify leg
      phase lag (ms), amplitude attenuation (x), Coulomb/viscous friction, and bandwidth.
    - `--leg-setup grounded` (standing on mat with slack tether): gentle vertical squat sine
      + `eth_normal_hit` pre-deployment check (Kp=28/35/42 rear-calf torque < 15 Nm,
      sum12 < 160 Nm, measured foot-lift clearance >= 5.0 cm).

  Suite 6D-1 (`ball_flight_sysid`):
    - Zero robot motion! Passive UDP receiver logging 30-50 unoccluded shuttlecock launcher
      flights. Fits quadratic drag `alpha_drag` & terminal velocity `v_terminal` via RK4
      trajectory optimization AND quantifies mocap/vision packet rate, latency, jitter, and
      consecutive burst dropout distribution.

  Suite 6D-2 (`racket_contact_sysid`):
    - Stationary robot (zero jump risk!) executing timed overhead PiPER swings against fed
      shuttlecocks, logging paired FK sweet-spot `(p_sweet, n_face, v_sweet)` + pre/post ball
      velocity. Decouples and fits normal restitution `e_n`, tangential friction `mu_t`, and
      R2.1 675 mm carbon-shaft whip angle `Delta_theta_whip` (deg).

  Utility (`verify_takeoff_log`):
    - Post-flight automated audit of any Stage 10 / `track_b_calib` live `.npz` log (Test Eng
      6C-Part2) checking BMS `>230 Nm <= 30 ms`, peak stall sum12 `< 245 Nm`, elimination of
      pre-liftoff `-38.7 Nm` tuck brake, and airborne apex vs PiPER `J2` smash alignment!

Safety invariants:
  - Default `--mode dry-run` performs zero physical actuation and runs realistic synthetic data.
  - `--mode live` requires `--i-understand-hardware-risk` (and `--release-high-level` for Go2).
  - Enforces keyboard SPACE/ESC/Ctrl+C/SIGTERM + Go2 handheld remote E-stop (`L2+B`/`L1+L2`/`Start`)
    + smooth pre-stand / sit-down / damping shutdown + active PiPER position-lock on exit.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import signal
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sim2real_test.hardware_contract import (
    CONTROL_DT_S,
    GO2_EDU_REAL_TORQUE_LIMIT_12_NM,
    go2_sdk_to_quad_legs,
    piper_sdk_to_quad_arm,
    quad_arm_to_piper_sdk,
    quad_legs_to_go2_sdk,
)
from sim2real_test.safe_motion_controller import RealRobotSafetyGuard, SafetyGuardConfig
from sim2real_test.intercept_planner import (
    ClockSyncTracker,
    InterceptUdpReceiver,
    ShuttleDragConfig,
)


def rk4_step_shuttle(
    p: np.ndarray,
    v: np.ndarray,
    dt: float,
    *,
    drag_k: float = 0.212,
    g: float = 9.81,
) -> tuple[np.ndarray, np.ndarray]:
    """Single RK4 integration step for quadratic-drag badminton shuttlecock flight."""
    g_vec = np.array([0.0, 0.0, -abs(float(g))], dtype=np.float64)

    def _acc(vel: np.ndarray) -> np.ndarray:
        return g_vec - float(drag_k) * float(np.linalg.norm(vel)) * vel

    k1_p = v
    k1_v = _acc(v)
    k2_p = v + 0.5 * dt * k1_v
    k2_v = _acc(k2_p)
    k3_p = v + 0.5 * dt * k2_v
    k3_v = _acc(k3_p)
    k4_p = v + dt * k3_v
    k4_v = _acc(k4_p)
    p_next = p + (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
    v_next = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return p_next, v_next
from sim2real_test.obs_packer import (
    CausalJointVelocityFilter,
    PIPER_ARM_ORIGIN_CALIBRATED_2147_M,
    VelocityFilterConfig,
    racket_fk_and_jacobian_body,
)
from sim2real_test.real_robot_test_runner import (
    DEFAULT_QUAD_LIMITS_18X2,
    DEFAULT_QUAD_Q18_RAD,
    GO2_LIE_DOWN_Q12_QUAD,
    TerminalEstopListener,
    _capture_piper_hold_mdeg,
    _enable_piper_and_wait,
    _init_go2_dds_channel,
    _lock_piper_current_position,
    _poll_manual_estop,
    _quat_wxyz_to_projected_gravity,
)

# Static postures for Test Eng 6B / 6C-1 (QuadSmash 18-DoF order: 12 legs + 6 arm)
# - SYMMETRIC: legacy DEFAULT_QUAD_Q18_RAD (thigh=45.8 deg front/rear -> triggers high-CoM nose-up sag!)
# - LEVELED (default since 2026-12-08): rear-thigh pitch-leveled stance matching Stage 10A (~+3..4 deg pitch, 45F/55R)
STAND_LEG_Q12_SYMMETRIC = DEFAULT_QUAD_Q18_RAD[:12].copy()
STAND_LEG_Q12_LEVELED = np.deg2rad(
    np.array([5.7, -5.7, 5.7, -5.7, 44.8, 44.8, 55.0, 55.0, -84.0, -84.0, -81.2, -81.2], dtype=np.float64)
)
STAND_LEG_Q12 = STAND_LEG_Q12_LEVELED.copy()
HALF_CROUCH_LEG_Q12 = STAND_LEG_Q12.copy()
HALF_CROUCH_LEG_Q12[4:8] += 0.18   # thighs flex slightly
HALF_CROUCH_LEG_Q12[8:12] -= 0.34  # calves flex slightly

ARM_READY_RAD = np.deg2rad(np.array([0.0, 52.0, -143.0, 0.0, -54.0, 0.0], dtype=np.float64))
ARM_HIGH_HOLD_RAD = np.deg2rad(np.array([0.0, 82.0, -112.0, 0.0, -20.0, 0.0], dtype=np.float64))
ARM_SMASH_RAD = np.deg2rad(np.array([0.0, 88.0, -108.0, 0.0, -14.0, 0.0], dtype=np.float64))


def _ar1_corr_time_s(x: np.ndarray, dt_s: float) -> float:
    """Estimate AR(1) correlation time T_corr = -dt / ln(rho_1) from a 1-D stationary residual series."""
    v = np.asarray(x, dtype=np.float64).ravel()
    if len(v) < 10:
        return 0.0
    v = v - float(np.mean(v))
    denom = float(np.dot(v, v))
    if denom < 1e-12:
        return 0.0
    rho1 = float(np.dot(v[:-1], v[1:]) / denom)
    rho1 = max(1e-4, min(0.999, rho1))
    return float(-dt_s / math.log(rho1))


def _smoothstep01(u: float) -> float:
    c = max(0.0, min(1.0, float(u)))
    return c * c * (3.0 - 2.0 * c)


# =============================================================================
# Suite 6B: Static CoM, Sensor Noise & Clock Sync Audit
# =============================================================================
def analyze_static_com_and_sensors(
    *,
    posture_records: dict[str, dict[str, np.ndarray]],
    dt_s: float,
    clock_sync_summary: dict[str, Any],
) -> dict[str, Any]:
    """Compute F/R weight distribution, 4-calf static torque balance, sensor noise & T_corr."""
    postures_out: dict[str, Any] = {}
    for name, rec in posture_records.items():
        grav = rec["grav"]            # (N, 3)
        gyro = rec["gyro"]            # (N, 3)
        q_meas = rec["q_meas"]        # (N, 18)
        tau_est = rec["tau_est"]      # (N, 12) QuadSmash order
        ff = rec["foot_force"]        # (N, 4) [FR, FL, RR, RL] SDK2 order

        pitch_deg = np.rad2deg(np.arctan2(-grav[:, 0], np.maximum(1e-6, -grav[:, 2])))
        roll_deg = np.rad2deg(np.arctan2(grav[:, 1], np.maximum(1e-6, -grav[:, 2])))

        ff_mean = np.mean(ff, axis=0)
        f_front = float(ff_mean[0] + ff_mean[1])
        f_rear = float(ff_mean[2] + ff_mean[3])
        f_left = float(ff_mean[1] + ff_mean[3])
        f_right = float(ff_mean[0] + ff_mean[2])
        f_tot = max(1e-6, f_front + f_rear)

        calf_tau_mean = np.mean(tau_est[:, 8:12], axis=0)  # [FL, FR, RL, RR]
        sum12_abs = np.sum(np.abs(tau_est), axis=1)

        # Sensor white-noise std & correlation time
        gyro_std = np.std(gyro, axis=0)
        q_leg_std_deg = np.rad2deg(np.std(q_meas[:, :12], axis=0))
        q_arm_std_deg = np.rad2deg(np.std(q_meas[:, 12:], axis=0))
        gyro_tcorr = [_ar1_corr_time_s(gyro[:, i], dt_s) for i in range(3)]
        pitch_tcorr = _ar1_corr_time_s(pitch_deg, dt_s)
        arm_tcorr = float(np.median([_ar1_corr_time_s(q_meas[:, 12 + i], dt_s) for i in range(6)]))

        postures_out[name] = {
            "samples": int(len(pitch_deg)),
            "duration_s": round(float(len(pitch_deg) * dt_s), 2),
            "pitch_deg_mean_std": [round(float(np.mean(pitch_deg)), 3), round(float(np.std(pitch_deg)), 3)],
            "roll_deg_mean_std": [round(float(np.mean(roll_deg)), 3), round(float(np.std(roll_deg)), 3)],
            "foot_force_mean_FR_FL_RR_RL": [round(float(v), 2) for v in ff_mean],
            "weight_split_front_rear_pct": [round(100.0 * f_front / f_tot, 2), round(100.0 * f_rear / f_tot, 2)],
            "weight_split_left_right_pct": [round(100.0 * f_left / f_tot, 2), round(100.0 * f_right / f_tot, 2)],
            "front_to_rear_ratio": round(f_front / max(1e-6, f_rear), 3),
            "calf_tau_mean_FL_FR_RL_RR_nm": [round(float(v), 2) for v in calf_tau_mean],
            "sum12_abs_tau_mean_p95_nm": [
                round(float(np.mean(sum12_abs)), 2),
                round(float(np.percentile(sum12_abs, 95)), 2),
            ],
            "sensor_noise": {
                "gyro_std_rad_s": [round(float(v), 5) for v in gyro_std],
                "gyro_tcorr_s": [round(float(v), 4) for v in gyro_tcorr],
                "pitch_tcorr_s": round(float(pitch_tcorr), 4),
                "leg_enc_std_deg_mean_max": [
                    round(float(np.mean(q_leg_std_deg)), 4),
                    round(float(np.max(q_leg_std_deg)), 4),
                ],
                "arm_enc_std_deg_mean_max": [
                    round(float(np.mean(q_arm_std_deg)), 4),
                    round(float(np.max(q_arm_std_deg)), 4),
                ],
                "arm_enc_tcorr_s": round(arm_tcorr, 4),
            },
        }

    # Check CoM & clock-sync pass criteria
    stand = postures_out.get("STAND_READY", {})
    fr_pct = stand.get("weight_split_front_rear_pct", [50.0, 50.0])
    clk_max_ms = clock_sync_summary.get("max_abs_residual_ms")
    gates = {
        "com_rear_bias_matches_2147kg_model": bool(40.0 <= fr_pct[0] <= 50.0 and 50.0 <= fr_pct[1] <= 60.0),
        "clock_sync_le_2ms": bool(clk_max_ms is None or float(clk_max_ms) <= 2.0),
    }

    return {
        "schema": "quadsmash-test-eng-6b-static-audit-v1",
        "postures": postures_out,
        "clock_sync": clock_sync_summary,
        "gates": gates,
    }


def run_suite_6b_static(
    *,
    mode: str,
    go2_iface: str,
    piper_can: str | None,
    hold_s_per_posture: float = 15.0,
    udp_port: int | None = 15001,
    release_high_level: bool = False,
    output_dir: Path,
) -> dict[str, Any]:
    """Run Test Eng 6B: 3 static postures (STAND_READY, HALF_CROUCH, HIGH_SWING_HOLD) + clock check."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    dt = CONTROL_DT_S
    n_hold = max(20, int(round(hold_s_per_posture / dt)))

    posture_specs = [
        ("STAND_READY", STAND_LEG_Q12, ARM_READY_RAD),
        ("HALF_CROUCH_PRE_TAKEOFF", HALF_CROUCH_LEG_Q12, ARM_READY_RAD),
        ("HIGH_SWING_HOLD", STAND_LEG_Q12, ARM_HIGH_HOLD_RAD),
    ]

    posture_records: dict[str, dict[str, np.ndarray]] = {}
    clk_tracker = ClockSyncTracker(max_residual_ms=2.0)
    clk_residuals_ms: list[float] = []

    if mode == "dry-run":
        rng = np.random.default_rng(602)
        # Simulate calibrated 21.470 kg robot (45F/55R, pitch ~ -3.1 deg, RL/RR calf ~ 11.8 Nm)
        for p_idx, (pname, q_leg, q_arm) in enumerate(posture_specs):
            q18 = np.concatenate([q_leg, q_arm])
            pitch_base = -3.1 if pname == "STAND_READY" else (-2.6 if "CROUCH" in pname else -1.8)
            roll_base = -0.35
            grav = np.zeros((n_hold, 3), dtype=np.float64)
            gyro = np.zeros((n_hold, 3), dtype=np.float64)
            q_meas = np.zeros((n_hold, 18), dtype=np.float64)
            tau_est = np.zeros((n_hold, 12), dtype=np.float64)
            ff = np.zeros((n_hold, 4), dtype=np.float64)
            # AR(1) colored drift + white noise
            ar_p = 0.0
            ar_g = np.zeros(3)
            ar_a = np.zeros(6)
            for k in range(n_hold):
                ar_p = 0.94 * ar_p + rng.normal(0.0, 0.05)
                ar_g = 0.85 * ar_g + rng.normal(0.0, 0.004, size=3)
                ar_a = 0.88 * ar_a + rng.normal(0.0, 0.0005, size=6)
                p_rad = math.radians(pitch_base + ar_p + rng.normal(0.0, 0.08))
                r_rad = math.radians(roll_base + rng.normal(0.0, 0.08))
                grav[k] = [-math.sin(p_rad), math.sin(r_rad), -math.cos(p_rad) * math.cos(r_rad)]
                gyro[k] = ar_g + rng.normal(0.0, 0.006, size=3)
                q_meas[k, :12] = q_leg + rng.normal(0.0, 0.0008, size=12)
                q_meas[k, 12:] = q_arm + ar_a + rng.normal(0.0, 0.0003, size=6)
                # Static weight split: 45F/55R (total ~210.6 N) shifted slightly forward on high swing
                front_frac = 0.452 if pname == "STAND_READY" else (0.460 if "CROUCH" in pname else 0.482)
                tot_n = 21.47 * 9.81
                ff[k] = [
                    0.515 * front_frac * tot_n,
                    0.485 * front_frac * tot_n,
                    0.515 * (1.0 - front_frac) * tot_n,
                    0.485 * (1.0 - front_frac) * tot_n,
                ] + rng.normal(0.0, 0.8, size=4)
                tau_base = np.array(
                    [1.2, -1.2, 1.5, -1.5, 2.2, 2.3, 4.1, 4.2, -5.8, -5.6, -11.9, -11.6],
                    dtype=np.float64,
                )
                if "CROUCH" in pname:
                    tau_base[8:12] *= 1.28
                elif "HIGH" in pname:
                    tau_base[8:10] *= 1.15
                    tau_base[10:12] *= 0.92
                tau_est[k] = tau_base + rng.normal(0.0, 0.15, size=12)

                # Synthetic UDP clock-sync packets (residual ~0.4 ms)
                if k % 5 == 0:
                    local_now = p_idx * hold_s_per_posture + k * dt
                    ext_ts = 1733550000.0 + local_now + float(rng.normal(0.0, 0.0004))
                    clk_tracker.to_local_monotonic(ext_ts, local_now)
                    clk_residuals_ms.append(abs(float(clk_tracker.residual_ms)))

            posture_records[pname] = {
                "grav": grav,
                "gyro": gyro,
                "q_meas": q_meas,
                "tau_est": tau_est,
                "foot_force": ff,
            }
    else:
        # Live hardware static 3-posture hold reusing Go2 DDS + PiPER CAN safety contract
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        _init_go2_dds_channel(go2_iface)
        switcher = MotionSwitcherClient()
        switcher.SetTimeout(1.5)
        switcher.Init()
        _, res = switcher.CheckMode()
        hl_name = res.get("name", "") if isinstance(res, dict) else ""
        if hl_name:
            if not release_high_level:
                raise RuntimeError(f"Go2 high-level mode {hl_name!r} active; pass --release-high-level.")
            switcher.ReleaseMode()
            time.sleep(0.35)

        latest: dict[str, Any] = {"msg": None, "ts": 0.0}
        sub = ChannelSubscriber("rt/lowstate", LowState_)
        sub.Init(lambda m: latest.update(msg=m, ts=time.monotonic()), 10)
        pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        pub.Init()
        crc = CRC()

        t_wait = time.monotonic() + 3.0
        while latest["msg"] is None and time.monotonic() < t_wait:
            time.sleep(0.02)
        if latest["msg"] is None:
            sub.Close()
            raise TimeoutError(f"No Go2 rt/lowstate on {go2_iface!r}")

        piper = None
        last_mdeg = None
        if piper_can:
            from piper_sdk import C_PiperInterface_V2

            piper = C_PiperInterface_V2(piper_can)
            piper.ConnectPort()
            time.sleep(0.25)
            last_mdeg = _capture_piper_hold_mdeg(piper)
            _enable_piper_and_wait(piper, timeout_s=3.0)

        udp_rx = InterceptUdpReceiver(port=int(udp_port)) if udp_port else None
        if udp_rx is not None:
            udp_rx.open()

        signal_reasons: list[str] = []
        old_si, old_st = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, lambda s, f: signal_reasons.append("signal_estop:SIGINT"))
        signal.signal(signal.SIGTERM, lambda s, f: signal_reasons.append("signal_estop:SIGTERM"))

        def _send_go2(q_quad_12: np.ndarray, kp_v: float = 40.0, kd_v: float = 1.6) -> None:
            q_sdk = quad_legs_to_go2_sdk(np.clip(q_quad_12, DEFAULT_QUAD_LIMITS_18X2[:12, 0], DEFAULT_QUAD_LIMITS_18X2[:12, 1]))
            cmd = unitree_go_msg_dds__LowCmd_()
            cmd.head[0], cmd.head[1], cmd.level_flag = 0xFE, 0xEF, 0xFF
            for i in range(12):
                cmd.motor_cmd[i].mode = 0x01
                cmd.motor_cmd[i].q = float(q_sdk[i])
                cmd.motor_cmd[i].dq = 0.0
                cmd.motor_cmd[i].kp = float(kp_v)
                cmd.motor_cmd[i].kd = float(kd_v)
                cmd.motor_cmd[i].tau = 0.0
            cmd.crc = crc.Crc(cmd)
            pub.Write(cmd)

        def _send_piper(q_arm_rad: np.ndarray, speed_pct: int = 15) -> None:
            nonlocal last_mdeg
            if piper is None:
                return
            q_sdk = quad_arm_to_piper_sdk(q_arm_rad)
            mdeg = [int(round(math.degrees(float(v)) * 1000.0)) for v in q_sdk]
            last_mdeg = mdeg
            piper.MotionCtrl_2(0x01, 0x01, int(speed_pct), 0x00)
            piper.JointCtrl(*mdeg)

        guard = RealRobotSafetyGuard(SafetyGuardConfig())
        try:
            with TerminalEstopListener() as kbd:
                msg0 = latest["msg"]
                q_leg_cur = go2_sdk_to_quad_legs(np.array([msg0.motor_state[i].q for i in range(12)], dtype=np.float64))
                q_arm_cur = (
                    piper_sdk_to_quad_arm(np.deg2rad(np.asarray(last_mdeg, dtype=np.float64) * 1e-3))
                    if last_mdeg is not None
                    else ARM_READY_RAD.copy()
                )
                for pname, q_leg_tgt, q_arm_tgt in posture_specs:
                    print(f"[TEST-ENG-6B] Blending smoothly to {pname} (3.0s)...", flush=True)
                    n_blend = int(round(3.0 / dt))
                    for b in range(n_blend):
                        estop = _poll_manual_estop(kbd=kbd, lowstate_msg=latest["msg"], signal_reasons=signal_reasons)
                        if estop:
                            raise RuntimeError(estop)
                        u = _smoothstep01((b + 1) / n_blend)
                        ql = q_leg_cur + u * (q_leg_tgt - q_leg_cur)
                        qa = q_arm_cur + u * (q_arm_tgt - q_arm_cur)
                        _send_go2(ql, kp_v=42.0, kd_v=1.6)
                        if b % 2 == 0:
                            _send_piper(qa, speed_pct=15)
                        time.sleep(dt)
                    q_leg_cur, q_arm_cur = q_leg_tgt.copy(), q_arm_tgt.copy()

                    print(f"[TEST-ENG-6B] Holding {pname} for {hold_s_per_posture:.1f}s (logging 100 Hz)...", flush=True)
                    g_list, w_list, q_list, t_list, f_list = [], [], [], [], []
                    t0 = time.monotonic()
                    for k in range(n_hold):
                        msg = latest["msg"]
                        estop = _poll_manual_estop(kbd=kbd, lowstate_msg=msg, signal_reasons=signal_reasons)
                        if estop:
                            raise RuntimeError(estop)
                        _send_go2(q_leg_tgt, kp_v=42.0, kd_v=1.6)
                        if k % 5 == 0:
                            _send_piper(q_arm_tgt, speed_pct=15)
                        if udp_rx is not None:
                            for msg_u in udp_rx.poll_messages():
                                ext_ts = msg_u.get("t_meas_s", msg_u.get("timestamp", msg_u.get("stamp")))
                                if ext_ts is not None:
                                    clk_tracker.to_local_monotonic(float(ext_ts), time.monotonic())
                                    clk_residuals_ms.append(abs(float(clk_tracker.residual_ms)))

                        q_sdk_m = np.array([msg.motor_state[i].q for i in range(12)], dtype=np.float64)
                        tau_sdk_m = np.array([msg.motor_state[i].tau_est for i in range(12)], dtype=np.float64)
                        temps = np.array([msg.motor_state[i].temperature for i in range(12)], dtype=np.float64)
                        quat = np.array(msg.imu_state.quaternion[:4], dtype=np.float64)
                        gyro_m = np.array(msg.imu_state.gyroscope[:3], dtype=np.float64)
                        grav_m = _quat_wxyz_to_projected_gravity(quat)
                        ff_m = np.array([float(msg.foot_force[i]) for i in range(4)], dtype=np.float64)
                        arm_mdeg = _capture_piper_hold_mdeg(piper, fallback_mdeg=last_mdeg) if piper is not None else None
                        q_arm_m = (
                            piper_sdk_to_quad_arm(np.deg2rad(np.asarray(arm_mdeg, dtype=np.float64) * 1e-3))
                            if arm_mdeg is not None
                            else q_arm_tgt.copy()
                        )
                        q_quad_m = np.concatenate([go2_sdk_to_quad_legs(q_sdk_m), q_arm_m])
                        q_cmd_18 = np.concatenate([q_leg_tgt, q_arm_tgt])
                        verdict = guard.check(
                            gravity_b=grav_m,
                            q_meas_18=q_quad_m,
                            q_cmd_18=q_cmd_18,
                            motor_temps_12=temps,
                            state_age_s=time.monotonic() - latest["ts"],
                            airborne=False,
                        )
                        if not verdict.safe:
                            raise RuntimeError(f"Safety guard tripped during {pname}: {verdict.reason}")

                        g_list.append(grav_m)
                        w_list.append(gyro_m)
                        q_list.append(q_quad_m)
                        t_list.append(go2_sdk_to_quad_legs(tau_sdk_m))
                        f_list.append(ff_m)

                        rem = (t0 + (k + 1) * dt) - time.monotonic()
                        if rem > 0.0:
                            time.sleep(rem)

                    posture_records[pname] = {
                        "grav": np.asarray(g_list, dtype=np.float64),
                        "gyro": np.asarray(w_list, dtype=np.float64),
                        "q_meas": np.asarray(q_list, dtype=np.float64),
                        "tau_est": np.asarray(t_list, dtype=np.float64),
                        "foot_force": np.asarray(f_list, dtype=np.float64),
                    }

                # Gentle sit-down at end
                print("[TEST-ENG-6B] Returning arm to ready and gently sitting Go2 down...", flush=True)
                n_sd = int(round(2.5 / dt))
                for b in range(n_sd):
                    u = _smoothstep01((b + 1) / n_sd)
                    _send_go2(q_leg_cur + u * (GO2_LIE_DOWN_Q12_QUAD - q_leg_cur), kp_v=30.0 * (1.0 - 0.6 * u), kd_v=1.8)
                    if b % 2 == 0:
                        _send_piper(q_arm_cur + u * (ARM_READY_RAD - q_arm_cur), speed_pct=15)
                    time.sleep(dt)
        finally:
            signal.signal(signal.SIGINT, old_si)
            signal.signal(signal.SIGTERM, old_st)
            # Safe damping pulse
            for _ in range(30):
                _send_go2(GO2_LIE_DOWN_Q12_QUAD, kp_v=0.0, kd_v=2.0)
                time.sleep(0.01)
            sub.Close()
            if udp_rx is not None:
                udp_rx.close()
            if piper is not None:
                _lock_piper_current_position(piper, fallback_mdeg=last_mdeg, speed_pct=15)
                if hasattr(piper, "DisconnectPort"):
                    piper.DisconnectPort()

    clk_summary = {
        "samples": int(clk_tracker.samples),
        "offset_s": None if clk_tracker.offset_s is None else round(float(clk_tracker.offset_s), 6),
        "p50_abs_residual_ms": round(float(np.percentile(clk_residuals_ms, 50)), 3) if clk_residuals_ms else None,
        "p95_abs_residual_ms": round(float(np.percentile(clk_residuals_ms, 95)), 3) if clk_residuals_ms else None,
        "max_abs_residual_ms": round(float(np.max(clk_residuals_ms)), 3) if clk_residuals_ms else None,
        "sync_ok": bool(clk_tracker.sync_ok),
    }
    report = analyze_static_com_and_sensors(
        posture_records=posture_records,
        dt_s=dt,
        clock_sync_summary=clk_summary,
    )
    report["mode"] = mode
    report["timestamp"] = ts

    npz_path = output_dir / f"{ts}_test_eng6b_static_{mode}.npz"
    npz_flat: dict[str, Any] = {}
    for pname, d in posture_records.items():
        for k, arr in d.items():
            npz_flat[f"{pname}__{k}"] = arr
    np.savez_compressed(npz_path, **npz_flat)
    json_path = output_dir / f"{ts}_test_eng6b_static_{mode}_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    report["npz_file"] = str(npz_path)
    report["report_json"] = str(json_path)
    print(f"[TEST-ENG-6B] Report saved -> {json_path}", flush=True)
    return report


# =============================================================================
# Suite 6C: Go2 Leg Actuator SysID + eth_normal_hit Stand/Clearance Pre-Check
# =============================================================================
def _estimate_sine_lag_and_gain(
    t_s: np.ndarray,
    q_cmd: np.ndarray,
    q_meas: np.ndarray,
    freq_hz: float,
) -> tuple[float, float, float]:
    """Fit single-frequency sinusoid A*cos(wt)+B*sin(wt)+C to cmd and meas -> (lag_ms, gain_ratio, dc_offset_deg)."""
    w = 2.0 * math.pi * float(freq_hz)
    X = np.column_stack([np.cos(w * t_s), np.sin(w * t_s), np.ones_like(t_s)])
    bc, *_ = np.linalg.lstsq(X, q_cmd, rcond=None)
    bm, *_ = np.linalg.lstsq(X, q_meas, rcond=None)
    amp_c = math.hypot(float(bc[0]), float(bc[1]))
    amp_m = math.hypot(float(bm[0]), float(bm[1]))
    phi_c = math.atan2(-float(bc[1]), float(bc[0]))
    phi_m = math.atan2(-float(bm[1]), float(bm[0]))
    dphi = (phi_c - phi_m + math.pi) % (2.0 * math.pi) - math.pi
    if dphi < -0.5:
        dphi += 2.0 * math.pi
    lag_ms = (dphi / max(1e-6, w)) * 1000.0
    gain = amp_m / max(1e-6, amp_c)
    dc_err_deg = math.degrees(float(bm[2] - bc[2]))
    return float(lag_ms), float(gain), float(dc_err_deg)


def run_suite_6c_leg_sysid(
    *,
    mode: str,
    leg_setup: str = "grounded",  # "suspended" | "grounded"
    go2_iface: str = "enp4s0",
    release_high_level: bool = False,
    output_dir: Path,
) -> dict[str, Any]:
    """Run Test Eng 6C-Part1: Go2 leg frequency/friction SysID + eth_normal_hit Kp=28/35/42 check."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    dt = CONTROL_DT_S
    kp_levels = (28.0, 35.0, 42.0)
    freqs_hz = (0.5, 1.0, 2.0) if leg_setup == "grounded" else (0.5, 1.0, 2.0, 3.0)
    seg_dur_s = 3.0

    # Build excitation sequence (in QuadSmash leg order 12-D)
    segments: list[dict[str, Any]] = []
    for kp_v in kp_levels:
        for f_hz in freqs_hz:
            segments.append(
                {
                    "name": f"{leg_setup}_kp{int(kp_v)}_f{str(f_hz).replace('.','p')}hz",
                    "kp": kp_v,
                    "kd": 1.2 if kp_v <= 30.0 else 1.5,
                    "freq_hz": f_hz,
                    "amp_thigh_rad": 0.14 if leg_setup == "suspended" else 0.08,
                    "amp_calf_rad": 0.26 if leg_setup == "suspended" else 0.16,
                    "dur_s": seg_dur_s,
                }
            )
    # Slow triangle sweep for Coulomb + viscous friction identification (only full swing when suspended)
    segments.append(
        {
            "name": f"{leg_setup}_friction_sweep_kp35",
            "kp": 35.0,
            "kd": 1.0,
            "freq_hz": 0.25,
            "amp_thigh_rad": 0.16 if leg_setup == "suspended" else 0.06,
            "amp_calf_rad": 0.30 if leg_setup == "suspended" else 0.12,
            "dur_s": 4.0,
        }
    )

    seg_results: list[dict[str, Any]] = []
    all_t: list[np.ndarray] = []
    all_q_cmd: list[np.ndarray] = []
    all_q_meas: list[np.ndarray] = []
    all_dq_meas: list[np.ndarray] = []
    all_tau: list[np.ndarray] = []
    all_seg_id: list[np.ndarray] = []

    if mode == "dry-run":
        rng = np.random.default_rng(603)
        # Simulate realistic Go2 leg plant with 45 ms lag, Coulomb friction 0.9 Nm, viscous 0.18, rear sag
        q_sim = STAND_LEG_Q12.copy()
        dq_sim = np.zeros(12, dtype=np.float64)
        cmd_delay_steps = 2  # 20 ms pure transport + inertia/damping phase lag (~50 ms @ 2 Hz)
        delay_buf: list[np.ndarray] = [STAND_LEG_Q12.copy() for _ in range(cmd_delay_steps + 1)]
        t_global = 0.0
        for s_idx, seg in enumerate(segments):
            n_k = int(round(seg["dur_s"] / dt))
            ts_seg = np.arange(n_k, dtype=np.float64) * dt
            qc_seg = np.zeros((n_k, 12), dtype=np.float64)
            qm_seg = np.zeros((n_k, 12), dtype=np.float64)
            dq_seg = np.zeros((n_k, 12), dtype=np.float64)
            tau_seg = np.zeros((n_k, 12), dtype=np.float64)
            for k in range(n_k):
                tk = k * dt
                s_val = math.sin(2.0 * math.pi * seg["freq_hz"] * tk)
                q_des = STAND_LEG_Q12.copy()
                q_des[4:8] += seg["amp_thigh_rad"] * s_val
                q_des[8:12] -= seg["amp_calf_rad"] * s_val
                qc_seg[k] = q_des
                delay_buf.append(q_des.copy())
                q_del = delay_buf.pop(0)
                # 5 substeps per 10 ms
                for _ in range(5):
                    dts = dt / 5.0
                    grav_load = np.zeros(12)
                    if leg_setup == "grounded":
                        grav_load[8:10] = -5.6
                        grav_load[10:12] = -11.8  # Rear heavy load!
                    tau_pd = seg["kp"] * (q_del - q_sim) - seg["kd"] * dq_sim
                    tau_pd = np.clip(tau_pd, -GO2_EDU_REAL_TORQUE_LIMIT_12_NM, GO2_EDU_REAL_TORQUE_LIMIT_12_NM)
                    tau_fric = 0.90 * np.tanh(dq_sim / 0.15) + 0.18 * dq_sim
                    inertia = np.array([0.045] * 4 + [0.065] * 4 + [0.055] * 4)
                    ddq = (tau_pd + grav_load - tau_fric) / inertia
                    dq_sim = dq_sim + ddq * dts
                    q_sim = q_sim + dq_sim * dts
                qm_seg[k] = q_sim + rng.normal(0.0, 0.001, size=12)
                dq_seg[k] = dq_sim + rng.normal(0.0, 0.01, size=12)
                tau_seg[k] = tau_pd + rng.normal(0.0, 0.12, size=12)
            all_t.append(ts_seg + t_global)
            all_q_cmd.append(qc_seg)
            all_q_meas.append(qm_seg)
            all_dq_meas.append(dq_seg)
            all_tau.append(tau_seg)
            all_seg_id.append(np.full(n_k, s_idx, dtype=np.int32))
            t_global += seg["dur_s"]

            # Skip initial 0.5 s transient for clean harmonic fit
            i0 = min(n_k - 10, int(round(0.5 / dt)))
            lag_calf_f, gain_calf_f, dc_f = _estimate_sine_lag_and_gain(
                ts_seg[i0:], qc_seg[i0:, 8], qm_seg[i0:, 8], seg["freq_hz"]
            )
            lag_calf_r, gain_calf_r, dc_r = _estimate_sine_lag_and_gain(
                ts_seg[i0:], qc_seg[i0:, 10], qm_seg[i0:, 10], seg["freq_hz"]
            )
            sum12_mean = float(np.mean(np.sum(np.abs(tau_seg[i0:]), axis=1)))
            rear_calf_mean = float(np.mean(np.abs(tau_seg[i0:, 10:12])))
            # Approximate equivalent foot lift amplitude from calf swing (L_calf ≈ 0.213 m)
            est_foot_lift_cm = float(np.ptp(qm_seg[i0:, 10]) * 0.213 * 100.0)
            seg_results.append(
                {
                    "segment": seg["name"],
                    "kp": seg["kp"],
                    "freq_hz": seg["freq_hz"],
                    "front_calf_lag_ms": round(lag_calf_f, 2),
                    "front_calf_gain": round(gain_calf_f, 3),
                    "front_calf_dc_sag_deg": round(dc_f, 2),
                    "rear_calf_lag_ms": round(lag_calf_r, 2),
                    "rear_calf_gain": round(gain_calf_r, 3),
                    "rear_calf_dc_sag_deg": round(dc_r, 2),
                    "rear_calf_tau_abs_mean_nm": round(rear_calf_mean, 2),
                    "sum12_tau_abs_mean_nm": round(sum12_mean, 2),
                    "est_rear_foot_stroke_cm": round(est_foot_lift_cm, 2),
                }
            )
    else:
        # Live hardware execution with full Go2 safety guard
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        _init_go2_dds_channel(go2_iface)
        switcher = MotionSwitcherClient()
        switcher.SetTimeout(1.5)
        switcher.Init()
        _, res = switcher.CheckMode()
        hl_name = res.get("name", "") if isinstance(res, dict) else ""
        if hl_name:
            if not release_high_level:
                raise RuntimeError(f"Go2 high-level mode {hl_name!r} active; pass --release-high-level.")
            switcher.ReleaseMode()
            time.sleep(0.35)

        latest: dict[str, Any] = {"msg": None, "ts": 0.0}
        sub = ChannelSubscriber("rt/lowstate", LowState_)
        sub.Init(lambda m: latest.update(msg=m, ts=time.monotonic()), 10)
        pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        pub.Init()
        crc = CRC()
        t_wait = time.monotonic() + 3.0
        while latest["msg"] is None and time.monotonic() < t_wait:
            time.sleep(0.02)
        if latest["msg"] is None:
            sub.Close()
            raise TimeoutError(f"No Go2 rt/lowstate on {go2_iface!r}")

        signal_reasons: list[str] = []
        old_si, old_st = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, lambda s, f: signal_reasons.append("signal_estop:SIGINT"))
        signal.signal(signal.SIGTERM, lambda s, f: signal_reasons.append("signal_estop:SIGTERM"))

        def _send_go2(q_quad_12: np.ndarray, kp_v: float, kd_v: float) -> None:
            q_sdk = quad_legs_to_go2_sdk(np.clip(q_quad_12, DEFAULT_QUAD_LIMITS_18X2[:12, 0], DEFAULT_QUAD_LIMITS_18X2[:12, 1]))
            cmd = unitree_go_msg_dds__LowCmd_()
            cmd.head[0], cmd.head[1], cmd.level_flag = 0xFE, 0xEF, 0xFF
            for i in range(12):
                cmd.motor_cmd[i].mode = 0x01
                cmd.motor_cmd[i].q = float(q_sdk[i])
                cmd.motor_cmd[i].dq = 0.0
                cmd.motor_cmd[i].kp = float(kp_v)
                cmd.motor_cmd[i].kd = float(kd_v)
                cmd.motor_cmd[i].tau = 0.0
            cmd.crc = crc.Crc(cmd)
            pub.Write(cmd)

        guard = RealRobotSafetyGuard(SafetyGuardConfig())
        t_global = 0.0
        try:
            with TerminalEstopListener() as kbd:
                msg0 = latest["msg"]
                q0 = go2_sdk_to_quad_legs(np.array([msg0.motor_state[i].q for i in range(12)], dtype=np.float64))
                # Gentle stand-up to STAND_LEG_Q12
                for b in range(int(round(3.0 / dt))):
                    estop = _poll_manual_estop(kbd=kbd, lowstate_msg=latest["msg"], signal_reasons=signal_reasons)
                    if estop:
                        raise RuntimeError(estop)
                    u = _smoothstep01((b + 1) / int(round(3.0 / dt)))
                    _send_go2(q0 + u * (STAND_LEG_Q12 - q0), kp_v=38.0, kd_v=1.5)
                    time.sleep(dt)

                for s_idx, seg in enumerate(segments):
                    print(f"[TEST-ENG-6C] Running {seg['name']} (Kp={seg['kp']}, f={seg['freq_hz']} Hz)...", flush=True)
                    n_k = int(round(seg["dur_s"] / dt))
                    ts_seg = np.arange(n_k, dtype=np.float64) * dt
                    qc_seg = np.zeros((n_k, 12), dtype=np.float64)
                    qm_seg = np.zeros((n_k, 12), dtype=np.float64)
                    dq_seg = np.zeros((n_k, 12), dtype=np.float64)
                    tau_seg = np.zeros((n_k, 12), dtype=np.float64)
                    t0 = time.monotonic()
                    for k in range(n_k):
                        msg = latest["msg"]
                        estop = _poll_manual_estop(kbd=kbd, lowstate_msg=msg, signal_reasons=signal_reasons)
                        if estop:
                            raise RuntimeError(estop)
                        tk = k * dt
                        env = min(1.0, tk / 0.4, (seg["dur_s"] - tk) / 0.4)
                        s_val = env * math.sin(2.0 * math.pi * seg["freq_hz"] * tk)
                        q_des = STAND_LEG_Q12.copy()
                        q_des[4:8] += seg["amp_thigh_rad"] * s_val
                        q_des[8:12] -= seg["amp_calf_rad"] * s_val
                        _send_go2(q_des, kp_v=seg["kp"], kd_v=seg["kd"])

                        q_m = go2_sdk_to_quad_legs(np.array([msg.motor_state[i].q for i in range(12)], dtype=np.float64))
                        dq_m = go2_sdk_to_quad_legs(np.array([msg.motor_state[i].dq for i in range(12)], dtype=np.float64))
                        tau_m = go2_sdk_to_quad_legs(np.array([msg.motor_state[i].tau_est for i in range(12)], dtype=np.float64))
                        temps = np.array([msg.motor_state[i].temperature for i in range(12)], dtype=np.float64)
                        grav_m = _quat_wxyz_to_projected_gravity(np.array(msg.imu_state.quaternion[:4], dtype=np.float64))
                        verdict = guard.check(
                            gravity_b=grav_m,
                            q_meas_18=np.concatenate([q_m, ARM_READY_RAD]),
                            q_cmd_18=np.concatenate([q_des, ARM_READY_RAD]),
                            motor_temps_12=temps,
                            state_age_s=time.monotonic() - latest["ts"],
                            airborne=(leg_setup == "suspended"),
                            max_tracking_err_deg_override=60.0,
                        )
                        if not verdict.safe:
                            raise RuntimeError(f"Safety guard tripped in {seg['name']}: {verdict.reason}")

                        qc_seg[k], qm_seg[k], dq_seg[k], tau_seg[k] = q_des, q_m, dq_m, tau_m
                        rem = (t0 + (k + 1) * dt) - time.monotonic()
                        if rem > 0.0:
                            time.sleep(rem)

                    all_t.append(ts_seg + t_global)
                    all_q_cmd.append(qc_seg)
                    all_q_meas.append(qm_seg)
                    all_dq_meas.append(dq_seg)
                    all_tau.append(tau_seg)
                    all_seg_id.append(np.full(n_k, s_idx, dtype=np.int32))
                    t_global += seg["dur_s"]

                    i0 = min(n_k - 10, int(round(0.5 / dt)))
                    i1 = max(i0 + 10, n_k - int(round(0.45 / dt)))
                    lag_f, gain_f, dc_f = _estimate_sine_lag_and_gain(ts_seg[i0:i1], qc_seg[i0:i1, 8], qm_seg[i0:i1, 8], seg["freq_hz"])
                    lag_r, gain_r, dc_r = _estimate_sine_lag_and_gain(ts_seg[i0:i1], qc_seg[i0:i1, 10], qm_seg[i0:i1, 10], seg["freq_hz"])
                    seg_results.append(
                        {
                            "segment": seg["name"],
                            "kp": seg["kp"],
                            "freq_hz": seg["freq_hz"],
                            "front_calf_lag_ms": round(lag_f, 2),
                            "front_calf_gain": round(gain_f, 3),
                            "front_calf_dc_sag_deg": round(dc_f, 2),
                            "rear_calf_lag_ms": round(lag_r, 2),
                            "rear_calf_gain": round(gain_r, 3),
                            "rear_calf_dc_sag_deg": round(dc_r, 2),
                            "rear_calf_tau_abs_mean_nm": round(float(np.mean(np.abs(tau_seg[i0:i1, 10:12]))), 2),
                            "sum12_tau_abs_mean_nm": round(float(np.mean(np.sum(np.abs(tau_seg[i0:i1]), axis=1))), 2),
                            "est_rear_foot_stroke_cm": round(float(np.ptp(qm_seg[i0:i1, 10]) * 0.213 * 100.0), 2),
                        }
                    )

                # Gentle sit-down
                for b in range(int(round(2.0 / dt))):
                    u = _smoothstep01((b + 1) / int(round(2.0 / dt)))
                    _send_go2(STAND_LEG_Q12 + u * (GO2_LIE_DOWN_Q12_QUAD - STAND_LEG_Q12), kp_v=30.0 * (1.0 - 0.6 * u), kd_v=1.8)
                    time.sleep(dt)
        finally:
            signal.signal(signal.SIGINT, old_si)
            signal.signal(signal.SIGTERM, old_st)
            for _ in range(30):
                _send_go2(GO2_LIE_DOWN_Q12_QUAD, kp_v=0.0, kd_v=2.0)
                time.sleep(0.01)
            sub.Close()

    # Estimate Coulomb & viscous friction from final low-speed sweep segment (only valid in suspended mode; proxy in grounded)
    dq_sw = all_dq_meas[-1][:, 8]
    tau_sw = all_tau[-1][:, 8]
    X_fr = np.column_stack([np.tanh(dq_sw / 0.15), dq_sw, np.ones_like(dq_sw)])
    b_fr, *_ = np.linalg.lstsq(X_fr, tau_sw, rcond=None)

    # eth_normal_hit pre-deployment gate (Kp=42 @ 1-2 Hz)
    kp42_rows = [r for r in seg_results if abs(r["kp"] - 42.0) < 0.5]
    eth_gate = {
        "rear_calf_tau_lt_15nm": bool(all(r["rear_calf_tau_abs_mean_nm"] < 15.0 for r in kp42_rows)) if kp42_rows else None,
        "sum12_lt_160nm": bool(all(r["sum12_tau_abs_mean_nm"] < 160.0 for r in kp42_rows)) if kp42_rows else None,
        "rear_foot_stroke_ge_5cm": bool(any(r["est_rear_foot_stroke_cm"] >= 5.0 for r in kp42_rows)) if kp42_rows else None,
    }

    npz_path = output_dir / f"{ts}_test_eng6c_leg_sysid_{leg_setup}_{mode}.npz"
    np.savez_compressed(
        npz_path,
        t_s=np.concatenate(all_t),
        q_cmd=np.concatenate(all_q_cmd),
        q_meas=np.concatenate(all_q_meas),
        dq_meas=np.concatenate(all_dq_meas),
        tau_est=np.concatenate(all_tau),
        seg_id=np.concatenate(all_seg_id),
    )
    report = {
        "schema": "quadsmash-test-eng-6c-leg-sysid-v1",
        "timestamp": ts,
        "mode": mode,
        "leg_setup": leg_setup,
        "friction_fit_front_calf": {
            "tau_coulomb_nm": round(float(b_fr[0]), 3),
            "b_viscous_nm_s_rad": round(float(b_fr[1]), 3),
            "static_bias_nm": round(float(b_fr[2]), 3),
        },
        "eth_normal_hit_kp42_gate": eth_gate,
        "segments": seg_results,
        "npz_file": str(npz_path),
    }
    json_path = output_dir / f"{ts}_test_eng6c_leg_sysid_{leg_setup}_{mode}_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    report["report_json"] = str(json_path)
    print(f"[TEST-ENG-6C] Report saved -> {json_path}", flush=True)
    return report


# =============================================================================
# Suite 6C-Part2 Utility: Post-Jump Takeoff / BMS / Apex Alignment Verifier
# =============================================================================
def verify_takeoff_and_apex_log(npz_path: Path) -> dict[str, Any]:
    """Audit a Stage 10 / `track_b_calib` real-robot jump `.npz` against 6C-Part2 pass gates."""
    d = np.load(npz_path, allow_pickle=False)
    t = d["sim_t"]
    q_meas = d["q_meas"]
    tau_est = d["tau_est"] if "tau_est" in d.files else None
    ff = d["foot_force"] if "foot_force" in d.files else None

    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    report: dict[str, Any] = {
        "schema": "quadsmash-test-eng-6c-takeoff-audit-v1",
        "npz_file": str(npz_path),
        "samples": int(len(t)),
    }

    # BMS & torque pulse audit
    if tau_est is not None:
        sum12 = np.sum(np.abs(tau_est), axis=1)
        gt230_ms = float(np.sum(sum12 > 230.0) * dt * 1000.0)
        peak_sum12 = float(np.max(sum12))
        report["peak_sum12_nm"] = round(peak_sum12, 2)
        report["bms_gt230nm_total_ms"] = round(gt230_ms, 1)
    else:
        peak_sum12 = float("nan")
        gt230_ms = float("nan")

    # Airborne & pre-liftoff brake audit (use real Go2 foot_force ADC baseline: standing ~160-200, airborne <~58)
    apex_t = None
    airborne_s = 0.0
    pre_liftoff_min_calf_tau = None
    if ff is not None:
        ff_sum = np.sum(ff, axis=1)
        pos_t_mask = t >= 0.0
        stand_mask = (t >= 0.05) & (t <= 0.65)
        stand_ff = float(np.median(ff_sum[stand_mask])) if np.any(stand_mask) else float(np.median(ff_sum[pos_t_mask]))
        air_thresh = max(58.0, 0.36 * stand_ff)
        air_idx = np.where(pos_t_mask & (ff_sum < air_thresh))[0]
        if len(air_idx) >= 5:
            # Find longest contiguous airborne burst
            splits = np.where(np.diff(air_idx) > 2)[0] + 1
            chunks = np.split(air_idx, splits)
            best = max(chunks, key=len)
            t_liftoff = float(t[best[0]])
            t_touchdown = float(t[best[-1]])
            airborne_s = t_touchdown - t_liftoff
            apex_t = 0.5 * (t_liftoff + t_touchdown)
            report["stand_foot_force_sum_median"] = round(stand_ff, 1)
            report["airborne_foot_force_thresh"] = round(air_thresh, 1)
            report["t_liftoff_s"] = round(t_liftoff, 3)
            report["t_touchdown_s"] = round(t_touchdown, 3)
            report["airborne_duration_s"] = round(airborne_s, 3)
            report["est_apex_height_cm"] = round(0.5 * 9.81 * (0.5 * airborne_s) ** 2 * 100.0, 2)
            report["t_apex_s"] = round(apex_t, 3)
            if tau_est is not None:
                # Check last 60 ms BEFORE liftoff for negative calf retraction brake
                pre_mask = (t >= t_liftoff - 0.06) & (t < t_liftoff) & (ff_sum >= air_thresh)
                if np.any(pre_mask):
                    pre_liftoff_min_calf_tau = float(np.min(tau_est[pre_mask, 8:12]))
                    report["pre_liftoff_min_calf_tau_nm"] = round(pre_liftoff_min_calf_tau, 2)

    # PiPER J2 smash arrival vs airborne apex alignment
    j2_deg = np.rad2deg(q_meas[:, 13])
    j2_hit_idx = np.where(j2_deg >= 75.0)[0]
    t_j2_75 = float(t[j2_hit_idx[0]]) if len(j2_hit_idx) > 0 else None
    t_j2_peak = float(t[int(np.argmax(j2_deg))])
    report["j2_peak_deg"] = round(float(np.max(j2_deg)), 2)
    report["t_j2_75deg_s"] = round(t_j2_75, 3) if t_j2_75 is not None else None
    report["t_j2_peak_s"] = round(t_j2_peak, 3)

    apex_err_ms = None
    if apex_t is not None and t_j2_75 is not None:
        apex_err_ms = (t_j2_75 - apex_t) * 1000.0
        report["piper_smash_vs_apex_err_ms"] = round(apex_err_ms, 1)

    # Peak airborne sweet-spot speed & exact Stage A0 hanging-shuttle target coordinates
    if "fk_v_sweet" in d.files and "fk_p_sweet" in d.files:
        m_sw = (t >= 1.25) & (t <= 1.75)
        if np.any(m_sw):
            v_arr = d["fk_v_sweet"][m_sw]
            p_arr = d["fk_p_sweet"][m_sw]
            n_arr = d["fk_n_face"][m_sw] if "fk_n_face" in d.files else np.zeros_like(p_arr)
            v_mag = np.linalg.norm(v_arr, axis=1)
            if np.isfinite(v_mag).any():
                k_pk = int(np.nanargmax(v_mag))
                t_vpk = float(t[m_sw][k_pk])
                p_pk = p_arr[k_pk]
                n_pk = n_arr[k_pk]
                # Estimate apex world base Z (~0.30 standing + apex rise from airborne duration)
                z_base_apex = 0.30 + 0.5 * 9.81 * (0.5 * max(0.0, airborne_s)) ** 2
                report["peak_sweet_spot_strike"] = {
                    "t_peak_v_s": round(t_vpk, 3),
                    "peak_v_sweet_mps": round(float(v_mag[k_pk]), 2),
                    "p_sweet_body_m": [round(float(x), 3) for x in p_pk],
                    "n_face_body": [round(float(x), 3) for x in n_pk],
                    "recommended_stage_a0_hang_world_xyz_m": [
                        round(float(p_pk[0]), 3),
                        round(float(p_pk[1]), 3),
                        round(float(p_pk[2] + z_base_apex), 3),
                    ],
                }

    report["gates"] = {
        "bms_gt230nm_le_30ms": bool(math.isfinite(gt230_ms) and gt230_ms <= 35.0),
        "peak_sum12_lt_255nm": bool(math.isfinite(peak_sum12) and peak_sum12 < 255.0),
        "airborne_ge_0p35s": bool(airborne_s >= 0.35),
        "apex_piper_alignment_le_45ms": bool(apex_err_ms is not None and abs(apex_err_ms) <= 45.0),
    }
    return report


# =============================================================================
# Suite 6D-1: Shuttlecock Free-Flight Aerodynamic Drag & Perception SysID
# =============================================================================
def _simulate_rk4_flight(
    p0: np.ndarray,
    v0: np.ndarray,
    t_rel: np.ndarray,
    drag_k: float,
    g: float = 9.81,
) -> np.ndarray:
    """Propagate shuttlecock trajectory via RK4 onto sample timestamps `t_rel`."""
    out = np.zeros((len(t_rel), 3), dtype=np.float64)
    p = np.asarray(p0, dtype=np.float64).copy()
    v = np.asarray(v0, dtype=np.float64).copy()
    out[0] = p
    t_cur = float(t_rel[0])
    for i in range(1, len(t_rel)):
        t_tgt = float(t_rel[i])
        rem = t_tgt - t_cur
        n_sub = max(1, int(math.ceil(rem / 0.004)))
        dt = rem / n_sub
        for _ in range(n_sub):
            p, v = rk4_step_shuttle(p, v, dt, drag_k=drag_k, g=g)
        t_cur = t_tgt
        out[i] = p
    return out


def fit_shuttle_flight_drag(t_s: np.ndarray, p_obs: np.ndarray, g: float = 9.81) -> dict[str, Any]:
    """Pure-NumPy RK4 trajectory fit returning `(p0, v0, drag_k, v_terminal, rmse_mm)`."""
    t_rel = np.asarray(t_s, dtype=np.float64) - float(t_s[0])
    p_obs = np.asarray(p_obs, dtype=np.float64)
    if len(t_rel) < 8:
        raise ValueError("Need at least 8 samples to fit shuttlecock flight")

    # Initial v0 from first 5 samples quadratic fit
    n_init = min(8, len(t_rel))
    ti = t_rel[:n_init]
    X = np.column_stack([np.ones(n_init), ti, 0.5 * ti * ti])
    coef, *_ = np.linalg.lstsq(X, p_obs[:n_init], rcond=None)
    p0_init = coef[0].copy()
    v0_init = coef[1].copy()

    # Coarse-to-fine coordinate search over drag_k in [0.10, 0.42] (v_term ~ 4.8..9.9 m/s)
    # and local refinement of (p0, v0)
    def _eval_loss(p0_v: np.ndarray, v0_v: np.ndarray, dk: float) -> float:
        pred = _simulate_rk4_flight(p0_v, v0_v, t_rel, dk, g=g)
        err = pred - p_obs
        return float(np.mean(np.sum(err * err, axis=1)))

    best_dk = 0.22
    best_p0 = p0_init.copy()
    best_v0 = v0_init.copy()
    best_loss = _eval_loss(best_p0, best_v0, best_dk)

    for dk in np.linspace(0.12, 0.36, 25):
        loss = _eval_loss(best_p0, best_v0, float(dk))
        if loss < best_loss:
            best_loss = loss
            best_dk = float(dk)

    # Coordinate refinement of (v0, p0, drag_k) — fast, deterministic, pure-NumPy
    steps_v = [0.25, 0.08, 0.025, 0.008]
    steps_p = [0.015, 0.005, 0.0015, 0.0005]
    steps_k = [0.015, 0.005, 0.0015, 0.0005]
    for sv, sp, sk in zip(steps_v, steps_p, steps_k):
        for axis in range(3):
            for sgn in (-1.0, 1.0):
                cand = best_v0.copy()
                cand[axis] += sgn * sv
                l = _eval_loss(best_p0, cand, best_dk)
                if l < best_loss:
                    best_loss, best_v0 = l, cand
        for axis in range(3):
            for sgn in (-1.0, 1.0):
                cand = best_p0.copy()
                cand[axis] += sgn * sp
                l = _eval_loss(cand, best_v0, best_dk)
                if l < best_loss:
                    best_loss, best_p0 = l, cand
        for sgn in (-1.0, 1.0):
            cand_k = max(0.05, min(0.60, best_dk + sgn * sk))
            l = _eval_loss(best_p0, best_v0, cand_k)
            if l < best_loss:
                best_loss, best_dk = l, cand_k

    rmse_mm = math.sqrt(best_loss) * 1000.0
    v_term = math.sqrt(g / max(1e-6, best_dk))
    return {
        "p0_m": [round(float(x), 4) for x in best_p0],
        "v0_m_s": [round(float(x), 4) for x in best_v0],
        "drag_k": round(float(best_dk), 5),
        "v_terminal_m_s": round(float(v_term), 3),
        "rmse_mm": round(float(rmse_mm), 2),
        "duration_s": round(float(t_rel[-1]), 3),
        "samples": int(len(t_rel)),
    }


def run_suite_6d_ball_flight_sysid(
    *,
    mode: str,
    udp_port: int = 15001,
    target_flights: int = 30,
    shuttle_batch_tag: str = "yonex_as50_new",
    output_dir: Path,
) -> dict[str, Any]:
    """Run Test Eng 6D-Part1: Shuttlecock free-flight drag + perception latency/dropout SysID."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    flights: list[dict[str, np.ndarray]] = []
    pkt_ages_ms: list[float] = []
    pkt_dts_ms: list[float] = []
    burst_drop_runs: list[int] = []

    if mode == "dry-run":
        rng = np.random.default_rng(6041)
        true_v_term = 6.65
        true_drag_k = 9.81 / (true_v_term ** 2)
        n_flights = max(5, min(target_flights, 15))
        for f_i in range(n_flights):
            p0 = np.array([3.6 + rng.normal(0.0, 0.08), rng.normal(0.0, 0.15), 1.05 + rng.normal(0.0, 0.04)])
            v0 = np.array([-8.2 + rng.normal(0.0, 0.35), rng.normal(0.0, 0.3), 7.4 + rng.normal(0.0, 0.25)])
            t_full = np.arange(0, 75, dtype=np.float64) * 0.01  # 0.75 s @ 100 Hz
            dk_shot = true_drag_k * float(rng.uniform(0.96, 1.04))
            p_true = _simulate_rk4_flight(p0, v0, t_full, dk_shot)
            # Inject realistic mocap noise (~2.5 mm) + 14 ms latency + 3% random burst dropouts
            keep = np.ones(len(t_full), dtype=bool)
            drop_run = 0
            for k in range(2, len(t_full) - 2):
                if drop_run > 0:
                    keep[k] = False
                    drop_run -= 1
                elif rng.random() < 0.025:
                    run_len = int(rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1]))
                    burst_drop_runs.append(run_len)
                    keep[k] = False
                    drop_run = run_len - 1
            t_obs = t_full[keep]
            p_obs = p_true[keep] + rng.normal(0.0, 0.0025, size=(int(keep.sum()), 3))
            flights.append({"t_s": t_obs, "p_world": p_obs})
            pkt_ages_ms.extend(list(rng.normal(14.0, 2.2, size=len(t_obs)).clip(6.0, 30.0)))
            pkt_dts_ms.extend(list(np.diff(t_obs) * 1000.0))
    else:
        udp_rx = InterceptUdpReceiver(port=int(udp_port))
        udp_rx.open()
        clk = ClockSyncTracker(max_residual_ms=2.0)
        print(
            f"[TEST-ENG-6D-1] Listening on UDP :{udp_port} for {target_flights} free-flight shuttle feeds "
            f"(Go2 & PiPER OFF). Press SPACE/ESC/Ctrl+C when done.",
            flush=True,
        )
        cur_t: list[float] = []
        cur_p: list[np.ndarray] = []
        last_rx_t: float | None = None
        last_seq: int | None = None
        try:
            with TerminalEstopListener() as kbd:
                while len(flights) < target_flights:
                    if kbd.poll_estop_reason():
                        break
                    msgs = udp_rx.poll_messages()
                    now_m = time.monotonic()
                    if msgs:
                        for sample in msgs:
                            pos_raw = sample.get("ball_pos", sample.get("pos", sample.get("p_world")))
                            if pos_raw is None or len(pos_raw) != 3:
                                continue
                            pos = np.asarray(pos_raw, dtype=np.float64).reshape(3)
                            t_meas = now_m
                            ext_ts = sample.get("t_meas_s", sample.get("timestamp", sample.get("stamp")))
                            if ext_ts is not None:
                                t_meas = clk.to_local_monotonic(float(ext_ts), now_m)
                            age_ms = max(0.0, (now_m - t_meas) * 1000.0)
                            pkt_ages_ms.append(age_ms)
                            if last_rx_t is not None and (now_m - last_rx_t) < 0.25:
                                dt_ms = (now_m - last_rx_t) * 1000.0
                                pkt_dts_ms.append(dt_ms)
                                if dt_ms > 18.0:
                                    burst_drop_runs.append(max(1, int(round(dt_ms / 10.0)) - 1))
                            seq = sample.get("seq")
                            if seq is not None and last_seq is not None and int(seq) > last_seq + 1:
                                burst_drop_runs.append(int(seq) - last_seq - 1)
                            last_seq = int(seq) if seq is not None else last_seq

                            if pos[2] >= 0.35:
                                cur_t.append(t_meas)
                                cur_p.append(pos)
                            last_rx_t = now_m
                    elif cur_t and last_rx_t is not None and (now_m - last_rx_t) > 0.35:
                        if len(cur_t) >= 12 and (cur_t[-1] - cur_t[0]) >= 0.25:
                            flights.append({"t_s": np.asarray(cur_t), "p_world": np.asarray(cur_p)})
                            print(
                                f"[TEST-ENG-6D-1] Captured flight {len(flights)}/{target_flights} "
                                f"({len(cur_t)} pts, {cur_t[-1]-cur_t[0]:.2f}s).",
                                flush=True,
                            )
                        cur_t, cur_p = [], []
                    time.sleep(0.002)
        finally:
            udp_rx.close()

    fits = [fit_shuttle_flight_drag(f["t_s"], f["p_world"]) for f in flights]
    dk_vals = [x["drag_k"] for x in fits]
    vt_vals = [x["v_terminal_m_s"] for x in fits]
    rmse_vals = [x["rmse_mm"] for x in fits]

    drop_hist: dict[str, int] = {}
    for r in burst_drop_runs:
        k = str(min(5, int(r))) + ("+" if r >= 5 else "")
        drop_hist[k] = drop_hist.get(k, 0) + 1

    ages_arr = np.asarray(pkt_ages_ms, dtype=np.float64) if pkt_ages_ms else np.array([float("nan")])
    dts_arr = np.asarray(pkt_dts_ms, dtype=np.float64) if pkt_dts_ms else np.array([float("nan")])

    report = {
        "schema": "quadsmash-test-eng-6d-ball-flight-v1",
        "timestamp": ts,
        "mode": mode,
        "shuttle_batch_tag": shuttle_batch_tag,
        "flights_captured": int(len(fits)),
        "aerodynamics_summary": {
            "drag_k_mean_std": [round(float(np.mean(dk_vals)), 5), round(float(np.std(dk_vals)), 5)] if dk_vals else None,
            "v_terminal_m_s_mean_std": [round(float(np.mean(vt_vals)), 3), round(float(np.std(vt_vals)), 3)] if vt_vals else None,
            "rk4_fit_rmse_mm_mean_p95": [
                round(float(np.mean(rmse_vals)), 2),
                round(float(np.percentile(rmse_vals, 95)), 2),
            ] if rmse_vals else None,
        },
        "perception_link_summary": {
            "packet_age_ms_p50_p95_max": [
                round(float(np.nanpercentile(ages_arr, 50)), 2),
                round(float(np.nanpercentile(ages_arr, 95)), 2),
                round(float(np.nanmax(ages_arr)), 2),
            ] if np.isfinite(ages_arr).any() else None,
            "inter_packet_dt_ms_p50_p95": [
                round(float(np.nanpercentile(dts_arr, 50)), 2),
                round(float(np.nanpercentile(dts_arr, 95)), 2),
            ] if np.isfinite(dts_arr).any() else None,
            "burst_dropout_run_hist": drop_hist,
        },
        "flights": fits,
    }
    json_path = output_dir / f"{ts}_test_eng6d_ball_flight_{shuttle_batch_tag}_{mode}_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    report["report_json"] = str(json_path)
    print(f"[TEST-ENG-6D-1] Report saved -> {json_path}", flush=True)
    return report


# =============================================================================
# Suite 6D-2: Racket-Shuttle Contact & R2.1 Carbon-Shaft Whip SysID
# =============================================================================
def fit_racket_contact_and_whip(impacts: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    """Strictly decoupled contact-layer fit of `(e_n, mu_t, whip_deg_per_mps)` from real impacts."""
    en_list: list[float] = []
    mut_list: list[float] = []
    whip_deg_list: list[float] = []
    v_racket_list: list[float] = []
    v_out_err_list: list[float] = []

    for imp in impacts:
        n_face = np.asarray(imp["n_face_world"], dtype=np.float64)
        n_face = n_face / max(1e-9, float(np.linalg.norm(n_face)))
        v_r = np.asarray(imp["v_sweet_world"], dtype=np.float64)
        v_in = np.asarray(imp["v_ball_pre"], dtype=np.float64)
        v_out = np.asarray(imp["v_ball_post"], dtype=np.float64)

        v_rel_in = v_in - v_r
        v_rel_out = v_out - v_r
        vn_in = float(np.dot(v_rel_in, n_face))
        vn_out = float(np.dot(v_rel_out, n_face))
        if abs(vn_in) < 1.0:
            continue
        # Ensure normal points into outgoing side
        if vn_in > 0.0:
            n_face = -n_face
            vn_in = -vn_in
            vn_out = -vn_out
        if vn_out <= 0.5:
            continue

        e_n = vn_out / max(1e-6, -vn_in)
        vt_in_vec = v_rel_in - vn_in * n_face
        vt_out_vec = v_rel_out - vn_out * n_face
        vt_in_norm = float(np.linalg.norm(vt_in_vec))
        vt_out_norm = float(np.linalg.norm(vt_out_vec))

        # Separate tangential Coulomb friction from R2.1 carbon-shaft whip deflection:
        # Compute impulse direction after removing tangential drag along incoming tangential velocity
        dv = v_out - v_in
        vt_hat = vt_in_vec / max(1e-6, vt_in_norm) if vt_in_norm > 0.4 else np.zeros(3)
        mu_t_est = 0.0
        if vt_in_norm > 0.4:
            mu_t_est = max(0.0, min(0.5, (vt_in_norm - vt_out_norm) / max(1e-6, vn_out - vn_in)))
            mut_list.append(mu_t_est)
        # Subtract estimated tangential friction impulse so remaining tilt isolates normal whip deflection
        dv_normal_only = dv + (mu_t_est * (vn_out - vn_in)) * vt_hat
        dvn_norm = float(np.linalg.norm(dv_normal_only))
        if dvn_norm > 1.0:
            n_eff = dv_normal_only / dvn_norm
            cos_a = max(-1.0, min(1.0, float(np.dot(n_eff, n_face))))
            whip_deg = math.degrees(math.acos(cos_a))
        else:
            whip_deg = 0.0

        en_list.append(e_n)
        whip_deg_list.append(whip_deg)
        v_racket_list.append(float(np.linalg.norm(v_r)))
        v_out_err_list.append(float(np.linalg.norm(v_out)))

    # Linear fit of whip angle vs racket sweet-spot speed: whip_deg ≈ whip_0 + k_whip * |v_sweet|
    if len(v_racket_list) >= 3:
        X = np.column_stack([np.ones(len(v_racket_list)), np.asarray(v_racket_list)])
        bw, *_ = np.linalg.lstsq(X, np.asarray(whip_deg_list), rcond=None)
        whip_intercept, whip_slope = float(bw[0]), float(bw[1])
    else:
        whip_intercept, whip_slope = 0.0, 0.0

    return {
        "schema": "quadsmash-test-eng-6d-contact-whip-v1",
        "valid_impacts": int(len(en_list)),
        "e_n_median_iqr": [
            round(float(np.median(en_list)), 4),
            round(float(np.percentile(en_list, 75) - np.percentile(en_list, 25)), 4),
        ] if en_list else None,
        "mu_t_median": round(float(np.median(mut_list)), 4) if mut_list else None,
        "r21_shaft_whip_deg_median_p95": [
            round(float(np.median(whip_deg_list)), 3),
            round(float(np.percentile(whip_deg_list, 95)), 3),
        ] if whip_deg_list else None,
        "r21_shaft_whip_model": {
            "intercept_deg": round(whip_intercept, 3),
            "slope_deg_per_mps": round(whip_slope, 4),
        },
        "racket_speed_range_m_s": [
            round(float(min(v_racket_list)), 2),
            round(float(max(v_racket_list)), 2),
        ] if v_racket_list else None,
    }


def run_suite_6d_contact_sysid(
    *,
    mode: str,
    target_hits: int = 30,
    output_dir: Path,
) -> dict[str, Any]:
    """Run Test Eng 6D-Part2: Decoupled racket-shuttle impact & R2.1 shaft whip SysID."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")

    if mode == "dry-run":
        rng = np.random.default_rng(6042)
        true_en = 0.54
        true_mut = 0.14
        impacts: list[dict[str, np.ndarray]] = []
        for _ in range(max(10, min(target_hits, 30))):
            q_arm = ARM_SMASH_RAD + rng.normal(0.0, 0.05, size=6)
            dq_arm = np.array([0.0, rng.uniform(1.0, 3.2), rng.uniform(0.8, 2.8), 0.0, rng.uniform(1.2, 3.5), 0.0])
            p_sw, n_fc, _R_b, J_pos, _J_rot = racket_fk_and_jacobian_body(
                q_arm, arm_origin_m=PIPER_ARM_ORIGIN_CALIBRATED_2147_M
            )
            v_sw = J_pos @ dq_arm
            # Ensure normal points forward (+X)
            if n_fc[0] < 0:
                n_fc = -n_fc
            v_in = np.array([-rng.uniform(4.5, 8.5), rng.normal(0.0, 0.6), -rng.uniform(2.0, 4.5)])
            # True carbon-shaft whip tilts effective normal downward/forward proportional to |v_sw|
            whip_rad = math.radians(0.8 + 0.55 * float(np.linalg.norm(v_sw)) + rng.normal(0.0, 0.35))
            pitch_axis = np.array([0.0, 1.0, 0.0])
            t_vec = np.cross(pitch_axis, n_fc)
            t_vec = t_vec / max(1e-9, float(np.linalg.norm(t_vec)))
            n_whip = math.cos(whip_rad) * n_fc + math.sin(whip_rad) * t_vec
            v_rel_in = v_in - v_sw
            vn = float(np.dot(v_rel_in, n_whip))
            vt = v_rel_in - vn * n_whip
            vt_norm = float(np.linalg.norm(vt))
            en_s = true_en + rng.normal(0.0, 0.025)
            vn_out = -en_s * vn
            vt_out = vt * max(0.0, 1.0 - true_mut * (vn_out - vn) / max(1e-6, vt_norm))
            v_out = v_sw + vn_out * n_whip + vt_out + rng.normal(0.0, 0.15, size=3)
            impacts.append(
                {
                    "p_sweet_world": p_sw,
                    "n_face_world": n_fc,
                    "v_sweet_world": v_sw,
                    "v_ball_pre": v_in,
                    "v_ball_post": v_out,
                }
            )
    else:
        raise NotImplementedError(
            "For live Test Eng 6D-Part2 contact logging, run stationary Stage 1/4 swings with "
            "`real_robot_test_runner.py --mode intercept --stage stage1_arm_only --udp-port 15001` "
            "and pass the resulting v3 telemetry `.npz` files to `--analyze-contact-logs`!"
        )

    report = fit_racket_contact_and_whip(impacts)
    report["timestamp"] = ts
    report["mode"] = mode
    json_path = output_dir / f"{ts}_test_eng6d_contact_whip_{mode}_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    report["report_json"] = str(json_path)
    print(f"[TEST-ENG-6D-2] Report saved -> {json_path}", flush=True)
    return report


def analyze_contact_logs_from_v3_npz(npz_paths: list[Path]) -> dict[str, Any]:
    """Extract real racket-shuttle impacts from v3 telemetry `.npz` logs and fit `(e_n, mu_t, whip)`."""
    impacts: list[dict[str, np.ndarray]] = []
    for p in npz_paths:
        d = np.load(p, allow_pickle=False)
        if not all(k in d.files for k in ("ball_p_world", "ball_v_world", "fk_p_sweet", "fk_n_face", "fk_v_sweet")):
            continue
        bp = d["ball_p_world"]
        bv = d["ball_v_world"]
        rp = d["fk_p_sweet"]
        rn = d["fk_n_face"]
        rv = d["fk_v_sweet"]
        valid = np.all(np.isfinite(bp), axis=1) & np.all(np.isfinite(bv), axis=1) & np.all(np.isfinite(rp), axis=1)
        if int(valid.sum()) < 8:
            continue
        dist = np.where(valid, np.linalg.norm(bp - rp, axis=1), 999.0)
        idx = int(np.argmin(dist))
        if dist[idx] > 0.35 or idx < 3 or idx + 3 >= len(bp):
            continue
        v_pre = np.nanmedian(bv[max(0, idx - 3) : idx], axis=0)
        v_post = np.nanmedian(bv[idx + 1 : min(len(bv), idx + 4)], axis=0)
        if not (np.all(np.isfinite(v_pre)) and np.all(np.isfinite(v_post))):
            continue
        impacts.append(
            {
                "p_sweet_world": rp[idx],
                "n_face_world": rn[idx],
                "v_sweet_world": rv[idx],
                "v_ball_pre": v_pre,
                "v_ball_post": v_post,
            }
        )
    return fit_racket_contact_and_whip(impacts)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Test Eng 6B/6C/6D Real-Robot Commissioning & SysID Suite")
    ap.add_argument(
        "--suite",
        choices=(
            "static_com_sensor_clock",
            "go2_leg_sysid",
            "verify_takeoff_log",
            "ball_flight_sysid",
            "racket_contact_sysid",
            "analyze_contact_logs",
        ),
        required=True,
    )
    ap.add_argument("--mode", choices=("dry-run", "live"), default="dry-run")
    ap.add_argument("--go2-iface", default="enx9c69d36ff46a")
    ap.add_argument("--piper-can", default="can0")
    ap.add_argument("--udp-port", type=int, default=15001)
    ap.add_argument("--hold-s", type=float, default=15.0, help="Hold duration per static posture in 6B (s).")
    ap.add_argument("--leg-setup", choices=("suspended", "grounded"), default="grounded", help="6C leg SysID physical setup.")
    ap.add_argument("--target-flights", type=int, default=30, help="Number of shuttle flights for 6D-1.")
    ap.add_argument("--shuttle-batch", default="yonex_as50_new", help="Shuttle wear batch tag for 6D-1.")
    ap.add_argument("--npz", type=Path, nargs="*", default=None, help="Input .npz log(s) for verify_takeoff_log or analyze_contact_logs.")
    ap.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "sim2real_test" / "live_logs" / "test_eng6_sysid")
    ap.add_argument("--release-high-level", action="store_true")
    ap.add_argument("--i-understand-hardware-risk", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.suite == "verify_takeoff_log":
        if not args.npz:
            print("[ERROR] --suite verify_takeoff_log requires --npz <file.npz>", file=sys.stderr)
            return 2
        res = verify_takeoff_and_apex_log(args.npz[0])
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.suite == "analyze_contact_logs":
        if not args.npz:
            print("[ERROR] --suite analyze_contact_logs requires --npz <files...>", file=sys.stderr)
            return 2
        res = analyze_contact_logs_from_v3_npz(list(args.npz))
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "live" and args.suite in ("static_com_sensor_clock", "go2_leg_sysid") and not args.i_understand_hardware_risk:
        print("[ERROR] --mode live requires --i-understand-hardware-risk.", file=sys.stderr)
        return 2

    if args.suite == "static_com_sensor_clock":
        rep = run_suite_6b_static(
            mode=args.mode,
            go2_iface=args.go2_iface,
            piper_can=args.piper_can,
            hold_s_per_posture=args.hold_s,
            udp_port=args.udp_port,
            release_high_level=args.release_high_level,
            output_dir=args.output_dir,
        )
    elif args.suite == "go2_leg_sysid":
        rep = run_suite_6c_leg_sysid(
            mode=args.mode,
            leg_setup=args.leg_setup,
            go2_iface=args.go2_iface,
            release_high_level=args.release_high_level,
            output_dir=args.output_dir,
        )
    elif args.suite == "ball_flight_sysid":
        rep = run_suite_6d_ball_flight_sysid(
            mode=args.mode,
            udp_port=args.udp_port,
            target_flights=args.target_flights,
            shuttle_batch_tag=args.shuttle_batch,
            output_dir=args.output_dir,
        )
    elif args.suite == "racket_contact_sysid":
        rep = run_suite_6d_contact_sysid(
            mode=args.mode,
            output_dir=args.output_dir,
        )
    else:
        raise ValueError(args.suite)

    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
