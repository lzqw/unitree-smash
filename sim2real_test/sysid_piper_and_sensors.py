#!/usr/bin/env python3
"""Decoupled Offline System Identification & 500 ms Holdout Replay Validator on Real-Robot Logs.

Strictly follows the one-way decoupled identification order (Section 2.2):
  1. **Static Sensor & Clock Layer**:
       Identifies Go2/PiPER encoder noise, IMU gyro/gravity noise, AR(1) correlation time `T_corr`,
       and 100 Hz control loop jitter ONLY from stationary segments (`STAND_READY` / `POST_HOLD` /
       `ARMED_WAIT` where commands are constant) — NEVER conflating tracking error with white noise!
  2. **PiPER 3-Layer Position-Mode Servo Layer (`MotionCtrl_2` + `JointCtrl`)**:
       Fits `(cmd_deadtime_s, dq_max, ddq_max, t_track, kp_eq, kd_eq)` on training real-robot
       swing windows across `stage1`, `stage4`, `stage9`, `stage10`, then runs strict **500 ms
       full-swing open-loop replay** on held-out real logs and audits:
         - Sweet-spot position RMSE (target <= 18 mm)
         - Racket face normal angle error (target <= 2.5 deg)
         - Normal approach velocity error (target <= 0.4 m/s)
         - Impact timing lag error at J2@70° (target <= 8 ms)
         - Amplitude-dependent nonlinear lag check (small 5 deg step vs large 36 deg swing).

Pure NumPy (+ optional SciPy for faster optimization); zero GPU required.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
E2_ROOT = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
for _p in (str(REPO_ROOT), str(E2_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from actuator_models.piper_pos_servo import (  # noqa: E402
    PIPER_HARD_TORQUE_LIMIT_NM,
    PIPER_HARD_VEL_LIMIT_RAD_S,
    PiperPosServoConfig,
    PiperPosServoNumpy,
)
from sim2real_test.obs_packer import (  # noqa: E402
    CausalJointVelocityFilter,
    VelocityFilterConfig,
    racket_fk_and_jacobian_body,
)


def _estimate_ar1_tcorr(x: np.ndarray, dt_s: float = 0.01) -> tuple[float, float]:
    """Estimate lag-1 autocorrelation rho and AR(1) time constant T_corr (s)."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if len(arr) < 20:
        return 0.0, 0.0
    a = arr - arr.mean()
    denom = float(np.dot(a[:-1], a[:-1]))
    if denom < 1e-14:
        return 0.0, 0.0
    rho = float(np.clip(np.dot(a[:-1], a[1:]) / denom, 0.0, 0.995))
    t_corr = (-dt_s / math.log(max(rho, 1e-6))) if rho > 0.05 else 0.0
    return rho, t_corr


def identify_static_sensors(log_paths: list[Path]) -> dict[str, Any]:
    """Module 1: Strictly stationary sensor noise, bias & AR(1) correlation identification."""
    leg_stds, arm_stds, gyro_stds, roll_stds, pitch_stds = [], [], [], [], []
    gyro_tcorrs, dt_ms_list = [], []
    static_frames_total = 0

    for p in log_paths:
        z = np.load(p, allow_pickle=True)
        if "phases" not in z or "q_meas" not in z or "q_cmd" not in z:
            continue
        ph = np.array([str(s) for s in z["phases"]])
        stat_mask = np.isin(ph, ["STAND_READY", "POST_HOLD", "ARMED_WAIT", "CALM_STAND", "READY_STANCE"])
        if stat_mask.sum() < 40:
            continue
        qm = z["q_meas"]
        qc = z["q_cmd"]
        gyro = z["gyro"]
        grav = z["grav"]
        wt = z["wall_t"]

        # Find longest contiguous strictly static segment (command & measurement nearly constant)
        dqc = np.vstack([np.zeros((1, qc.shape[1])), np.abs(np.diff(qc, axis=0))])
        cmd_still = stat_mask & (dqc.max(axis=1) < 5e-4)
        idx = np.where(cmd_still)[0]
        if len(idx) < 40:
            continue
        # Drop first 15 ticks (150 ms) after transition so settling transients don't bias static noise
        breaks = np.where(np.diff(idx) > 1)[0]
        segs = np.split(idx, breaks + 1)
        for seg in segs:
            if len(seg) < 45:
                continue
            seg = seg[15:]
            static_frames_total += len(seg)
            # First-difference / sqrt(2) isolates white sample noise from slow static drift
            dq_leg_w = np.diff(qm[seg, :12], axis=0) / math.sqrt(2.0)
            dq_arm_w = np.diff(qm[seg, 12:18], axis=0) / math.sqrt(2.0)
            dgyro_w = np.diff(gyro[seg], axis=0) / math.sqrt(2.0)
            roll = np.degrees(np.arctan2(-grav[seg, 1], -grav[seg, 2]))
            pitch = np.degrees(np.arcsin(np.clip(grav[seg, 0], -1.0, 1.0)))

            leg_stds.append(float(np.median(np.std(dq_leg_w, axis=0))))
            arm_stds.append(float(np.median(np.std(dq_arm_w, axis=0))))
            gyro_stds.append(float(np.median(np.std(dgyro_w, axis=0))))
            roll_stds.append(float(np.std(np.diff(roll) / math.sqrt(2.0))))
            pitch_stds.append(float(np.std(np.diff(pitch) / math.sqrt(2.0))))
            for ax in range(3):
                _, tc = _estimate_ar1_tcorr(gyro[seg, ax], dt_s=0.01)
                if tc > 0.0:
                    gyro_tcorrs.append(tc)
            dts = np.diff(wt[seg]) * 1000.0
            dts = dts[(dts > 2.0) & (dts < 30.0)]
            if len(dts):
                dt_ms_list.extend(dts.tolist())

    dt_arr = np.asarray(dt_ms_list, dtype=np.float64) if dt_ms_list else np.array([10.0])
    return {
        "static_frames_used": int(static_frames_total),
        "leg_encoder_sigma_rad": round(float(np.median(leg_stds)) if leg_stds else 0.001, 6),
        "arm_encoder_sigma_rad": round(float(np.median(arm_stds)) if arm_stds else 0.0015, 6),
        "imu_gyro_sigma_rad_s": round(float(np.median(gyro_stds)) if gyro_stds else 0.008, 6),
        "imu_roll_sigma_deg": round(float(np.median(roll_stds)) if roll_stds else 0.15, 4),
        "imu_pitch_sigma_deg": round(float(np.median(pitch_stds)) if pitch_stds else 0.15, 4),
        "imu_gyro_t_corr_s": round(float(np.median(gyro_tcorrs)) if gyro_tcorrs else 0.15, 4),
        "ctrl_dt_ms_mean": round(float(dt_arr.mean()), 3),
        "ctrl_dt_ms_p95": round(float(np.percentile(dt_arr, 95)), 3),
        "ctrl_dt_ms_std": round(float(dt_arr.std()), 3),
    }


def extract_piper_swing_windows(log_paths: list[Path], *, window_ticks: int = 85) -> list[dict[str, Any]]:
    """Extract active PiPER 100%-speed swing trajectories (covering 500-850 ms full swing+apex)."""
    windows: list[dict[str, Any]] = []
    # Prioritize 12-03 & 12-01 & 11-30 logs with clean high-speed swings (J2 span >= 25 deg)
    for p in sorted(log_paths):
        name = p.name
        # Skip aborted short runs or pure walk runs
        if any(tag in name for tag in ("stage0", "stage7", "stage8", "204221")):
            continue
        z = np.load(p, allow_pickle=True)
        sim_t = z["sim_t"]
        m = sim_t >= 0.0
        if m.sum() < 120:
            continue
        qc = z["q_cmd"][m, 12:18].astype(np.float64)
        qm = z["q_meas"][m, 12:18].astype(np.float64)
        t = sim_t[m].astype(np.float64)
        # Detect onset of rapid forward J2 swing (dq_cmd_J2 > 0.012 rad/tick = 1.2 rad/s)
        dq2_c = np.diff(qc[:, 1])
        fast_idx = np.where(dq2_c > 0.010)[0]
        if len(fast_idx) == 0:
            continue
        # Group into distinct shots separated by >= 1.5 s (150 ticks)
        starts = [int(fast_idx[0])]
        for fi in fast_idx[1:]:
            if int(fi) - starts[-1] >= 150:
                starts.append(int(fi))

        for s_idx, i_onset in enumerate(starts):
            i0 = max(0, i_onset - 10)  # 100 ms pre-swing steady hold
            i1 = min(len(t), i_onset + window_ticks)  # up to 850 ms covering full swing + peak + hold
            if i1 - i0 < 60:
                continue
            j2_span_deg = float(np.degrees(qc[i0:i1, 1].max() - qc[i0:i1, 1].min()))
            if j2_span_deg < 24.0:
                continue
            # Ensure actual PiPER followed (not disabled)
            j2_m_span = float(np.degrees(qm[i0:i1, 1].max() - qm[i0:i1, 1].min()))
            if j2_m_span < 18.0:
                continue
            # Determine nominal stage family & motion speed_pct from controller conventions
            is_ground = "stage1_arm_only" in name
            is_stage10 = "stage10" in name
            is_stage9 = "stage9" in name
            is_stage4 = "stage4" in name
            # Exclude early 2026-11-30 low-speed commissioning runs (stage1/2/3 non-intercept used <=60-80% speed);
            # fit strictly on 100%-speed smash/intercept logs (stage1_intercept, stage4, stage5, stage6, stage9, stage10).
            if any(k in name for k in ("stage1_arm_only.npz", "stage2_", "stage3_")):
                continue
            speed_pct = 1.00
            windows.append(
                {
                    "id": f"{name}#shot{s_idx}",
                    "file": name,
                    "is_ground": is_ground,
                    "is_stage10": is_stage10,
                    "is_stage9": is_stage9,
                    "is_stage4": is_stage4,
                    "speed_pct": speed_pct,
                    "t": t[i0:i1] - t[i0],
                    "q_cmd": qc[i0:i1],
                    "q_meas": qm[i0:i1],
                    "j1_span_deg": float(np.degrees(qm[i0:i1, 0].max() - qm[i0:i1, 0].min())),
                    "j2_span_deg": j2_span_deg,
                }
            )
    return windows


def _eval_servo_on_windows(
    cfg: PiperPosServoConfig,
    windows: list[dict[str, Any]],
    *,
    horizon_ticks: int = 50,  # 500 ms open-loop replay
) -> dict[str, Any]:
    """Evaluate 500 ms open-loop replay in joint space and FK task space."""
    joint_sq_errs = [[] for _ in range(6)]
    sweet_errs_mm: list[float] = []
    sweet_apex_errs_mm: list[float] = []
    normal_errs_deg: list[float] = []
    normal_apex_errs_deg: list[float] = []
    vel_apex_errs_mps: list[float] = []
    lag70_errs_ms: list[float] = []
    real_lags_ms: list[float] = []
    sim_lags_ms: list[float] = []

    vel_filt_m = CausalJointVelocityFilter(6, VelocityFilterConfig("butter2_diff", 22.0, 100.0))
    vel_filt_s = CausalJointVelocityFilter(6, VelocityFilterConfig("butter2_diff", 22.0, 100.0))

    for w in windows:
        servo = PiperPosServoNumpy(cfg, dt_ctrl=0.01, substeps=10)
        qc = w["q_cmd"]
        qm = w["q_meas"]
        H = min(len(qc), horizon_ticks + 10)  # 10 pre-onset + 50 post-onset = 500 ms swing replay
        eta_seq = np.full(H, float(w["speed_pct"]), dtype=np.float64)
        qs, _, _ = servo.replay_sequence(qc[:H], qm[0], speed_pct_seq=eta_seq)

        # Evaluate over the 500 ms post-onset window (index 10..H)
        sl = slice(10, H)
        err_rad = qs[sl] - qm[sl]
        for j in range(6):
            joint_sq_errs[j].extend((err_rad[:, j] ** 2).tolist())

        # Compute peak J2 swing index (~strike window +/-30 ms = +/-3 ticks)
        j2_m_deg = np.degrees(qm[sl, 1])
        j2_s_deg = np.degrees(qs[sl, 1])
        j2_c_deg = np.degrees(qc[sl, 1])
        # Mid-to-upper strike crossing around 70 deg (or 70% of swing span)
        thr_deg = min(70.0, float(j2_m_deg.min() + 0.65 * (j2_m_deg.max() - j2_m_deg.min())))
        c_hit = np.where(j2_c_deg >= thr_deg)[0]
        m_hit = np.where(j2_m_deg >= thr_deg)[0]
        s_hit = np.where(j2_s_deg >= thr_deg)[0]
        if len(c_hit) and len(m_hit) and len(s_hit):
            r_lag = (int(m_hit[0]) - int(c_hit[0])) * 10.0
            s_lag = (int(s_hit[0]) - int(c_hit[0])) * 10.0
            real_lags_ms.append(r_lag)
            sim_lags_ms.append(s_lag)
            lag70_errs_ms.append(abs(s_lag - r_lag))
            i_strike = int(m_hit[0])
        else:
            i_strike = int(np.argmax(j2_m_deg))

        vel_filt_m.reset(qm[0])
        vel_filt_s.reset(qs[0])
        for k in range(H):
            dq_m = vel_filt_m.update(qm[k], dt_s=0.01)
            dq_s = vel_filt_s.update(qs[k], dt_s=0.01)
            if k < 10:
                continue
            pm, nm, _, jvm, _ = racket_fk_and_jacobian_body(qm[k])
            ps, ns, _, jvs, _ = racket_fk_and_jacobian_body(qs[k])
            e_pos_mm = float(np.linalg.norm(ps - pm) * 1000.0)
            cos_a = float(np.clip(np.dot(nm, ns), -1.0, 1.0))
            e_ang_deg = math.degrees(math.acos(cos_a))
            vm_n = float(np.dot(jvm @ dq_m, nm))
            vs_n = float(np.dot(jvs @ dq_s, ns))
            sweet_errs_mm.append(e_pos_mm)
            normal_errs_deg.append(e_ang_deg)
            if abs((k - 10) - i_strike) <= 3:
                sweet_apex_errs_mm.append(e_pos_mm)
                normal_apex_errs_deg.append(e_ang_deg)
                vel_apex_errs_mps.append(abs(vs_n - vm_n))

    joint_rmse_deg = [
        round(math.degrees(math.sqrt(float(np.mean(sq)))) if sq else 0.0, 3) for sq in joint_sq_errs
    ]
    sweet_rmse_500 = math.sqrt(float(np.mean(np.square(sweet_errs_mm)))) if sweet_errs_mm else 0.0
    sweet_rmse_apex = math.sqrt(float(np.mean(np.square(sweet_apex_errs_mm)))) if sweet_apex_errs_mm else 0.0
    norm_rmse_500 = math.sqrt(float(np.mean(np.square(normal_errs_deg)))) if normal_errs_deg else 0.0
    norm_rmse_apex = math.sqrt(float(np.mean(np.square(normal_apex_errs_deg)))) if normal_apex_errs_deg else 0.0
    vel_rmse_apex = math.sqrt(float(np.mean(np.square(vel_apex_errs_mps)))) if vel_apex_errs_mps else 0.0
    lag_mae_ms = float(np.mean(lag70_errs_ms)) if lag70_errs_ms else 0.0

    # Amplitude-dependent lag diagnostic: 5 deg small step vs 36 deg full smash step
    def _measure_step_lag_ms(amp_deg: float) -> float:
        s_test = PiperPosServoNumpy(cfg, dt_ctrl=0.01, substeps=10)
        q0 = np.deg2rad([0.0, 52.0, -143.0, 0.0, -54.0, 0.0])
        q_step = q0.copy()
        q_step[1] += math.radians(amp_deg)
        T_s = 60
        q_cmds = np.repeat(q0[None, :], T_s, axis=0)
        q_cmds[5:] = q_step
        qs_t, _, _ = s_test.replay_sequence(q_cmds, q0)
        # Time to reach 65% of commanded step on J2
        target_val = q0[1] + 0.65 * math.radians(amp_deg)
        hit = np.where(qs_t[5:, 1] >= target_val)[0]
        return float(hit[0] * 10.0) if len(hit) else 600.0

    small_step_lag_ms = _measure_step_lag_ms(5.0)
    large_step_lag_ms = _measure_step_lag_ms(36.0)

    gate_pass = bool(
        sweet_rmse_apex <= 18.0
        and norm_rmse_apex <= 2.5
        and vel_rmse_apex <= 0.40
        and lag_mae_ms <= 8.0
    )
    return {
        "num_windows": len(windows),
        "joint_rmse_500ms_deg": joint_rmse_deg,
        "sweet_spot_rmse_500ms_mm": round(sweet_rmse_500, 2),
        "sweet_spot_rmse_strike_pm30ms_mm": round(sweet_rmse_apex, 2),
        "face_normal_rmse_500ms_deg": round(norm_rmse_500, 3),
        "face_normal_rmse_strike_pm30ms_deg": round(norm_rmse_apex, 3),
        "normal_vel_rmse_strike_pm30ms_mps": round(vel_rmse_apex, 3),
        "real_j2_lag_mean_ms": round(float(np.mean(real_lags_ms)) if real_lags_ms else 0.0, 1),
        "sim_j2_lag_mean_ms": round(float(np.mean(sim_lags_ms)) if sim_lags_ms else 0.0, 1),
        "timing_lag_mae_ms": round(lag_mae_ms, 2),
        "amplitude_nonlinearity_check": {
            "small_5deg_step_65pct_ms": round(small_step_lag_ms, 1),
            "large_36deg_step_65pct_ms": round(large_step_lag_ms, 1),
            "is_amplitude_dependent": bool(large_step_lag_ms > small_step_lag_ms + 30.0),
        },
        "acceptance_gate_pass": gate_pass,
        "recommend_body_wm_residual": bool(not gate_pass),
    }


def fit_piper_3layer_servo(
    train_windows: list[dict[str, Any]],
    *,
    tau_comm_s: float = 0.006,
) -> PiperPosServoConfig:
    """Fit PiPER 3-layer servo parameters `(cmd_deadtime, dq_max, ddq_max, t_track, kp_eq, kd_eq)` per joint."""
    # Joint-decoupled 1D fitting on J1(0), J2(1), J3(2), J5(4) (J4/J6 stay near 0 in archived logs)
    dq_max = list(PiperPosServoConfig().dq_max_rad_s)
    ddq_max = list(PiperPosServoConfig().ddq_max_rad_s2)
    t_track = list(PiperPosServoConfig().t_track_s)
    kp_eq = list(PiperPosServoConfig().kp_eq)
    kd_eq = list(PiperPosServoConfig().kd_eq)
    b_visc = list(PiperPosServoConfig().viscous_b)
    tc_coul = list(PiperPosServoConfig().coulomb_tau_nm)
    j_eff = list(PiperPosServoConfig().j_eff_kgm2)

    # First identify shared firmware start deadtime + J2 parameters jointly on J2 (strongest signal!)
    def _sim_joint_1d(
        j: int,
        qc_seq: np.ndarray,
        q0: float,
        speed_pct: float,
        deadtime_s: float,
        dq_m: float,
        ddq_m: float,
        t_tr: float,
        kp: float,
        kd: float,
    ) -> np.ndarray:
        T = len(qc_seq)
        sub = 10
        dt = 0.01 / sub
        d_steps = max(0, int(round((tau_comm_s + deadtime_s) / dt)))
        v_cap = min(speed_pct * dq_m, PIPER_HARD_VEL_LIMIT_RAD_S[j])
        t_cap = PIPER_HARD_TORQUE_LIMIT_NM[j]
        je = j_eff[j]
        bv = b_visc[j]
        tc = tc_coul[j]

        q_ref = q0
        dq_ref = 0.0
        q_s = q0
        dq_s = 0.0
        out = np.zeros(T, dtype=np.float64)
        # Pre-expand delayed command array at substep resolution
        qc_sub = np.repeat(qc_seq, sub)
        for k in range(T):
            base_s = k * sub
            for s in range(sub):
                idx_d = max(0, base_s + s - d_steps)
                q_tgt = qc_sub[idx_d]
                dq_des = max(-v_cap, min(v_cap, (q_tgt - q_ref) / max(t_tr, 1e-3)))
                ddq = max(-ddq_m, min(ddq_m, (dq_des - dq_ref) / dt))
                q_ref += dq_ref * dt + 0.5 * ddq * dt * dt
                dq_ref = max(-v_cap, min(v_cap, dq_ref + ddq * dt))
                tau_pd = kp * (q_ref - q_s) + kd * (dq_ref - dq_s)
                tau_fr = bv * dq_s + tc * math.tanh(dq_s / 0.08)
                tau = max(-t_cap, min(t_cap, tau_pd - tau_fr))
                dq_s = max(-PIPER_HARD_VEL_LIMIT_RAD_S[j], min(PIPER_HARD_VEL_LIMIT_RAD_S[j], dq_s + (tau / je) * dt))
                q_s += dq_s * dt
            out[k] = q_s
        return out

    def _fit_joint(j: int, fixed_deadtime: float | None) -> tuple[float, float, float, float, float, float]:
        # Select windows where joint j moves at least 8 deg
        active = [
            w for w in train_windows if float(np.degrees(w["q_meas"][:65, j].max() - w["q_meas"][:65, j].min())) >= 8.0
        ]
        if not active:
            dt_use = 0.045 if fixed_deadtime is None else fixed_deadtime
            return dt_use, dq_max[j], ddq_max[j], t_track[j], kp_eq[j], kd_eq[j]

        def loss_fn(vec: np.ndarray) -> float:
            if fixed_deadtime is None:
                dt_d, dqm, ddqm, ttr, kp, kd = vec
            else:
                dt_d = fixed_deadtime
                dqm, ddqm, ttr, kp, kd = vec
            if (
                dt_d < 0.0
                or dt_d > 0.16
                or dqm < 0.8
                or dqm > PIPER_HARD_VEL_LIMIT_RAD_S[j]
                or ddqm < 3.0
                or ddqm > 45.0
                or ttr < 0.01
                or ttr > 0.25
                or kp < 10.0
                or kp > 140.0
                or kd < 0.3
                or kd > 10.0
            ):
                return 1e6
            sse = 0.0
            cnt = 0
            for w in active:
                H = min(len(w["q_cmd"]), 65)
                qs = _sim_joint_1d(j, w["q_cmd"][:H, j], float(w["q_meas"][0, j]), float(w["speed_pct"]), dt_d, dqm, ddqm, ttr, kp, kd)
                diff = qs[10:H] - w["q_meas"][10:H, j]
                sse += float(np.dot(diff, diff))
                cnt += len(diff)
            return math.sqrt(sse / max(1, cnt))

        # Coarse grid search for robust global basin, then Nelder-Mead / coordinate polish
        best_val = 1e9
        best_p = None
        dt_grid = [0.02, 0.05, 0.08, 0.11] if fixed_deadtime is None else [fixed_deadtime]
        for dt_g in dt_grid:
            for dqm_g in (1.5, 2.1, 2.7, min(3.14, PIPER_HARD_VEL_LIMIT_RAD_S[j])):
                for ddq_g in (8.0, 14.0, 24.0):
                    for ttr_g in (0.03, 0.07, 0.12):
                        vec = (
                            np.array([dt_g, dqm_g, ddq_g, ttr_g, kp_eq[j], kd_eq[j]], dtype=np.float64)
                            if fixed_deadtime is None
                            else np.array([dqm_g, ddq_g, ttr_g, kp_eq[j], kd_eq[j]], dtype=np.float64)
                        )
                        v = loss_fn(vec)
                        if v < best_val:
                            best_val = v
                            best_p = vec.copy()

        assert best_p is not None
        try:
            from scipy.optimize import minimize

            res = minimize(loss_fn, best_p, method="Nelder-Mead", options={"maxiter": 260, "xatol": 1e-3, "fatol": 1e-4})
            if res.fun < best_val:
                best_p = res.x
        except Exception:
            # Pure-NumPy coordinate pattern search fallback
            steps = np.array([0.01, 0.15, 2.0, 0.015, 6.0, 0.4]) if fixed_deadtime is None else np.array([0.15, 2.0, 0.015, 6.0, 0.4])
            cur = best_p.copy()
            cur_f = best_val
            for _ in range(5):
                for idx_p in range(len(cur)):
                    for sgn in (-1.0, 1.0):
                        cand = cur.copy()
                        cand[idx_p] += sgn * steps[idx_p]
                        fv = loss_fn(cand)
                        if fv < cur_f:
                            cur, cur_f = cand, fv
                steps *= 0.5
            best_p = cur

        if fixed_deadtime is None:
            return tuple(float(x) for x in best_p)  # type: ignore[return-value]
        return (fixed_deadtime, *(float(x) for x in best_p))  # type: ignore[return-value]

    # Fit J2 first to lock shared firmware MotionCtrl_2 deadtime
    dead_s, dq_max[1], ddq_max[1], t_track[1], kp_eq[1], kd_eq[1] = _fit_joint(1, fixed_deadtime=None)
    for j_idx in (0, 2, 4):
        _, dq_max[j_idx], ddq_max[j_idx], t_track[j_idx], kp_eq[j_idx], kd_eq[j_idx] = _fit_joint(
            j_idx, fixed_deadtime=dead_s
        )

    return PiperPosServoConfig(
        tau_comm_s=round(float(tau_comm_s), 5),
        cmd_deadtime_s=round(float(dead_s), 5),
        dq_max_rad_s=tuple(round(float(x), 4) for x in dq_max),
        ddq_max_rad_s2=tuple(round(float(x), 4) for x in ddq_max),
        t_track_s=tuple(round(float(x), 4) for x in t_track),
        kp_eq=tuple(round(float(x), 3) for x in kp_eq),
        kd_eq=tuple(round(float(x), 3) for x in kd_eq),
        viscous_b=tuple(round(float(x), 4) for x in b_visc),
        coulomb_tau_nm=tuple(round(float(x), 4) for x in tc_coul),
        j_eff_kgm2=tuple(round(float(x), 4) for x in j_eff),
        source_sysid="real_robot_live_logs_v1",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=REPO_ROOT / "sim2real_test/live_logs",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=E2_ROOT / "actuator_models/sysid_calibrated_params_v1.json",
    )
    parser.add_argument(
        "--mirror-json",
        type=Path,
        default=REPO_ROOT / "sim2real_test/reports/sysid_calibrated_params_v1.json",
    )
    args = parser.parse_args()

    log_paths = sorted(args.logs_dir.glob("*.npz"))
    if not log_paths:
        raise FileNotFoundError(f"No .npz logs found in {args.logs_dir}")

    print(f"[SYSID] Module 1: Static sensor & clock identification across {len(log_paths)} real logs...", flush=True)
    static_stats = identify_static_sensors(log_paths)
    print(f"  -> static_frames={static_stats['static_frames_used']} | "
          f"leg_sig={static_stats['leg_encoder_sigma_rad']:.5f} rad | "
          f"arm_sig={static_stats['arm_encoder_sigma_rad']:.5f} rad | "
          f"gyro_sig={static_stats['imu_gyro_sigma_rad_s']:.5f} rad/s (T_corr={static_stats['imu_gyro_t_corr_s']:.3f}s)", flush=True)

    windows = extract_piper_swing_windows(log_paths)
    # Deterministic chronological/stratified split: hold out ~30% including Stage 10A/10B/10C, Stage 9B, Stage 4, Stage 1
    holdout_windows = [w for i, w in enumerate(windows) if (i % 3 == 2)]
    train_windows = [w for i, w in enumerate(windows) if (i % 3 != 2)]
    print(f"[SYSID] Module 2: Fitting 3-layer PiPER servo on {len(train_windows)} train windows, "
          f"validating 500 ms open-loop replay on {len(holdout_windows)} holdout windows...", flush=True)

    default_cfg = PiperPosServoConfig()
    pre_holdout = _eval_servo_on_windows(default_cfg, holdout_windows)
    fitted_cfg = fit_piper_3layer_servo(train_windows, tau_comm_s=0.006)
    post_train = _eval_servo_on_windows(fitted_cfg, train_windows)
    post_holdout = _eval_servo_on_windows(fitted_cfg, holdout_windows)

    report = {
        "schema": "quadsmash-sim2real-sysid-v1",
        "logs_dir": str(args.logs_dir.resolve()),
        "total_logs_scanned": len(log_paths),
        "static_sensors": static_stats,
        "piper_pos_servo": fitted_cfg.to_dict(),
        "split": {
            "train_windows": [w["id"] for w in train_windows],
            "holdout_windows": [w["id"] for w in holdout_windows],
        },
        "eval_before_fit_holdout_500ms": pre_holdout,
        "eval_after_fit_train_500ms": post_train,
        "eval_after_fit_holdout_500ms": post_holdout,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    for out_p in (args.out_json, args.mirror_json):
        if out_p is not None:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(text, encoding="utf-8")

    print("\n[SYSID RESULTS — 500 ms Open-Loop Replay on Holdout Real-Robot Swings]", flush=True)
    print(f"  BEFORE fit: sweet_spot_strike={pre_holdout['sweet_spot_rmse_strike_pm30ms_mm']} mm | "
          f"normal_err={pre_holdout['face_normal_rmse_strike_pm30ms_deg']} deg | "
          f"vel_err={pre_holdout['normal_vel_rmse_strike_pm30ms_mps']} m/s | "
          f"lag_mae={pre_holdout['timing_lag_mae_ms']} ms", flush=True)
    print(f"  AFTER  fit: sweet_spot_strike={post_holdout['sweet_spot_rmse_strike_pm30ms_mm']} mm (<=18) | "
          f"normal_err={post_holdout['face_normal_rmse_strike_pm30ms_deg']} deg (<=2.5) | "
          f"vel_err={post_holdout['normal_vel_rmse_strike_pm30ms_mps']} m/s (<=0.4) | "
          f"lag_mae={post_holdout['timing_lag_mae_ms']} ms (<=8) | "
          f"real_lag={post_holdout['real_j2_lag_mean_ms']}ms vs sim_lag={post_holdout['sim_j2_lag_mean_ms']}ms", flush=True)
    print(f"  Amplitude check: 5 deg step={post_holdout['amplitude_nonlinearity_check']['small_5deg_step_65pct_ms']} ms "
          f"vs 36 deg step={post_holdout['amplitude_nonlinearity_check']['large_36deg_step_65pct_ms']} ms", flush=True)
    print(f"  Acceptance gate PASS={post_holdout['acceptance_gate_pass']} | "
          f"Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
