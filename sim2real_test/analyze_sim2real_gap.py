#!/usr/bin/env python3
"""Reproducible quantitative Sim-to-Real state correspondence & gap analyzer.

Compares archived real-robot telemetry (`sim2real_test/live_logs/*.npz`) against
paired Isaac Lab PhysX traces (`sim2real_runs/**/trace_*.npz` when locally present)
across:
  1. Static weight / CoM front-rear torque balance (`STAND_READY`)
  2. Identical-controller CPG+IK locomotion (`Stage 9A` & `Stage 9B 2.0 Hz` / `2.45 Hz`)
  3. Frozen RL MLP locomotion divergence (`Stage 8A` real fail vs sim pass)
  4. Dynamic jump-smash timing, motor overload, BMS guard, and PiPER CAN servo lag
     (`Stage 10A/10B/10C` & `Stage 9A/9B`).

Pure-NumPy, zero PyTorch, zero GPU required.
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim2real_test.hardware_contract import CONTROL_DT_S
from sim2real_test.small_area_walk_controller import RobustOnboardLegOdometry, go2_leg_fk_and_jac


def _quat_to_rpy_deg(q_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w, x, y, z = q_wxyz[:, 0], q_wxyz[:, 1], q_wxyz[:, 2], q_wxyz[:, 3]
    roll = np.degrees(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    yaw = np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    return roll, pitch, yaw


def _replay_real_odom(z: Any, t_end: float) -> tuple[np.ndarray, float]:
    t = z["sim_t"]
    m = (t >= 0.0) & (t <= t_end + 1e-6)
    qm = z["q_meas"][m, :12]
    grav = z["grav"][m]
    gyro = z["gyro"][m]
    odom = RobustOnboardLegOdometry(dt_s=CONTROL_DT_S)
    odom.reset()
    xy = np.zeros(2, dtype=np.float64)
    yaw = 0.0
    for k in range(len(qm)):
        dq = (qm[k] - qm[k - 1]) / CONTROL_DT_S if k > 0 else np.zeros(12, dtype=np.float64)
        _, xy, yaw = odom.update(qm[k], dq, gyro[k], grav[k])
    return xy.copy(), math.degrees(yaw)


def analyze_real_walk(npz_path: Path, phase_set: set[str], ff_thr: float = 25.0) -> dict[str, Any]:
    z = np.load(npz_path, allow_pickle=True)
    t_all = z["sim_t"]
    ph_all = np.array([str(p) for p in z["phases"]])
    m = (t_all >= 0.0) & np.isin(ph_all, list(phase_set))
    if not m.any():
        return {"file": npz_path.name, "empty": True}

    t = t_all[m]
    grav = z["grav"][m]
    qm = z["q_meas"][m, :12]
    qc = z["q_cmd"][m, :12]
    tau = z["tau_est"][m]
    ff_quad = z["foot_force"][m][:, [1, 0, 3, 2]]  # FR,FL,RR,RL -> FL,FR,RL,RR
    fc = ff_quad >= ff_thr

    roll = np.degrees(np.arctan2(-grav[:, 1], -grav[:, 2]))
    pitch = np.degrees(np.arcsin(np.clip(grav[:, 0], -1.0, 1.0)))
    tilt = z["tilt_deg"][m]
    s12 = np.sum(np.abs(tau), axis=1)
    qerr = np.degrees(np.abs(qc - qm))

    fzs_m = np.array([go2_leg_fk_and_jac(qm[k])[0][:, 2] for k in range(len(qm))])
    fzs_c = np.array([go2_leg_fk_and_jac(qc[k])[0][:, 2] for k in range(len(qc))])
    lift_m = [round(float((np.percentile(fzs_m[:, i], 95) - np.percentile(fzs_m[:, i], 5)) * 100.0), 2) for i in range(4)]
    lift_c = [round(float((np.percentile(fzs_c[:, i], 95) - np.percentile(fzs_c[:, i], 5)) * 100.0), 2) for i in range(4)]

    # Cross-correlation tracking lag & amplitude ratio on representative leg joints
    lag_stats: dict[str, dict[str, float]] = {}
    for j, jname in [(4, "FL_thigh"), (6, "RL_thigh"), (8, "FL_calf"), (10, "RL_calf")]:
        a = qc[:, j] - qc[:, j].mean()
        b = qm[:, j] - qm[:, j].mean()
        if a.std() > 1e-4 and b.std() > 1e-4 and len(a) > 20:
            corrs = [float(np.corrcoef(a[: len(a) - L if L else None], b[L:])[0, 1]) for L in range(12)]
            best_L = int(np.argmax(corrs))
            lag_stats[jname] = {
                "lag_ms": best_L * 10,
                "corr": round(corrs[best_L], 3),
                "amp_ratio": round(float(b.std() / a.std()), 3),
                "dc_bias_deg": round(float(np.degrees(qm[:, j].mean() - qc[:, j].mean())), 2),
            }

    idx_end = int(np.where(m)[0][-1])
    xy_end, yaw_end = _replay_real_odom(z, float(t_all[idx_end]))

    return {
        "file": npz_path.name,
        "ticks": int(m.sum()),
        "t_span_s": [round(float(t[0]), 2), round(float(t[-1]), 2)],
        "roll_deg": {"mean": round(float(roll.mean()), 2), "std": round(float(roll.std()), 2), "min": round(float(roll.min()), 2), "max": round(float(roll.max()), 2)},
        "pitch_deg": {"mean": round(float(pitch.mean()), 2), "std": round(float(pitch.std()), 2), "min": round(float(pitch.min()), 2), "max": round(float(pitch.max()), 2)},
        "tilt_max_deg": round(float(tilt.max()), 2),
        "duty_FL_FR_RL_RR": [round(float(fc[:, i].mean()), 3) for i in range(4)],
        "diag_sync": round(float(((fc[:, 0] == fc[:, 3]) & (fc[:, 1] == fc[:, 2])).mean()), 3),
        "sum12_nm": {"mean": round(float(s12.mean()), 1), "p95": round(float(np.percentile(s12, 95)), 1), "max": round(float(s12.max()), 1)},
        "calf_tau_mean_front_vs_rear_nm": [round(float(np.abs(tau[:, 8:10]).mean()), 2), round(float(np.abs(tau[:, 10:12]).mean()), 2)],
        "qerr_mean_H_T_C_deg": [round(float(qerr[:, 0:4].mean()), 2), round(float(qerr[:, 4:8].mean()), 2), round(float(qerr[:, 8:12].mean()), 2)],
        "lift_cmd_cm": lift_c,
        "lift_meas_cm": lift_m,
        "odom_xy_end_m": [round(float(xy_end[0]), 3), round(float(xy_end[1]), 3)],
        "odom_yaw_end_deg": round(float(yaw_end), 1),
        "joint_lag": lag_stats,
    }


def analyze_sim_walk(npz_path: Path, phase_set: set[str]) -> dict[str, Any]:
    if not npz_path.is_file():
        return {"file": npz_path.name, "missing_local_sim_trace": True}
    z = np.load(npz_path, allow_pickle=True)
    ph = np.array([str(p) for p in z["phase_en"]])
    m = np.isin(ph, list(phase_set))
    if not m.any():
        return {"file": npz_path.name, "empty": True}

    t = z["times_s"]
    fc = z["foot_contact"][m]
    roll = z["roll_deg"][m] if "roll_deg" in z else _quat_to_rpy_deg(z["body_quat_w"][m, 0])[0]
    pitch = z["pitch_deg"][m] if "pitch_deg" in z else _quat_to_rpy_deg(z["body_quat_w"][m, 0])[1]
    tilt = z["tilt_deg"][m]
    rp = z["root_pos_w"]
    est = z["est_xy"] if "est_xy" in z else z["est_xy_m"]
    idx_end = int(np.where(m)[0][-1])

    out: dict[str, Any] = {
        "file": npz_path.name,
        "ticks": int(m.sum()),
        "t_span_s": [round(float(t[np.where(m)[0][0]]), 2), round(float(t[idx_end]), 2)],
        "roll_deg": {"mean": round(float(roll.mean()), 2), "std": round(float(roll.std()), 2), "min": round(float(roll.min()), 2), "max": round(float(roll.max()), 2)},
        "pitch_deg": {"mean": round(float(pitch.mean()), 2), "std": round(float(pitch.std()), 2), "min": round(float(pitch.min()), 2), "max": round(float(pitch.max()), 2)},
        "tilt_max_deg": round(float(tilt.max()), 2),
        "duty_FL_FR_RL_RR": [round(float(fc[:, i].mean()), 3) for i in range(4)],
        "diag_sync": round(float(((fc[:, 0] == fc[:, 3]) & (fc[:, 1] == fc[:, 2])).mean()), 3),
        "root_xy_end_m": [round(float(rp[idx_end, 0] - rp[0, 0]), 3), round(float(rp[idx_end, 1] - rp[0, 1]), 3)],
        "odom_xy_end_m": [round(float(est[idx_end, 0]), 3), round(float(est[idx_end, 1]), 3)],
        "odom_yaw_end_deg": round(float(z["est_yaw_deg"][idx_end]), 1),
    }
    if "joint_torque" in z:
        jt = z["joint_torque"][m, :12]
        s12 = np.sum(np.abs(jt), axis=1)
        out["sum12_nm"] = {"mean": round(float(s12.mean()), 1), "p95": round(float(np.percentile(s12, 95)), 1), "max": round(float(s12.max()), 1)}
        out["calf_tau_mean_front_vs_rear_nm"] = [round(float(np.abs(jt[:, 8:10]).mean()), 2), round(float(np.abs(jt[:, 10:12]).mean()), 2)]
    return out


def analyze_real_jump_sync(npz_path: Path) -> dict[str, Any]:
    z = np.load(npz_path, allow_pickle=True)
    m = z["sim_t"] >= 0.0
    t = z["sim_t"][m]
    tau = z["tau_est"][m]
    ff = z["foot_force"][m]
    qm = z["q_meas"][m]
    qc = z["q_cmd"][m]
    s12 = np.sum(np.abs(tau), axis=1)

    air = np.all(ff < 25.0, axis=1)
    best_a = cur_a = best_end = 0
    for i, a in enumerate(air):
        if a:
            cur_a += 1
            if cur_a > best_a:
                best_a = cur_a
                best_end = i
        else:
            cur_a = 0
    i_lo = best_end - best_a + 1
    i_ld = best_end
    i_ap = (i_lo + i_ld) // 2

    sw = slice(max(0, i_lo - 40), min(len(t), i_ld + 35))
    j2c = np.degrees(qc[:, 13])
    j2m = np.degrees(qm[:, 13])
    im_pk = sw.start + int(np.argmax(j2m[sw]))
    c70 = np.where(j2c[sw] >= 70.0)[0]
    m70 = np.where(j2m[sw] >= 70.0)[0]
    lag70_ms = round((float(t[sw.start + m70[0]]) - float(t[sw.start + c70[0]])) * 1000.0, 1) if (len(c70) and len(m70)) else None

    cur230 = max230 = 0
    for v in s12:
        cur230 = cur230 + 1 if v > 230.0 else 0
        max230 = max(max230, cur230)

    return {
        "file": npz_path.name,
        "airtime_s": round(best_a * 0.01, 2),
        "t_liftoff_s": round(float(t[i_lo]), 2),
        "t_apex_s": round(float(t[i_ap]), 2),
        "t_land_s": round(float(t[i_ld]), 2),
        "sum12_peak_nm": round(float(s12.max()), 1),
        "gt230_cont_ms": max230 * 10,
        "calf_peak_nm": round(float(np.abs(tau[:, 8:12]).max()), 1),
        "thigh_peak_nm": round(float(np.abs(tau[:, 4:8]).max()), 1),
        "piper_j2_at_apex_cmd_vs_meas_deg": [round(float(j2c[i_ap]), 1), round(float(j2m[i_ap]), 1)],
        "piper_j2_peak_meas_deg_and_delta_apex_ms": [round(float(j2m[im_pk]), 1), round((float(t[im_pk]) - float(t[i_ap])) * 1000.0, 0)],
        "piper_lag_at_70deg_ms": lag70_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Sim-to-Real locomotion & jump state correspondence.")
    parser.add_argument("--out-json", type=str, default="", help="Optional output JSON path.")
    args = parser.parse_args()

    logs = REPO_ROOT / "sim2real_test" / "live_logs"
    runs = REPO_ROOT / "sim2real_runs"
    omni = {"WALK_FORWARD", "STRAFE_LEFT", "ARC_YAW_ALIGN"}

    report = {
        "cpg_ik_stage9a": {
            "sim_combined": analyze_sim_walk(runs / "20261201_test_eng4_approach_jump/traces/trace_stage9a_walk_jump_safe__real_combined_sim2real.npz", {"WALK_FORWARD"}),
            "real_210114": analyze_real_walk(logs / "20261203_210114_stage9a_walk_jump_safe.npz", {"WALK_FORWARD"}),
        },
        "cpg_ik_stage9b": {
            "sim_combined_2hz": analyze_sim_walk(runs / "20261201_test_eng4_approach_jump/traces/trace_stage9b_omni_jump_smash__real_combined_sim2real.npz", omni),
            "real_210506_2hz": analyze_real_walk(logs / "20261203_210506_stage9b_omni_jump_smash.npz", omni),
            "real_211138_245hz": analyze_real_walk(logs / "20261203_211138_stage9b_omni_jump_smash.npz", omni),
        },
        "rl_mlp_vs_cpg_stage8": {
            "sim_8a_mlp": analyze_sim_walk(runs / "20261201_test_eng3_small_walk/trace_stage8a_walk_approach_safe__real_combined_sim2real.npz", {"WALK_FORWARD"}),
            "real_8a_mlp_fail_194215": analyze_real_walk(logs / "20261201_194215_stage8a_walk_approach_safe.npz", {"WALK_FORWARD"}),
            "real_8a_mlp_fail_195533": analyze_real_walk(logs / "20261201_195533_stage8a_walk_approach_safe.npz", {"WALK_FORWARD"}),
            "real_8a_cpg_pass_204516": analyze_real_walk(logs / "20261201_204516_stage8a_walk_approach_safe.npz", {"WALK_FORWARD"}),
            "real_8b_cpg_pass_204623": analyze_real_walk(logs / "20261201_204623_stage8b_walk_omni_maneuver.npz", omni),
        },
        "real_jump_and_piper_sync": {
            "stage10a_203053": analyze_real_jump_sync(logs / "20261203_203053_stage10a_adv_highz_smash.npz"),
            "stage10c_205048": analyze_real_jump_sync(logs / "20261203_205048_stage10c_oblique_back_highz.npz"),
            "stage10b_205731": analyze_real_jump_sync(logs / "20261203_205731_stage10b_oblique_left_smash.npz"),
            "stage9a_210114": analyze_real_jump_sync(logs / "20261203_210114_stage9a_walk_jump_safe.npz"),
            "stage9b_211138": analyze_real_jump_sync(logs / "20261203_211138_stage9b_omni_jump_smash.npz"),
        },
    }

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
        print(f"[SIM2REAL_GAP] Saved quantitative summary to {out_p}")
    else:
        print(text)


if __name__ == "__main__":
    main()
