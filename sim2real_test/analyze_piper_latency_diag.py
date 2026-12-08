#!/usr/bin/env python3
"""Automated Root-Cause Analyzer for Test Engineering 6A (PiPER S-V1.9-0 Latency Diagnostics).

Pure-NumPy analyzer taking the `.npz` + `_meta.json` produced by `piper_latency_diag_runner.py`
(plus an optional `--compare-no-racket` run) and generating:
  1. Per-trial & per-variant step/ramp response metrics:
     - `t_onset_ms`: pure transport + firmware start deadtime
     - `t_50pct_ms`, `t_65pct_ms`, `t_90pct_ms`, `t_settle_ms`: rise/settle timing
     - `lag_at_mid_ms`: command-vs-measured crossing lag at midpoint (directly comparable to
       the 211-230 ms J2@70 deg metric in SIM2REAL_FULL_REPORT.md!)
     - `peak_dq_rad_s` (firmware high-speed feedback & causal filtered), `peak_ddq_rad_s2`,
       `peak_effort_nm`, `peak_current_a`, `overshoot_deg`
  2. Quantitative 6-factor Root-Cause Attribution Breakdown (in ms):
     - Factor 1: Pure CAN TX/RX + firmware deadtime (`L1` + `L3` onset)
     - Factor 2: Firmware EEPROM `max_joint_spd` / `max_joint_acc` hard bottleneck
     - Factor 3: `MotionCtrl_2` every-tick resend overhead (`V2a - V2b`) & `JointCtrl` resend (`V2b - V2c`)
     - Factor 4: Host smoothstep + firmware `MOVE_J` double-planning penalty (`V4a - V4e`)
     - Factor 5: Multi-joint synchronization slowdown (`V6d - L3_36deg`) & gravity/racket inertia penalty
     - Factor 6: Speedup unlocked by `oneshot/lead`, `0xAD` high-follow, or `MOVE_CPV (0x05)`
  3. Actionable deployment recommendations (exact updated `piper_lead_s`, runner CAN dispatch fix,
     and refreshed `PiperPosServoConfig` estimates) saved as Markdown + JSON!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _first_crossing_ms(t_s: np.ndarray, progress: np.ndarray, thresh: float) -> float | None:
    idx = np.where(progress >= thresh)[0]
    if len(idx) == 0:
        return None
    i = int(idx[0])
    if i == 0:
        return float(t_s[0] * 1000.0)
    p0, p1 = float(progress[i - 1]), float(progress[i])
    t0, t1 = float(t_s[i - 1]), float(t_s[i])
    if abs(p1 - p0) < 1e-9:
        return float(t1 * 1000.0)
    frac = max(0.0, min(1.0, (thresh - p0) / (p1 - p0)))
    return float((t0 + frac * (t1 - t0)) * 1000.0)


def _analyze_single_trial(
    *,
    manifest: dict[str, Any],
    t_s: np.ndarray,
    q_cmd: np.ndarray,
    q_start: np.ndarray,
    q_end: np.ndarray,
    q_meas: np.ndarray,
    dq_filt: np.ndarray,
    dq_hispd: np.ndarray,
    effort_nm: np.ndarray,
    current_a: np.ndarray,
) -> dict[str, Any]:
    j = int(manifest["active_joint"])
    if j < 0:
        j = 1  # J2 is primary smash timing axis for 4-joint Stage 10A/10B trials

    q0_cmd_deg = float(np.rad2deg(q_start[0, j]))
    q1_deg = float(np.rad2deg(q_end[0, j]))
    qm_deg = np.rad2deg(q_meas[:, j])
    qc_deg = np.rad2deg(q_cmd[:, j])
    q0_meas_deg = float(qm_deg[0])
    start_err_deg = abs(q0_meas_deg - q0_cmd_deg)
    delta_deg = q1_deg - q0_cmd_deg
    sgn = 1.0 if delta_deg >= 0.0 else -1.0
    amp_deg = max(1e-3, abs(delta_deg))
    amp_meas_deg = max(1e-3, abs(q1_deg - q0_meas_deg))

    prog_meas = sgn * (qm_deg - q0_meas_deg) / amp_meas_deg
    prog_cmd = sgn * (qc_deg - q0_cmd_deg) / amp_deg

    # Use firmware high-speed motor velocity when finite, else causal filtered velocity
    dq_j = dq_hispd[:, j]
    if not np.isfinite(dq_j).any():
        dq_j = dq_filt[:, j]
    dq_use = np.where(np.isfinite(dq_j), dq_j, dq_filt[:, j])
    dt_med = float(np.median(np.diff(t_s))) if len(t_s) > 1 else 0.005
    ddq_use = np.gradient(dq_filt[:, j], max(1e-4, dt_med))

    # Onset deadtime: first instant angle moves >= max(0.25 deg, 5% step) OR signed velocity >= 0.12 rad/s
    onset_prog_thresh = max(0.05, 0.25 / amp_deg)
    t_onset_pos = _first_crossing_ms(t_s, prog_meas, onset_prog_thresh)
    vel_idx = np.where(sgn * dq_use >= 0.12)[0]
    t_onset_vel = float(t_s[int(vel_idx[0])] * 1000.0) if len(vel_idx) > 0 else None
    if t_onset_pos is not None and t_onset_vel is not None:
        t_onset_ms = min(t_onset_pos, t_onset_vel)
    else:
        t_onset_ms = t_onset_pos if t_onset_pos is not None else t_onset_vel

    t_10_ms = _first_crossing_ms(t_s, prog_meas, 0.10)
    t_50_ms = _first_crossing_ms(t_s, prog_meas, 0.50)
    t_65_ms = _first_crossing_ms(t_s, prog_meas, 0.65)
    t_90_ms = _first_crossing_ms(t_s, prog_meas, 0.90)

    t_cmd_50_ms = _first_crossing_ms(t_s, prog_cmd, 0.50)
    t_cmd_65_ms = _first_crossing_ms(t_s, prog_cmd, 0.65)
    lag_50_ms = (t_50_ms - t_cmd_50_ms) if (t_50_ms is not None and t_cmd_50_ms is not None) else None
    lag_65_ms = (t_65_ms - t_cmd_65_ms) if (t_65_ms is not None and t_cmd_65_ms is not None) else None

    # Settling time: last sample outside ±3% (or ±0.5 deg) of final target
    tol_deg = max(0.5, 0.03 * amp_deg)
    outside = np.where(np.abs(qm_deg - q1_deg) > tol_deg)[0]
    t_settle_ms = float(t_s[int(outside[-1])] * 1000.0) if len(outside) > 0 and int(outside[-1]) < len(t_s) - 1 else None

    overshoot_deg = max(0.0, float(np.max(sgn * (qm_deg - q1_deg))))
    final_err_deg = float(abs(qm_deg[-1] - q1_deg))
    peak_dq = float(np.nanmax(np.abs(dq_use)))
    peak_dq_filt = float(np.nanmax(np.abs(dq_filt[:, j])))
    peak_ddq = float(np.nanmax(np.abs(ddq_use)))
    eff_j = effort_nm[:, j]
    cur_j = current_a[:, j]
    peak_eff = float(np.nanmax(np.abs(eff_j))) if np.isfinite(eff_j).any() else float("nan")
    peak_cur = float(np.nanmax(np.abs(cur_j))) if np.isfinite(cur_j).any() else float("nan")

    # For multi-joint trials, also record per-joint t_90_ms across moving joints
    per_joint_t90: dict[str, float | None] = {}
    if int(manifest["active_joint"]) < 0:
        for jj in range(6):
            dj = float(np.rad2deg(q_end[0, jj] - q_start[0, jj]))
            if abs(dj) >= 5.0:
                sj = 1.0 if dj >= 0 else -1.0
                pj = sj * (np.rad2deg(q_meas[:, jj]) - np.rad2deg(q_start[0, jj])) / abs(dj)
                per_joint_t90[f"J{jj+1}"] = _first_crossing_ms(t_s, pj, 0.90)

    def _r(v: float | None, nd: int = 2) -> float | None:
        if v is None or not math.isfinite(v):
            return None
        return round(float(v), nd)

    return {
        "trial_idx": int(manifest["trial_idx"]),
        "subtest_id": manifest["subtest_id"],
        "variant_id": manifest["variant_id"],
        "repeat_idx": int(manifest.get("repeat_idx", 0)),
        "active_joint": int(manifest["active_joint"]),
        "step_deg": float(manifest["step_deg"]),
        "speed_pct": int(manifest["speed_pct"]),
        "move_mode": int(manifest["move_mode"]),
        "is_mit_mode": int(manifest["is_mit_mode"]),
        "t_onset_ms": _r(t_onset_ms, 2),
        "t_10pct_ms": _r(t_10_ms, 2),
        "t_50pct_ms": _r(t_50_ms, 2),
        "t_65pct_ms": _r(t_65_ms, 2),
        "t_90pct_ms": _r(t_90_ms, 2),
        "t_settle_ms": _r(t_settle_ms, 2),
        "lag_50pct_ms": _r(lag_50_ms, 2),
        "lag_65pct_ms": _r(lag_65_ms, 2),
        "peak_dq_rad_s": _r(peak_dq, 3),
        "peak_dq_filt_rad_s": _r(peak_dq_filt, 3),
        "peak_ddq_rad_s2": _r(peak_ddq, 2),
        "peak_effort_nm": _r(peak_eff, 2),
        "peak_current_a": _r(peak_cur, 2),
        "overshoot_deg": _r(overshoot_deg, 2),
        "start_err_deg": _r(start_err_deg, 2),
        "final_err_deg": _r(final_err_deg, 2),
        "per_joint_t90_ms": per_joint_t90 or None,
    }


def _aggregate_variants(trial_metrics: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for m in trial_metrics:
        grouped.setdefault(m["variant_id"], []).append(m)

    agg: dict[str, dict[str, Any]] = {}
    numeric_keys = (
        "t_onset_ms",
        "t_50pct_ms",
        "t_65pct_ms",
        "t_90pct_ms",
        "lag_50pct_ms",
        "lag_65pct_ms",
        "peak_dq_rad_s",
        "peak_ddq_rad_s2",
        "peak_effort_nm",
        "overshoot_deg",
        "final_err_deg",
    )
    for vid, rows in grouped.items():
        entry: dict[str, Any] = {
            "subtest_id": rows[0]["subtest_id"],
            "n_repeats": len(rows),
            "step_deg": rows[0]["step_deg"],
            "speed_pct": rows[0]["speed_pct"],
            "move_mode": rows[0]["move_mode"],
            "is_mit_mode": rows[0]["is_mit_mode"],
        }
        for k in numeric_keys:
            vals = [float(r[k]) for r in rows if r.get(k) is not None and math.isfinite(float(r[k]))]
            entry[k] = round(float(np.mean(vals)), 2) if vals else None
            entry[f"{k}_std"] = round(float(np.std(vals)), 2) if len(vals) > 1 else 0.0
        agg[vid] = entry
    return agg


def analyze_piper_latency_run(
    npz_path: Path,
    *,
    meta_path: Path | None = None,
    compare_no_racket_npz: Path | None = None,
) -> dict[str, Any]:
    """Load Test Eng 6A logs and produce complete quantitative root-cause attribution."""
    npz_path = Path(npz_path)
    if meta_path is None:
        cand = npz_path.with_name(npz_path.stem + "_meta.json")
        if cand.exists():
            meta_path = cand
    if meta_path is None or not meta_path.exists():
        raise FileNotFoundError(f"Matching _meta.json not found for {npz_path}")

    meta = json.loads(meta_path.read_text())
    data = np.load(npz_path, allow_pickle=False)
    trial_ids = data["trial_idx"]

    trial_metrics: list[dict[str, Any]] = []
    for manifest in meta.get("trials", []):
        if manifest.get("status") not in ("OK", None):
            continue
        t_idx = int(manifest["trial_idx"])
        mask = trial_ids == t_idx
        if int(mask.sum()) < 5:
            continue
        m = _analyze_single_trial(
            manifest=manifest,
            t_s=data["t_rel_s"][mask],
            q_cmd=data["q_cmd_model"][mask],
            q_start=data["q_start_model"][mask],
            q_end=data["q_end_model"][mask],
            q_meas=data["q_meas_model"][mask],
            dq_filt=data["dq_filt_model"][mask],
            dq_hispd=data["dq_motor_hispd"][mask],
            effort_nm=data["effort_nm"][mask],
            current_a=data["current_a"][mask],
        )
        trial_metrics.append(m)

    by_var = _aggregate_variants(trial_metrics)

    def _g(vid: str, field: str) -> float | None:
        return by_var.get(vid, {}).get(field)

    def _diff(v_a: str, v_b: str, field: str) -> float | None:
        a, b = _g(v_a, field), _g(v_b, field)
        if a is None or b is None:
            return None
        return round(float(a - b), 2)

    # ------------------------------------------------------------------
    # Quantitative 6-factor Root-Cause Decomposition
    # ------------------------------------------------------------------
    l3_onsets = [
        _g(v, "t_onset_ms")
        for v in ("V3_j2_step_02deg", "V3_j2_step_05deg", "V3_j2_step_10deg", "V3_j2_step_20deg", "V3_j2_step_36deg")
        if _g(v, "t_onset_ms") is not None
    ]
    pure_deadtime_ms = round(float(np.median(l3_onsets)), 2) if l3_onsets else None

    l3_t65_small = _g("V3_j2_step_05deg", "t_65pct_ms")
    l3_t65_large = _g("V3_j2_step_36deg", "t_65pct_ms")
    amp_scaling_ms = round(l3_t65_large - l3_t65_small, 2) if (l3_t65_small is not None and l3_t65_large is not None) else None

    mc2_every_tick_penalty_ms = _diff("V2a_mc2_every_tick_100hz", "V2b_mc2_once_jctrl_100hz", "t_65pct_ms")
    jctrl_stream_penalty_ms = _diff("V2b_mc2_once_jctrl_100hz", "V2c_mc2_once_jctrl_oneshot", "t_65pct_ms")
    double_plan_penalty_ms = _diff("V4a_smoothstep_100hz_mc2tick", "V4e_oneshot_jump", "t_65pct_ms")
    lead_150ms_gain_ms = _diff("V4a_smoothstep_100hz_mc2tick", "V4f_lead_150ms_100hz", "t_65pct_ms")
    multijoint_sync_penalty_ms = _diff("V6d_stage10a_4joint_oneshot", "V3_j2_step_36deg", "t_65pct_ms")
    gravity_asym_ms = _diff("V6a_j2_forward_52_to_88", "V6b_j2_return_88_to_52", "t_65pct_ms")
    high_follow_gain_ms = _diff("V5_movej_spd_100", "V5_high_follow_0xAD_25deg", "t_65pct_ms")
    move_cpv_gain_ms = _diff("V5_movej_spd_100", "V5_move_cpv_0x05_25deg", "t_65pct_ms")

    # Optional with-racket vs no-racket inertia penalty comparison
    racket_inertia_penalty_ms: float | None = None
    if compare_no_racket_npz is not None and Path(compare_no_racket_npz).exists():
        no_racket_rep = analyze_piper_latency_run(Path(compare_no_racket_npz))
        t_with = _g("V3_j2_step_36deg", "t_65pct_ms")
        t_no = no_racket_rep["variants"].get("V3_j2_step_36deg", {}).get("t_65pct_ms")
        if t_with is not None and t_no is not None:
            racket_inertia_penalty_ms = round(float(t_with - t_no), 2)

    # Identify dominant peak J2 velocity & accel on large 36 deg single-shot step
    peak_dq_j2_36 = _g("V3_j2_step_36deg", "peak_dq_rad_s")
    peak_ddq_j2_36 = _g("V3_j2_step_36deg", "peak_ddq_rad_s2")
    peak_eff_j2_36 = _g("V3_j2_step_36deg", "peak_effort_nm")
    stage10a_lag_65 = _g("V6c_stage10a_4joint_smoothstep", "lag_65pct_ms")
    stage10a_t65_oneshot = _g("V6d_stage10a_4joint_oneshot", "t_65pct_ms")

    # Build human-readable ranked root-cause conclusions & controller recommendations
    causes: list[dict[str, Any]] = []
    if pure_deadtime_ms is not None:
        causes.append(
            {
                "factor": "1_can_transport_and_firmware_deadtime",
                "magnitude_ms": pure_deadtime_ms,
                "verdict": (
                    "LOW (normal CAN/firmware pipeline)"
                    if pure_deadtime_ms <= 25.0
                    else "HIGH (firmware command buffer/queue deadtime!)"
                ),
            }
        )
    if amp_scaling_ms is not None:
        causes.append(
            {
                "factor": "2_firmware_kinematic_rate_acc_saturation",
                "magnitude_ms": amp_scaling_ms,
                "measured_j2_peak_dq_rad_s": peak_dq_j2_36,
                "measured_j2_peak_ddq_rad_s2": peak_ddq_j2_36,
                "measured_j2_peak_effort_nm": peak_eff_j2_36,
                "verdict": (
                    "DOMINANT_ROOT_CAUSE (firmware speed/accel planner cap, torque well below 32 Nm)"
                    if (amp_scaling_ms > 50.0 and (peak_eff_j2_36 is None or peak_eff_j2_36 < 24.0))
                    else "TORQUE_OR_INERTIA_LIMITED"
                    if (peak_eff_j2_36 is not None and peak_eff_j2_36 >= 24.0)
                    else "MODERATE"
                ),
            }
        )
    if mc2_every_tick_penalty_ms is not None:
        causes.append(
            {
                "factor": "3_motionctrl2_every_tick_resend_overhead",
                "magnitude_ms": mc2_every_tick_penalty_ms,
                "jctrl_100hz_resend_ms": jctrl_stream_penalty_ms,
                "verdict": (
                    "SIGNIFICANT — STOP sending MotionCtrl_2 every 10 ms tick!"
                    if abs(mc2_every_tick_penalty_ms) >= 10.0
                    else "NEGLIGIBLE (<10 ms)"
                ),
            }
        )
    if double_plan_penalty_ms is not None:
        causes.append(
            {
                "factor": "4_host_smoothstep_double_planning_penalty",
                "magnitude_ms": double_plan_penalty_ms,
                "lead_150ms_savings_ms": lead_150ms_gain_ms,
                "verdict": (
                    "MAJOR_SOFTWARE_BOTTLENECK — bypass host 0.24s smoothstep during smash!"
                    if double_plan_penalty_ms >= 25.0
                    else "MINOR (<25 ms)"
                ),
            }
        )
    if multijoint_sync_penalty_ms is not None or gravity_asym_ms is not None:
        causes.append(
            {
                "factor": "5_multijoint_sync_and_gravity_racket_load",
                "multijoint_sync_penalty_ms": multijoint_sync_penalty_ms,
                "gravity_asymmetry_ms": gravity_asym_ms,
                "racket_inertia_penalty_ms": racket_inertia_penalty_ms,
            }
        )
    if high_follow_gain_ms is not None or move_cpv_gain_ms is not None:
        causes.append(
            {
                "factor": "6_advanced_firmware_mode_speedup",
                "high_follow_0xAD_savings_ms": high_follow_gain_ms,
                "move_cpv_0x05_savings_ms": move_cpv_gain_ms,
            }
        )

    # Actionable recommendations
    recommendations: list[str] = []
    if mc2_every_tick_penalty_ms is not None and mc2_every_tick_penalty_ms >= 10.0:
        recommendations.append(
            f"Patch `real_robot_test_runner.py` to send `MotionCtrl_2` ONLY on mode/speed transitions "
            f"instead of every 10 ms tick (saves ~{mc2_every_tick_penalty_ms:.1f} ms)."
        )
    if double_plan_penalty_ms is not None and double_plan_penalty_ms >= 25.0:
        recommendations.append(
            f"Replace 0.24s host smoothstep ramp during smash with direct smash-target / lookahead dispatch "
            f"(saves ~{double_plan_penalty_ms:.1f} ms of double-planning lag)."
        )
    if high_follow_gain_ms is not None and high_follow_gain_ms >= 35.0:
        recommendations.append(
            f"`MOVE_J + 0xAD` high-follow cut 25 deg lag by ~{high_follow_gain_ms:.1f} ms; evaluate for Track-B/Track-A smash window!"
        )
    elif move_cpv_gain_ms is not None and move_cpv_gain_ms >= 35.0:
        recommendations.append(
            f"`MOVE_CPV (0x05)` cut 25 deg lag by ~{move_cpv_gain_ms:.1f} ms; evaluate for Track-B/Track-A smash window!"
        )

    recommended_lead_s = None
    if stage10a_lag_65 is not None:
        recommended_lead_s = round(max(0.03, min(0.28, stage10a_lag_65 / 1000.0)), 3)
        recommendations.append(
            f"For current Stage 10A/10B/10C smoothstep controller (`--track track_b_calib`), set "
            f"`--piper-lead-s {recommended_lead_s:.3f}` (measured Stage 10A 4-joint 65% lag = {stage10a_lag_65:.1f} ms)."
        )
    if stage10a_t65_oneshot is not None:
        recommendations.append(
            f"If switching smash dispatch to single-shot target jump, set `--piper-lead-s {stage10a_t65_oneshot/1000.0:.3f}` "
            f"(4-joint single-shot t_65% = {stage10a_t65_oneshot:.1f} ms)."
        )

    return {
        "schema": "quadsmash-test-eng-6a-analysis-v1",
        "source_npz": str(npz_path),
        "mode": meta.get("mode"),
        "racket_state": meta.get("racket_state"),
        "firmware_audit": meta.get("firmware_audit"),
        "l1_can_probe": meta.get("l1_can_probe"),
        "root_cause_breakdown": {
            "pure_deadtime_ms": pure_deadtime_ms,
            "amplitude_scaling_5_to_36deg_ms": amp_scaling_ms,
            "motionctrl2_every_tick_penalty_ms": mc2_every_tick_penalty_ms,
            "jctrl_100hz_resend_penalty_ms": jctrl_stream_penalty_ms,
            "host_smoothstep_double_plan_penalty_ms": double_plan_penalty_ms,
            "lead_150ms_savings_ms": lead_150ms_gain_ms,
            "multijoint_sync_penalty_ms": multijoint_sync_penalty_ms,
            "gravity_asymmetry_ms": gravity_asym_ms,
            "racket_inertia_penalty_ms": racket_inertia_penalty_ms,
            "high_follow_0xAD_savings_ms": high_follow_gain_ms,
            "move_cpv_0x05_savings_ms": move_cpv_gain_ms,
            "stage10a_smoothstep_lag_65pct_ms": stage10a_lag_65,
            "stage10a_oneshot_t65pct_ms": stage10a_t65_oneshot,
            "recommended_piper_lead_s": recommended_lead_s,
        },
        "causes_ranked": causes,
        "recommendations": recommendations,
        "variants": by_var,
        "trials": trial_metrics,
    }


def render_markdown_report(rep: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Test Engineering 6A — AgileX PiPER S-V1.9-0 Latency Root-Cause Report")
    lines.append("")
    lines.append(f"- **Source NPZ**: `{rep['source_npz']}`")
    lines.append(f"- **Mode**: `{rep['mode']}` | **Racket**: `{rep['racket_state']}`")
    fa = rep.get("firmware_audit") or {}
    lines.append(f"- **Firmware**: `{fa.get('firmware_version', 'unknown')}` | "
                 f"EEPROM `max_spd={fa.get('motor_max_spd_rad_s')}` rad/s | "
                 f"`max_acc={fa.get('motor_max_acc_rad_s2')}` rad/s² | "
                 f"`collision_lvl={fa.get('collision_protection_level')}`")
    l1 = rep.get("l1_can_probe")
    if l1:
        lines.append(
            f"- **L1 CAN RX Freshness**: effective `{l1.get('effective_joint_rx_hz')}` Hz "
            f"(SDK reported `{l1.get('sdk_reported_joint_hz_mean')}` Hz), "
            f"inter-update `p50/p95/max = {l1.get('inter_update_dt_ms')}` ms, "
            f"duplicate polls `{l1.get('duplicate_poll_ratio', 0)*100:.1f}%`"
        )
    lines.append("")
    lines.append("## 1. Quantitative 6-Factor Root-Cause Breakdown")
    lines.append("")
    lines.append("| Root-Cause Factor | Measured Value (ms) | Interpretation |")
    lines.append("| :--- | :---: | :--- |")
    rc = rep["root_cause_breakdown"]
    rows_rc = [
        ("Pure CAN + firmware onset deadtime (`L3` median `t_onset`)", rc["pure_deadtime_ms"], "Fixed transport/pipeline delay before motion begins"),
        ("Amplitude scaling `5° -> 36°` (`L3` `t_65%` growth)", rc["amplitude_scaling_5_to_36deg_ms"], "Firmware kinematic speed/accel planner saturation"),
        ("`MotionCtrl_2` every-tick resend penalty (`V2a - V2b`)", rc["motionctrl2_every_tick_penalty_ms"], "Overhead from sending `0x151` every 10 ms tick"),
        ("`JointCtrl` 100 Hz resend penalty (`V2b - V2c`)", rc["jctrl_100hz_resend_penalty_ms"], "Overhead from re-sending identical `0x155-157` @ 100 Hz"),
        ("Host 0.24 s smoothstep double-planning (`V4a - V4e`)", rc["host_smoothstep_double_plan_penalty_ms"], "Compounding of host ramp + PiPER internal S-curve"),
        ("Multi-joint sync slowdown (`V6d - L3_36deg`)", rc["multijoint_sync_penalty_ms"], "Slowdown from synchronizing J2+J3+J5 arrival"),
        ("Gravity torque asymmetry (`V6a - V6b`)", rc["gravity_asymmetry_ms"], "Upward vs downward gravity/inertia difference"),
        ("Racket inertia penalty (`with_racket - no_racket`)", rc["racket_inertia_penalty_ms"], "Extra lag from R2.1 + AXFORCE80 inertia"),
        ("`MOVE_J + 0xAD` high-follow speedup (`V5_100 - 0xAD`)", rc["high_follow_0xAD_savings_ms"], "Positive = faster than default `0x00` mode"),
        ("`MOVE_CPV (0x05)` speedup (`V5_100 - 0x05`)", rc["move_cpv_0x05_savings_ms"], "Positive = faster than default `MOVE_J`"),
    ]
    for label, val, note in rows_rc:
        v_str = f"**{val:+.2f}**" if val is not None else "N/A"
        lines.append(f"| {label} | {v_str} | {note} |")

    lines.append("")
    lines.append("## 2. Actionable Deployment Recommendations")
    lines.append("")
    for rec in rep.get("recommendations", []):
        lines.append(f"- {rec}")

    lines.append("")
    lines.append("## 3. Per-Variant Measured Response Table")
    lines.append("")
    lines.append("| Variant | Step | `t_onset` (ms) | `t_65%` (ms) | `t_90%` (ms) | `lag_65%` (ms) | Peak `dq` (rad/s) | Peak `ddq` (rad/s²) | Peak `eff` (Nm) | Overshoot (°) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for vid, v in rep["variants"].items():
        def _f(x: Any) -> str:
            return "-" if x is None else f"{x}"
        lines.append(
            f"| `{vid}` | {v['step_deg']:+.0f}° | {_f(v['t_onset_ms'])} | {_f(v['t_65pct_ms'])} | "
            f"{_f(v['t_90pct_ms'])} | {_f(v['lag_65pct_ms'])} | {_f(v['peak_dq_rad_s'])} | "
            f"{_f(v['peak_ddq_rad_s2'])} | {_f(v['peak_effort_nm'])} | {_f(v['overshoot_deg'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze Test Eng 6A PiPER Latency Diagnostic Logs")
    ap.add_argument("--npz", type=Path, required=True, help="Path to Test Eng 6A .npz file.")
    ap.add_argument("--meta", type=Path, default=None, help="Optional explicit _meta.json path.")
    ap.add_argument(
        "--compare-no-racket",
        type=Path,
        default=None,
        help="Optional no-racket .npz run to quantify exact R2.1+AXFORCE80 racket inertia lag (ms).",
    )
    ap.add_argument("--out-json", type=Path, default=None, help="Output JSON report path.")
    ap.add_argument("--out-md", type=Path, default=None, help="Output Markdown report path.")
    args = ap.parse_args(argv)

    rep = analyze_piper_latency_run(
        args.npz,
        meta_path=args.meta,
        compare_no_racket_npz=args.compare_no_racket,
    )
    out_json = args.out_json or args.npz.with_name(args.npz.stem + "_report.json")
    out_md = args.out_md or args.npz.with_name(args.npz.stem + "_report.md")
    out_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n")
    md_text = render_markdown_report(rep)
    out_md.write_text(md_text)

    print(md_text, flush=True)
    print(f"[ANALYZE-6A] Saved JSON -> {out_json}", flush=True)
    print(f"[ANALYZE-6A] Saved MD   -> {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
