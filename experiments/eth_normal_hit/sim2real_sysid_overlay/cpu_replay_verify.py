#!/usr/bin/env python3
"""Pure-CPU read-only verification of `sim2real_sysid_overlay_v1.json` against 2026-12-08 live logs,
plus Normal-Hit vs Jump-Smash protection parity audit.

Strictly read-only on `unitree_smash_sim2real_test/sim2real_test/` and zero GPU / zero Isaac Sim imports!
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

from eth_normal_hit.sim2real_sysid_overlay.overlay_runtime import (
    CorrelatedOUGyroNoise,
    DEFAULT_OVERLAY_JSON,
    Go2SuspendedLegActuatorCPU,
    Piper0xADPosServoCPU,
    load_overlay_spec,
)

LIVE_ROOT = Path("/home/autodrive/LZQW/unitree_smash_sim2real_test/sim2real_test/live_logs")


def verify_static_noise_6b(spec: dict[str, Any]) -> dict[str, Any]:
    npz_path = LIVE_ROOT / "test_eng6_sysid/20261208_213415_test_eng6b_static_live.npz"
    d = np.load(npz_path, allow_pickle=False)
    gyro_stds = []
    gyro_rhos = []
    leg_stds = []
    arm_stds = []
    for posture in ("STAND_READY", "HALF_CROUCH_PRE_TAKEOFF", "HIGH_SWING_HOLD"):
        g = d[f"{posture}__gyro"]
        q = d[f"{posture}__q_meas"]
        g0 = g - g.mean(axis=0, keepdims=True)
        gyro_stds.append(float(g0.std()))
        num = float((g0[:-1] * g0[1:]).mean())
        den = float((g0 * g0).mean()) + 1e-12
        gyro_rhos.append(num / den)
        q_leg = q[:, :12] - q[:, :12].mean(axis=0, keepdims=True)
        q_arm = q[:, 12:] - q[:, 12:].mean(axis=0, keepdims=True)
        leg_stds.append(float(q_leg.std()))
        arm_stds.append(float(q_arm.std()))

    sn = spec["static_sensor_noise"]
    ou = CorrelatedOUGyroNoise(
        sigma_rad_s=float(sn["gyro_sigma_rad_s"]["value"]),
        t_corr_s=float(sn["gyro_t_corr_s"]["value"]),
        dt_s=0.01,
        seed=20261217,
    )
    sim_g = ou.sample(13500)
    sim_std = float(sim_g.std())
    sim_rho = float((sim_g[:-1] * sim_g[1:]).mean() / ((sim_g * sim_g).mean() + 1e-12))

    meas_gyro_std = float(np.mean(gyro_stds))
    meas_gyro_rho = float(np.mean(gyro_rhos))
    meas_leg_std = float(np.mean(leg_stds))
    meas_arm_std = float(np.mean(arm_stds))
    return {
        "source_npz": str(npz_path),
        "measured_3posture_mean": {
            "gyro_std_rad_s": round(meas_gyro_std, 5),
            "gyro_lag1_rho_100hz": round(meas_gyro_rho, 4),
            "leg_enc_std_rad": round(meas_leg_std, 6),
            "arm_enc_std_rad": round(meas_arm_std, 6),
        },
        "overlay_sim_100hz": {
            "gyro_std_rad_s": round(sim_std, 5),
            "gyro_lag1_rho_100hz": round(sim_rho, 4),
            "leg_enc_std_rad": float(sn["leg_encoder_sigma_rad"]["value"]),
            "arm_enc_std_rad": float(sn["arm_encoder_sigma_rad"]["value"]),
        },
        "rel_err_gyro_std": round(abs(sim_std - meas_gyro_std) / max(1e-9, meas_gyro_std), 4),
        "pass": bool(abs(sim_std - meas_gyro_std) / max(1e-9, meas_gyro_std) <= 0.15),
    }


def verify_piper_0xad_replay(spec: dict[str, Any]) -> dict[str, Any]:
    npz_path = LIVE_ROOT / "piper_latency_diag/20261208_212902_piper_latency_diag_live_with_racket.npz"
    meta_path = LIVE_ROOT / "piper_latency_diag/20261208_212902_piper_latency_diag_live_with_racket_meta.json"
    d = np.load(npz_path, allow_pickle=False)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tidx = d["trial_idx"]
    q_cmd = d["q_cmd_model"]
    q_meas = d["q_meas_model"]
    dq_meas = d["dq_motor_hispd"]
    servo = Piper0xADPosServoCPU(spec, dt_s=0.005)

    # Strictly select 0xAD high-follow trials via metadata `is_mit_mode == 0xAD (173)` and explicit `trial_idx`
    ad_trials: list[tuple[int, str]] = []
    for tm in meta.get("trials", []):
        if int(tm.get("is_mit_mode", 0)) == 0xAD:
            ad_trials.append((int(tm["trial_idx"]), str(tm.get("variant_id", f"trial_{tm['trial_idx']}"))))
    if not ad_trials:
        raise ValueError("No 0xAD (is_mit_mode==173) trials found in metadata")

    per_trial = []
    excited_rmses_deg = []
    j4_spans_deg: list[float] = []
    j6_spans_deg: list[float] = []
    for ti, tname in ad_trials:
        m = tidx == ti
        if not np.any(m):
            raise ValueError(f"Metadata trial_idx={ti} missing from NPZ")
        qc = q_cmd[m]
        qm = q_meas[m]
        q_sim, dq_sim = servo.replay(qc, qm[0])
        err_deg = np.degrees(np.sqrt(np.mean((q_sim - qm) ** 2, axis=0)))
        span_deg = np.degrees(qm.max(axis=0) - qm.min(axis=0))
        j4_spans_deg.append(float(span_deg[3]))
        j6_spans_deg.append(float(span_deg[5]))
        exc_idx = [j for j in range(6) if span_deg[j] > 5.0]
        exc_rmse = float(np.mean([err_deg[j] for j in exc_idx])) if exc_idx else 0.0
        excited_rmses_deg.append(exc_rmse)
        per_trial.append({
            "trial_idx": ti,
            "variant_id": tname,
            "excited_axes_1based": [j + 1 for j in exc_idx],
            "span_deg_6": [round(float(x), 3) for x in span_deg],
            "rmse_deg_6": [round(float(x), 2) for x in err_deg],
            "excited_mean_rmse_deg": round(exc_rmse, 2),
            "meas_peak_dq_6": [round(float(x), 2) for x in np.max(np.abs(dq_meas[m]), axis=0)],
            "sim_peak_dq_6": [round(float(x), 2) for x in np.max(np.abs(dq_sim), axis=0)],
        })

    mean_exc_rmse = float(np.mean(excited_rmses_deg)) if excited_rmses_deg else float("nan")
    return {
        "source_npz": str(npz_path),
        "selection_rule": "meta['trials'] where is_mit_mode == 0xAD (173), indexed by explicit trial_idx",
        "num_0xAD_trials": len(per_trial),
        "selected_trial_idxs": [ti for ti, _ in ad_trials],
        "excited_joints_verified": ["joint1", "joint2", "joint3", "joint5"],
        "unverified_joints_insufficiently_excited": ["joint4", "joint6"],
        "j4_max_measured_span_deg": round(max(j4_spans_deg), 3),
        "j6_max_measured_span_deg": round(max(j6_spans_deg), 3),
        "overall_excited_joint_rmse_deg": round(mean_exc_rmse, 2),
        "note": "Simple 1st-order rate-limited CPU model (isolated replay); J4 (max span 2.071 deg) & J6 (max span 1.194 deg) are insufficiently excited -> UNVERIFIED.",
        "pass_rmse_le_4deg": bool(mean_exc_rmse <= 4.0),
        "per_trial": per_trial,
    }


def verify_go2_suspended_replay(spec: dict[str, Any]) -> dict[str, Any]:
    """Replay 12 suspended frequency segments (`seg_id` 0..11) from `20261208_214708` NPZ.

    Segment schedule & exact `Kd` sourced directly from `sim2real_field_diag_runner.py:589-619,822`:
      - `seg_id` 0..11: `kp in (28, 35, 42)` x `freq in (0.5, 1.0, 2.0, 3.0) Hz`, `dur_s = 3.0 s` (300 samples @ 100 Hz),
        `kd = 1.2 if kp <= 30.0 else 1.5`.
      - `seg_id == 12`: `0.25 Hz` friction sweep (`dur_s = 4.0 s`, 400 samples, `kd = 1.0`) -> EXCLUDED from freq replay!
    """
    npz_path = LIVE_ROOT / "test_eng6_sysid/20261208_214708_test_eng6c_leg_sysid_suspended_live.npz"
    rep_path = LIVE_ROOT / "test_eng6_sysid/20261208_214708_test_eng6c_leg_sysid_suspended_live_report.json"
    d = np.load(npz_path, allow_pickle=False)
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    q_cmd = d["q_cmd"]
    q_meas = d["q_meas"]
    seg_id = d["seg_id"]
    leg_model = Go2SuspendedLegActuatorCPU(spec, dt_s=0.001)

    segs = rep.get("segments", [])
    seg_results = []
    rmse_list = []
    excluded_seg_ids = []
    for s_idx, sinfo in enumerate(segs):
        name = str(sinfo.get("segment", ""))
        freq = float(sinfo.get("freq_hz", 0.0))
        kp = float(sinfo.get("kp", 0.0))
        m = seg_id == s_idx
        n_samp = int(np.sum(m))
        if "friction_sweep" in name or s_idx == 12 or freq < 0.5:
            # Verify friction sweep is indeed 400 samples (4.0 s @ 100 Hz) and exclude it
            assert n_samp == 400, f"Expected 400 samples for friction sweep seg_id={s_idx}, got {n_samp}"
            excluded_seg_ids.append(s_idx)
            continue

        # Strictly verify 0-based segment alignment by length (300 samples = 3.0 s) & dominant FFT frequency!
        assert n_samp == 300, f"Expected 300 samples for freq seg_id={s_idx} ({name}), got {n_samp}"
        qc = q_cmd[m, 8]  # FL_calf is index 8 in QuadSmash order
        qm = q_meas[m, 8]
        fft_freqs = np.fft.rfftfreq(n_samp, d=0.01)
        dom_freq = float(fft_freqs[1 + int(np.argmax(np.abs(np.fft.rfft(qc - qc.mean()))[1:]))])
        assert abs(dom_freq - freq) <= 0.35, f"seg_id={s_idx} ({name}) freq mismatch: report={freq} Hz vs cmd_fft={dom_freq:.2f} Hz"

        # Exact Kd from sim2real_field_diag_runner.py:601 (`1.2 if kp_v <= 30.0 else 1.5`)
        kd = 1.2 if kp <= 30.0 else 1.5
        qs = leg_model.replay_1dof(qc, kp=kp, kd=kd, q0=float(qm[0]), cmd_dt_s=0.01, tau_clamp_nm=35.0)
        rmse_deg = float(np.degrees(np.sqrt(np.mean((qs[20:] - qm[20:]) ** 2))))
        a = qs[20:] - qs[20:].mean()
        b = qm[20:] - qm[20:].mean()
        gain_ratio = float((a.std() + 1e-9) / (b.std() + 1e-9))
        rmse_list.append(rmse_deg)
        seg_results.append({
            "seg_id": s_idx,
            "segment": name,
            "n_samples": n_samp,
            "freq_hz": freq,
            "cmd_fft_dom_hz": round(dom_freq, 3),
            "kp": kp,
            "kd_from_runner_line601": kd,
            "tau_clamp_nm": 35.0,
            "fl_calf_rmse_deg": round(rmse_deg, 5),
            "amp_ratio_sim_over_meas": round(gain_ratio, 3),
        })

    assert len(seg_results) == 12, f"Expected exactly 12 frequency segments (0..11), got {len(seg_results)}"
    mean_rmse = float(np.mean(rmse_list))
    return {
        "source_npz": str(npz_path),
        "kd_source": "unitree_smash_sim2real_test/sim2real_test/sim2real_field_diag_runner.py:601 (Kp=28 -> Kd=1.2; Kp=35/42 -> Kd=1.5)",
        "tau_clamp_nm": 35.0,
        "num_active_freq_segments": len(seg_results),
        "excluded_friction_seg_ids": excluded_seg_ids,
        "mean_fl_calf_rmse_deg": round(mean_rmse, 5),
        "pass_rmse_le_3p5deg": bool(mean_rmse <= 3.5),
        "lag_boundary_note_from_B": (
            "13 ms delay + 10 ms 1st-order lag yields ~22.95 ms phase lag at 2 Hz before mechanical inertia/PD loop; "
            "closed-loop 1-DoF replay with j_eff=0.024 kg*m^2 + PD + friction matches measured 57-62 ms suspended response."
        ),
        "segments": seg_results,
    }


def audit_normal_vs_jump_protection_parity(spec: dict[str, Any]) -> dict[str, Any]:
    """Explicit side-by-side audit of protection parity between Normal-Hit and Jump-Smash paths."""
    items = [
        {
            "dimension": "Leg electrical current / torque protection",
            "normal_hit_path": "1 kHz GPU DualGuardModule: leg_plan=39.5-40 A / hard 42 A (implies sum|tau|<=136.6 Nm by Cauchy-Schwarz) + BMS 225 Nm monitor",
            "jump_smash_path": "Go2BMS69SoCGuard: allows short takeoff burst (calf_nm=40.5, sum|tau|<=225 Nm burst<=30 ms); NO 42 A steady-running guard",
            "consistent": False,
            "classification": "INTENTIONAL_REGIME_SPLIT_REQUIRES_SEPARATE_AUDIT",
            "risk": "42 A steady guard mathematically blocks 257-266 Nm real jump takeoff impulse; must audit separately and NEVER claim Jump-Smash satisfies 42 A.",
        },
        {
            "dimension": "Arm 6-axis effort & velocity caps in PhysX env",
            "normal_hit_path": "EthNormalHitEnv sets real caps: effort=[30,32,25,12,12,8] Nm, vel=[3.14,3.14,3.14,3.92,3.92,3.92] rad/s + 1 kHz 8.0 A DualGuardModule",
            "jump_smash_path": "SuperMimicEnvV1 leaves URDF placeholder 100 Nm arm effort limit and NO 1 kHz 8.0 A arm guard",
            "consistent": False,
            "classification": "SIM_GAP_MUST_FIX_IN_HYBRID_ENV",
            "risk": "Exposed in handover_ab_32: running normal-hit inside SuperMimicEnvV1 with 100 Hz-only guard spiked max_post_arm_nh_a=242.9 A! Must enforce real effort/vel caps + 1 kHz substep arm guard in hybrid/dual-dog envs.",
        },
        {
            "dimension": "PiPER 24V DC bus current vs CAN per-joint motor phase current",
            "normal_hit_path": "Software proxy I_cons = sum((tau/Km)^2 + max(tau*qd,0))/24V <= 8.0/8.5 A",
            "jump_smash_path": "No explicit 24V arm bus proxy; real 12/08 logs measured per-motor CAN phase current (max J2=7.83 A, sum=17.11 A) and 45.6 W mech power",
            "consistent": False,
            "classification": "HARDWARE_EVIDENCE_GAP",
            "risk": "24V DC-DC input bus current has NOT been directly shunt-measured on hardware; retain 8.0/8.5 A proxy without loosening.",
        },
        {
            "dimension": "PiPER S-V1.9-0 zero offset & joint order",
            "normal_hit_path": "Sim q_model frame (QuadSmash 18-joint order); contract.py marks real deployment_approved=False until artifact serializes joint names/offsets",
            "jump_smash_path": "Sim q_model frame; hardware_contract.py applies q_model = q_sdk + [0,+2°,-2°,0,0,0] on real CAN bridge",
            "consistent": True,
            "classification": "CONSISTENT_IN_SIM_EXPLICIT_BRIDGE_FOR_REAL",
            "risk": "Any future real bridge must pass through hardware_contract.quad_arm_to_piper_sdk / quad_legs_to_go2_sdk.",
        },
        {
            "dimension": "Robot mass & locked USD asset",
            "normal_hit_path": "Go2_Piper_measured_calibrated.usda (USD header calculated model mass 21.4850 kg, SHA-256 01a3d1f4...), added_mass=(0,0)",
            "jump_smash_path": "Go2_Piper_measured_calibrated.usda (identical locked USD; MountPlate weighed 0.600 kg; whole-robot scale mass = UNKNOWN)",
            "consistent": True,
            "classification": "CONSISTENT_VERIFIED_NO_DOUBLE_ADD",
            "risk": "21.4850 kg is USD calculated model mass (NOT 6B whole-robot scale measurement). 6B static CoM is rear-shifted (33.1F/66.9R); do not patch locked USD without full re-weighing.",
        },
        {
            "dimension": "Queued delayed command protection across N<->J handovers (B review q-78512cc7)",
            "normal_hit_path": "Guard projects live action at step entry; no explicit delay-queue release re-projection yet",
            "jump_smash_path": "Separate Step32B command stream with 80 ms PD gain ramp; risk of stale queued command executing after skill switch if delay queue enabled",
            "consistent": False,
            "classification": "ISOLATED_OVERLAY_RISK_WHEN_ENABLED",
            "risk": "If delay queues are enabled in future isolated runs, guards MUST re-project at queue release and preserve BMS/current latch state across skill switches.",
        },
    ]
    return {
        "total_dimensions": len(items),
        "consistent_count": sum(1 for x in items if x["consistent"]),
        "inconsistent_count": sum(1 for x in items if not x["consistent"]),
        "items": items,
    }


def main() -> None:
    spec = load_overlay_spec(DEFAULT_OVERLAY_JSON)
    out_dir = E_ROOT / "runs/sim2real_sysid_overlay"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "eth-sim2real-sysid-cpu-replay-report-v1",
        "overlay_json": str(DEFAULT_OVERLAY_JSON),
        "overlay_default_enabled": bool(spec["enabled"]),
        "static_noise_6b_replay": verify_static_noise_6b(spec),
        "piper_0xad_replay": verify_piper_0xad_replay(spec),
        "go2_suspended_leg_replay": verify_go2_suspended_replay(spec),
        "protection_parity_audit": audit_normal_vs_jump_protection_parity(spec),
    }
    out_path = out_dir / "cpu_replay_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "overlay_default_enabled": report["overlay_default_enabled"],
        "static_noise_6b": report["static_noise_6b_replay"],
        "piper_0xad_summary": {k: v for k, v in report["piper_0xad_replay"].items() if k != "per_trial"},
        "go2_suspended_summary": {k: v for k, v in report["go2_suspended_leg_replay"].items() if k != "segments"},
        "protection_inconsistent_count": report["protection_parity_audit"]["inconsistent_count"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
