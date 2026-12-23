#!/usr/bin/env python3
"""Unified Exact-16kHz Return Performance + Biomechanical Gait Naturalness Evaluator.

Strictly mirrors `REAL_SHUTTLE/exp1/run_exp1_real_shuttle.py` (exact 16 kHz PhysX, real
BWF feathered shuttlecock L=4.1 m, t=0 simultaneous launch & move, causal 40 ms tracking delay,
21.485 kg calibrated Go2+PiPER USD, Go2 69% SoC BMS guard) while logging complete per-tick
biomechanical gait & whole-body motion naturalness diagnostics across ALL 4 phases:
  1. Approach Locomotion (moving): diagonal trot fidelity, duty factor, swing clearance,
     stance foot slip, hip splay RMS/P95, torso tilt/bounce, action rate & jerk, torque rate, CoT.
  2. Ready Stance Settling: 4-foot lock rate, micro-shuffle foot speed, hip splay, height.
  3. Loco -> Bridge -> Jump Transitions: boundary dq/dtau discontinuities, bridge splay & jerk.
  4. Airborne Jump-Smash & Post-Hit Upright Landing Recovery: jump jerk/energy, final standing
     height z_end, final hip splay, final pose RMSE to default canine stance, 4-foot settle,
     holding torque, and residual velocity jitter.

Default flags reproduce the frozen Step 32B champion bit-for-bit (zero behavioral change).
Optional natural-gait runtime modules (all default OFF) allow clean ablation & Pareto curves:
  - `--cmd-accel-xy`: smooth acceleration-limited SE(2) velocity command shaping (m/s^2)
  - `--adaptive-gait-freq`: speed-adaptive gait frequency `f_min + (f_max - f_min) * clamp(v/v_ref)`
  - `--lb-blend-ticks`: C^1 smooth action blending across Loco -> Bridge transition
  - `--posthit-standup`: causal post-touchdown upright athletic ready-stance recovery transition
    (strictly NO-OP until AFTER shuttle release AND stable 4-foot touchdown catch -> mathematically
     ZERO effect on AHR or TSR!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from typing import Any

import numpy as np

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for _p in (str(REAL_ROOT / "exp1"), str(REAL_ROOT), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

CHAMP = HERE / "final_2147kg_calibrated_champion"
NET_X_M = 1.50
ROBOT_MASS_KG = 21.485


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]


def build_zone_trials(
    anchor_xy: tuple[float, float],
    serve_bank: list[dict],
    zone_bounds: tuple[float, float, float, float],
    include_c2: bool = True,
    seed: int = 20261208,
) -> list[dict[str, Any]]:
    ax, ay = anchor_xy
    za_hi, zb_hi, zc1_hi, zc2_hi = zone_bounds
    zones = [
        ("zone_a_micro", 0.00, za_hi),
        ("zone_b_approach", za_hi, zb_hi),
        ("zone_c1_extend", zb_hi, zc1_hi),
    ]
    if include_c2:
        zones.append(("zone_c2_outer", zc1_hi, zc2_hi))

    rng = np.random.default_rng(seed)
    trials: list[dict[str, Any]] = []
    n_s = len(serve_bank)
    for zi, (zkey, r_lo, r_hi) in enumerate(zones):
        assert n_s % 4 == 0
        q_n = n_s // 4
        r_raw = np.sqrt(rng.uniform(r_lo * r_lo, r_hi * r_hi, size=q_n))
        th_raw = rng.uniform(0.0, 0.5 * math.pi, size=q_n)
        for q_i in range(q_n):
            r = float(r_raw[q_i])
            th = float(th_raw[q_i])
            dx = r * math.cos(th)
            dy = r * math.sin(th)
            quad_offsets = [
                (dx, dy, th),
                (dx, -dy, -th),
                (-dx, dy, math.pi - th),
                (-dx, -dy, -math.pi + th),
            ]
            for qi_sub, (ox, oy, ang) in enumerate(quad_offsets):
                c_idx = (q_i * 4 + qi_sub) % n_s
                sx = ax + ox
                sy = ay + oy
                trials.append({
                    "trial_global_idx": len(trials),
                    "zone_key": zkey,
                    "zone_idx": zi,
                    "case_idx": c_idx,
                    "case_id": str(serve_bank[c_idx]["case_id"]),
                    "start_xy_m": [round(sx, 5), round(sy, 5)],
                    "rel_offset_xy_m": [round(ox, 5), round(oy, 5)],
                    "d_xy_m": round(math.hypot(ox, oy), 5),
                    "angle_deg": round(math.degrees(ang) % 360.0, 2),
                    "net_blocked": bool(sx >= 1.18),
                })
    return trials


def compute_gait_naturalness_index(g: dict[str, Any]) -> dict[str, float]:
    """Transparent biomechanical Gait Naturalness Index (GNI in [0, 100]) + 4 sub-scores.

    Each sub-score is normalized cleanly to [0, 100] from physical quadruped biomechanics:
      1. loco_gait_score (35%): trot fidelity, swing clearance (target 6-8 cm), low stance slip,
         narrow canine hip splay, low torso tilt & vertical bounce, low CoT.
      2. smoothness_score (25%): low locomotion/bridge/jump action rate & 2nd-order jerk,
         low torque rate, smooth loco->bridge boundary handoff.
      3. ready_settle_score (10%): 4-foot quiet lock rate (zero micro-shuffle), low settling slip,
         upright neutral height.
      4. landing_recovery_score (30%): upright final ready height z_end (target 0.31-0.323 m),
         narrow final hip splay (<6 deg), close leg pose RMSE to default canine stance (<0.12 rad),
         4-foot stable recovery, low final velocity jitter & holding torque.
    """
    def lin(val: float, good: float, bad: float) -> float:
        if val is None or not math.isfinite(val):
            return 0.0
        if good < bad:
            s = (bad - val) / max(bad - good, 1e-6)
        else:
            s = (val - bad) / max(good - bad, 1e-6)
        return float(max(0.0, min(1.0, s))) * 100.0

    # 1. Locomotion Gait Quality (35%)
    s_trot = lin(g["loco_trot_fidelity_pct"], 85.0, 35.0)
    # Optimal clearance bell: 5.5..9.0 cm is ideal; <2 cm scuffing or >14 cm exaggerated
    clr = g["loco_swing_clearance_cm"]
    s_clr = 0.0 if (clr is None or not math.isfinite(clr)) else (lin(clr, 6.5, 2.0) if clr <= 9.0 else lin(clr, 9.0, 15.0))
    s_slip = lin(g["loco_stance_slip_mps"], 0.08, 0.35)
    s_hip = lin(g["loco_hip_splay_deg"], 6.0, 22.0)
    s_tilt = lin(g["loco_tilt_rms_deg"], 2.0, 10.0)
    s_vz = lin(g["loco_vz_rms_mps"], 0.06, 0.28)
    s_cot = lin(g["loco_cot"], 0.45, 2.00)
    loco_score = (
        0.20 * s_trot + 0.16 * s_clr + 0.18 * s_slip + 0.18 * s_hip
        + 0.10 * s_tilt + 0.08 * s_vz + 0.10 * s_cot
    )

    # 2. Whole-Body Smoothness & Handoff Continuity (25%)
    s_l_rate = lin(g["loco_act_rate_rad"], 0.04, 0.22)
    s_l_jerk = lin(g["loco_act_jerk_rad"], 0.05, 0.30)
    s_lb_dq = lin(g["handoff_lb_dq_rad"], 0.08, 0.55)
    s_j_jerk = lin(g["jump_act_jerk_rad"], 0.06, 0.35)
    s_trate = lin(g["loco_torque_rate_nms"], 180.0, 900.0)
    smooth_score = 0.22 * s_l_rate + 0.23 * s_l_jerk + 0.20 * s_lb_dq + 0.20 * s_j_jerk + 0.15 * s_trate

    # 3. Quiet Ready-Stance Settling (10%)
    s_s4f = lin(g["settle_4foot_pct"], 98.0, 70.0)
    s_sslip = lin(g["settle_foot_jitter_mps"], 0.015, 0.12)
    s_ship = lin(g["settle_hip_splay_deg"], 4.0, 16.0)
    settle_score = 0.40 * s_s4f + 0.35 * s_sslip + 0.25 * s_ship

    # 4. Athletic Upright Post-Hit Landing Recovery (30%)
    pz = g["post_z_end_m"]
    s_pz = 0.0 if (pz is None or not math.isfinite(pz)) else lin(abs(pz - 0.318), 0.010, 0.120)
    s_phip = lin(g["post_hip_splay_deg"], 5.0, 22.0)
    s_pq = lin(g["post_q_err_rad"], 0.10, 0.55)
    s_ptilt = lin(g["post_tilt_deg"], 2.5, 14.0)
    s_p4f = lin(g["post_4foot_pct"], 98.0, 75.0)
    s_pqd = lin(g["post_qd_rms_rads"], 0.15, 1.50)
    s_ptau = lin(g["post_tau_sum12_nm"], 62.0, 130.0)
    landing_score = (
        0.24 * s_pz + 0.18 * s_phip + 0.22 * s_pq + 0.10 * s_ptilt
        + 0.10 * s_p4f + 0.08 * s_pqd + 0.08 * s_ptau
    )

    gni = 0.35 * loco_score + 0.25 * smooth_score + 0.10 * settle_score + 0.30 * landing_score
    return {
        "GNI_total": round(gni, 2),
        "sub_loco_gait": round(loco_score, 2),
        "sub_smoothness": round(smooth_score, 2),
        "sub_ready_settle": round(settle_score, 2),
        "sub_landing_recovery": round(landing_score, 2),
    }


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from real_shuttle_trajectories import (
        build_mirror_paired_32_real,
        causal_predict_intercept_batch_real,
        convert_cases_to_real_highclear_batch,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("zone_main", "d0_anchor", "polar41"), default="zone_main")
    ap.add_argument("--method", choices=("ours_sim",), default="ours_sim")
    ap.add_argument("--serve-set", choices=("fixed128", "val128", "val128_fast"), default="fixed128")
    ap.add_argument("--polar-radii", type=str, default=None)
    ap.add_argument("--polar-serves", type=int, choices=(16, 32), default=32)
    ap.add_argument("--include-c2", action="store_true", default=True)
    ap.add_argument("--no-c2", action="store_true", help="Exclude Zone C2 (runs A+B+C1 only)")
    ap.add_argument("--aero-length-m", type=float, default=4.1)
    ap.add_argument("--dt-clear", type=float, default=1.05)
    ap.add_argument("--intercept-x", type=float, default=1.10)
    ap.add_argument("--actor-ckpt", type=Path, default=REAL_ROOT / "champions/step32b_real_shuttle_L41_champion.pt")
    ap.add_argument("--bridge-ckpt", type=Path, default=CHAMP / "step31_running_jump_bridge_v5_champion.pt")
    ap.add_argument("--loco-ckpt", type=Path, default=CHAMP / "loco_v4_sprint_champion.pt")
    ap.add_argument("--loco-calf-nm", type=float, default=35.0)
    ap.add_argument("--bridge-calf-nm", type=float, default=32.0)
    ap.add_argument("--rc-event-residual-s", type=float, default=0.024)
    ap.add_argument("--contact-normal-pitch-rad", type=float, default=-0.008)
    ap.add_argument("--near-gain-radius-m", type=float, default=0.065)
    ap.add_argument("--bridge-off-x", type=float, default=0.144)
    ap.add_argument("--bridge-off-y", type=float, default=0.0)
    ap.add_argument("--loco-sag-x", type=float, default=-0.003)
    ap.add_argument("--near-sag-x", type=float, default=None, help="Optional separate sag-x for is_near_mode lanes (defaults to --loco-sag-x)")
    ap.add_argument("--deadband-pos-m", type=float, default=0.005)
    ap.add_argument("--early-quiet-r", type=float, default=0.005)
    ap.add_argument("--early-quiet-v", type=float, default=0.06)
    ap.add_argument("--early-unlock-r", type=float, default=0.014)
    ap.add_argument("--kp-xy", type=float, default=4.20)
    ap.add_argument("--kd-xy", type=float, default=0.50)
    ap.add_argument("--ki-xy", type=float, default=1.00)
    ap.add_argument("--i-radius-m", type=float, default=0.10)
    ap.add_argument("--vx-fwd", type=float, default=1.65)
    ap.add_argument("--vx-bwd", type=float, default=1.20)
    ap.add_argument("--vy-max", type=float, default=1.15)
    ap.add_argument("--wz-max", type=float, default=1.85)
    ap.add_argument("--pre-plant-s", type=float, default=0.14)
    ap.add_argument("--pre-plant-r", type=float, default=0.055)
    ap.add_argument("--oblique-gain", type=float, default=0.90)
    ap.add_argument("--oblique-deadzone-m", type=float, default=0.035)
    ap.add_argument("--oblique-neg-y-scale", type=float, default=1.0, help="Scale on negative lateral oblique push (-Y); <1 prevents double-pushing on top of Step 32B intrinsic -0.15 m/s smash drift")
    ap.add_argument("--oblique-vel-lead-y", type=float, default=0.22, help="Velocity lead time (s) for lateral oblique jump vectoring")
    ap.add_argument("--d-abort-m", type=float, default=0.35)
    ap.add_argument("--clamp-pos-err-m", type=float, default=0.35)
    ap.add_argument("--t-handoff-nom", type=float, default=0.788)
    ap.add_argument("--t-handoff-min", type=float, default=0.788)
    ap.add_argument("--obs-delay-s", type=float, default=0.04)
    ap.add_argument("--zone-bounds", type=str, default="0.06,0.34,0.50,1.20")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--physics-dt", type=float, default=6.25e-5)
    ap.add_argument("--seed", type=int, default=882072)
    ap.add_argument("--physics-device", default="cuda:0")
    ap.add_argument("--tag", type=str, default="baseline_step32b")
    # --- Optional Natural-Gait Runtime Modules (ALL default OFF for exact baseline audit!) ---
    ap.add_argument("--cmd-accel-xy", type=float, default=0.0, help="Smooth vel_cmd accel limit (m/s^2); 0=disabled")
    ap.add_argument("--adaptive-gait-freq", action="store_true", help="Speed-adaptive trot frequency f_min..f_max")
    ap.add_argument("--gait-freq-min", type=float, default=2.0)
    ap.add_argument("--gait-freq-max", type=float, default=2.6)
    ap.add_argument("--lb-blend-ticks", type=int, default=0, help="C^1 smooth blend ticks across Loco->Bridge")
    ap.add_argument("--loco-act-lpf", type=float, default=0.0, help="Leg target LPF alpha during loco (0=off)")
    ap.add_argument("--quiet-stance-blend", type=float, default=0.0, help="Smooth blend toward neutral 4-foot stance during early_quiet/pre_plant (0=off)")
    ap.add_argument("--posthit-standup", action="store_true", help="Causal post-touchdown upright ready-stance standup")
    ap.add_argument("--standup-delay-s", type=float, default=0.30, help="Min time after shuttle release before standup")
    ap.add_argument("--standup-ramp-s", type=float, default=0.48, help="Smooth C^2 quintic ramp duration to upright ready stance")
    ap.add_argument("--standup-rate-max", type=float, default=2.2, help="Max leg joint target slew rate during standup (rad/s, <3.0 SRR cap)")
    ap.add_argument("--standup-imu-gain", type=float, default=0.22, help="Causal IMU roll/pitch leveling gain during standup")
    ap.add_argument("--standup-kp", type=float, default=30.0, help="Standing Kp during upright recovery")
    ap.add_argument("--standup-kd", type=float, default=1.45, help="Standing Kd during upright recovery")
    ap.add_argument("--standup-arm-neutral", action="store_true", help="Also return arm smoothly to neutral ready pose")
    ap.add_argument("--crouch-taper", action="store_true", help="Causal post-touchdown Go2StandingTransfer crouch-bias taper (closed-loop upright standup)")
    ap.add_argument("--crouch-taper-delay-s", type=float, default=0.36, help="Delay after shuttle release before tapering crouch bias")
    ap.add_argument("--crouch-taper-ramp-s", type=float, default=0.45, help="Smooth ramp duration for crouch-bias taper")
    ap.add_argument("--crouch-taper-gain", type=float, default=0.80, help="Target Go2StandingTransfer closed-loop actor gain when upright")
    ap.add_argument("--crouch-taper-hip-scale", type=float, default=0.25, help="Residual hip scale once tapered upright (pulls frog-splay inward cleanly)")
    ap.add_argument("--posthit-loco-standup", action="store_true", help="Closed-loop Stage 4 handoff back to 21.485 kg loco policy (cmd=0) for athletic upright ready-stance recovery")
    ap.add_argument("--posthit-loco-ckpt", type=Path, default=None, help="Optional checkpoint for Stage 4 upright recovery (defaults to --loco-ckpt)")
    ap.add_argument("--posthit-loco-delay-s", type=float, default=0.38, help="Min delay after shuttle release before Stage 4 closed-loop standup")
    ap.add_argument("--posthit-loco-blend-s", type=float, default=0.18, help="C^1 smooth blend duration from Step 32B catch into Stage 4 loco standup")
    ap.add_argument("--posthit-loco-kp", type=float, default=25.0, help="Leg Kp during Stage 4 closed-loop standup (25..33 Nm/rad)")
    ap.add_argument("--posthit-loco-kd-lo", type=float, default=0.55, help="Leg Kd while rising during Stage 4 standup")
    ap.add_argument("--posthit-loco-kd-hi", type=float, default=1.10, help="Leg Kd once upright during Stage 4 standup")
    ap.add_argument("--posthit-loco-rp-max", type=float, default=24.0, help="Max torso roll/pitch deg to trigger Stage 4 standup")
    ap.add_argument("--posthit-loco-rate-max", type=float, default=0.0, help="Max leg joint target slew rate during Stage 4 standup (rad/s, 0=off; e.g. 1.6 keeps |leg_qd|<3.0 SRR safe!)")
    ap.add_argument("--posthit-loco-arm-rate", type=float, default=0.90, help="Max arm return slew rate during Stage 4 standup (rad/s, <=0.95 keeps strict 1.0 rad/s joint-vel safe!)")
    ap.add_argument("--posthit-loco-min-feet", type=int, default=3, help="Min support feet to trigger Stage 4 standup")
    ap.add_argument("--loco-near-ckpt", type=Path, default=None, help="Optional separate loco checkpoint for near mode (defaults to --loco-ckpt)")
    ap.add_argument("--action-corrector-ckpt", type=Path, default=None, help="Optional Dual-Policy Official-Unitree Action Corrector checkpoint for Stage 1")
    ap.add_argument("--corrector-alpha", type=float, default=1.0, help="Continuous authority knob [0..1] for Action Corrector (0=pure current policy, 1=full corrector)")
    ap.add_argument("--corrector-adaptive", action="store_true", help="Enable causal velocity-command-adaptive authority & quiet-stance Unitree fusion inside Action Corrector")
    ap.add_argument("--corrector-clean", action="store_true", help="Use UnitreeActionCorrectorPolicyClean (zero micro-step dip + symmetric early s_lat)")
    ap.add_argument("--stand-mode", choices=("corr", "curr"), default="corr")
    ap.add_argument("--slat-lo", type=float, default=0.46)
    ap.add_argument("--slat-hi", type=float, default=0.86)
    ap.add_argument("--slat-yield", type=float, default=0.82)
    ap.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi
    from quadsmash.rl.supermimic_independent_panel import fixed128_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg, resolve_task_contract, validate_sweep_contract, zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol, score_terminal_episode
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand import jump_metrics
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from clean_highjump_controller import (
        CausalHighZGatedDualActor, Go2BMS69SoCGuard, apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd, apply_causal_shortfall_oblique_jump,
        apply_robot_usd_override, compute_causal_height_adaptive_push,
        configure_env_actuators, resolve_robot_usd_override, update_leg_pd_and_calf_effort,
    )
    from fast_crouch_bridge_runner import FastCrouchBridgeRunner
    from run_exp1_real_shuttle import build_polar41_trials, build_zone_main_trials

    drag_k = 1.0 / float(args.aero_length_m)
    device = torch.device(args.physics_device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    trained = torch.load(args.actor_ckpt.resolve(), map_location="cpu", weights_only=False)
    meta_c = trained.get("metadata", {}).get("causal_highz_dual") or {}
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    if not source_path.is_absolute():
        source_path = exec_root / source_path
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    relaxed_proto = relaxed_scoring_protocol()
    run_contract = dict(contract, relaxed_scoring=relaxed_proto)
    pe = resolve_contract(trained)[0]
    rec_mode = pe["recovery_gate"]

    zone_bounds = tuple(float(x.strip()) for x in args.zone_bounds.split(","))
    assert len(zone_bounds) == 4

    if args.serve_set in ("val128", "val128_fast"):
        val256_all = json.loads(
            Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json").read_text()
        )["cases"]
        f128 = [c for c in val256_all if c["panel"] == "A"][:64] + [c for c in val256_all if c["panel"] == "B"][:64]
    else:
        f128, _ = fixed128_cases(contract["protocol_sha256"], args.seed)
    serve_bank = convert_cases_to_real_highclear_batch(
        f128, dt_clear_s=float(args.dt_clear), handoff_slice_rem_s=None,
        drag_k=drag_k, flight_time_mode="add_dt", intercept_x_override=float(args.intercept_x),
    )

    br_ck = torch.load(args.bridge_ckpt.resolve(), map_location="cpu", weights_only=False)
    base_ax, base_ay = float(br_ck["anchor_xy_m"][0]), float(br_ck["anchor_xy_m"][1])
    anchor_dx, anchor_dy = float(args.bridge_off_x), float(args.bridge_off_y)
    ready_x, ready_y = base_ax + anchor_dx, base_ay

    inc_c2 = bool(args.include_c2) and (not bool(args.no_c2))
    blocked_trials: list[dict[str, Any]] = []
    if args.mode == "d0_anchor":
        sim_trials = [{
            "trial_global_idx": ci, "zone_key": "d0_anchor", "zone_label": "Anchor (d = 0 m)",
            "case_idx": ci, "case_id": c["case_id"], "panel": c["panel"],
            "spawn_dir": "center", "spawn_phi_deg": 0.0, "d_xy_m": 0.0,
            "delta_xy_m": [0.0, 0.0], "start_xy_m": [round(ready_x, 5), round(ready_y, 5)],
            "anchor_xy_m": [round(ready_x, 5), round(ready_y, 5)],
            "net_projected": False, "net_blocked": False,
            "flight_time_s": round(float(c["prediction_only"]["flight_time_s"]), 4),
        } for ci, c in enumerate(serve_bank)]
    elif args.mode == "polar41":
        paired32 = build_mirror_paired_32_real(
            f128, dt_clear_s=float(args.dt_clear), drag_k=drag_k,
            flight_time_mode="add_dt", intercept_x_override=float(args.intercept_x),
        )
        if int(args.polar_serves) == 16:
            paired32 = paired32[:8] + paired32[16:24]
        serve_bank = paired32
        pradii = [float(x.strip()) for x in args.polar_radii.split(",")] if args.polar_radii else None
        # Use physical racket-tip net-clearance limit (1.155 m, matching build_zone_main_trials) so no legal node spawns touching x=1.50 m net.
        import run_exp1_real_shuttle as _re1
        _re1.NET_SAFE_MAX_X_M = 1.155
        sim_trials, blocked_trials = build_polar41_trials(paired32, (ready_x, ready_y), zone_bounds=zone_bounds, polar_radii=pradii)
    else:
        sim_trials = build_zone_main_trials(serve_bank, (ready_x, ready_y), include_c2=inc_c2, zone_bounds=zone_bounds)
        if args.serve_set == "val128_fast":
            za = [t for t in sim_trials if t["zone_key"] == "zone_a_micro"][::4][:32]
            zb = [t for t in sim_trials if t["zone_key"] == "zone_b_approach"][::2][:48]
            zc = [t for t in sim_trials if t["zone_key"] == "zone_c1_extend"][::2][:48]
            zc2 = [t for t in sim_trials if t["zone_key"] == "zone_c2_outer"][::4][:32] if inc_c2 else []
            sim_trials = za + zb + zc + zc2
    batch_size = min(int(args.batch_size), max(1, len(sim_trials)))
    n_batches = (len(sim_trials) + batch_size - 1) // batch_size

    cfg = make_task_cfg(batch_size, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = 5.60
    cfg.seed = args.seed
    cfg.sim.device = args.physics_device
    if abs(cfg.sim.dt - 6.25e-5) < 1e-9:
        validate_sweep_contract(cfg, run_contract, None)
    cfg.drag_k_per_m = float(drag_k)
    apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))

    class TrueSimLaunchEnv(SuperMimicEnvV1, FrozenPanelEnv):
        def _pre_physics_step(self, final_actions: torch.Tensor):
            self._sm_final_action = final_actions.detach().clone()
            self.action_delta.copy_((final_actions.clamp(-1.0, 1.0) - self.last_action).square().sum(1))
            self._record_action(final_actions)
            self.action_clip_count += (final_actions.abs() > 1.0).sum(1)
            limits = self.robot.data.joint_pos_limits[:, self.joint_ids]
            targets = limits[..., 0] + 0.5 * (self.last_action + 1.0) * (limits[..., 1] - limits[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = targets
            self._sm_joint_targets = self.targets[:, self.joint_ids].detach().clone()
            self._contact_bonus.zero_()
            if self._v4_ready and self.cases is not None:
                ids = torch.where(~self.launch_done)[0]
                if len(ids):
                    self.initialize_rally_launch(ids)

    init_cases = [serve_bank[sim_trials[i % len(sim_trials)]["case_idx"]] for i in range(batch_size)]
    env = TrueSimLaunchEnv(
        cfg, cases=init_cases, reset_noise=zero_panel_reset_noise(batch_size, args.seed),
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"], relaxed_survival_diagnostic=True,
    )
    rc_init = env._sm_residual_controller.reference_controller
    rc_init.physics["quadratic_drag_k_per_m"] = float(drag_k)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)

    foot_ids_ord, foot_names_ord = env.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
    sensor_names = list(env.feet_contact.body_names)
    sensor_foot_perm = torch.tensor([sensor_names.index(nm) for nm in foot_names_ord], dtype=torch.long, device=device)
    leg_ids_t = torch.tensor(env.joint_ids[:12], dtype=torch.long, device=device)

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.5, calf_nm=23.5,
        hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=25.0, leg_kd=0.50,
    )
    bms_guard = Go2BMS69SoCGuard(batch_size, act_state["leg_ids"], device, dt_s=0.01)
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    full_25 = torch.full((batch_size,), 25.0, device=device)
    full_05 = torch.full((batch_size,), 0.50, device=device)
    full_235 = torch.full((batch_size,), 23.5, device=device)
    full_loco_cf = torch.full((batch_size,), float(args.loco_calf_nm), device=device)
    full_br_cf = torch.full((batch_size,), float(args.bridge_calf_nm), device=device)

    def load_act(key: str):
        a, _ = load_ppo_initialized_actor(source_path, device)
        a.load_state_dict(trained.get(key, trained["actor"]), strict=True)
        a.configure_approach_gate(pe["arm_preparation_seconds"])
        a.eval()
        return a

    exec_actor = CausalHighZGatedDualActor(
        load_act("actor"), load_act("actor_highz_specialist"), env,
        dz_gate_lo=float(meta_c.get("dz_gate_lo", 0.028)), dz_gate_span=float(meta_c.get("dz_gate_span", 0.012)),
        actor_ext_hz=load_act("actor_ext_highz_specialist"), dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.050)), dz_ext_span=float(meta_c.get("dz_ext_span", 0.010)),
        actor_lf=load_act("actor_lf_specialist"), dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.085)), dy_lf_span=float(meta_c.get("dy_lf_span", 0.030)),
        fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)), fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
    )
    fast_bridge = FastCrouchBridgeRunner(args.bridge_ckpt, batch_size, device)

    loco_cfg = BasicLocomotionConfig(
        kp_x=float(args.kp_xy), kd_x=float(args.kd_xy), vx_max_fwd=float(args.vx_fwd), vx_max_bwd=float(args.vx_bwd),
        kp_y=float(args.kp_xy), kd_y=float(args.kd_xy), vy_max=float(args.vy_max),
        ki_xy=float(args.ki_xy), i_max_mps=0.16, i_radius_m=float(args.i_radius_m),
        kp_yaw=2.80, kd_yaw=0.22, wz_max=float(args.wz_max),
        deadband_pos_m=float(args.deadband_pos_m), deadband_yaw_rad=0.020,
        ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
        thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
        arm_prepose_mode="neutral",
        tol_pos_m=0.020, tol_yaw_rad=0.045, tol_vel_mps=0.060, settle_ticks=999999,
        settle_leg_blend_alpha=0.0, move_timeout_s=10.0, use_crouch_run_in=False,
    )
    if args.action_corrector_ckpt is not None:
        for _gp in (str(REAL_ROOT / "gait_pareto"), str(REAL_ROOT / "exp1_correct")):
            if _gp not in sys.path:
                sys.path.insert(0, _gp)
        if args.corrector_clean:
            from unitree_action_corrector_v2_clean import UnitreeActionCorrectorPolicyClean
            loco = UnitreeActionCorrectorPolicyClean(
                batch_size, device, corrector_checkpoint=args.action_corrector_ckpt,
                cfg=loco_cfg, corrector_alpha=float(args.corrector_alpha),
                stand_mode=str(args.stand_mode), slat_lo=float(args.slat_lo),
                slat_hi=float(args.slat_hi), slat_yield=float(args.slat_yield),
            )
        else:
            from unitree_action_corrector_policy import UnitreeActionCorrectorPolicy
            loco = UnitreeActionCorrectorPolicy(
                batch_size, device, corrector_checkpoint=args.action_corrector_ckpt,
                cfg=loco_cfg, corrector_alpha=float(args.corrector_alpha),
                adaptive_authority=bool(args.corrector_adaptive),
            )
    else:
        loco = BasicLocomotionPolicy(
            batch_size, device, cfg=loco_cfg, locomotion_checkpoint=args.loco_ckpt,
            manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
        )
    loco_near = None
    if float(args.near_gain_radius_m) > 0.0:
        near_cfg = BasicLocomotionConfig(
            kp_x=3.20, kd_x=0.22, vx_max_fwd=1.45, vx_max_bwd=1.05,
            kp_y=3.20, kd_y=0.22, vy_max=0.90,
            ki_xy=1.80, i_max_mps=0.16, i_radius_m=0.18,
            kp_yaw=2.80, kd_yaw=0.22, wz_max=0.95,
            deadband_pos_m=float(args.deadband_pos_m), deadband_yaw_rad=0.020,
            ramp_delay_s=0.00, ramp_duration_s=0.06, walk_actor_gain=1.0,
            thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
            arm_prepose_mode="neutral",
            tol_pos_m=0.020, tol_yaw_rad=0.045, tol_vel_mps=0.060, settle_ticks=999999,
            settle_leg_blend_alpha=0.0, move_timeout_s=10.0, use_crouch_run_in=False,
        )
        if args.action_corrector_ckpt is not None and args.loco_near_ckpt is None:
            if args.corrector_clean:
                from unitree_action_corrector_v2_clean import UnitreeActionCorrectorPolicyClean
                loco_near = UnitreeActionCorrectorPolicyClean(
                    batch_size, device, corrector_checkpoint=args.action_corrector_ckpt,
                    cfg=near_cfg, corrector_alpha=float(args.corrector_alpha),
                    stand_mode=str(args.stand_mode), slat_lo=float(args.slat_lo),
                    slat_hi=float(args.slat_hi), slat_yield=float(args.slat_yield),
                )
            else:
                from unitree_action_corrector_policy import UnitreeActionCorrectorPolicy
                loco_near = UnitreeActionCorrectorPolicy(
                    batch_size, device, corrector_checkpoint=args.action_corrector_ckpt,
                    cfg=near_cfg, corrector_alpha=float(args.corrector_alpha),
                    adaptive_authority=bool(args.corrector_adaptive),
                )
        else:
            loco_near = BasicLocomotionPolicy(
                batch_size, device, cfg=near_cfg,
                locomotion_checkpoint=(args.loco_near_ckpt if args.loco_near_ckpt is not None else args.loco_ckpt),
                manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
            )

    loco_standup = None
    if args.posthit_loco_standup:
        su_ckpt = args.posthit_loco_ckpt if args.posthit_loco_ckpt is not None else args.loco_ckpt
        su_cfg = BasicLocomotionConfig(
            kp_x=0.0, kd_x=0.0, vx_max_fwd=0.0, vx_max_bwd=0.0,
            kp_y=0.0, kd_y=0.0, vy_max=0.0, ki_xy=0.0,
            kp_yaw=0.0, kd_yaw=0.0, wz_max=0.0,
            deadband_pos_m=99.0, deadband_yaw_rad=99.0,
            ramp_delay_s=0.0, ramp_duration_s=0.01, walk_actor_gain=1.0,
            thigh_offset_rad=0.0, front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
            arm_prepose_mode="neutral", arm_rate_limit_rad_s=float(args.posthit_loco_arm_rate),
            tol_pos_m=0.05, tol_yaw_rad=0.10, tol_vel_mps=0.10, settle_ticks=999999,
            settle_leg_blend_alpha=0.0, move_timeout_s=10.0, use_crouch_run_in=False,
        )
        loco_standup = BasicLocomotionPolicy(
            batch_size, device, cfg=su_cfg, locomotion_checkpoint=su_ckpt,
            manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
        )

    def _norm_from_q(q_18: torch.Tensor) -> torch.Tensor:
        return (2.0 * (q_18 - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1.0).clamp(-1.0, 1.0)

    def _q_from_norm(act_18: torch.Tensor) -> torch.Tensor:
        return limits[:, 0] + 0.5 * (act_18.clamp(-1.0, 1.0) + 1.0) * (limits[:, 1] - limits[:, 0])

    default_act18 = _norm_from_q(default_q)
    scoring_rel = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=relaxed_proto)
    scoring_str = dict(protocol, _root=str(exec_root), preparation_seconds=0.0, relaxed_scoring=None)

    t0_wall = time.perf_counter()
    results_ep: list[dict[str, Any]] = []

    with torch.inference_mode():
        for bi in range(n_batches):
            b_start = bi * batch_size
            batch = sim_trials[b_start : b_start + batch_size]
            n_real = len(batch)
            padded = batch + [batch[-1]] * (batch_size - n_real)

            env.cases = [serve_bank[tr["case_idx"]] for tr in padded]
            noise = zero_panel_reset_noise(batch_size, args.seed + bi)
            tgt_xy = torch.zeros((batch_size, 2), device=device)
            tgt_yaw = torch.zeros(batch_size, device=device)
            ready_t = torch.tensor([[ready_x, ready_y]], device=device).expand(batch_size, 2).clone()
            anchor_t = ready_t.clone()
            bridge_off_t = torch.tensor([[anchor_dx, anchor_dy]], device=device).expand(batch_size, 2).clone()
            for i, tr in enumerate(padded):
                noise["root_xy_m"][i, 0] = tr["start_xy_m"][0]
                noise["root_xy_m"][i, 1] = tr["start_xy_m"][1]
                tgt_xy[i, 0] = ready_x + args.loco_sag_x
                tgt_xy[i, 1] = ready_y

            env.reset_noise = noise
            update_leg_pd_and_calf_effort(env, act_state, full_25, full_05, full_235, force=True)
            bms_guard.reset(); loco.reset()
            if loco_near is not None:
                loco_near.reset()
            if loco_standup is not None:
                loco_standup.reset()
            fast_bridge.reset()
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            obs, _ = wrapper.reset()
            p_obs = obs["policy"]
            rc = env._sm_residual_controller.reference_controller
            rc.physics["quadratic_drag_k_per_m"] = float(drag_k)

            ep0_active = torch.ones(batch_size, dtype=torch.bool, device=device)
            in_jump = torch.zeros(batch_size, dtype=torch.bool, device=device)
            aborted = torch.zeros(batch_size, dtype=torch.bool, device=device)
            pre_planted = torch.zeros(batch_size, dtype=torch.bool, device=device)
            early_quiet = torch.zeros(batch_size, dtype=torch.bool, device=device)
            init_rloc0 = env.robot.data.root_link_pos_w - env.scene.env_origins
            is_near_mode = ((init_rloc0[:, :2] - anchor_t).norm(dim=-1) < float(args.near_gain_radius_m)) if loco_near is not None else torch.zeros(batch_size, dtype=torch.bool, device=device)
            near_sag_val = float(args.loco_sag_x) if args.near_sag_x is None else float(args.near_sag_x)
            tgt_xy[:, 0] = torch.where(is_near_mode, torch.full_like(tgt_xy[:, 0], ready_x + near_sag_val), torch.full_like(tgt_xy[:, 0], ready_x + float(args.loco_sag_x)))
            jump_start_s = torch.zeros(batch_size, device=device)
            t_hit_pred = torch.full((batch_size,), float("nan"), device=device)
            t_ho_nom_eff = torch.full((batch_size,), float(args.t_handoff_nom), device=device)
            t_ho_min_eff = torch.full((batch_size,), float(args.t_handoff_min), device=device)
            pred_locked = torch.zeros(batch_size, dtype=torch.bool, device=device)
            ho_pos_err = torch.full((batch_size,), float("nan"), device=device)
            ho_vel_mps = torch.full((batch_size,), float("nan"), device=device)
            ho_tau_rem = torch.full((batch_size,), float("nan"), device=device)
            ho_dxy = torch.full((batch_size, 2), float("nan"), device=device)
            ho_vxy = torch.full((batch_size, 2), float("nan"), device=device)
            ho_mode_code = torch.zeros(batch_size, dtype=torch.long, device=device)
            fall_stage_code = torch.zeros(batch_size, dtype=torch.long, device=device)  # 0=none,1=loco,2=bridge,3=jump_pre_rel,4=landing

            # Optional smooth blend & standup buffers
            lb_blend_rem = torch.zeros(batch_size, dtype=torch.long, device=device)
            lb_prev_act = torch.zeros((batch_size, 18), device=device)
            loco_prev_q12 = default_q[:12][None].expand(batch_size, -1).clone()
            standup_started = torch.zeros(batch_size, dtype=torch.bool, device=device)
            standup_t0 = torch.zeros(batch_size, device=device)
            standup_q_cur = default_q[None].expand(batch_size, -1).clone()
            loco_su_started = torch.zeros(batch_size, dtype=torch.bool, device=device)
            loco_su_t0 = torch.zeros(batch_size, device=device)
            loco_su_q_prev = default_q[:12][None].expand(batch_size, -1).clone()
            quiet_ramp = torch.zeros(batch_size, device=device)
            taper_started = torch.zeros(batch_size, dtype=torch.bool, device=device)
            taper_t0 = torch.zeros(batch_size, device=device)
            rc_p32_init = rc.parameters[:, 32].clone()
            rc_p33_init = rc.parameters[:, 33].clone()
            rc_p34_init = rc.parameters[:, 34].clone()
            rc_p36_init = rc.parameters[:, 36].clone()

            # Per-lane biomechanical gait accumulators
            prev_qcmd12 = default_q[:12][None].expand(batch_size, -1).clone()
            prev2_qcmd12 = default_q[:12][None].expand(batch_size, -1).clone()
            prev_tau12 = torch.zeros((batch_size, 12), device=device)
            prev_in_jump = torch.zeros(batch_size, dtype=torch.bool, device=device)

            acc = {k: torch.zeros(batch_size, device=device) for k in (
                "mv_n", "mv_trot_ok", "mv_duty", "mv_clr_sum", "mv_clr_n",
                "mv_slip_sum", "mv_slip_n", "mv_hip2", "mv_tilt2", "mv_vz2",
                "mv_rate", "mv_jerk", "mv_trate", "mv_tau_rms", "mv_pow", "mv_dist", "mv_lrasym",
                "st_n", "st_4f", "st_fvel", "st_hip2", "st_z",
                "br_n", "br_hip2", "br_jerk",
                "jp_n", "jp_rate", "jp_jerk", "jp_trate", "jp_energy",
                "ho_lb_dq", "ho_lb_dtau",
            )}
            mv_hip_max = torch.zeros(batch_size, device=device)
            # Rolling ring buffer of last 40 ticks (0.40 s) per lane for post-hit landing naturalness!
            RING = 40
            ring_ptr = torch.zeros(batch_size, dtype=torch.long, device=device)
            ring_cnt = torch.zeros(batch_size, dtype=torch.long, device=device)
            ring_z = torch.zeros((batch_size, RING), device=device)
            ring_hip2 = torch.zeros((batch_size, RING), device=device)
            ring_qerr2 = torch.zeros((batch_size, RING), device=device)
            ring_tilt = torch.zeros((batch_size, RING), device=device)
            ring_4f = torch.zeros((batch_size, RING), device=device)
            ring_qd2 = torch.zeros((batch_size, RING), device=device)
            ring_tau12 = torch.zeros((batch_size, RING), device=device)
            all_idx = torch.arange(batch_size, dtype=torch.long, device=device)

            cursor = len(env.rally_records)
            first_rec: dict[int, dict] = {}
            max_ticks = 460

            for tick in range(max_ticks):
                t_now = env.episode_length_buf.float() * env.step_dt
                rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
                rvel = env.robot.data.root_com_lin_vel_w[:, :2]
                pos_err = (rloc[:, :2] - anchor_t).norm(dim=-1)
                spd_xy = rvel.norm(dim=-1)

                need_pred = ep0_active & (~pred_locked) & env.launch_done & (t_now >= args.obs_delay_s - 1e-6)
                if bool(need_pred.any()):
                    pids = torch.where(need_pred)[0]
                    bp_w = (env.shuttle.data.root_pos_w[pids] - env.scene.env_origins[pids]).cpu().numpy()
                    bv_w = env.shuttle.data.root_lin_vel_w[pids].cpu().numpy()
                    val, trem_np, _ = causal_predict_intercept_batch_real(bp_w, bv_w, intercept_x=float(args.intercept_x), drag_k=drag_k)
                    t_now_np = t_now[pids].cpu().numpy()
                    for k_i, lane_i in enumerate(pids.cpu().tolist()):
                        if val[k_i] and math.isfinite(trem_np[k_i]):
                            t_hit_pred[lane_i] = float(t_now_np[k_i] + trem_np[k_i])
                            pred_locked[lane_i] = True
                            if loco_near is not None:
                                is_near_mode[lane_i] = bool(float(pos_err[lane_i].item()) < float(args.near_gain_radius_m))
                                tgt_xy[lane_i, 0] = ready_x + (near_sag_val if bool(is_near_mode[lane_i].item()) else float(args.loco_sag_x))

                tau_rem = torch.where(pred_locked, t_hit_pred - t_now, torch.full_like(t_now, 9.9))
                yaw_now = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                can_trigger = ep0_active & (~in_jump) & (~aborted) & pred_locked
                settled_near = (pos_err < 0.05) & (spd_xy < 0.14) & (yaw_now.abs() < 0.10)
                early_fire = can_trigger & settled_near & (tau_rem <= t_ho_nom_eff + 1e-6)
                deadline_fire = can_trigger & (~early_fire) & (tau_rem <= t_ho_min_eff + 1e-6)

                abort_now = deadline_fire & (pos_err > args.d_abort_m)
                if bool(abort_now.any()):
                    aids = torch.where(abort_now)[0]
                    aborted[aids] = True
                    ho_pos_err[aids] = pos_err[aids]
                    ho_vel_mps[aids] = spd_xy[aids]
                    ho_tau_rem[aids] = tau_rem[aids]
                    ho_dxy[aids] = anchor_t[aids] - rloc[aids, :2]
                    ho_vxy[aids] = rvel[aids]
                    ho_mode_code[aids] = 3

                enter_now = early_fire | (deadline_fire & (~abort_now))
                if bool(enter_now.any()):
                    eids = torch.where(enter_now)[0]
                    in_jump[eids] = True
                    jump_start_s[eids] = t_now[eids]
                    ho_pos_err[eids] = pos_err[eids]
                    ho_vel_mps[eids] = spd_xy[eids]
                    ho_tau_rem[eids] = tau_rem[eids]
                    ho_dxy[eids] = anchor_t[eids] - rloc[eids, :2]
                    ho_vxy[eids] = rvel[eids]
                    ho_mode_code[eids] = torch.where(early_fire[eids], torch.ones_like(eids), torch.full_like(eids, 2))
                    if args.lb_blend_ticks > 0:
                        lb_blend_rem[eids] = int(args.lb_blend_ticks)
                        lb_prev_act[eids] = _norm_from_q(torch.cat([prev_qcmd12[eids], env.robot.data.joint_pos[eids][:, env.joint_ids[12:]]], dim=-1))
                    fast_bridge.reset(eids)
                    env.observed_airborne[eids] = False
                    env.observed_airborne_seen[eids] = False
                    env._observed_air_time[eids] = 0.0
                    had_bg = env.body_ground_seen[eids].clone()
                    max_bg_f = env.maximum_body_ground_force[eids].clone()
                    jump_metrics.reset(env, eids)
                    env.body_ground_seen[eids] = had_bg
                    env.maximum_body_ground_force[eids] = max_bg_f
                    env._sm_reset_events(eids)
                    env._sm_body[eids] = had_bg
                    env._sm_residual_controller.reset(eids)
                    if float(args.contact_normal_pitch_rad) != 0.0:
                        rc.parameters[eids, 37] = (rc.base[37] + float(args.contact_normal_pitch_rad)).clamp(-0.35, 0.35)
                    if float(args.rc_event_residual_s) != 0.0 and rc.parameters.shape[1] >= 26:
                        rc.parameters[eids, 25] = rc.base[25] + float(args.rc_event_residual_s)

                in_move = ep0_active & (~in_jump)
                act = torch.zeros((batch_size, 18), device=device, dtype=p_obs.dtype)
                kp_all = full_25.clone()
                kd_all = full_05.clone()
                cf_all = torch.where(in_move, full_loco_cf, full_235)
                loco_moving_now = torch.zeros(batch_size, dtype=torch.bool, device=device)
                loco_settling_now = torch.zeros(batch_size, dtype=torch.bool, device=device)
                in_fb_now = torch.zeros(batch_size, dtype=torch.bool, device=device)

                if bool(in_move.any()):
                    tgt_err = (rloc[:, :2] - tgt_xy).norm(dim=-1)
                    enter_q = in_move & pred_locked & (~aborted) & (tgt_err <= args.early_quiet_r) & (spd_xy <= args.early_quiet_v) & (yaw_now.abs() <= 0.06)
                    early_quiet |= enter_q
                    if args.early_unlock_r > args.early_quiet_r:
                        early_quiet &= (tgt_err <= args.early_unlock_r)
                    if bool(early_quiet.any()):
                        loco.int_err_xy[early_quiet] = 0.0
                        if loco_near is not None:
                            loco_near.int_err_xy[early_quiet] = 0.0
                    if args.pre_plant_s > 0.0:
                        pre_planted |= in_move & pred_locked & (~aborted) & (~is_near_mode) & (tau_rem <= t_ho_nom_eff + args.pre_plant_s + 1e-6) & (tgt_err <= args.pre_plant_r)

                    hold_cur = (~pred_locked) | aborted | pre_planted | early_quiet
                    eff_tgt_xy = torch.where(hold_cur[:, None], rloc[:, :2], tgt_xy)

                    if args.adaptive_gait_freq:
                        v_ratio = (spd_xy / 1.10).clamp(0.0, 1.0)
                        f_adapt = float(args.gait_freq_min) + (float(args.gait_freq_max) - float(args.gait_freq_min)) * v_ratio
                        loco.gait_freq_hz = float(f_adapt.mean().item())
                        if loco_near is not None:
                            loco_near.gait_freq_hz = float(args.gait_freq_min)

                    if loco_near is not None:
                        m_near = in_move & is_near_mode
                        m_far = in_move & (~is_near_mode)
                        m_act = torch.zeros_like(act)
                        vcmd_norm = torch.zeros(batch_size, device=device)
                        if bool(m_near.any()):
                            a_n, _ = loco_near.act(
                                public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                                target_xy=eff_tgt_xy, target_yaw=tgt_yaw,
                                default_joint_pos=default_q, joint_limits=limits, active_mask=m_near,
                            )
                            m_act = torch.where(m_near[:, None], a_n, m_act)
                            vcmd_norm = torch.where(m_near, loco_near.last_vel_cmd.norm(dim=-1), vcmd_norm)
                        if bool(m_far.any()):
                            a_f, _ = loco.act(
                                public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                                target_xy=eff_tgt_xy, target_yaw=tgt_yaw,
                                default_joint_pos=default_q, joint_limits=limits, active_mask=m_far,
                            )
                            m_act = torch.where(m_far[:, None], a_f, m_act)
                            vcmd_norm = torch.where(m_far, loco.last_vel_cmd.norm(dim=-1), vcmd_norm)
                    else:
                        m_act, _ = loco.act(
                            public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                            target_xy=eff_tgt_xy, target_yaw=tgt_yaw,
                            default_joint_pos=default_q, joint_limits=limits, active_mask=in_move,
                        )
                        vcmd_norm = loco.last_vel_cmd.norm(dim=-1)

                    if args.loco_act_lpf > 0.0:
                        q_m = _q_from_norm(m_act)
                        q_f = (1.0 - args.loco_act_lpf) * q_m[:, :12] + args.loco_act_lpf * loco_prev_q12
                        loco_prev_q12 = torch.where(in_move[:, None], q_f, loco_prev_q12)
                        q_m[:, :12] = q_f
                        m_act = _norm_from_q(q_m)

                    loco_moving_now = in_move & (vcmd_norm >= 0.03) & (~hold_cur)
                    loco_settling_now = in_move & (~loco_moving_now) & pred_locked & (~aborted)

                    if args.quiet_stance_blend > 0.0:
                        q_quiet = in_move & (hold_cur | (vcmd_norm < 0.03)) & (spd_xy < 0.12)
                        quiet_ramp = torch.where(q_quiet, (quiet_ramp + 0.10).clamp(max=1.0), (quiet_ramp - 0.25).clamp(min=0.0))
                        if bool((quiet_ramp > 1e-4).any()):
                            q_m = _q_from_norm(m_act)
                            q_def_leg = default_q[:12][None].expand(batch_size, -1)
                            w_q = (quiet_ramp * float(args.quiet_stance_blend))[:, None]
                            q_m[:, :12] = torch.lerp(q_m[:, :12], q_def_leg, w_q)
                            m_act = _norm_from_q(q_m)

                    act = torch.where(in_move[:, None], m_act, act)

                if bool(in_jump.any()):
                    t_since = (t_now - jump_start_s).clamp_min(0.0)
                    jc = t_since + 2.00
                    jobs = p_obs.clone()
                    jobs[:, 775] = jc
                    jobs[:, 759] = (env.goal_time_s - jc).clamp(-5.0, 5.0)
                    rg = recovery_gate(env.rally, jobs, mode=rec_mode).reshape(-1, 1)
                    rg = torch.where(in_jump[:, None], rg, torch.zeros_like(rg))
                    lrt = env.rally.release_time - jump_start_s + 2.00

                    done_br = fast_bridge.update_tempo_from_rc(rc, in_jump & ep0_active)
                    in_fb = in_jump & ep0_active & (~done_br)
                    in_act = in_jump & ep0_active & done_br
                    in_fb_now = in_fb

                    if bool(in_act.any()):
                        res = exec_actor._gated_distribution(jobs, rg, release_time=lrt).loc.clamp(-1.0, 1.0)
                        # Optional Closed-Loop Causal Crouch-Bias Taper (Go2StandingTransfer native upright recovery!)
                        # Strictly NO-OP until AFTER shuttle release + safe >=3-foot touchdown catch -> ZERO effect on AHR / TSR!
                        if args.crouch_taper:
                            dt_rel_ct = (jc - lrt).clamp_min(0.0)
                            n_feet_ct = (p_obs[:, 57:61] > 0.5).sum(dim=-1)
                            gb_ct = p_obs[:, 6:9]
                            rp_deg_ct = torch.maximum(
                                torch.atan2(gb_ct[:, 1].abs(), (-gb_ct[:, 2]).clamp_min(1e-4)),
                                torch.asin(gb_ct[:, 0].abs().clamp(0.0, 1.0)),
                            ) * (180.0 / math.pi)
                            vz_ct = env.robot.data.root_com_lin_vel_w[:, 2]
                            can_taper = (
                                in_act & (rg[:, 0] > 0.5) & (dt_rel_ct >= float(args.crouch_taper_delay_s))
                                & (n_feet_ct >= 3) & (rp_deg_ct <= 22.0) & (vz_ct >= -0.35)
                            )
                            new_tp = can_taper & (~taper_started)
                            if bool(new_tp.any()):
                                tp_ids = torch.where(new_tp)[0]
                                taper_started[tp_ids] = True
                                taper_t0[tp_ids] = t_now[tp_ids]
                            tp_on = in_act & taper_started
                            if bool(tp_on.any()):
                                u_tp = ((t_now - taper_t0) / max(float(args.crouch_taper_ramp_s), 1e-4)).clamp(0.0, 1.0)
                                s_tp = u_tp * u_tp * (3.0 - 2.0 * u_tp)
                                # Smoothly taper Go2StandingTransfer's legacy deep-squat bias (+0.272/-0.271 -> 0.0)
                                # while raising closed-loop standing actor gain (0.40 -> 0.80) and tapering frog-splay residual!
                                rc.parameters[:, 32] = torch.where(tp_on, rc_p32_init * (1.0 - s_tp), rc.parameters[:, 32])
                                rc.parameters[:, 33] = torch.where(tp_on, rc_p33_init * (1.0 - s_tp), rc.parameters[:, 33])
                                rc.parameters[:, 34] = torch.where(tp_on, rc_p34_init * (1.0 - s_tp), rc.parameters[:, 34])
                                rc.parameters[:, 36] = torch.where(tp_on, rc_p36_init + s_tp * (float(args.crouch_taper_gain) - rc_p36_init), rc.parameters[:, 36])
                                # Smoothly attenuate legacy frog-squat residual on legs (0:12) toward neutral upright balance
                                h_sc = 1.0 - s_tp * (1.0 - float(args.crouch_taper_hip_scale))
                                res = res.clone()
                                res[:, :12] = torch.where(tp_on[:, None], res[:, :12] * h_sc[:, None], res[:, :12])

                        kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                            rc, jc, active_mask=in_act,
                            dz_thr_m=float(meta_c.get("dz_thr", 0.024)), dz_span_m=float(meta_c.get("dz_span", 0.085)),
                            base_calf_nm=23.5, max_calf_nm=float(meta_c.get("calf_nm", 40.5)),
                            base_kp=25.0, max_kp=float(meta_c.get("push_kp", 31.8)),
                            base_kd=0.50, min_kd=float(meta_c.get("push_kd", 0.44)),
                            push_lo=float(meta_c.get("push_local_lo", 1.04)), push_hi=float(meta_c.get("push_local_hi", 1.21)),
                        )
                        kd_l = apply_causal_posthit_landing_settle_kd(kd_l, jobs, jc, rg, lrt, meta_c, active_mask=in_act, rc=rc)
                        res, kp_l, kd_l, cf_l = apply_2147_com_rebalance(rc, jc, res, kp_l, kd_l, cf_l, meta_c, active_mask=in_act)
                        if float(args.oblique_gain) > 0.0:
                            if abs(float(args.oblique_neg_y_scale) - 1.0) > 1e-6 or abs(float(args.oblique_vel_lead_y) - 0.22) > 1e-6:
                                from trace_lr_pair_16khz import apply_drift_aware_oblique_jump
                                res, kp_l, kd_l, cf_l = apply_drift_aware_oblique_jump(
                                    rc, jc, res, kp_l, kd_l, cf_l,
                                    root_xy=rloc[:, :2], root_yaw=yaw_now, root_vel_xy_w=rvel, anchor_xy=anchor_t,
                                    active_mask=in_act, gain=float(args.oblique_gain), deadzone_m=float(args.oblique_deadzone_m),
                                    vel_lead_y=float(args.oblique_vel_lead_y), neg_y_scale=float(args.oblique_neg_y_scale),
                                )
                            else:
                                res, kp_l, kd_l, cf_l = apply_causal_shortfall_oblique_jump(
                                    rc, jc, res, kp_l, kd_l, cf_l,
                                    root_xy=rloc[:, :2], root_yaw=yaw_now, root_vel_xy_w=rvel, anchor_xy=anchor_t,
                                    active_mask=in_act, gain=float(args.oblique_gain), deadzone_m=float(args.oblique_deadzone_m),
                                )
                        j_act = env._sm_residual_controller.apply_residual({"policy": jobs}, res, default_q, limits).detach()

                        # Optional Causal Post-Touchdown Upright Athletic Ready-Stance Recovery!
                        # Strictly NO-OP until AFTER shuttle release + safe >=3-foot touchdown catch -> ZERO effect on AHR / TSR!
                        if args.posthit_standup:
                            dt_rel = (jc - lrt).clamp_min(0.0)
                            n_feet_now = (p_obs[:, 57:61] > 0.5).sum(dim=-1)
                            gb_now = p_obs[:, 6:9]
                            rp_deg_now = torch.maximum(
                                torch.atan2(gb_now[:, 1].abs(), (-gb_now[:, 2]).clamp_min(1e-4)),
                                torch.asin(gb_now[:, 0].abs().clamp(0.0, 1.0)),
                            ) * (180.0 / math.pi)
                            vz_cur = env.robot.data.root_com_lin_vel_w[:, 2]
                            can_stand = (
                                in_act & (rg[:, 0] > 0.5) & (dt_rel >= float(args.standup_delay_s))
                                & (n_feet_now >= 3) & (rp_deg_now <= 24.0) & (vz_cur >= -0.45)
                            )
                            new_su = can_stand & (~standup_started)
                            if bool(new_su.any()):
                                su_ids = torch.where(new_su)[0]
                                standup_started[su_ids] = True
                                standup_t0[su_ids] = t_now[su_ids]
                                # Start smoothly from actual measured joint angles (zero jump discontinuity!)
                                standup_q_cur[su_ids] = env.robot.data.joint_pos[su_ids][:, env.joint_ids]
                            su_active = in_act & standup_started
                            if bool(su_active.any()):
                                u_su = ((t_now - standup_t0) / max(float(args.standup_ramp_s), 1e-4)).clamp(0.0, 1.0)
                                s_su = u_su * u_su * u_su * (10.0 + u_su * (-15.0 + 6.0 * u_su))
                                # Two-phase hip/leg standup: lift torso slightly ahead of hip narrowing to avoid ground drag!
                                u_hip = ((u_su - 0.12) / 0.88).clamp(0.0, 1.0)
                                s_hip = u_hip * u_hip * u_hip * (10.0 + u_hip * (-15.0 + 6.0 * u_hip))

                                q_des = default_q[None].expand(batch_size, -1).clone()
                                # Causal IMU roll/pitch leveling trim during standup (keeps torso dead-level < 3 deg!)
                                g_imu = float(args.standup_imu_gain)
                                if g_imu > 0.0:
                                    # Pitch trim: gb_x > 0 (nose down) -> push front legs slightly more (-thigh/+calf)
                                    dp = (g_imu * gb_now[:, 0]).clamp(-0.14, 0.14)
                                    dr = (g_imu * gb_now[:, 1]).clamp(-0.14, 0.14)
                                    q_des[:, 4:6] -= dp[:, None]      # FL/FR thigh
                                    q_des[:, 6:8] += dp[:, None]      # RL/RR thigh
                                    q_des[:, 8:10] += 0.8 * dp[:, None]
                                    q_des[:, 10:12] -= 0.8 * dp[:, None]
                                    q_des[:, 0:4] += dr[:, None]      # gentle roll hip balance

                                # Rate-limited smooth approach from standup_q_cur -> q_des (strictly < 3.0 rad/s SRR limit!)
                                max_step_leg = float(args.standup_rate_max) * 0.01
                                max_step_hip = max_step_leg * (0.45 + 0.55 * s_hip)
                                cur_leg = standup_q_cur[:, :12]
                                des_leg = q_des[:, :12]
                                step_hip = (des_leg[:, :4] - cur_leg[:, :4]).clamp(-max_step_hip[:, None], max_step_hip[:, None])
                                step_tc = (des_leg[:, 4:12] - cur_leg[:, 4:12]).clamp(-max_step_leg, max_step_leg)
                                next_leg = torch.cat([cur_leg[:, :4] + step_hip, cur_leg[:, 4:12] + step_tc], dim=-1)
                                next_leg = next_leg.clamp(limits[:12, 0], limits[:12, 1])

                                q_act_cur = _q_from_norm(j_act)
                                if args.standup_arm_neutral:
                                    step_arm = (default_q[12:][None] - standup_q_cur[:, 12:]).clamp(-0.035, 0.035)
                                    next_arm = (standup_q_cur[:, 12:] + step_arm).clamp(limits[12:, 0], limits[12:, 1])
                                else:
                                    next_arm = q_act_cur[:, 12:]
                                next_full = torch.cat([next_leg, next_arm], dim=-1)
                                standup_q_cur = torch.where(su_active[:, None], next_full, standup_q_cur)

                                # Blend policy -> upright standup smoothly over first 120 ms for C^1 torque continuity
                                w_bl = ((t_now - standup_t0) / 0.12).clamp(0.0, 1.0)
                                w_bl = (w_bl * w_bl * (3.0 - 2.0 * w_bl))[:, None]
                                q_out_su = torch.lerp(q_act_cur, next_full, w_bl)
                                j_act = torch.where(su_active[:, None], _norm_from_q(q_out_su), j_act)

                                kp_su = float(args.standup_kp)
                                kd_su = float(args.standup_kd)
                                kp_l = torch.where(
                                    su_active[:, None] if kp_l.ndim == 2 else su_active,
                                    (kp_l + s_su[:, None] * (kp_su - kp_l) if kp_l.ndim == 2 else kp_l + s_su * (kp_su - kp_l)),
                                    kp_l,
                                )
                                kd_l = torch.where(
                                    su_active[:, None] if kd_l.ndim == 2 else su_active,
                                    torch.maximum(kd_l, kd_l + (s_su[:, None] if kd_l.ndim == 2 else s_su) * (kd_su - kd_l)),
                                    kd_l,
                                )

                        # Stage 4 Closed-Loop Post-Landing Handoff back to 21.485 kg loco policy (cmd = 0)!
                        # Strictly NO-OP until AFTER shuttle release + safe >=3-foot touchdown catch -> ZERO effect on AHR / TSR!
                        if loco_standup is not None:
                            dt_rel_ls = (jc - lrt).clamp_min(0.0)
                            n_feet_ls = (p_obs[:, 57:61] > 0.5).sum(dim=-1)
                            gb_ls = p_obs[:, 6:9]
                            rp_deg_ls = torch.maximum(
                                torch.atan2(gb_ls[:, 1].abs(), (-gb_ls[:, 2]).clamp_min(1e-4)),
                                torch.asin(gb_ls[:, 0].abs().clamp(0.0, 1.0)),
                            ) * (180.0 / math.pi)
                            vz_ls = env.robot.data.root_com_lin_vel_w[:, 2]
                            vxy_ls = env.robot.data.root_com_lin_vel_w[:, :2].norm(dim=-1)
                            can_ls = (
                                in_act & (rg[:, 0] > 0.5) & (dt_rel_ls >= float(args.posthit_loco_delay_s))
                                & (n_feet_ls >= int(args.posthit_loco_min_feet))
                                & (rp_deg_ls <= float(args.posthit_loco_rp_max))
                                & (vz_ls >= -0.30) & (vz_ls <= 0.35) & (vxy_ls <= 0.55)
                            )
                            new_ls = can_ls & (~loco_su_started)
                            if bool(new_ls.any()):
                                ls_ids = torch.where(new_ls)[0]
                                loco_su_started[ls_ids] = True
                                loco_su_t0[ls_ids] = t_now[ls_ids]
                                loco_standup.reset(ls_ids)
                                # Seed prev_act12 & arm from actual measured joints for zero-discontinuity entry!
                                cur_q_all = env.robot.data.joint_pos[ls_ids][:, env.joint_ids]
                                seed_raw = ((cur_q_all[:, :12] - default_q[:12][None]) / max(loco_standup.backbone_action_scale, 1e-4)).clamp(-4.0, 4.0)
                                loco_standup.last_raw[ls_ids] = seed_raw
                                loco_standup.last_arm_cmd[ls_ids] = cur_q_all[:, 12:]
                                loco_standup.arm_cmd_init[ls_ids] = True
                                loco_su_q_prev[ls_ids] = _q_from_norm(j_act[ls_ids])[:, :12]
                            ls_active = in_act & loco_su_started
                            if bool(ls_active.any()):
                                su_act, _ = loco_standup.act(
                                    public_obs=p_obs, root_xy=rloc[:, :2], root_yaw=yaw_now,
                                    target_xy=rloc[:, :2], target_yaw=yaw_now,
                                    default_joint_pos=default_q, joint_limits=limits, active_mask=ls_active,
                                )
                                if float(args.posthit_loco_rate_max) > 0.0:
                                    q_su_all = _q_from_norm(su_act)
                                    max_dq = float(args.posthit_loco_rate_max) * 0.01
                                    q_su_leg = loco_su_q_prev + (q_su_all[:, :12] - loco_su_q_prev).clamp(-max_dq, max_dq)
                                    q_su_leg = q_su_leg.clamp(limits[:12, 0], limits[:12, 1])
                                    loco_su_q_prev = torch.where(ls_active[:, None], q_su_leg, loco_su_q_prev)
                                    q_su_all[:, :12] = q_su_leg
                                    su_act = _norm_from_q(q_su_all)
                                u_ls = ((t_now - loco_su_t0) / max(float(args.posthit_loco_blend_s), 1e-4)).clamp(0.0, 1.0)
                                s_ls_1d = u_ls * u_ls * (3.0 - 2.0 * u_ls)
                                s_ls = s_ls_1d[:, None]
                                j_act = torch.where(ls_active[:, None], torch.lerp(j_act, su_act, s_ls), j_act)
                                # Match loco training PD (Kp=25..posthit_loco_kp smoothly blended, Kd=kd_lo->kd_hi once upright) & BMS-guarded calf!
                                z_cur_ls = (env.robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2])
                                upright_ls = ((z_cur_ls - 0.275) / 0.035).clamp(0.0, 1.0)
                                kp_ls_tgt = 25.0 + s_ls_1d * (float(args.posthit_loco_kp) - 25.0)
                                kd_ls_tgt = float(args.posthit_loco_kd_lo) + (float(args.posthit_loco_kd_hi) - float(args.posthit_loco_kd_lo)) * upright_ls
                                kp_l = torch.where(
                                    ls_active[:, None] if kp_l.ndim == 2 else ls_active,
                                    kp_ls_tgt[:, None] if kp_l.ndim == 2 else kp_ls_tgt,
                                    kp_l,
                                )
                                kd_l = torch.where(
                                    ls_active[:, None] if kd_l.ndim == 2 else ls_active,
                                    kd_ls_tgt[:, None] if kd_l.ndim == 2 else kd_ls_tgt,
                                    kd_l,
                                )
                                cf_l = torch.where(ls_active[:, None] if cf_l.ndim == 2 else ls_active, full_loco_cf[:, None] if cf_l.ndim == 2 else full_loco_cf, cf_l)

                        if kp_l.ndim == 2 and kp_all.ndim == 1:
                            kp_all = kp_all[:, None].expand(batch_size, 12).clone()
                        if kd_l.ndim == 2 and kd_all.ndim == 1:
                            kd_all = kd_all[:, None].expand(batch_size, 12).clone()
                        if cf_l.ndim == 2 and cf_all.ndim == 1:
                            cf_all = cf_all[:, None].expand(batch_size, 4).clone()
                        kp_all = torch.where(in_act[:, None] if kp_all.ndim == 2 else in_act, kp_l if kp_l.ndim == kp_all.ndim else kp_l[:, None], kp_all)
                        kd_all = torch.where(in_act[:, None] if kd_all.ndim == 2 else in_act, kd_l if kd_l.ndim == kd_all.ndim else kd_l[:, None], kd_all)
                        cf_all = torch.where(in_act[:, None] if cf_all.ndim == 2 else in_act, cf_l if cf_l.ndim == cf_all.ndim else cf_l[:, None], cf_all)
                    else:
                        _ = env._sm_residual_controller.base.action({"policy": jobs}, default_q, limits)
                        j_act = act.clone()

                    if bool(in_fb.any()):
                        if cf_all.ndim == 2:
                            cf_all = torch.where(in_fb[:, None], full_br_cf[:, None], cf_all)
                        else:
                            cf_all = torch.where(in_fb, full_br_cf, cf_all)
                        br_act = fast_bridge.step_action(env, default_q, limits, active_mask=in_fb, anchor_offset_xy=bridge_off_t, clamp_pos_err_m=args.clamp_pos_err_m)
                        if args.lb_blend_ticks > 0:
                            bl_m = in_fb & (lb_blend_rem > 0)
                            if bool(bl_m.any()):
                                alpha = 1.0 - (lb_blend_rem.float() / float(args.lb_blend_ticks + 1))
                                alpha = (alpha * alpha * (3.0 - 2.0 * alpha))[:, None]
                                br_act = torch.where(bl_m[:, None], torch.lerp(lb_prev_act, br_act, alpha), br_act)
                                lb_blend_rem = torch.where(bl_m, lb_blend_rem - 1, lb_blend_rem)
                        env._sm_residual_controller.mixer.reset(torch.where(in_fb)[0])
                        j_act = torch.where(in_fb[:, None], br_act, j_act)
                    act = torch.where(in_jump[:, None], j_act, act)

                # --- Record Pre-Step Command Smoothness & Boundary Discontinuity ---
                qcmd12 = _q_from_norm(act)[:, :12]
                dq_cmd = (qcmd12 - prev_qcmd12)
                d2q_cmd = (qcmd12 - 2.0 * prev_qcmd12 + prev2_qcmd12)
                dq_norm = dq_cmd.norm(dim=-1) / math.sqrt(12.0)
                d2q_norm = d2q_cmd.norm(dim=-1) / math.sqrt(12.0)
                lb_switch = ep0_active & in_jump & (~prev_in_jump)
                if bool(lb_switch.any()):
                    acc["ho_lb_dq"] = torch.where(lb_switch, dq_cmd.abs().max(dim=-1).values, acc["ho_lb_dq"])

                cf_all = bms_guard.clamp_calf_for_bms(cf_all, base_calf_nm=23.5)
                update_leg_pd_and_calf_effort(env, act_state, kp_all, kd_all, cf_all)

                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n["policy"]
                bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_active)
                new_fall = ep0_active & env.body_ground_seen & (fall_stage_code == 0)
                if bool(new_fall.any()):
                    f_code = torch.where(
                        ~in_jump, torch.full_like(fall_stage_code, 1),
                        torch.where(in_fb_now, torch.full_like(fall_stage_code, 2),
                        torch.where(env.rally.released, torch.full_like(fall_stage_code, 4), torch.full_like(fall_stage_code, 3))),
                    )
                    fall_stage_code = torch.where(new_fall, f_code, fall_stage_code)

                # --- Post-Step Biomechanical Gait & Naturalness Telemetry ---
                d = env.robot.data
                leg_q = d.joint_pos[:, leg_ids_t]
                leg_qd = d.joint_vel[:, leg_ids_t]
                tau12 = d.applied_torque[:, leg_ids_t]
                sum12 = tau12.abs().sum(dim=-1)
                dtau_s = (tau12 - prev_tau12).norm(dim=-1) / 0.01
                if bool(lb_switch.any()):
                    acc["ho_lb_dtau"] = torch.where(lb_switch, (sum12 - prev_tau12.abs().sum(dim=-1)).abs(), acc["ho_lb_dtau"])

                fc_force = env.feet_contact.data.net_forces_w.norm(dim=-1)[:, sensor_foot_perm]
                fc_bool = fc_force > 1.0
                fc_f = fc_bool.float()
                foot_pos_w = d.body_pos_w[:, foot_ids_ord, :]
                foot_vel_xy = d.body_lin_vel_w[:, foot_ids_ord, :2].norm(dim=-1)
                foot_z = foot_pos_w[:, :, 2]

                roll, pitch, _ = euler_xyz_from_quat(d.root_link_quat_w)
                roll = wrap_to_pi(roll); pitch = wrap_to_pi(pitch)
                tilt_rad2 = roll.square() + pitch.square()
                tilt_deg_now = torch.rad2deg(tilt_rad2.sqrt())
                vz_now = d.root_com_lin_vel_w[:, 2]
                vxy_now = d.root_com_lin_vel_w[:, :2].norm(dim=-1)
                hip_rad = leg_q[:, :4]
                hip_rad2 = hip_rad.square().mean(dim=-1)
                hip_abs_max = hip_rad.abs().max(dim=-1).values
                q_err2_now = (leg_q - default_q[:12][None]).square().mean(dim=-1)
                qd2_now = leg_qd.square().mean(dim=-1)
                # L/R mirror asymmetry for standing/moving comparison: FL vs FR, RL vs RR
                lr_asym = (
                    (leg_q[:, 0] + leg_q[:, 1]).abs() + (leg_q[:, 2] + leg_q[:, 3]).abs()
                    + (leg_q[:, 4] - leg_q[:, 5]).abs() + (leg_q[:, 6] - leg_q[:, 7]).abs()
                    + (leg_q[:, 8] - leg_q[:, 9]).abs() + (leg_q[:, 10] - leg_q[:, 11]).abs()
                ) / 6.0

                # 1. Locomotion moving telemetry
                if bool(loco_moving_now.any()):
                    m = loco_moving_now.float()
                    # Clean diagonal trot: (FL & RR & ~FR & ~RL) or (FR & RL & ~FL & ~RR), or brief 4-foot double-support transition
                    diag_a = fc_bool[:, 0] & fc_bool[:, 3] & (~fc_bool[:, 1]) & (~fc_bool[:, 2])
                    diag_b = fc_bool[:, 1] & fc_bool[:, 2] & (~fc_bool[:, 0]) & (~fc_bool[:, 3])
                    trot_ok = (diag_a | diag_b).float()
                    swing_m = (~fc_bool).float()
                    acc["mv_n"] += m
                    acc["mv_trot_ok"] += m * trot_ok
                    acc["mv_duty"] += m * fc_f.mean(dim=-1)
                    acc["mv_clr_sum"] += m * (swing_m * (foot_z - 0.022).clamp_min(0.0)).sum(dim=-1)
                    acc["mv_clr_n"] += m * swing_m.sum(dim=-1)
                    acc["mv_slip_sum"] += m * (fc_f * foot_vel_xy).sum(dim=-1)
                    acc["mv_slip_n"] += m * fc_f.sum(dim=-1)
                    acc["mv_hip2"] += m * hip_rad2
                    mv_hip_max = torch.where(loco_moving_now, torch.maximum(mv_hip_max, hip_abs_max), mv_hip_max)
                    acc["mv_tilt2"] += m * tilt_rad2
                    acc["mv_vz2"] += m * vz_now.square()
                    acc["mv_rate"] += m * dq_norm
                    acc["mv_jerk"] += m * d2q_norm
                    acc["mv_trate"] += m * dtau_s
                    acc["mv_tau_rms"] += m * tau12.square().mean(dim=-1).sqrt()
                    acc["mv_pow"] += m * (tau12 * leg_qd).abs().sum(dim=-1) * 0.01
                    acc["mv_dist"] += m * vxy_now * 0.01
                    acc["mv_lrasym"] += m * lr_asym

                # 2. Locomotion settling / ready-hold telemetry
                if bool(loco_settling_now.any()):
                    s = loco_settling_now.float()
                    acc["st_n"] += s
                    acc["st_4f"] += s * (fc_f.sum(dim=-1) >= 3.5).float()
                    acc["st_fvel"] += s * foot_vel_xy.mean(dim=-1)
                    acc["st_hip2"] += s * hip_rad2
                    acc["st_z"] += s * (d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2])

                # 3. Bridge crouch telemetry
                if bool(in_fb_now.any()):
                    b = in_fb_now.float()
                    acc["br_n"] += b
                    acc["br_hip2"] += b * hip_rad2
                    acc["br_jerk"] += b * d2q_norm

                # 4. Jump-Smash & landing telemetry + final-0.40s ring buffer
                jp_now = ep0_active & in_jump & (~in_fb_now)
                if bool(jp_now.any()):
                    j = jp_now.float()
                    acc["jp_n"] += j
                    acc["jp_rate"] += j * dq_norm
                    acc["jp_jerk"] += j * d2q_norm
                    acc["jp_trate"] += j * dtau_s
                    acc["jp_energy"] += j * (tau12 * leg_qd).abs().sum(dim=-1) * 0.01
                    # Update ring buffer for active post-jump lanes
                    j_ids = torch.where(jp_now)[0]
                    ptrs = ring_ptr[j_ids]
                    ring_z[j_ids, ptrs] = d.root_link_pos_w[j_ids, 2] - env.scene.env_origins[j_ids, 2]
                    ring_hip2[j_ids, ptrs] = hip_rad2[j_ids]
                    ring_qerr2[j_ids, ptrs] = q_err2_now[j_ids]
                    ring_tilt[j_ids, ptrs] = tilt_deg_now[j_ids]
                    ring_4f[j_ids, ptrs] = (fc_f[j_ids].sum(dim=-1) >= 3.5).float()
                    ring_qd2[j_ids, ptrs] = qd2_now[j_ids]
                    ring_tau12[j_ids, ptrs] = sum12[j_ids]
                    ring_ptr[j_ids] = (ptrs + 1) % RING
                    ring_cnt[j_ids] = (ring_cnt[j_ids] + 1).clamp(max=RING)

                prev2_qcmd12.copy_(prev_qcmd12)
                prev_qcmd12.copy_(qcmd12)
                prev_tau12.copy_(tau12)
                prev_in_jump.copy_(in_jump)

                for rec in env.rally_records[cursor:]:
                    ln = int(rec["env_id"])
                    if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                        first_rec[ln] = rec
                        ep0_active[ln] = False
                cursor = len(env.rally_records)
                if len(first_rec) == batch_size:
                    break

            rem = [i for i in range(batch_size) if i not in first_rec]
            if rem:
                rids = torch.tensor(rem, dtype=torch.long, device=device)
                env._inside_step = True
                try:
                    env.reset_time_outs[rids] = True
                    env._reset_idx(rids)
                finally:
                    env._inside_step = False
                for rec in env.rally_records[cursor:]:
                    ln = int(rec["env_id"])
                    if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                        first_rec[ln] = rec

            # Finalize per-episode return + gait naturalness dict
            for i in range(n_real):
                tr = batch[i]
                raw = first_rec[i]
                sr = score_terminal_episode(raw, scoring_rel)
                ss = score_terminal_episode(raw, scoring_str)
                pk = float(bms_guard.peak_sum12_nm[i].item())
                gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
                bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
                rcnt = int(ring_cnt[i].item())
                if rcnt > 0:
                    sl = slice(0, rcnt)
                    p_z = float(ring_z[i, sl].mean().item())
                    p_hip = math.degrees(math.sqrt(max(0.0, float(ring_hip2[i, sl].mean().item()))))
                    p_q = math.sqrt(max(0.0, float(ring_qerr2[i, sl].mean().item())))
                    p_tilt = float(ring_tilt[i, sl].mean().item())
                    p_4f = 100.0 * float(ring_4f[i, sl].mean().item())
                    p_qd = math.sqrt(max(0.0, float(ring_qd2[i, sl].mean().item())))
                    p_tau = float(ring_tau12[i, sl].mean().item())
                else:
                    p_z = p_hip = p_q = p_tilt = p_4f = p_qd = p_tau = float("nan")

                mvn = float(acc["mv_n"][i].item())
                stn = float(acc["st_n"][i].item())
                brn = float(acc["br_n"][i].item())
                jpn = float(acc["jp_n"][i].item())
                mv_dist = float(acc["mv_dist"][i].item())
                mv_pow = float(acc["mv_pow"][i].item())

                mode_names = {0: "never_triggered", 1: "early_settled", 2: "deadline_forced", 3: "aborted_unreachable"}
                fstage_names = {0: "none", 1: "loco", 2: "bridge", 3: "jump_pre_rel", 4: "landing"}
                cp = raw.get("contact_point")
                land = raw.get("first_landing_xy")
                cp_ok = cp is not None and len(cp) == 3 and all(math.isfinite(float(x)) for x in cp)
                land_ok = land is not None and len(land) == 2 and all(math.isfinite(float(x)) for x in land)
                lx = float(land[0]) if land_ok else float("nan")
                ly = float(land[1]) if land_ok else float("nan")
                bg = bool(raw["jump"].get("body_landing", False))
                rnet = bool(raw.get("robot_net_fault", False))
                bnet = bool(raw.get("shuttle_net_contact", False))
                valid_hit = bool(raw.get("legal_initial_contact", False) and raw.get("string_hit", False) and cp_ok and float(cp[0]) < NET_X_M)
                lrs = bool(
                    valid_hit and raw.get("crossed_net", False) and (not bnet) and (not rnet)
                    and (not bg) and (not bool(ss.get("rally_fault", False))) and land_ok
                    and (NET_X_M <= lx <= 8.20) and (abs(ly) <= 2.59)
                )
                h_pe = float(ho_pos_err[i].item())
                h_ve = float(ho_vel_mps[i].item())
                h_dx = float(ho_dxy[i, 0].item()); h_dy = float(ho_dxy[i, 1].item())
                h_vx = float(ho_vxy[i, 0].item()); h_vy = float(ho_vxy[i, 1].item())

                results_ep.append({
                    **tr,
                    "AHR": bool(ss["qualified_airborne_string_contact"]),
                    "TSR_str": bool(ss["ball_side_complete_except_recovery"]),
                    "TSR_rel": bool(sr["ball_side_complete_except_recovery"]),
                    "SRR_str": bool(ss["recovery_success"] and bok),
                    "SRR_rel": bool(sr["recovery_success"] and bok),
                    "CSSR_rel": bool(sr["complete5"] and bok),
                    "CSSR_str": bool(ss["complete5"] and bok),
                    "LRS": lrs,
                    "bms_safe": bok,
                    "peak_sum12_tau_nm": round(pk, 1),
                    "body_landing": bg,
                    "robot_net_fault": rnet,
                    "shuttle_net_contact": bnet,
                    "first_landing_m": [round(lx, 3) if math.isfinite(lx) else None, round(ly, 3) if math.isfinite(ly) else None],
                    "handoff_pos_err_m": round(h_pe, 4) if math.isfinite(h_pe) else None,
                    "handoff_vel_mps": round(h_ve, 3) if math.isfinite(h_ve) else None,
                    "handoff_dxy_m": [round(h_dx, 4), round(h_dy, 4)] if (math.isfinite(h_dx) and math.isfinite(h_dy)) else None,
                    "handoff_vxy_mps": [round(h_vx, 3), round(h_vy, 3)] if (math.isfinite(h_vx) and math.isfinite(h_vy)) else None,
                    "handoff_mode": mode_names[int(ho_mode_code[i].item())],
                    "fall_stage": fstage_names[int(fall_stage_code[i].item())],
                    "rejection_reasons_rel": list(sr.get("rejection_reasons", [])),
                    "rejection_reasons_str": list(ss.get("rejection_reasons", [])),
                    "relaxed_recovery": raw.get("relaxed_recovery"),
                    "stage4_triggered": bool(loco_su_started[i].item()),
                    "gait": {
                        "mv_n": mvn,
                        "mv_trot_pct": (100.0 * float(acc["mv_trot_ok"][i].item()) / mvn) if mvn > 0 else None,
                        "mv_duty": (float(acc["mv_duty"][i].item()) / mvn) if mvn > 0 else None,
                        "mv_clr_cm": (100.0 * float(acc["mv_clr_sum"][i].item()) / max(1.0, float(acc["mv_clr_n"][i].item()))) if float(acc["mv_clr_n"][i].item()) > 0 else None,
                        "mv_slip_mps": (float(acc["mv_slip_sum"][i].item()) / max(1.0, float(acc["mv_slip_n"][i].item()))) if float(acc["mv_slip_n"][i].item()) > 0 else None,
                        "mv_hip_deg": math.degrees(math.sqrt(max(0.0, float(acc["mv_hip2"][i].item()) / mvn))) if mvn > 0 else None,
                        "mv_hip_max_deg": math.degrees(float(mv_hip_max[i].item())) if mvn > 0 else None,
                        "mv_tilt_deg": math.degrees(math.sqrt(max(0.0, float(acc["mv_tilt2"][i].item()) / mvn))) if mvn > 0 else None,
                        "mv_vz_mps": math.sqrt(max(0.0, float(acc["mv_vz2"][i].item()) / mvn)) if mvn > 0 else None,
                        "mv_rate_rad": (float(acc["mv_rate"][i].item()) / mvn) if mvn > 0 else None,
                        "mv_jerk_rad": (float(acc["mv_jerk"][i].item()) / mvn) if mvn > 0 else None,
                        "mv_trate_nms": (float(acc["mv_trate"][i].item()) / mvn) if mvn > 0 else None,
                        "mv_tau_rms_nm": (float(acc["mv_tau_rms"][i].item()) / mvn) if mvn > 0 else None,
                        "mv_cot": (mv_pow / (ROBOT_MASS_KG * 9.81 * mv_dist)) if mv_dist > 0.05 else None,
                        "mv_lrasym_rad": (float(acc["mv_lrasym"][i].item()) / mvn) if mvn > 0 else None,
                        "st_n": stn,
                        "st_4f_pct": (100.0 * float(acc["st_4f"][i].item()) / stn) if stn > 0 else None,
                        "st_fvel_mps": (float(acc["st_fvel"][i].item()) / stn) if stn > 0 else None,
                        "st_hip_deg": math.degrees(math.sqrt(max(0.0, float(acc["st_hip2"][i].item()) / stn))) if stn > 0 else None,
                        "st_z_m": (float(acc["st_z"][i].item()) / stn) if stn > 0 else None,
                        "br_hip_deg": math.degrees(math.sqrt(max(0.0, float(acc["br_hip2"][i].item()) / brn))) if brn > 0 else None,
                        "br_jerk_rad": (float(acc["br_jerk"][i].item()) / brn) if brn > 0 else None,
                        "ho_lb_dq_rad": float(acc["ho_lb_dq"][i].item()) if jpn > 0 else None,
                        "ho_lb_dtau_nm": float(acc["ho_lb_dtau"][i].item()) if jpn > 0 else None,
                        "jp_rate_rad": (float(acc["jp_rate"][i].item()) / jpn) if jpn > 0 else None,
                        "jp_jerk_rad": (float(acc["jp_jerk"][i].item()) / jpn) if jpn > 0 else None,
                        "jp_trate_nms": (float(acc["jp_trate"][i].item()) / jpn) if jpn > 0 else None,
                        "jp_energy_j": float(acc["jp_energy"][i].item()) if jpn > 0 else None,
                        "post_z_end_m": p_z if math.isfinite(p_z) else None,
                        "post_hip_splay_deg": p_hip if math.isfinite(p_hip) else None,
                        "post_q_err_rad": p_q if math.isfinite(p_q) else None,
                        "post_tilt_deg": p_tilt if math.isfinite(p_tilt) else None,
                        "post_4foot_pct": p_4f if math.isfinite(p_4f) else None,
                        "post_qd_rms_rads": p_qd if math.isfinite(p_qd) else None,
                        "post_tau_sum12_nm": p_tau if math.isfinite(p_tau) else None,
                    },
                })

            print(f"  [batch {bi+1}/{n_batches}] n={n_real} wall={time.perf_counter()-t0_wall:.1f}s", flush=True)

    for tr in blocked_trials:
        results_ep.append({
            **tr,
            "AHR": False, "TSR_str": False, "TSR_rel": False, "SRR_str": False, "SRR_rel": False,
            "CSSR_rel": False, "CSSR_str": False, "LRS": False, "bms_safe": True,
            "peak_sum12_tau_nm": 0.0, "body_landing": False, "robot_net_fault": False, "shuttle_net_contact": False,
            "first_landing_m": [None, None],
            "handoff_pos_err_m": None, "handoff_vel_mps": None, "handoff_dxy_m": None, "handoff_vxy_mps": None,
            "handoff_mode": "net_blocked", "fall_stage": "none",
            "rejection_reasons_rel": ["net_blocked"], "rejection_reasons_str": ["net_blocked"],
            "relaxed_recovery": None, "stage4_triggered": False, "gait": {},
        })

    def mean_g(sub, key, nd=3):
        vals = [r["gait"][key] for r in sub if r.get("gait") and r["gait"].get(key) is not None and math.isfinite(r["gait"][key])]
        return round(float(np.mean(vals)), nd) if vals else None

    def p95_g(sub, key, nd=3):
        vals = [r["gait"][key] for r in sub if r.get("gait") and r["gait"].get(key) is not None and math.isfinite(r["gait"][key])]
        return round(float(np.percentile(vals, 95)), nd) if vals else None

    def agg(sub):
        n = len(sub)
        if n == 0:
            return {"n": 0}
        def pct(k):
            c = sum(1 for r in sub if r[k])
            return {"k": c, "n": n, "pct": round(100.0 * c / n, 2), "ci95": wilson_ci_pct(c, n)}
        g_agg = {
            "loco_trot_fidelity_pct": mean_g(sub, "mv_trot_pct", 2),
            "loco_duty_factor": mean_g(sub, "mv_duty", 3),
            "loco_swing_clearance_cm": mean_g(sub, "mv_clr_cm", 2),
            "loco_stance_slip_mps": mean_g(sub, "mv_slip_mps", 4),
            "loco_hip_splay_deg": mean_g(sub, "mv_hip_deg", 2),
            "loco_hip_peak_p95_deg": p95_g(sub, "mv_hip_max_deg", 2),
            "loco_tilt_rms_deg": mean_g(sub, "mv_tilt_deg", 2),
            "loco_vz_rms_mps": mean_g(sub, "mv_vz_mps", 4),
            "loco_act_rate_rad": mean_g(sub, "mv_rate_rad", 4),
            "loco_act_jerk_rad": mean_g(sub, "mv_jerk_rad", 4),
            "loco_torque_rate_nms": mean_g(sub, "mv_trate_nms", 1),
            "loco_tau_rms_nm": mean_g(sub, "mv_tau_rms_nm", 2),
            "loco_cot": mean_g(sub, "mv_cot", 3),
            "loco_lr_asym_rad": mean_g(sub, "mv_lrasym_rad", 4),
            "settle_4foot_pct": mean_g(sub, "st_4f_pct", 2),
            "settle_foot_jitter_mps": mean_g(sub, "st_fvel_mps", 4),
            "settle_hip_splay_deg": mean_g(sub, "st_hip_deg", 2),
            "settle_z_m": mean_g(sub, "st_z_m", 4),
            "bridge_hip_splay_deg": mean_g(sub, "br_hip_deg", 2),
            "bridge_act_jerk_rad": mean_g(sub, "br_jerk_rad", 4),
            "handoff_lb_dq_rad": mean_g(sub, "ho_lb_dq_rad", 4),
            "handoff_lb_dtau_nm": mean_g(sub, "ho_lb_dtau_nm", 1),
            "jump_act_rate_rad": mean_g(sub, "jp_rate_rad", 4),
            "jump_act_jerk_rad": mean_g(sub, "jp_jerk_rad", 4),
            "jump_torque_rate_nms": mean_g(sub, "jp_trate_nms", 1),
            "jump_energy_j": mean_g(sub, "jp_energy_j", 1),
            "post_z_end_m": mean_g(sub, "post_z_end_m", 4),
            "post_hip_splay_deg": mean_g(sub, "post_hip_splay_deg", 2),
            "post_q_err_rad": mean_g(sub, "post_q_err_rad", 4),
            "post_tilt_deg": mean_g(sub, "post_tilt_deg", 2),
            "post_4foot_pct": mean_g(sub, "post_4foot_pct", 2),
            "post_qd_rms_rads": mean_g(sub, "post_qd_rms_rads", 3),
            "post_tau_sum12_nm": mean_g(sub, "post_tau_sum12_nm", 1),
        }
        gni = compute_gait_naturalness_index(g_agg)
        return {
            "n": n,
            "AHR": pct("AHR"), "TSR_str": pct("TSR_str"), "TSR_rel": pct("TSR_rel"),
            "SRR_str": pct("SRR_str"), "SRR_rel": pct("SRR_rel"),
            "CSSR_rel": pct("CSSR_rel"), "CSSR_str": pct("CSSR_str"),
            "LRS": pct("LRS"), "bms_safe": pct("bms_safe"),
            "body_falls": sum(1 for r in sub if r["body_landing"]),
            "robot_net_faults": sum(1 for r in sub if r["robot_net_fault"]),
            "shuttle_net_hits": sum(1 for r in sub if r["shuttle_net_contact"]),
            "aborted_unreachable": sum(1 for r in sub if r.get("handoff_mode") == "aborted_unreachable"),
            "peak_sum12_tau_nm_max": round(max((r["peak_sum12_tau_nm"] for r in sub), default=0.0), 1),
            "gait": g_agg,
            "GNI": gni,
        }

    zones_present = list(dict.fromkeys(r["zone_key"] for r in results_ep if not r.get("net_blocked")))
    by_zone = {zk: agg([r for r in results_ep if r["zone_key"] == zk and not r.get("net_blocked")]) for zk in zones_present}
    abc = [r for r in results_ep if r["zone_key"] in ("zone_a_micro", "zone_b_approach", "zone_c1_extend")]
    ov = agg(abc) if abc else agg([r for r in results_ep if not r.get("net_blocked")])
    ov_all = agg([r for r in results_ep if not r.get("net_blocked")])

    hz_khz = round(1.0 / float(args.physics_dt) / 1000.0, 2)
    summary = {
        "schema": "exp1-real-feathered-shuttle-pareto-v2",
        "tag": args.tag,
        "mode": args.mode,
        "method": args.method,
        "serve_set": args.serve_set,
        "zone_bounds_m": list(zone_bounds),
        "anchor_xy_m": [round(ready_x, 5), round(ready_y, 5)],
        "physics_dt": float(args.physics_dt),
        "physics_dt_s": float(args.physics_dt),
        "physics_khz": hz_khz,
        "physx_mass_kg": ROBOT_MASS_KG,
        "d_abort_m": float(args.d_abort_m),
        "obs_delay_s": float(args.obs_delay_s),
        "oblique_gain": float(args.oblique_gain),
        "contact_normal_pitch_rad": float(args.contact_normal_pitch_rad),
        "near_gain_radius_m": float(args.near_gain_radius_m),
        "actor_ckpt": str(args.actor_ckpt.resolve()),
        "bridge_ckpt": str(args.bridge_ckpt.resolve()),
        "loco_ckpt": str(args.loco_ckpt.resolve()),
        "action_corrector_ckpt": str(args.action_corrector_ckpt.resolve()) if args.action_corrector_ckpt is not None else None,
        "corrector_alpha": float(args.corrector_alpha),
        "loco_near_ckpt": str(args.loco_near_ckpt.resolve()) if args.loco_near_ckpt is not None else None,
        "posthit_loco_standup": bool(args.posthit_loco_standup),
        "posthit_loco_ckpt": str(args.posthit_loco_ckpt.resolve()) if args.posthit_loco_ckpt is not None else None,
        "posthit_loco_delay_s": float(args.posthit_loco_delay_s),
        "posthit_loco_blend_s": float(args.posthit_loco_blend_s),
        "posthit_loco_kp": float(args.posthit_loco_kp),
        "lb_blend_ticks": int(args.lb_blend_ticks),
        "quiet_stance_blend": float(args.quiet_stance_blend),
        "wall_s": round(time.perf_counter() - t0_wall, 1),
        "overall_abc1": ov,
        "overall_abc1_384": ov if abc else None,
        "overall_all": ov_all,
        "by_zone": by_zone,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "episodes.json").write_text(json.dumps({"tag": args.tag, "mode": args.mode, "serve_set": args.serve_set, "summary": summary, "episodes": results_ep}, indent=2) + "\n")

    print(f"\n================ [{args.tag} | {args.mode} | {args.serve_set} | {hz_khz:g} kHz | wall={summary['wall_s']}s] ================")
    if args.mode == "polar41":
        by_r = {}
        for e in results_ep:
            if e.get("net_blocked"):
                continue
            by_r.setdefault(round(float(e["d_xy_m"]), 2), {}).setdefault(round(float(e["spawn_phi_deg"]), 1), []).append(e)
        for rv in sorted(by_r):
            row = []
            for phi in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
                sub = by_r[rv].get(phi)
                if not sub:
                    row.append(f"{int(phi):3d}:  -  ")
                else:
                    cr = 100.0 * sum(x["CSSR_rel"] for x in sub) / len(sub)
                    fl = sum(1 for x in sub if x["body_landing"])
                    row.append(f"{int(phi):3d}:{cr:4.0f}(f{fl})")
            all_r = [x for sub in by_r[rv].values() for x in sub]
            rm = 100.0 * sum(x["CSSR_rel"] for x in all_r) / max(1, len(all_r))
            # L-R mean diff over mirrored pairs present at this radius
            pairs = [(0.0, 180.0), (45.0, 135.0), (315.0, 225.0)]
            lrs = []
            for p_r, p_l in pairs:
                if p_r in by_r[rv] and p_l in by_r[rv]:
                    mr = 100.0 * sum(x["CSSR_rel"] for x in by_r[rv][p_r]) / len(by_r[rv][p_r])
                    ml = 100.0 * sum(x["CSSR_rel"] for x in by_r[rv][p_l]) / len(by_r[rv][p_l])
                    lrs.append(mr - ml)
            dlr = f"{np.mean(lrs):+5.1f}" if lrs else "  -  "
            print(f"  r={rv:4.2f}m mean={rm:5.1f}% dLR={dlr} | " + " ".join(row))
        from collections import Counter
        fc = Counter(e["fall_stage"] for e in results_ep if e["body_landing"])
        print("  Fall stages (all legal):", dict(fc))
    else:
        for zk in zones_present:
            z = by_zone[zk]
            sub_z = [r for r in results_ep if r["zone_key"] == zk]
            d_parts = []
            for dn in ("left_court", "right_court", "near_net", "rear_court"):
                ds = [r for r in sub_z if r.get("spawn_dir") == dn]
                if ds:
                    d_parts.append(f"{dn[0].upper()}:{100.0*sum(x['CSSR_rel'] for x in ds)/len(ds):.0f}%")
            print(
                f"  {zk:16s}: AHR={z['AHR']['pct']:5.2f}% TSR={z['TSR_rel']['pct']:5.2f}% SRR={z['SRR_rel']['pct']:5.2f}% "
                f"CSSR={z['CSSR_rel']['pct']:5.2f}% (str={z['CSSR_str']['pct']:5.2f}%) BMS={z['bms_safe']['pct']:5.1f}% "
                f"| GNI={z['GNI']['GNI_total']:5.2f} | {' '.join(d_parts)}"
            )
        from collections import Counter
        fc = Counter(e["fall_stage"] for e in results_ep if e["body_landing"])
        print("  Fall stages:", dict(fc))
    g = ov["gait"]
    gni = ov["GNI"]
    print(f"  OVERALL         : CSSR={ov['CSSR_rel']['pct']:5.2f}% {ov['CSSR_rel']['ci95']} | SRR={ov['SRR_rel']['pct']:5.2f}% | BMS={ov['bms_safe']['pct']:5.1f}%")
    print(f"  GNI TOTAL       : {gni['GNI_total']:5.2f} / 100  (Loco={gni['sub_loco_gait']} | Smooth={gni['sub_smoothness']} | Settle={gni['sub_ready_settle']} | LandRec={gni['sub_landing_recovery']})")
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        os._exit(1)
