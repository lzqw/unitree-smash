#!/usr/bin/env python3
"""Step 18B: Full Official Exact 16 kHz (62.5 us) End-to-End Verification Suite
for Sim-to-Real Move (loco_ppo_v3_sim2real) -> Continuous RunInBridge v3 Glide
-> Directed Oblique Jump (±10-15 cm High-Z Backward & Left/Right-Wide Lateral)
+ Fast-Ball Early Jump Trigger + Extreme-High-Z Takeoff-Point Margin Adjustment!

Eliminates "walk -> brake -> re-crouch -> jump" latency inside the 0.64-0.86 s rally flight:
  1. Phase 0 (Pre-Launch Positioning): `loco_ppo_v3_sim2real` (phase-clocked, L/R symmetric,
     negative calf feedback, 0 calf_offset hack) walks from perturbed pose into continuous
     2 kHz `RunInBridge v3` glide to `j_clock = 2.00 s` (with net-safe / Extreme-High-Z
     takeoff-point setback when high clear is forecasted).
  2. Phase 1 (Real-Time Directed Oblique Jump + Smash + Recovery):
     - Zero footsteps and zero braking pause after shuttle launch (`t = 2.00 s`).
     - `compute_directed_oblique_push_and_steer` fuses Fast-Ball Early Trigger (`20-40 ms` lead),
       High-Z Backward-Upward Oblique Jump (`-10~15 cm`), and Left/Right-Wide Lateral Oblique Jump
       (`±10~15 cm`) directly into grounded takeoff push-off, guarded by `Go2BMS69SoCGuard`.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

import numpy as np
import torch

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path(__file__).resolve().parent
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

PIPER_MAX_NM = [30.0, 32.0, 25.0, 12.0, 12.0, 8.0]


def log_line(msg: str) -> None:
    try:
        print(msg, flush=True)
    except BrokenPipeError:
        pass


def concat_reset_noises(noises: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = noises[0].keys()
    return {k: np.concatenate([n[k] for n in noises], axis=0) for k in keys}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def regime_breakdown(cases: list[dict], recs: dict[int, dict], scored_rel: list[dict], scored_str: list[dict], apex_x: np.ndarray, apex_y: np.ndarray) -> dict[str, Any]:
    """Compute High-Z, Extreme-High-Z, Left-Wide, Right-Wide, and Fast-Ball breakdown metrics."""
    buckets = {
        "high_z_ge181": [],
        "extreme_high_z_ge1845": [],
        "left_wide_y_ge010": [],
        "right_wide_y_le_m010": [],
        "fast_ball_ft_le072": [],
        "nominal_center": [],
    }
    for i, c in enumerate(cases):
        po = c.get("prediction_only", {})
        ip = po.get("intercept_position_m", [1.10, 0.0, 1.78])
        ft = float(po.get("flight_time_s", 0.75))
        y_m, z_m = float(ip[1]), float(ip[2])
        if z_m >= 1.810:
            buckets["high_z_ge181"].append(i)
        if z_m >= 1.845:
            buckets["extreme_high_z_ge1845"].append(i)
        if y_m >= 0.100:
            buckets["left_wide_y_ge010"].append(i)
        elif y_m <= -0.100:
            buckets["right_wide_y_le_m010"].append(i)
        if ft <= 0.720:
            buckets["fast_ball_ft_le072"].append(i)
        if z_m < 1.810 and abs(y_m) < 0.100 and ft > 0.720:
            buckets["nominal_center"].append(i)

    out = {}
    for k, idxs in buckets.items():
        if not idxs:
            out[k] = {"n": 0}
            continue
        n = len(idxs)
        out[k] = {
            "n": n,
            "qstr": sum(1 for i in idxs if scored_rel[i]["qualified_airborne_string_contact"]),
            "rel_c5": sum(1 for i in idxs if scored_rel[i]["complete5"]),
            "rel_c5_pct": round(100.0 * sum(1 for i in idxs if scored_rel[i]["complete5"]) / n, 2),
            "str_c5": sum(1 for i in idxs if scored_str[i]["complete5"]),
            "str_c5_pct": round(100.0 * sum(1 for i in idxs if scored_str[i]["complete5"]) / n, 2),
            "rnet": sum(1 for i in idxs if recs[i].get("robot_net_fault")),
            "mean_apex_x_m": round(float(np.mean(apex_x[idxs])), 4),
            "mean_apex_y_m": round(float(np.mean(apex_y[idxs])), 4),
        }
    return out


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import (
        CHAMPION_CHECKPOINT,
        DEFAULT_G07_EXECUTION_ROOT,
        FrozenJumpSpikeGuard,
    )
    from eval_move_and_jumpspike import (
        make_ball_shift_offsets,
        make_small_range_reset_noise,
        summarize_records,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-ckpt", type=Path, required=True)
    parser.add_argument(
        "--locomotion-ckpt",
        type=Path,
        default=HERE / "step12a_loco_v3_sim2real/basic_locomotion_best.pt",
    )
    parser.add_argument(
        "--run-in-bridge-ckpt",
        type=Path,
        default=HERE / "step11_bridge_v3_sim2real/run_in_bridge_best.pt",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=[
            "official_fixed128_directed_jump",
            "small_range_robot_f128",
            "shifted_ball_and_robot_f128",
            "perturbation_stress_f128",
            "sim2real_69soc_friction_f128",
            "extreme_highz_takeoff_margin_f128",
        ],
    )
    parser.add_argument("--bridge-anchor-x", type=float, default=-0.008)
    parser.add_argument("--cases-spec", type=Path, default=None, help="Non-FIXED128 spec json (e.g. val256_strict); default FIXED128")
    parser.add_argument("--physics-dt", type=float, default=6.25e-5)
    parser.add_argument("--skip-move", action="store_true", help="Native start (no move phase) for paired comparison")
    parser.add_argument("--no-arm-fix", action="store_true")
    parser.add_argument("--reset-history-on-handoff", action="store_true")
    parser.add_argument("--policy-ckpt-override-actor", type=Path, default=None)
    parser.add_argument("--extreme-highz-thr-m", type=float, default=1.840)
    parser.add_argument("--extreme-highz-max-setback-m", type=float, default=0.095)
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--episode-length-s", type=float, default=15.0)
    parser.add_argument("--physics-device", default="cuda:0")
    parser.add_argument("--robot-usd", type=str, default="auto", help="'auto', 'measured_calibrated', 'legacy_v4_r3', or explicit .usd/.usda path")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_independent_panel import fixed128_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg,
        resolve_task_contract,
        validate_sweep_contract,
        zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import (
        relaxed_scoring_protocol,
        score_terminal_episode,
    )
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    assert str(REC_ROOT) in inspect.getfile(load_ppo_initialized_actor)

    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from clean_highjump_controller import (
        CausalHighZGatedDualActor,
        Go2BMS69SoCGuard,
        apply_2147_com_rebalance,
        apply_causal_posthit_landing_settle_kd,
        apply_robot_usd_override,
        compute_causal_height_adaptive_push,
        compute_directed_oblique_push_and_steer,
        configure_env_actuators,
        resolve_robot_usd_override,
        update_leg_pd_and_calf_effort,
    )
    from move_and_jumpspike_env import (
        PHASE_JUMP_SPIKE,
        PHASE_MOVE,
        TwoStageMoveAndJumpSpikeController,
        build_move_and_jumpspike_env_class,
        make_clock_aligned_jump_obs,
        shift_cases_xy,
    )
    from takeoff_planner import OptimalTakeoffPlanner, TakeoffPlan, predict_shuttle_intercept_rk4

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

    trained = torch.load(args.policy_ckpt, map_location="cpu", weights_only=False)
    meta_dir = trained.get("metadata", {}).get("directed_oblique_jump")
    use_directed_jump = bool(meta_dir and meta_dir.get("enabled", True))
    meta_c = (
        meta_dir
        or trained.get("metadata", {}).get("causal_highz_dual")
        or trained.get("metadata", {}).get("t2_30nm_complete5")
        or trained.get("metadata", {}).get("t2_30nm_approach_opt")
        or trained.get("metadata", {}).get("bridge_45nm_coadapt")
        or {}
    )
    hw_unlocked = bool(meta_c.get("hw_unlocked", True))
    dz_thr = float(meta_c.get("dz_thr", 0.005))
    dz_span = float(meta_c.get("dz_span", 0.072))
    hip_thigh_nm = float(meta_c.get("hip_thigh_nm", 23.5))
    hip_thigh_vel = float(meta_c.get("hip_thigh_vel", 30.0))
    base_calf_nm = float(meta_c.get("base_calf_nm", 23.5))
    calf_nm = float(meta_c.get("calf_nm", 32.0))
    calf_vel = float(meta_c.get("calf_vel", 30.1))
    push_kp = float(meta_c.get("push_kp", 28.3))
    push_kd = float(meta_c.get("push_kd", 0.45))
    push_lo = float(meta_c.get("push_local_lo", 1.04))
    push_hi = float(meta_c.get("push_local_hi", 1.21))
    anchor_x = float(args.bridge_anchor_x)

    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    scoring_protocol_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=run_contract["relaxed_scoring"])
    scoring_protocol_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)
    policy_execution = resolve_contract(trained)[0]
    rec_mode = policy_execution["recovery_gate"]

    if args.cases_spec is not None:
        f128_cases = json.loads(Path(args.cases_spec).read_text())["cases"]
        f128_identity = {"spec": str(args.cases_spec), "case_count": len(f128_cases)}
    else:
        f128_cases, f128_identity = fixed128_cases(contract["protocol_sha256"], args.seed)
        assert len(f128_cases) == 128
    NC = len(f128_cases)

    T_HI = 0.0 if args.skip_move else 2.00
    planner = OptimalTakeoffPlanner(
        t_handoff_init_s=T_HI,
        align_yaw_to_zero=True,
        physics_config_path=exec_root / "configs/shuttle_physics_v2.json",
    )

    def make_shifted_plan(dx: float = 0.0, dy: float = 0.0, extra_highz_setback_m: float = 0.0) -> TakeoffPlan:
        p = planner.plan_from_shift(dx, dy, t_handoff_init_s=T_HI)
        # For Extreme High-Z serves, shift move_target_x & optimal_takeoff_x backward (keeping court ball unshifted!)
        # while shifting virtual_goal_x by 0.65*setback so the robot stands further back with +20~35 ms extra arrival margin!
        sb = float(extra_highz_setback_m)  # <= 0.0 (backward away from net)
        vg = (p.virtual_goal_xyz_m[0] + 0.55 * sb, p.virtual_goal_xyz_m[1], p.virtual_goal_xyz_m[2])
        ot = (p.optimal_takeoff_xy_m[0] + sb, p.optimal_takeoff_xy_m[1])
        mt = (p.move_target_xy_m[0] + anchor_x + sb, p.move_target_xy_m[1])
        return TakeoffPlan(
            delta_x_m=p.delta_x_m + sb,
            delta_y_m=p.delta_y_m,
            virtual_goal_xyz_m=vg,
            optimal_takeoff_xy_m=ot,
            move_target_xy_m=mt,
            move_target_yaw_rad=p.move_target_yaw_rad,
            t_handoff_init_s=T_HI,
            predicted_intercept_xyz_m=p.predicted_intercept_xyz_m,
            predicted_flight_time_s=p.predicted_flight_time_s,
        )

    def make_extreme_highz_causal_plan(case_dict: dict) -> TakeoffPlan:
        """Causal aerodynamic RK4 forecast from shuttle launch state: shifts takeoff point backward
        ONLY on Extreme High-Z serves (z_rk4 >= extreme_highz_thr_m) to leave extra time & net margin!"""
        pos0 = case_dict["launch"]["position_m"]
        vel0 = case_dict["launch"]["velocity_mps"]
        p_est, _, _ = predict_shuttle_intercept_rk4(
            pos0, vel0,
            drag_k_per_m=planner.drag_k_per_m,
            wind_mps=planner.wind_mps,
            target_z_m=1.84,
            x_bounds_m=(0.95, 1.22),
        )
        # Also check z at x = 1.08 m plane via RK4
        z_at_plane = float(p_est[2])
        excess_z = max(0.0, z_at_plane - float(args.extreme_highz_thr_m))
        setback = -min(float(args.extreme_highz_max_setback_m), excess_z * 1.60) if excess_z > 0.0 else 0.0
        return make_shifted_plan(0.0, 0.0, extra_highz_setback_m=setback)

    groups: list[dict[str, Any]] = []
    for bname in args.benchmarks:
        if bname in ("official_fixed128_directed_jump", "official_fixed128_bridge_45nm"):
            plans = [make_shifted_plan(0.0, 0.0) for _ in range(NC)]
            noise = zero_panel_reset_noise(NC, args.seed)
            groups.append({"name": bname, "cases": f128_cases, "plans": plans, "noise": noise})
        elif bname == "small_range_robot_f128":
            plans = [make_shifted_plan(0.0, 0.0) for _ in range(NC)]
            noise = make_small_range_reset_noise(
                NC, seed=args.seed + 202,
                dx_range=(-0.55, 0.35), dy_range=(-0.55, 0.55), dyaw_deg_range=(-30.0, 30.0),
                center_xy=np.zeros((NC, 2), dtype=np.float32),
            )
            groups.append({"name": bname, "cases": f128_cases, "plans": plans, "noise": noise})
        elif bname == "shifted_ball_and_robot_f128":
            ball_shifts = make_ball_shift_offsets(
                NC, seed=args.seed + 303, ball_dx_range=(-0.30, 0.00), ball_dy_range=(-0.50, 0.50),
            )
            raw_plans = [planner.plan_from_shift(float(dx), float(dy), t_handoff_init_s=T_HI) for dx, dy in ball_shifts]
            shifted_cases = shift_cases_xy(f128_cases, raw_plans)
            plans = [make_shifted_plan(float(dx), float(dy)) for dx, dy in ball_shifts]
            noise = make_small_range_reset_noise(
                NC, seed=args.seed + 404,
                dx_range=(-0.35, 0.25), dy_range=(-0.25, 0.25), dyaw_deg_range=(-25.0, 25.0),
                center_xy=np.zeros((NC, 2), dtype=np.float32),
            )
            groups.append({"name": bname, "cases": shifted_cases, "plans": plans, "noise": noise})
        elif bname == "perturbation_stress_f128":
            plans = [make_shifted_plan(0.0, 0.0) for _ in range(NC)]
            noise = make_small_range_reset_noise(
                NC, seed=args.seed + 505,
                dx_range=(-0.50, 0.35), dy_range=(-0.50, 0.50), dyaw_deg_range=(-30.0, 30.0),
                center_xy=np.zeros((NC, 2), dtype=np.float32),
            )
            rr = np.random.default_rng(args.seed + 506)
            noise["joint_position_rad"][:, :12] = rr.uniform(-0.08, 0.08, (NC, 12)).astype(np.float32)
            noise["joint_position_rad"][:, 12:] = rr.uniform(-0.06, 0.06, (NC, 6)).astype(np.float32)
            groups.append({"name": bname, "cases": f128_cases, "plans": plans, "noise": noise})
        elif bname == "sim2real_69soc_friction_f128":
            plans = [make_shifted_plan(0.0, 0.0) for _ in range(NC)]
            noise = make_small_range_reset_noise(
                NC, seed=args.seed + 606,
                dx_range=(-0.55, 0.35), dy_range=(-0.55, 0.55), dyaw_deg_range=(-30.0, 30.0),
                center_xy=np.zeros((NC, 2), dtype=np.float32),
            )
            groups.append({"name": bname, "cases": f128_cases, "plans": plans, "noise": noise, "sim2real_69soc": True})
        elif bname == "extreme_highz_takeoff_margin_f128":
            plans = [make_extreme_highz_causal_plan(c) for c in f128_cases]
            noise = make_small_range_reset_noise(
                NC, seed=args.seed + 202,
                dx_range=(-0.55, 0.35), dy_range=(-0.55, 0.55), dyaw_deg_range=(-30.0, 30.0),
                center_xy=np.zeros((NC, 2), dtype=np.float32),
            )
            groups.append({"name": bname, "cases": f128_cases, "plans": plans, "noise": noise})
        else:
            raise ValueError(f"Unknown benchmark: {bname}")

    all_cases = [c for g in groups for c in g["cases"]]
    all_plans = [p for g in groups for p in g["plans"]]
    all_noise = concat_reset_noises([g["noise"] for g in groups])
    total_lanes = len(all_cases)

    cfg = make_task_cfg(total_lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = int(round(0.01 / cfg.sim.dt))
    cfg.episode_length_s = float(args.episode_length_s)
    cfg.seed = int(args.seed)
    cfg.sim.device = args.physics_device
    validate_sweep_contract(cfg, run_contract, None)
    usd_ov = resolve_robot_usd_override(args.robot_usd, trained.get("metadata", {}))
    active_robot_usd = apply_robot_usd_override(cfg, usd_ov)
    log_line(f"[STEP 18B Robot USD] {active_robot_usd}")
    max_ticks = int(round(cfg.episode_length_s / 0.01)) + 10

    MoveAndJumpSpikeEnv = build_move_and_jumpspike_env_class()
    env = MoveAndJumpSpikeEnv(
        cfg,
        cases=all_cases,
        reset_noise=all_noise,
        takeoff_plans=all_plans,
        skip_move_phase=bool(args.skip_move),
        jump_episode_length_s=8.0,
        goal_anchor_on_handoff=False,
        reset_history_on_handoff=bool(args.reset_history_on_handoff),
        residual_policy_checkpoint=source,
        g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    act_state = configure_env_actuators(
        env, hw_unlocked=hw_unlocked, hip_thigh_nm=hip_thigh_nm, calf_nm=base_calf_nm,
        hip_thigh_vel=hip_thigh_vel, calf_vel=calf_vel, leg_kp=25.0, leg_kd=0.50,
    )
    ht_idx = torch.tensor(act_state["hip_thigh_ids"], device=device)
    cf_idx = torch.tensor(act_state["calf_ids"], device=device)
    arm_ids = env.joint_ids[12:]
    piper_lim_t = torch.tensor(PIPER_MAX_NM, device=device)
    rc = env._sm_residual_controller.reference_controller

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained["actor"], strict=True)
    if policy_execution.get("arm_preparation_seconds") is not None:
        actor.configure_approach_gate(policy_execution["arm_preparation_seconds"])
    actor.eval()
    frozen_guard = FrozenJumpSpikeGuard(actor, args.policy_ckpt)
    frozen_guard.verify(raise_on_mutation=True)
    exec_actor = actor
    if "actor_highz_specialist" in trained:
        actor_hz, _ = load_ppo_initialized_actor(source_path, device)
        actor_hz.load_state_dict(trained["actor_highz_specialist"], strict=True)
        if policy_execution.get("arm_preparation_seconds") is not None:
            actor_hz.configure_approach_gate(policy_execution["arm_preparation_seconds"])
        actor_hz.eval()
        actor_ext = None
        if "actor_ext_highz_specialist" in trained:
            actor_ext, _ = load_ppo_initialized_actor(source_path, device)
            actor_ext.load_state_dict(trained["actor_ext_highz_specialist"], strict=True)
            if policy_execution.get("arm_preparation_seconds") is not None:
                actor_ext.configure_approach_gate(policy_execution["arm_preparation_seconds"])
            actor_ext.eval()
        actor_lf = None
        if "actor_lf_specialist" in trained:
            actor_lf, _ = load_ppo_initialized_actor(source_path, device)
            actor_lf.load_state_dict(trained["actor_lf_specialist"], strict=True)
            if policy_execution.get("arm_preparation_seconds") is not None:
                actor_lf.configure_approach_gate(policy_execution["arm_preparation_seconds"])
            actor_lf.eval()
        exec_actor = CausalHighZGatedDualActor(
            actor, actor_hz, env,
            dz_gate_lo=float(meta_c.get("dz_gate_lo", dz_thr)),
            dz_gate_span=float(meta_c.get("dz_gate_span", 0.010)),
            actor_ext_hz=actor_ext,
            dz_ext_lo=float(meta_c.get("dz_ext_lo", 0.048)),
            dz_ext_span=float(meta_c.get("dz_ext_span", 0.010)),
            actor_lf=actor_lf,
            dy_lf_lo=float(meta_c.get("dy_lf_lo", 0.085)),
            dy_lf_span=float(meta_c.get("dy_lf_span", 0.030)),
            fast_lf_hi=float(meta_c.get("fast_lf_hi", 2.715)),
            fast_lf_span=float(meta_c.get("fast_lf_span", 0.035)),
        )

    loco_cfg = BasicLocomotionConfig(
        kp_x=2.40, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52,
        kp_y=2.40, kd_y=0.25, vy_max=0.46,
        kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85,
        deadband_pos_m=0.015, deadband_yaw_rad=0.020,
        ramp_delay_s=0.04, ramp_duration_s=0.18,
        walk_actor_gain=1.0, thigh_offset_rad=0.0,
        front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
        arm_prepose_mode="neutral",
        tol_pos_m=0.030, tol_yaw_rad=0.050, tol_vel_mps=0.12,
        settle_ticks=12, settle_leg_blend_alpha=0.0, move_timeout_s=7.5,
        use_crouch_run_in=False,
        run_in_stage_tol_pos_m=0.038,
        run_in_stage_tol_yaw_rad=0.060,
        run_in_stage_tol_vel_mps=0.12,
        run_in_stage_ticks=6,
    )
    locomotion_policy = BasicLocomotionPolicy(
        total_lanes, device, cfg=loco_cfg,
        locomotion_checkpoint=args.locomotion_ckpt,
        run_in_bridge_checkpoint=args.run_in_bridge_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json",
        execution_root=exec_root,
    )
    env._on_reset_callback = locomotion_policy.reset

    class DirectedJumpMoveController(TwoStageMoveAndJumpSpikeController):
        """Upgraded TwoStage controller injecting Directed Oblique Jump + Fast-Ball Early Trigger
        into Phase 1 residual BEFORE `apply_residual` (zero step/brake pause!)."""

        @torch.inference_mode()
        def compute_action_and_push(self, env_i, public_obs: torch.Tensor):
            default_q = env_i._sm_residual_default
            limits = env_i._sm_residual_limits
            in_move = env_i.phase_mode == PHASE_MOVE

            move_action = torch.zeros((env_i.num_envs, 18), device=env_i.device, dtype=public_obs.dtype)
            if bool(in_move.any()):
                self._update_shadow_walk_observer(env_i, public_obs, in_move)
                root_local = env_i.robot.data.root_link_pos_w - env_i.scene.env_origins
                root_xy = root_local[:, :2]
                root_yaw = yaw_from_quat_wxyz(env_i.robot.data.root_link_quat_w)
                prev_arm_cmd = torch.where(
                    self.locomotion_policy.arm_cmd_init[:, None],
                    self.locomotion_policy.last_arm_cmd,
                    default_q[12:][None, :].expand(env_i.num_envs, -1),
                ).clone()
                move_action, move_info = self.locomotion_policy.act(
                    public_obs=public_obs, root_xy=root_xy, root_yaw=root_yaw,
                    target_xy=env_i._plan_move_target_xy, target_yaw=env_i._plan_move_target_yaw,
                    default_joint_pos=default_q, joint_limits=limits, active_mask=in_move,
                )
                # Command-based arm slew limiter in Subphase 0B (prevents 100 Hz gravity-sag ratchet on 21.47 kg calibrated PiPER!)
                if self.locomotion_policy.run_in_bridge is not None and not args.no_arm_fix:
                    in_br = in_move & (self.locomotion_policy.subphase == 1)
                    if bool(in_br.any()):
                        b_idx_used = (self.locomotion_policy.bridge_idx - 1).clamp(0, 200)
                        idx_cmd = ((b_idx_used // 2) * 2 + 2).clamp(max=200)
                        des_arm = self.locomotion_policy.bridge_ref_arm_q[idx_cmd]
                        max_arm_step = self.locomotion_policy.cfg.arm_rate_limit_rad_s * self.locomotion_policy.dt_s
                        b_arm = (
                            prev_arm_cmd + (des_arm - prev_arm_cmd).clamp(-max_arm_step, max_arm_step)
                        ).clamp(limits[12:, 0], limits[12:, 1])
                        self.locomotion_policy.last_arm_cmd = torch.where(
                            in_br[:, None], b_arm.detach(), self.locomotion_policy.last_arm_cmd
                        )
                        b_arm_norm = (
                            2.0 * (b_arm - limits[12:, 0]) / (limits[12:, 1] - limits[12:, 0]) - 1.0
                        ).clamp(-1.0, 1.0)
                        move_action = move_action.clone()
                        move_action[:, 12:] = torch.where(in_br[:, None], b_arm_norm, move_action[:, 12:])
                walk_tick = env_i._sm_residual_controller.reference_controller.teacher.walk.tick
                walk_even = (walk_tick % 2) == 0
                handoff_mask = in_move & ((move_info["settled_ready"] & walk_even) | move_info["timed_out"])
                if bool(handoff_mask.any()):
                    handoff_ids = torch.where(handoff_mask)[0]
                    env_i.trigger_handoff(
                        handoff_ids,
                        arrived=move_info["settled_ready"][handoff_ids],
                        timed_out=move_info["timed_out"][handoff_ids] & ~move_info["settled_ready"][handoff_ids],
                        pos_err_m=move_info["pos_err_m"][handoff_ids],
                        yaw_err_rad=move_info["yaw_err_rad"][handoff_ids],
                        horiz_speed_mps=move_info["horiz_speed_mps"][handoff_ids],
                    )
                    if self.shadow_warmup_walk and self.locomotion_policy.run_in_bridge is not None:
                        walk_mod = env_i._sm_residual_controller.reference_controller.teacher.walk
                        walk_mod.last_raw[handoff_ids] = self._shadow_walk_raw[handoff_ids]

            in_jump = env_i.phase_mode == PHASE_JUMP_SPIKE
            if not bool(in_jump.any()):
                return move_action, None

            jump_clock_s = env_i.current_jump_clock_s()
            jump_obs = make_clock_aligned_jump_obs(
                public_obs, jump_clock_s, env_i.phase_mode, goal_time_s=env_i.goal_time_s
            )
            pre_launch_jump = in_jump & (~env_i.launch_done) & (~env_i.observed_airborne)
            if bool(pre_launch_jump.any()):
                jump_obs[pre_launch_jump, 770:775] = torch.tensor(
                    [1.0, 0.0, 0.0, 0.0, 0.0], device=jump_obs.device, dtype=jump_obs.dtype
                )
            rg = recovery_gate(env_i.rally, jump_obs, mode=self.recovery_gate_mode).reshape(-1, 1)
            rg = torch.where(in_jump[:, None], rg, torch.zeros_like(rg))
            clock_offset = torch.where(
                in_jump,
                env_i.handoff_step.float() * env_i.step_dt - env_i._plan_t_handoff_init,
                torch.zeros_like(env_i._plan_t_handoff_init),
            )
            local_release_time = env_i.rally.release_time - clock_offset
            residual = (
                self.frozen_actor._gated_distribution(jump_obs, rg, release_time=local_release_time)
                .loc.clamp(-1.0, 1.0)
            )
            residual = torch.where(in_jump[:, None], residual, torch.zeros_like(residual))

            push_pack = None
            if hw_unlocked:
                if use_directed_jump:
                    dj_cfg = dict(meta_dir)
                    kp_l, kd_l, cf_l, leg_res_delta, _ = compute_directed_oblique_push_and_steer(
                        rc, jump_clock_s, dj_cfg,
                        active_mask=in_jump,
                        extra_back_shift_m=env_i._plan_delta_xy[:, 0],
                    )
                    if bool((leg_res_delta != 0.0).any()):
                        residual = residual.clone()
                        residual[:, :12] = (residual[:, :12] + leg_res_delta).clamp(-1.0, 1.0)
                else:
                    kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                        rc, jump_clock_s, active_mask=in_jump,
                        dz_thr_m=dz_thr, dz_span_m=dz_span,
                        base_calf_nm=base_calf_nm, max_calf_nm=calf_nm,
                        base_kp=25.0, max_kp=push_kp, base_kd=0.50, min_kd=push_kd,
                        push_lo=push_lo, push_hi=push_hi,
                        extra_back_shift_m=env_i._plan_delta_xy[:, 0],
                    )
                kd_l = apply_causal_posthit_landing_settle_kd(
                    kd_l, jump_obs, jump_clock_s, rg, local_release_time, meta_c, active_mask=in_jump, rc=rc,
                )
                residual, kp_l, kd_l, cf_l = apply_2147_com_rebalance(
                    rc, jump_clock_s, residual, kp_l, kd_l, cf_l, meta_c, active_mask=in_jump,
                )
                push_pack = (kp_l, kd_l, cf_l)

            jump_action = env_i._sm_residual_controller.apply_residual(
                {"policy": jump_obs}, residual, default_q, limits
            ).detach()
            return torch.where(in_jump[:, None], jump_action, move_action), push_pack

    controller = DirectedJumpMoveController(
        locomotion_policy=locomotion_policy,
        frozen_actor=exec_actor,
        frozen_guard=frozen_guard,
        recovery_gate_mode=rec_mode,
        shadow_warmup_walk=True,
    )

    env._episode_has_stepped.zero_()
    env.episode_index.fill_(-1)
    controller.reset()
    t0 = time.perf_counter()
    obs, _ = wrapper.reset()

    ep0_active = torch.ones(total_lanes, dtype=torch.bool, device=device)
    peak_ht_tau = torch.zeros(total_lanes, device=device)
    peak_calf_tau = torch.zeros(total_lanes, device=device)
    peak_arm_ratio = torch.zeros(total_lanes, device=device)
    peak_base_z = torch.zeros(total_lanes, device=device)
    peak_racket_z = torch.zeros(total_lanes, device=device)
    apex_x = torch.zeros(total_lanes, device=device)
    apex_y = torch.zeros(total_lanes, device=device)
    bms_guard = Go2BMS69SoCGuard(total_lanes, act_state["leg_ids"], device, dt_s=0.01)

    s2r_mask = torch.zeros(total_lanes, dtype=torch.bool, device=device)
    _off = 0
    for _g in groups:
        if _g.get("sim2real_69soc"):
            s2r_mask[_off : _off + len(_g["cases"])] = True
        _off += len(_g["cases"])
    s2r_gen = torch.Generator(device=device).manual_seed(args.seed + 999)

    cursor = len(env.rally_records)
    first_rec: dict[int, dict[str, Any]] = {}

    log_line(
        f"[STEP 18B DIRECTED-JUMP 16 kHz E2E SUITE] ckpt={args.policy_ckpt.name} | directed_jump={use_directed_jump} "
        f"| anchor_x={anchor_x:+.3f}m | lanes={total_lanes} | groups={[g['name'] for g in groups]}"
    )

    with torch.inference_mode():
        p_obs = obs["policy"]
        for tick in range(max_ticks):
            obs_ctrl = p_obs
            if bool(s2r_mask.any()):
                obs_ctrl = p_obs.clone()
                ns_n = int(s2r_mask.sum().item())
                obs_ctrl[s2r_mask, 0:3] += torch.randn((ns_n, 3), generator=s2r_gen, device=device) * 0.025
                obs_ctrl[s2r_mask, 3:6] += torch.randn((ns_n, 3), generator=s2r_gen, device=device) * 0.020
                obs_ctrl[s2r_mask, 6:9] += torch.randn((ns_n, 3), generator=s2r_gen, device=device) * 0.008
                obs_ctrl[s2r_mask, 9:21] += torch.randn((ns_n, 12), generator=s2r_gen, device=device) * 0.004
                obs_ctrl[s2r_mask, 27:39] += torch.randn((ns_n, 12), generator=s2r_gen, device=device) * 0.04
                bp = (obs_ctrl[s2r_mask, 67:68] > 0.5).float()
                obs_ctrl[s2r_mask, 61:64] += torch.randn((ns_n, 3), generator=s2r_gen, device=device) * 0.010 * bp
                obs_ctrl[s2r_mask, 64:67] += torch.randn((ns_n, 3), generator=s2r_gen, device=device) * 0.10 * bp

            act, push_pack = controller.compute_action_and_push(env, obs_ctrl)
            if push_pack is not None:
                kp_l, kd_l, cf_l = push_pack
                cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=base_calf_nm)
                if bool(s2r_mask.any()):
                    s2r_kp = s2r_mask[:, None] if kp_l.ndim == 2 else s2r_mask
                    s2r_kd = s2r_mask[:, None] if kd_l.ndim == 2 else s2r_mask
                    kp_l = torch.where(s2r_kp, kp_l * 0.95, kp_l)
                    kd_l = torch.where(s2r_kd, kd_l * 1.05, kd_l)
                    s2r_cf = s2r_mask[:, None] if cf_l.ndim == 2 else s2r_mask
                    cf_l = torch.where(s2r_cf, cf_l * 0.95, cf_l)
                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

            obs_n, _, _, _ = wrapper.step(act)
            p_obs = obs_n["policy"]

            m0 = ep0_active & (env.phase_mode == PHASE_JUMP_SPIKE)
            if bool(m0.any()):
                d = env.robot.data
                tau = d.applied_torque
                bms_guard.update(tau, active_mask=m0)
                peak_ht_tau = torch.where(m0, torch.maximum(peak_ht_tau, tau[:, ht_idx].abs().amax(dim=1)), peak_ht_tau)
                peak_calf_tau = torch.where(m0, torch.maximum(peak_calf_tau, tau[:, cf_idx].abs().amax(dim=1)), peak_calf_tau)
                peak_arm_ratio = torch.where(m0, torch.maximum(peak_arm_ratio, (tau[:, arm_ids].abs() / piper_lim_t[None, :]).amax(dim=1)), peak_arm_ratio)
                root_loc = d.root_link_pos_w - env.scene.env_origins
                new_hi = m0 & (root_loc[:, 2] > peak_base_z)
                apex_x = torch.where(new_hi, root_loc[:, 0], apex_x)
                apex_y = torch.where(new_hi, root_loc[:, 1], apex_y)
                peak_base_z = torch.where(m0, torch.maximum(peak_base_z, root_loc[:, 2]), peak_base_z)
                peak_racket_z = torch.where(m0, torch.maximum(peak_racket_z, d.body_link_pos_w[:, env.racket_body_id, 2]), peak_racket_z)

            for rec in env.rally_records[cursor:]:
                ln = int(rec["env_id"])
                if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                    first_rec[ln] = rec
                    ep0_active[ln] = False
            cursor = len(env.rally_records)

            if (tick + 1) % 100 == 0:
                n_jump = int((env.phase_mode == PHASE_JUMP_SPIKE).sum().item())
                n_arr = int(env.move_arrived.sum().item())
                n_bg = int((env.body_ground_seen & ep0_active).sum().item())
                n_q = int(((env.rally.legal_initial_contact & env.rally.string_hit & env.rally.airborne_string_hit) & ep0_active).sum().item())
                log_line(
                    f"  .. tick={tick+1:4d}/{max_ticks} ({time.perf_counter()-t0:6.1f}s) "
                    f"done={len(first_rec):3d}/{total_lanes} jump={n_jump:3d} arr={n_arr:3d} "
                    f"qstr_live={n_q:3d} bg_live={n_bg:2d}"
                )
            if len(first_rec) == total_lanes:
                break

    dt = time.perf_counter() - t0
    if len(first_rec) != total_lanes:
        raise RuntimeError(f"Only {len(first_rec)}/{total_lanes} lanes completed in {max_ticks} ticks")

    apex_x_np = apex_x.cpu().numpy()
    apex_y_np = apex_y.cpu().numpy()

    out_summary: dict[str, Any] = {
        "policy_ckpt": str(args.policy_ckpt.resolve()),
        "locomotion_ckpt": str(args.locomotion_ckpt.resolve()),
        "run_in_bridge_ckpt": str(args.run_in_bridge_ckpt.resolve()),
        "directed_oblique_jump": use_directed_jump,
        "bridge_anchor_x": anchor_x,
        "v33d_disk_sha256": sha256_file(CHAMPION_CHECKPOINT),
        "panel_identity": f128_identity,
        "total_wall_s": round(dt, 1),
        "groups": {},
    }
    detailed: dict[str, Any] = dict(out_summary, groups={})

    offset = 0
    for g in groups:
        glen = len(g["cases"])
        sl = slice(offset, offset + glen)
        g_recs = {i: first_rec[offset + i] for i in range(glen)}
        offset += glen
        gs = summarize_records(
            g["name"], g_recs, scoring_protocol_rel, scoring_protocol_str, dt,
            score_terminal_episode=score_terminal_episode,
        )
        scored_r = [score_terminal_episode(g_recs[i], scoring_protocol_rel) for i in range(glen)]
        scored_s = [score_terminal_episode(g_recs[i], scoring_protocol_str) for i in range(glen)]
        gs["regime_breakdown"] = regime_breakdown(g["cases"], g_recs, scored_r, scored_s, apex_x_np[sl], apex_y_np[sl])
        hw_tel = {
            "peak_hip_thigh_tau_nm": round(float(peak_ht_tau[sl].max()), 2),
            "p95_hip_thigh_tau_nm": round(float(torch.quantile(peak_ht_tau[sl], 0.95)), 2),
            "peak_calf_tau_nm": round(float(peak_calf_tau[sl].max()), 2),
            "p95_calf_tau_nm": round(float(torch.quantile(peak_calf_tau[sl], 0.95)), 2),
            "peak_piper_tau_ratio": round(float(peak_arm_ratio[sl].max()), 3),
            "p95_piper_tau_ratio": round(float(torch.quantile(peak_arm_ratio[sl], 0.95)), 3),
            "median_apex_base_z_m": round(float(peak_base_z[sl].median()), 3),
            "median_apex_x_m": round(float(apex_x[sl].median()), 3),
            "median_apex_y_m": round(float(apex_y[sl].median()), 3),
            "median_racket_z_m": round(float(peak_racket_z[sl].median()), 3),
            **bms_guard.summary_dict(sl),
        }
        gs["hardware_telemetry"] = hw_tel
        detailed["groups"][g["name"]] = gs
        out_summary["groups"][g["name"]] = {k: v for k, v in gs.items() if k != "episodes_detail"}
        log_line(
            f"[{g['name']:36s}] arr={gs['move_arrived']:3d}/{glen} (fall={gs['move_falls']}, to={gs['move_timed_out']}) "
            f"| qstr={gs['qstr']:3d} b_rel={gs['b_rel']:3d} b_str={gs['b_str']:3d} loob={gs['loob']:2d} woob={gs['woob']:2d} "
            f"| REL_c5={gs['rel_c5']:3d}/{glen} ({gs['rel_c5_pct']:5.2f}%) [PA={gs['pa_rel_c5']}/64 PB={gs['pb_rel_c5']}/64] "
            f"| STR_c5={gs['str_c5']:3d}/{glen} ({gs['str_c5_pct']:5.2f}%) "
            f"| rnet={gs['rnet']} bg={gs['bg']}(q={gs['bg_q']}) BMS={hw_tel['bms_69soc_safe_count']}/{glen}({hw_tel['peak_sum12_tau_nm']}Nm)"
        )

    post_audit = frozen_guard.verify(raise_on_mutation=True)
    out_summary["frozen_weight_audit"] = post_audit.to_dict()
    (args.output / "summary.json").write_text(json.dumps(out_summary, indent=2) + "\n")
    (args.output / "detailed_results.json").write_text(json.dumps(detailed, indent=2) + "\n")
    log_line(f"[STEP 18B DONE in {dt:.1f}s | saved={args.output / 'summary.json'}]")
    os._exit(0)


if __name__ == "__main__":
    main()
