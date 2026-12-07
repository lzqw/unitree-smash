#!/usr/bin/env python3
"""Step 8: Full Official Exact 16 kHz (62.5 us) End-to-End Blind Verification Suite
for Chaos-Free Move (loco_ppo_v2_polish) -> Closed-Loop RunInBridge (run_in_bridge_v2_polish)
-> Real 20.71 kg Go2 45.4 Nm High-Jump Smash + Co-Adapted Recovery!

Runs 100% END-TO-END from t = 0.00 s (ZERO snapshots, ZERO teleportation, ZERO chaotic
0.00-2.00 s Go2WalkTransfer!) at EXACT official 16 kHz (dt = 6.25e-5 s, validate_sweep_contract
passed) using unmodified official score_terminal_episode (REL_c5 & STR_c5) across:
  1. official_fixed128_bridge_45nm   (128 FIXED128, start=(0,0,0), RunInBridge replaces chaotic walk)
  2. small_range_robot_f128          (128 FIXED128, exact seed 882072+202, ±0.55m / ±30°)
  3. shifted_ball_and_robot_f128     (128 FIXED128, exact seeds 303/404, shifted ball + displaced robot)
  4. perturbation_stress_f128        (128 FIXED128, harsh ±0.50m/±30° + ±0.08 rad leg & ±0.06 rad arm noise)
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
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
            "official_fixed128_bridge_45nm",
            "small_range_robot_f128",
            "shifted_ball_and_robot_f128",
            "perturbation_stress_f128",
            "sim2real_69soc_friction_f128",
        ],
    )
    parser.add_argument("--hw-unlocked", type=int, default=None, help="Override metadata hw_unlocked (0 or 1)")
    parser.add_argument("--push-kp", type=float, default=None)
    parser.add_argument("--push-kd", type=float, default=None)
    parser.add_argument("--bridge-anchor-x", type=float, default=None)
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--episode-length-s", type=float, default=15.0)
    parser.add_argument("--physics-device", default="cuda:0")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_independent_panel import fixed128_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import resolve_contract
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

    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy
    from clean_highjump_controller import (
        CausalHighZGatedDualActor,
        Go2BMS69SoCGuard,
        compute_causal_height_adaptive_push,
        configure_env_actuators,
        update_leg_pd_and_calf_effort,
    )
    from move_and_jumpspike_env import (
        PHASE_JUMP_SPIKE,
        PHASE_MOVE,
        TwoStageMoveAndJumpSpikeController,
        build_move_and_jumpspike_env_class,
        shift_cases_xy,
    )
    from takeoff_planner import OptimalTakeoffPlanner, TakeoffPlan

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

    trained = torch.load(args.policy_ckpt, map_location="cpu", weights_only=False)
    meta_c = (
        trained.get("metadata", {}).get("causal_highz_dual")
        or trained.get("metadata", {}).get("t2_30nm_complete5")
        or trained.get("metadata", {}).get("t2_30nm_approach_opt")
        or trained.get("metadata", {}).get("bridge_45nm_coadapt")
        or {}
    )
    hw_unlocked = bool(meta_c.get("hw_unlocked", True)) if args.hw_unlocked is None else bool(args.hw_unlocked)
    causal_adapt = bool(meta_c.get("causal_height_adaptive", True))
    dz_thr = float(meta_c.get("dz_thr", 0.004))
    dz_span = float(meta_c.get("dz_span", 0.075))
    hip_thigh_nm = float(meta_c.get("hip_thigh_nm", 23.5))
    hip_thigh_vel = float(meta_c.get("hip_thigh_vel", 30.0))
    base_calf_nm = float(meta_c.get("base_calf_nm", 23.5))
    calf_nm = float(meta_c.get("calf_nm", 32.5))
    calf_vel = float(meta_c.get("calf_vel", 30.1))
    push_kp = float(meta_c.get("push_kp", 28.5)) if args.push_kp is None else float(args.push_kp)
    push_kd = float(meta_c.get("push_kd", 0.44)) if args.push_kd is None else float(args.push_kd)
    push_lo = float(meta_c.get("push_local_lo", 1.04))
    push_hi = float(meta_c.get("push_local_hi", 1.21))
    default_anc = 0.004 if "step11_bridge_v3" in str(args.run_in_bridge_ckpt) else float(meta_c.get("bridge_anchor_x", 0.014))
    anchor_x = default_anc if args.bridge_anchor_x is None else float(args.bridge_anchor_x)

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

    f128_cases, f128_identity = fixed128_cases(contract["protocol_sha256"], args.seed)
    assert len(f128_cases) == 128

    planner = OptimalTakeoffPlanner(
        t_handoff_init_s=2.00,
        align_yaw_to_zero=True,
        physics_config_path=exec_root / "configs/shuttle_physics_v2.json",
    )

    def make_shifted_plan(dx: float = 0.0, dy: float = 0.0) -> TakeoffPlan:
        p = planner.plan_from_shift(dx, dy, t_handoff_init_s=2.00)
        # Shift move_target_xy by anchor_x so RunInBridge's anchor_xy shifts cleanly by anchor_x!
        return TakeoffPlan(
            delta_x_m=p.delta_x_m,
            delta_y_m=p.delta_y_m,
            virtual_goal_xyz_m=p.virtual_goal_xyz_m,
            optimal_takeoff_xy_m=p.optimal_takeoff_xy_m,
            move_target_xy_m=(p.move_target_xy_m[0] + anchor_x, p.move_target_xy_m[1]),
            move_target_yaw_rad=p.move_target_yaw_rad,
            t_handoff_init_s=2.00,
            predicted_intercept_xyz_m=p.predicted_intercept_xyz_m,
            predicted_flight_time_s=p.predicted_flight_time_s,
        )

    groups: list[dict[str, Any]] = []
    for bname in args.benchmarks:
        if bname == "official_fixed128_bridge_45nm":
            plans = [make_shifted_plan(0.0, 0.0) for _ in range(128)]
            noise = zero_panel_reset_noise(128, args.seed)
            groups.append({"name": bname, "cases": f128_cases, "plans": plans, "noise": noise})
        elif bname == "small_range_robot_f128":
            plans = [make_shifted_plan(0.0, 0.0) for _ in range(128)]
            noise = make_small_range_reset_noise(
                128,
                seed=args.seed + 202,
                dx_range=(-0.55, 0.35),
                dy_range=(-0.55, 0.55),
                dyaw_deg_range=(-30.0, 30.0),
                center_xy=np.zeros((128, 2), dtype=np.float32),
            )
            groups.append({"name": bname, "cases": f128_cases, "plans": plans, "noise": noise})
        elif bname == "shifted_ball_and_robot_f128":
            ball_shifts = make_ball_shift_offsets(
                128,
                seed=args.seed + 303,
                ball_dx_range=(-0.30, 0.00),
                ball_dy_range=(-0.50, 0.50),
            )
            plans = [make_shifted_plan(float(dx), float(dy)) for dx, dy in ball_shifts]
            shifted_cases = shift_cases_xy(f128_cases, plans)
            noise = make_small_range_reset_noise(
                128,
                seed=args.seed + 404,
                dx_range=(-0.35, 0.25),
                dy_range=(-0.25, 0.25),
                dyaw_deg_range=(-25.0, 25.0),
                center_xy=np.zeros((128, 2), dtype=np.float32),
            )
            groups.append({"name": bname, "cases": shifted_cases, "plans": plans, "noise": noise})
        elif bname == "perturbation_stress_f128":
            plans = [make_shifted_plan(0.0, 0.0) for _ in range(128)]
            noise = make_small_range_reset_noise(
                128,
                seed=args.seed + 505,
                dx_range=(-0.50, 0.35),
                dy_range=(-0.50, 0.50),
                dyaw_deg_range=(-30.0, 30.0),
                center_xy=np.zeros((128, 2), dtype=np.float32),
            )
            rr = np.random.default_rng(args.seed + 506)
            noise["joint_position_rad"][:, :12] = rr.uniform(-0.08, 0.08, (128, 12)).astype(np.float32)
            noise["joint_position_rad"][:, 12:] = rr.uniform(-0.06, 0.06, (128, 6)).astype(np.float32)
            groups.append({"name": bname, "cases": f128_cases, "plans": plans, "noise": noise})
        elif bname == "sim2real_69soc_friction_f128":
            plans = [make_shifted_plan(0.0, 0.0) for _ in range(128)]
            noise = make_small_range_reset_noise(
                128,
                seed=args.seed + 606,
                dx_range=(-0.55, 0.35),
                dy_range=(-0.55, 0.55),
                dyaw_deg_range=(-30.0, 30.0),
                center_xy=np.zeros((128, 2), dtype=np.float32),
            )
            groups.append({"name": bname, "cases": f128_cases, "plans": plans, "noise": noise, "sim2real_69soc": True})
        else:
            raise ValueError(f"Unknown benchmark: {bname}")

    all_cases = [c for g in groups for c in g["cases"]]
    all_plans = [p for g in groups for p in g["plans"]]
    all_noise = concat_reset_noises([g["noise"] for g in groups])
    total_lanes = len(all_cases)

    cfg = make_task_cfg(total_lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5  # EXACT official 16 kHz!
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = float(args.episode_length_s)
    cfg.seed = int(args.seed)
    cfg.sim.device = args.physics_device
    validate_sweep_contract(cfg, run_contract, None)
    max_ticks = int(round(cfg.episode_length_s / 0.01)) + 10

    MoveAndJumpSpikeEnv = build_move_and_jumpspike_env_class()
    env = MoveAndJumpSpikeEnv(
        cfg,
        cases=all_cases,
        reset_noise=all_noise,
        takeoff_plans=all_plans,
        skip_move_phase=False,
        jump_episode_length_s=8.0,
        goal_anchor_on_handoff=False,
        reset_history_on_handoff=False,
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
    pre_audit = frozen_guard.verify(raise_on_mutation=True)
    frozen_guard_hz = None
    exec_actor = actor
    if "actor_highz_specialist" in trained:
        actor_hz, _ = load_ppo_initialized_actor(source_path, device)
        actor_hz.load_state_dict(trained["actor_highz_specialist"], strict=True)
        if policy_execution.get("arm_preparation_seconds") is not None:
            actor_hz.configure_approach_gate(policy_execution["arm_preparation_seconds"])
        actor_hz.eval()
        frozen_guard_hz = FrozenJumpSpikeGuard(actor_hz, args.policy_ckpt)
        frozen_guard_hz.verify(raise_on_mutation=True)
        exec_actor = CausalHighZGatedDualActor(
            actor, actor_hz, env,
            dz_gate_lo=float(meta_c.get("dz_gate_lo", dz_thr)),
            dz_gate_span=float(meta_c.get("dz_gate_span", 0.010)),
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
        total_lanes,
        device,
        cfg=loco_cfg,
        locomotion_checkpoint=args.locomotion_ckpt,
        run_in_bridge_checkpoint=args.run_in_bridge_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json",
        execution_root=exec_root,
    )
    env._on_reset_callback = locomotion_policy.reset
    controller = TwoStageMoveAndJumpSpikeController(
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
    rc = env._sm_residual_controller.reference_controller

    log_line(
        f"[STEP 8 EXACT 16 kHz END-TO-END SUITE] ckpt={args.policy_ckpt.name} | hw_unlocked={hw_unlocked} "
        f"| push_kp={push_kp:.1f} push_kd={push_kd:.2f} anchor_x={anchor_x:+.3f}m | lanes={total_lanes} "
        f"| groups={[g['name'] for g in groups]}"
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
            act = controller.compute_action(env, obs_ctrl)

            # Phase-scheduled Go2 SDK LowCmd: unlock real calf torque & push Kp ONLY during takeoff push-off in Phase 1!
            in_jump = env.phase_mode == PHASE_JUMP_SPIKE
            if hw_unlocked and bool(in_jump.any()):
                j_clock = env.current_jump_clock_s()
                if causal_adapt:
                    kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
                        rc, j_clock, active_mask=in_jump,
                        dz_thr_m=dz_thr, dz_span_m=dz_span,
                        base_calf_nm=base_calf_nm, max_calf_nm=calf_nm,
                        base_kp=25.0, max_kp=push_kp, base_kd=0.50, min_kd=push_kd,
                        push_lo=push_lo, push_hi=push_hi,
                        extra_back_shift_m=env._plan_delta_xy[:, 0],
                        min_active_calf_nm=meta_c.get("min_active_calf_nm"),
                        min_active_kp=meta_c.get("min_active_kp"),
                        gate_span_m=float(meta_c.get("dz_gate_span", 0.010)),
                    )
                else:
                    ev_t = torch.where(rc.planned, rc.event_time, torch.full((total_lanes,), 2.75, device=device))
                    local = (j_clock - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t - 2.75)) * rc.parameters[:, 4]
                    in_push = in_jump & (local >= push_lo) & (local <= push_hi)
                    kp_l = torch.where(in_push, torch.full((total_lanes,), push_kp, device=device), torch.full((total_lanes,), 25.0, device=device))
                    kd_l = torch.where(in_push, torch.full((total_lanes,), push_kd, device=device), torch.full((total_lanes,), 0.50, device=device))
                    cf_l = torch.where(in_push, torch.full((total_lanes,), calf_nm, device=device), torch.full((total_lanes,), base_calf_nm, device=device))
                cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=base_calf_nm)
                if bool(s2r_mask.any()):
                    kp_l = torch.where(s2r_mask, kp_l * 0.95, kp_l)
                    kd_l = torch.where(s2r_mask, kd_l * 1.05, kd_l)
                    cf_l = torch.where(s2r_mask, cf_l * 0.95, cf_l)
                update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)

            obs_n, _, _, _ = wrapper.step(act)
            p_obs = obs_n["policy"]

            # Track episode-0 hardware telemetry in Phase 1
            m0 = ep0_active & (env.phase_mode == PHASE_JUMP_SPIKE)
            if bool(m0.any()):
                d = env.robot.data
                tau = d.applied_torque
                bms_guard.update(tau, active_mask=m0)
                peak_ht_tau = torch.where(m0, torch.maximum(peak_ht_tau, tau[:, ht_idx].abs().amax(dim=1)), peak_ht_tau)
                peak_calf_tau = torch.where(m0, torch.maximum(peak_calf_tau, tau[:, cf_idx].abs().amax(dim=1)), peak_calf_tau)
                peak_arm_ratio = torch.where(m0, torch.maximum(peak_arm_ratio, (tau[:, arm_ids].abs() / piper_lim_t[None, :]).amax(dim=1)), peak_arm_ratio)
                peak_base_z = torch.where(m0, torch.maximum(peak_base_z, d.root_link_pos_w[:, 2]), peak_base_z)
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

    out_summary: dict[str, Any] = {
        "policy_ckpt": str(args.policy_ckpt.resolve()),
        "locomotion_ckpt": str(args.locomotion_ckpt.resolve()),
        "run_in_bridge_ckpt": str(args.run_in_bridge_ckpt.resolve()),
        "hw_unlocked": hw_unlocked,
        "push_kp": push_kp,
        "push_kd": push_kd,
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
        hw_tel = {
            "peak_hip_thigh_tau_nm": round(float(peak_ht_tau[sl].max()), 2),
            "p95_hip_thigh_tau_nm": round(float(torch.quantile(peak_ht_tau[sl], 0.95)), 2),
            "peak_calf_tau_nm": round(float(peak_calf_tau[sl].max()), 2),
            "p95_calf_tau_nm": round(float(torch.quantile(peak_calf_tau[sl], 0.95)), 2),
            "peak_piper_tau_ratio": round(float(peak_arm_ratio[sl].max()), 3),
            "p95_piper_tau_ratio": round(float(torch.quantile(peak_arm_ratio[sl], 0.95)), 3),
            "median_apex_base_z_m": round(float(peak_base_z[sl].median()), 3),
            "p95_apex_base_z_m": round(float(torch.quantile(peak_base_z[sl], 0.95)), 3),
            "median_racket_z_m": round(float(peak_racket_z[sl].median()), 3),
            **bms_guard.summary_dict(sl),
        }
        gs["hardware_telemetry"] = hw_tel
        detailed["groups"][g["name"]] = gs
        out_summary["groups"][g["name"]] = {k: v for k, v in gs.items() if k != "episodes_detail"}
        log_line(
            f"[{g['name']:30s}] arr={gs['move_arrived']:3d}/{glen} (fall={gs['move_falls']}, to={gs['move_timed_out']}) "
            f"t_mv={gs['mean_move_duration_s']:.2f}s err={gs['mean_handoff_pos_err_cm']:4.1f}cm/{gs['mean_handoff_yaw_err_deg']:4.1f}deg "
            f"| qstr={gs['qstr']:3d} b_rel={gs['b_rel']:3d} b_str={gs['b_str']:3d} bnet={gs['bnet']:2d} loob={gs['loob']:2d} woob={gs['woob']:2d} "
            f"| REL_c5={gs['rel_c5']:3d}/{glen} ({gs['rel_c5_pct']:5.2f}%) [PA={gs['pa_rel_c5']}/64 PB={gs['pb_rel_c5']}/64] "
            f"| STR_c5={gs['str_c5']:3d}/{glen} ({gs['str_c5_pct']:5.2f}%) "
            f"| rnet={gs['rnet']} bg={gs['bg']} bg_q={gs['bg_q']} num_fail={gs['numerical_failures']} "
            f"| z={hw_tel['median_apex_base_z_m']:.3f}m rkt={hw_tel['median_racket_z_m']:.3f}m tau={hw_tel['peak_hip_thigh_tau_nm']:.1f}/{hw_tel['peak_calf_tau_nm']:.1f}Nm arm={hw_tel['peak_piper_tau_ratio']:.2f}x"
        )

    post_audit = frozen_guard.verify(raise_on_mutation=True)
    out_summary["frozen_weight_audit"] = post_audit.to_dict()
    if frozen_guard_hz is not None:
        out_summary["frozen_highz_specialist_audit"] = frozen_guard_hz.verify(raise_on_mutation=True).to_dict()
    (args.output / "summary.json").write_text(json.dumps(out_summary, indent=2) + "\n")
    (args.output / "detailed_results.json").write_text(json.dumps(detailed, indent=2) + "\n")
    log_line(f"[STEP 8 DONE in {dt:.1f}s | saved={args.output / 'summary.json'}]")
    os._exit(0)


if __name__ == "__main__":
    main()
