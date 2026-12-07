#!/usr/bin/env python3
"""Step 6: Full Official Exact 16 kHz (62.5 us) End-to-End Blind Verification Suite.

Evaluates our Clean Chaos-Free Move-to-Takeoff (loco_ppo_v2_polish) -> 45.4 Nm
Standing High-Jump Smash (Clean3HeadResidualActorCritic) -> Dynamic Stepping Recovery
pipeline at EXACT official 16 kHz (dt = 6.25e-5 s, validate_sweep_contract passed)
using unmodified official score_terminal_episode (REL_c5 & STR_c5) across ALL FOUR
blind benchmarks in a single packed parallel GPU PhysX run (or selectable subsets):

  1. official_fixed128_clean        (128 official FIXED128, start=(0,0,0), moves to takeoff inside 0-2.0s prep)
  2. small_range_robot_f128         (128 official FIXED128, exact seed 882072+202, dx∈[-0.55,0.35], dy∈[-0.55,0.55], ±30°)
  3. shifted_ball_and_robot_f128    (128 official FIXED128, exact seeds 303/404, ball shift + displaced robot)
  4. perturbation_stress_f128       (128 official FIXED128, harsh ±0.50m/±30° + ±0.08 rad leg & ±0.06 rad arm joint noise)

Also audits full real-hardware telemetry (Unitree Go2 [23.7, 23.7, 45.4] Nm,
AgileX PiPER [30, 32, 25, 12, 12, 8] Nm, apex base_z, racket_z, pitch) and
verifies original champion V33d weights on disk remain 100% bitwise untouched.
"""
from __future__ import annotations

import argparse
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
    parser.add_argument("--policy-ckpt", type=Path, required=True, help="Trained clean_16khz_best.pt checkpoint")
    parser.add_argument(
        "--locomotion-ckpt",
        type=Path,
        default=MOVE_ROOT / "runs/loco_ppo_v2_polish/basic_locomotion_best.pt",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=[
            "official_fixed128_clean",
            "small_range_robot_f128",
            "shifted_ball_and_robot_f128",
            "perturbation_stress_f128",
        ],
    )
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--episode-length-s", type=float, default=14.0)
    parser.add_argument("--jump-episode-length-s", type=float, default=8.0)
    parser.add_argument("--physics-device", default="cuda:0")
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
    assert str(REC_ROOT) in inspect.getfile(load_ppo_initialized_actor), (
        f"Wrong quadsmash imported: {inspect.getfile(load_ppo_initialized_actor)}"
    )

    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from clean_highjump_controller import (
        CleanHighJumpParams,
        CleanStandingHighJumpLegs,
        configure_env_actuators,
        decode_norm_to_q,
        encode_q_to_norm,
        update_leg_pd_gains,
    )
    from clean_residual_policy import (
        OBS_DIM,
        Clean3HeadResidualActorCritic,
        build_phase_gates,
        extract_causal_obs90,
    )
    from move_and_jumpspike_env import (
        PHASE_JUMP_SPIKE,
        PHASE_MOVE,
        build_move_and_jumpspike_env_class,
        make_clock_aligned_jump_obs,
        shift_cases_xy,
    )
    from takeoff_planner import TakeoffPlan

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()

    # Load trained Step 5D checkpoint & extract calibrated CleanHighJumpParams
    ckpt = torch.load(args.policy_ckpt, map_location="cpu", weights_only=False)
    hj_p = CleanHighJumpParams(**ckpt.get("hj_params", {}))
    J_HANDOFF_INIT = 1.95  # Matches Step 5D J_CLOCK_START=1.95 -> ball launches 0.05s later at j_clock=2.00s!

    trained_v33d = torch.load(CHAMPION_CHECKPOINT, map_location="cpu", weights_only=False)
    source_path = Path(trained_v33d["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    scoring_protocol_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=run_contract["relaxed_scoring"])
    scoring_protocol_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)
    policy_execution = resolve_contract(trained_v33d)[0]
    rec_mode = policy_execution["recovery_gate"]

    f128_cases, f128_identity = fixed128_cases(contract["protocol_sha256"], args.seed)
    assert len(f128_cases) == 128

    def make_clean_plan(dx: float = 0.0, dy: float = 0.0) -> TakeoffPlan:
        tx = float(hj_p.takeoff_x_m + dx)
        ty = float(hj_p.takeoff_y_m + dy)
        return TakeoffPlan(
            delta_x_m=float(dx),
            delta_y_m=float(dy),
            virtual_goal_xyz_m=(1.10 + float(dx), 0.0 + float(dy), 1.80),
            optimal_takeoff_xy_m=(tx, ty),
            move_target_xy_m=(tx, ty),
            move_target_yaw_rad=0.0,
            t_handoff_init_s=J_HANDOFF_INIT,
        )

    groups: list[dict[str, Any]] = []
    for bname in args.benchmarks:
        if bname == "official_fixed128_clean":
            plans = [make_clean_plan(0.0, 0.0) for _ in range(128)]
            noise = zero_panel_reset_noise(128, args.seed)
            groups.append({"name": bname, "cases": f128_cases, "plans": plans, "noise": noise})
        elif bname == "small_range_robot_f128":
            plans = [make_clean_plan(0.0, 0.0) for _ in range(128)]
            centers = np.array([p.move_target_xy_m for p in plans], dtype=np.float32)
            noise = make_small_range_reset_noise(
                128,
                seed=args.seed + 202,
                dx_range=(-0.55, 0.35),
                dy_range=(-0.55, 0.55),
                dyaw_deg_range=(-30.0, 30.0),
                center_xy=centers,
            )
            groups.append({"name": bname, "cases": f128_cases, "plans": plans, "noise": noise})
        elif bname == "shifted_ball_and_robot_f128":
            ball_shifts = make_ball_shift_offsets(
                128,
                seed=args.seed + 303,
                ball_dx_range=(-0.30, 0.00),
                ball_dy_range=(-0.50, 0.50),
            )
            plans = [make_clean_plan(float(dx), float(dy)) for dx, dy in ball_shifts]
            shifted_cases = shift_cases_xy(f128_cases, plans)
            nom_center = np.tile(np.array([hj_p.takeoff_x_m, hj_p.takeoff_y_m], dtype=np.float32), (128, 1))
            noise = make_small_range_reset_noise(
                128,
                seed=args.seed + 404,
                dx_range=(-0.35, 0.25),
                dy_range=(-0.25, 0.25),
                dyaw_deg_range=(-25.0, 25.0),
                center_xy=nom_center,
            )
            groups.append({"name": bname, "cases": shifted_cases, "plans": plans, "noise": noise})
        elif bname == "perturbation_stress_f128":
            plans = [make_clean_plan(0.0, 0.0) for _ in range(128)]
            centers = np.array([p.move_target_xy_m for p in plans], dtype=np.float32)
            noise = make_small_range_reset_noise(
                128,
                seed=args.seed + 505,
                dx_range=(-0.50, 0.35),
                dy_range=(-0.50, 0.50),
                dyaw_deg_range=(-30.0, 30.0),
                center_xy=centers,
            )
            rr = np.random.default_rng(args.seed + 506)
            noise["joint_position_rad"][:, :12] = rr.uniform(-0.08, 0.08, (128, 12)).astype(np.float32)
            noise["joint_position_rad"][:, 12:] = rr.uniform(-0.06, 0.06, (128, 6)).astype(np.float32)
            groups.append({"name": bname, "cases": f128_cases, "plans": plans, "noise": noise})
        else:
            raise ValueError(f"Unknown benchmark: {bname}")

    all_cases = [c for g in groups for c in g["cases"]]
    all_plans = [p for g in groups for p in g["plans"]]
    all_noise = concat_reset_noises([g["noise"] for g in groups])
    total_lanes = len(all_cases)

    cfg = make_task_cfg(total_lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5  # EXACT 16 kHz official physics!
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
        jump_episode_length_s=float(args.jump_episode_length_s),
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

    # Configure real 20.71 kg Unitree Go2 hardware actuators!
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.7, calf_nm=45.4,
        hip_thigh_vel=30.1, calf_vel=15.7, leg_kp=28.0, leg_kd=0.65,
    )

    # Load frozen V33d Approach base & verify untouched disk weights!
    v33d_actor, _ = load_ppo_initialized_actor(source_path, device)
    v33d_actor.load_state_dict(trained_v33d["actor"], strict=True)
    if policy_execution.get("arm_preparation_seconds") is not None:
        v33d_actor.configure_approach_gate(policy_execution["arm_preparation_seconds"])
    frozen_guard = FrozenJumpSpikeGuard(v33d_actor, CHAMPION_CHECKPOINT)
    pre_audit = frozen_guard.verify(raise_on_mutation=True)
    v33d_actor.eval()

    # Load trained 3-head causal residual policy
    policy = Clean3HeadResidualActorCritic(
        obs_dim=OBS_DIM,
        takeoff_scale_rad=0.28,
        approach_leg_scale_rad=0.24,
        approach_arm_scale_rad=0.65,
        recovery_leg_scale_rad=0.28,
    ).to(device)
    policy.load_state_dict(ckpt["policy_state_dict"], strict=True)
    policy.eval()

    # Phase 0 locomotion policy (moves smoothly from ANY perturbed initial pose -> takeoff target + prejump arm!)
    loco_move = BasicLocomotionPolicy(
        total_lanes,
        device,
        cfg=BasicLocomotionConfig(
            kp_x=2.40, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52,
            kp_y=2.40, kd_y=0.25, vy_max=0.46,
            kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85,
            deadband_pos_m=0.015, deadband_yaw_rad=0.020,
            ramp_delay_s=0.04, ramp_duration_s=0.18,
            walk_actor_gain=1.0, thigh_offset_rad=0.0, calf_offset_rad=0.0,
            arm_prepose_mode="blend_near_target",
            arm_blend_radius_m=0.30,
            tol_pos_m=0.032, tol_yaw_rad=0.055, tol_vel_mps=0.10,
            settle_ticks=12, settle_leg_blend_alpha=0.0, move_timeout_s=5.5,
        ),
        locomotion_checkpoint=args.locomotion_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json",
        execution_root=exec_root,
    )
    # Phase 1 post-landing dynamic stepping balancer (same verified loco_v2_polish weights!)
    loco_rec = BasicLocomotionPolicy(
        total_lanes,
        device,
        cfg=BasicLocomotionConfig(
            kp_x=0.8, kd_x=0.4, vx_max_fwd=0.35, vx_max_bwd=0.35,
            kp_y=0.8, kd_y=0.4, vy_max=0.30, kp_yaw=1.2, kd_yaw=0.25, wz_max=0.50,
            deadband_pos_m=0.10, deadband_yaw_rad=0.10, ramp_delay_s=0.0, ramp_duration_s=0.05,
            walk_actor_gain=1.0, thigh_offset_rad=0.0, calf_offset_rad=0.0,
            arm_prepose_mode="neutral", settle_leg_blend_alpha=0.0,
        ),
        locomotion_checkpoint=args.locomotion_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json",
        execution_root=exec_root,
    )
    hj_legs = CleanStandingHighJumpLegs(total_lanes, device, hj_p)

    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    leg_lo, leg_hi = limits[:12, 0] + 0.02, limits[:12, 1] - 0.02
    arm_lo, arm_hi = limits[12:, 0] + 0.02, limits[12:, 1] - 0.02
    piper_lim_t = torch.tensor(PIPER_MAX_NM, device=device)
    hip_thigh_idx = torch.tensor(act_state["hip_thigh_ids"], device=device)
    calf_idx = torch.tensor(act_state["calf_ids"], device=device)
    arm_ids = env.joint_ids[12:]

    env._on_reset_callback = loco_move.reset
    env._episode_has_stepped.zero_()
    env.episode_index.fill_(-1)
    hj_legs.reset()
    loco_move.reset()
    loco_rec.reset()

    t0 = time.perf_counter()
    obs, _ = wrapper.reset()

    landed_tick = torch.full((total_lanes,), -1, dtype=torch.long, device=device)
    land_xy = torch.zeros((total_lanes, 2), device=device)
    prev_arm_q = env.robot.data.joint_pos[:, arm_ids].clone()

    # Per-lane hardware telemetry (for episode 0 only)
    ep0_active = torch.ones(total_lanes, dtype=torch.bool, device=device)
    peak_ht_tau = torch.zeros(total_lanes, device=device)
    peak_calf_tau = torch.zeros(total_lanes, device=device)
    peak_arm_ratio = torch.zeros(total_lanes, device=device)
    peak_base_z = torch.zeros(total_lanes, device=device)
    peak_racket_z = torch.zeros(total_lanes, device=device)
    peak_pitch_hit = torch.zeros(total_lanes, device=device)

    cursor = len(env.rally_records)
    first_rec: dict[int, dict[str, Any]] = {}
    log_line(
        f"[STEP 6 EXACT 16 kHz SUITE] policy={args.policy_ckpt.name} | total_lanes={total_lanes} "
        f"| groups={[g['name'] for g in groups]} | takeoff=({hj_p.takeoff_x_m:.3f},{hj_p.takeoff_y_m:.3f}) "
        f"| v33d_sha={pre_audit.full_actor_sha256_before[:16]}"
    )

    with torch.inference_mode():
        pub = obs["policy"].clone()
        for tick in range(max_ticks):
            in_move = env.phase_mode == PHASE_MOVE
            in_jump = env.phase_mode == PHASE_JUMP_SPIKE
            root_local = env.robot.data.root_link_pos_w - env.scene.env_origins
            root_yaw = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)

            # 1) Phase 0: Move-to-takeoff with loco_ppo_v2_polish
            move_act = torch.zeros((total_lanes, 18), device=device)
            if bool(in_move.any()):
                move_act, mv_info = loco_move.act(
                    public_obs=pub,
                    root_xy=root_local[:, :2],
                    root_yaw=root_yaw,
                    target_xy=env._plan_move_target_xy,
                    target_yaw=env._plan_move_target_yaw,
                    default_joint_pos=default_q,
                    joint_limits=limits,
                    active_mask=in_move,
                )
                # Ensure wall_time >= 1.95s before handoff so official event_order (contact >= 2.00s) holds natively!
                wall_t = env.episode_length_buf.float() * env.step_dt
                ready_now = in_move & (mv_info["arrived"] | mv_info["timed_out"]) & (wall_t >= 1.95 - 1e-6)
                if bool(ready_now.any()):
                    h_ids = torch.where(ready_now)[0]
                    env.trigger_handoff(
                        h_ids,
                        arrived=mv_info["arrived"][h_ids],
                        timed_out=mv_info["timed_out"][h_ids],
                        pos_err_m=mv_info["pos_err_m"][h_ids],
                        yaw_err_rad=mv_info["yaw_err_rad"][h_ids],
                        horiz_speed_mps=mv_info["horiz_speed_mps"][h_ids],
                    )
                    hj_legs.reset(h_ids)
                    landed_tick[h_ids] = -1
                    loco_rec.reset(h_ids)
                    prev_arm_q[h_ids] = env.robot.data.joint_pos[h_ids][:, arm_ids]
                    in_move = env.phase_mode == PHASE_MOVE
                    in_jump = env.phase_mode == PHASE_JUMP_SPIKE

            # 2) Phase 1: Clean 45.4 Nm Standing High-Jump + 3-Head Causal Residual + Dynamic Stepping Recovery
            kp_l = torch.full((total_lanes,), 28.0, device=device)
            kd_l = torch.full((total_lanes,), 0.65, device=device)
            final_act = move_act.clone()

            if bool(in_jump.any()):
                j_clock = env.current_jump_clock_s()
                j_obs = make_clock_aligned_jump_obs(pub, j_clock, env.phase_mode)
                # Keep pre-launch phase token cleanly at 0 during the 50ms settle before launch
                pre_launch = in_jump & (j_clock < 2.00 - 1e-6)
                if bool(pre_launch.any()):
                    j_obs[pre_launch, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device)

                rg = recovery_gate(env.rally, j_obs, mode=rec_mode).reshape(-1, 1)
                # Convert env.rally.release_time (wall time) -> local jump clock!
                handoff_wall_t = env.handoff_step.clamp_min(0).float() * env.step_dt
                local_rel_t = torch.where(
                    env.rally.released,
                    (env.rally.release_time - handoff_wall_t + env._plan_t_handoff_init).clamp_min(0.0),
                    torch.zeros(total_lanes, device=device),
                )
                v33d_res = v33d_actor._gated_distribution(j_obs, rg, release_time=local_rel_t).loc.clamp(-1.0, 1.0)
                arm_res = torch.zeros_like(v33d_res)
                arm_res[:, 12:] = v33d_res[:, 12:]
                g07_act = env._sm_residual_controller.apply_residual({"policy": j_obs}, arm_res, default_q, limits).detach().clone()

                rc = env._sm_residual_controller.reference_controller
                newly = in_jump & rc.planned & (~hj_legs.jump_triggered)
                if bool(newly.any()):
                    hj_legs.latch_plan(torch.where(newly)[0], rc.event_time, j_clock, rc.target_offset_world)

                q_leg, kp_j, kd_j, ph = hj_legs.compute(j_obs, j_clock, default_q, limits, released=None)
                q_base = decode_norm_to_q(g07_act, limits)
                q_base[:, :12] = q_leg

                # Detect touchdown -> 0.10s damped catch -> dynamic stepping loco_v2_polish!
                ft_cnt = (j_obs[:, 57:61] > 0.5).sum(dim=1)
                jl = in_jump & (landed_tick < 0) & env.observed_airborne_seen & (ft_cnt >= 2) & (j_clock >= hj_legs.t_crouch0 + 0.52)
                if bool(jl.any()):
                    ji = torch.where(jl)[0]
                    landed_tick[ji] = tick
                    land_xy[ji] = root_local[ji, :2]
                    loco_rec.reset(ji)

                in_lrec = in_jump & (landed_tick >= 0) & ((tick - landed_tick) >= 10)
                if bool(in_lrec.any()):
                    la, _ = loco_rec.act(
                        public_obs=j_obs, root_xy=root_local[:, :2], root_yaw=root_yaw,
                        target_xy=land_xy, target_yaw=torch.zeros(total_lanes, device=device),
                        default_joint_pos=default_q, joint_limits=limits, active_mask=in_lrec,
                    )
                    q_base[:, :12] = torch.where(in_lrec[:, None], decode_norm_to_q(la.clone(), limits)[:, :12], q_base[:, :12])
                    kp_j = torch.where(in_lrec, torch.full_like(kp_j, 28.0), kp_j)
                    kd_j = torch.where(in_lrec, torch.full_like(kd_j, 0.70), kd_j)

                released_now = env.rally.had_contact & env.rally.released
                in_air_now = ph["in_tuck"] | (env.observed_airborne & (~ph["in_land"]))
                in_rec_now = ph["in_land"] | (landed_tick >= 0)

                obs90 = extract_causal_obs90(
                    j_obs, j_clock=j_clock, event_time=rc.event_time, t_crouch0=hj_legs.t_crouch0,
                    target_offset_world=rc.target_offset_world, in_crouch=ph["in_crouch"], in_push=ph["in_push"],
                    in_air=in_air_now, had_contact=env.rally.had_contact, released=released_now,
                    in_rec=in_rec_now, release_time_local=local_rel_t,
                )
                g_tk, g_ap, g_rc = build_phase_gates(
                    in_crouch=ph["in_crouch"], in_push=ph["in_push"], in_air=in_air_now, in_rec=in_rec_now,
                    released=released_now, t_to_hit=(rc.event_time - j_clock), ball_present=(j_obs[:, 67] > 0.5),
                )
                mu_rad, act_scale = policy.raw_mean_rad(obs90, g_tk, g_ap, g_rc)
                res_rad = torch.where(act_scale > 1e-4, mu_rad.clamp(-0.75, 0.75), torch.zeros_like(mu_rad))

                q_cmd = q_base + res_rad
                q_cmd[:, :12] = q_cmd[:, :12].clamp(leg_lo[None], leg_hi[None])
                q_cmd[:, 12:] = q_cmd[:, 12:].clamp(arm_lo[None], arm_hi[None])
                prev_arm_q = torch.where(in_jump[:, None], q_cmd[:, 12:], env.robot.data.joint_pos[:, arm_ids])

                jump_act = encode_q_to_norm(q_cmd, limits)
                final_act = torch.where(in_jump[:, None], jump_act, final_act)
                kp_l = torch.where(in_jump, kp_j, kp_l)
                kd_l = torch.where(in_jump, kd_j, kd_l)

                # Track episode-0 hardware telemetry in Phase 1
                m0 = ep0_active & in_jump
                if bool(m0.any()):
                    tau = env.robot.data.applied_torque
                    ht_t = tau[:, hip_thigh_idx].abs().amax(dim=1)
                    cf_t = tau[:, calf_idx].abs().amax(dim=1)
                    ar_r = (tau[:, arm_ids].abs() / piper_lim_t[None, :]).amax(dim=1)
                    bz = env.robot.data.root_link_pos_w[:, 2]
                    rz = env.robot.data.body_link_pos_w[:, env.racket_body_id, 2]
                    gb = env.robot.data.projected_gravity_b
                    p_abs = torch.rad2deg(torch.atan2(gb[:, 0], -gb[:, 2].clamp(max=-1e-4)).abs())
                    peak_ht_tau = torch.where(m0, torch.maximum(peak_ht_tau, ht_t), peak_ht_tau)
                    peak_calf_tau = torch.where(m0, torch.maximum(peak_calf_tau, cf_t), peak_calf_tau)
                    peak_arm_ratio = torch.where(m0, torch.maximum(peak_arm_ratio, ar_r), peak_arm_ratio)
                    peak_base_z = torch.where(m0, torch.maximum(peak_base_z, bz), peak_base_z)
                    peak_racket_z = torch.where(m0, torch.maximum(peak_racket_z, rz), peak_racket_z)
                    near_hit = m0 & ((j_clock - rc.event_time).abs() < 0.05)
                    peak_pitch_hit = torch.where(near_hit, torch.maximum(peak_pitch_hit, p_abs), peak_pitch_hit)

            update_leg_pd_gains(env, act_state, kp_l, kd_l)
            obs_n, _, _, _ = wrapper.step(final_act)
            pub = obs_n["policy"].clone()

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
        "hj_params": hj_p.to_dict(),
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
        # Panel A (0..63) vs Panel B (64..127) breakdown + real-hardware telemetry!
        pa_recs = {i: g_recs[i] for i in range(min(64, glen))}
        pb_recs = {i - 64: g_recs[i] for i in range(64, glen)}
        pa_s = summarize_records(f"{g['name']}_PA", pa_recs, scoring_protocol_rel, scoring_protocol_str, dt, score_terminal_episode=score_terminal_episode) if pa_recs else {}
        pb_s = summarize_records(f"{g['name']}_PB", pb_recs, scoring_protocol_rel, scoring_protocol_str, dt, score_terminal_episode=score_terminal_episode) if pb_recs else {}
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
            "median_pitch_hit_deg": round(float(peak_pitch_hit[sl].median()), 1),
        }
        gs["panel_a"] = {k: pa_s[k] for k in ("rel_c5", "rel_c5_pct", "str_c5", "str_c5_pct", "qstr", "b_rel", "b_str", "rnet", "bg_q") if k in pa_s}
        gs["panel_b"] = {k: pb_s[k] for k in ("rel_c5", "rel_c5_pct", "str_c5", "str_c5_pct", "qstr", "b_rel", "b_str", "rnet", "bg_q") if k in pb_s}
        gs["hardware_telemetry"] = hw_tel

        detailed["groups"][g["name"]] = gs
        out_summary["groups"][g["name"]] = {k: v for k, v in gs.items() if k != "episodes_detail"}
        log_line(
            f"[{g['name']:28s}] arr={gs['move_arrived']:3d}/{glen} (fall={gs['move_falls']}, to={gs['move_timed_out']}) "
            f"t_mv={gs['mean_move_duration_s']:.2f}s err={gs['mean_handoff_pos_err_cm']:4.1f}cm/{gs['mean_handoff_yaw_err_deg']:4.1f}deg "
            f"| qstr={gs['qstr']:3d} b_rel={gs['b_rel']:3d} b_str={gs['b_str']:3d} "
            f"| REL_c5={gs['rel_c5']:3d}/{glen} ({gs['rel_c5_pct']:5.2f}%) [PA={gs['panel_a'].get('rel_c5',0)}/64 PB={gs['panel_b'].get('rel_c5',0)}/64] "
            f"| STR_c5={gs['str_c5']:3d}/{glen} ({gs['str_c5_pct']:5.2f}%) "
            f"| rnet={gs['rnet']} bg_q={gs['bg_q']} num_fail={gs['numerical_failures']} "
            f"| z={hw_tel['median_apex_base_z_m']:.3f}m rkt={hw_tel['median_racket_z_m']:.3f}m tau={hw_tel['peak_hip_thigh_tau_nm']:.1f}/{hw_tel['peak_calf_tau_nm']:.1f}Nm arm={hw_tel['peak_piper_tau_ratio']:.2f}x"
        )

    post_audit = frozen_guard.verify(raise_on_mutation=True)
    out_summary["frozen_weight_audit"] = post_audit.to_dict()
    (args.output / "summary.json").write_text(json.dumps(out_summary, indent=2) + "\n")
    (args.output / "detailed_results.json").write_text(json.dumps(detailed, indent=2) + "\n")
    log_line(
        f"[STEP 6 DONE in {dt:.1f}s | V33d UNTOUCHED={post_audit.all_bitwise_unchanged}] "
        f"saved={args.output / 'summary.json'}"
    )
    os._exit(0)


if __name__ == "__main__":
    main()
