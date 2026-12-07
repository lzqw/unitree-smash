#!/usr/bin/env python3
"""Step 4A: Fast 2000 Hz GPU diagnostic of the Clean Chaos-Free Move-to-Takeoff +
Standing High-Jump Smash pipeline on 64 disjoint TRAIN serves (ZERO FIXED128 leakage!).

Runs 4 paired 64-lane arms in parallel (256 lanes total):
  - Arm 0: clean_stand_base_45nm       (calm standing at takeoff_xy -> 45.4 Nm high-jump + G07 causal IK arm)
  - Arm 1: clean_stand_v33d_arm_45nm   (same + frozen V33d Approach arm residual!)
  - Arm 2: move_v2polish_clean_45nm    (FULL END-TO-END: perturbed start ±0.55m/±30° -> loco_ppo_v2_polish -> 45.4 Nm high-jump + G07 arm)
  - Arm 3: move_v2polish_v33d_45nm     (FULL END-TO-END: perturbed start ±0.55m/±30° -> loco_ppo_v2_polish -> 45.4 Nm high-jump + V33d Approach arm)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path(__file__).resolve().parent
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(HERE), str(MOVE_ROOT), str(REC_ROOT), str(REC_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def main():
    from isaaclab.app import AppLauncher
    from champion_registry import CHAMPION_CHECKPOINT, DEFAULT_G07_EXECUTION_ROOT
    from eval_move_and_jumpspike import make_small_range_reset_noise, summarize_records

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physics-dt", type=float, default=0.0005)  # 2000 Hz fast accurate contact
    parser.add_argument("--takeoff-x", type=float, default=0.5625)
    parser.add_argument("--takeoff-y", type=float, default=-0.02)
    parser.add_argument("--t-jump-to-hit", type=float, default=0.6169)
    parser.add_argument("--seed", type=int, default=882072)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.control.full_racket_train_evaluation_v4 import training_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import (
        make_task_cfg,
        resolve_task_contract,
        zero_panel_reset_noise,
    )
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol, score_terminal_episode
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor

    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from move_and_jumpspike_env import (
        PHASE_JUMP_SPIKE,
        PHASE_MOVE,
        build_move_and_jumpspike_env_class,
        make_clock_aligned_jump_obs,
    )
    from takeoff_planner import OptimalTakeoffPlanner
    from clean_highjump_controller import (
        CleanHighJumpParams,
        CleanStandingHighJumpLegs,
        configure_env_actuators,
        decode_norm_to_q,
        encode_q_to_norm,
        update_leg_pd_gains,
    )

    torch.manual_seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    trained = torch.load(CHAMPION_CHECKPOINT, map_location="cpu", weights_only=False)
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)

    contract, protocol, _, receipt = resolve_task_contract(
        source, source_path, execution_root=exec_root, root=exec_root
    )
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=run_contract["relaxed_scoring"])
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)
    policy_execution = resolve_contract(trained)[0]
    rec_mode = policy_execution["recovery_gate"]

    # Load 64 disjoint TRAIN serves (ZERO FIXED128 leakage!)
    all_train, _ = training_cases(exec_root, protocol)
    print(f"[TRAIN SUITE] Total frozen TRAIN cases = {len(all_train)}; using first 64 for Step 4A calibration.", flush=True)
    sub64 = all_train[:64]
    n_sub = len(sub64)

    hj_params = CleanHighJumpParams(
        takeoff_x_m=float(args.takeoff_x),
        takeoff_y_m=float(args.takeoff_y),
        t_jump_to_hit_s=float(args.t_jump_to_hit),
    )

    # Custom TakeoffPlan pointing move_target_xy directly to (takeoff_x, takeoff_y), yaw=0, t_handoff_init=1.96s!
    planner = OptimalTakeoffPlanner(t_handoff_init_s=1.96, align_yaw_to_zero=True)
    def make_clean_plan():
        pl = planner.plan_from_shift(0.0, 0.0, t_handoff_init_s=1.96)
        from takeoff_planner import TakeoffPlan
        return TakeoffPlan(
            delta_x_m=0.0,
            delta_y_m=0.0,
            virtual_goal_xyz_m=pl.virtual_goal_xyz_m,
            optimal_takeoff_xy_m=(hj_params.takeoff_x_m, hj_params.takeoff_y_m),
            move_target_xy_m=(hj_params.takeoff_x_m, hj_params.takeoff_y_m),
            move_target_yaw_rad=0.0,
            t_handoff_init_s=1.96,
            predicted_intercept_xyz_m=pl.predicted_intercept_xyz_m,
        )

    clean_plans = [make_clean_plan() for _ in range(n_sub)]

    # Build 4 paired arms (256 lanes total); pre-pose arm on standing lanes just like loco blend!
    prejump_arm_np = np.array([-0.980, 1.182, -2.370, -1.739, -0.992, -0.706], dtype=np.float32)
    default_arm_np = np.array([0.0786861032, 1.20102334, -2.585356, -0.156469598, -1.056915283, 0.13533029], dtype=np.float32)
    stand_noise = zero_panel_reset_noise(n_sub, args.seed)
    stand_noise["root_xy_m"] = np.tile(np.array([[hj_params.takeoff_x_m, hj_params.takeoff_y_m]], dtype=np.float32), (n_sub, 1))
    stand_noise["root_yaw_rad"] = np.zeros(n_sub, dtype=np.float32)
    stand_noise["joint_position_rad"][:, 12:] = (prejump_arm_np - default_arm_np)[None, :]

    centers_mv = np.tile(np.array([[hj_params.takeoff_x_m, hj_params.takeoff_y_m]], dtype=np.float32), (n_sub, 1))
    move_noise = make_small_range_reset_noise(
        n_sub,
        seed=args.seed + 505,
        dx_range=(-0.55, 0.35),
        dy_range=(-0.55, 0.55),
        dyaw_deg_range=(-30.0, 30.0),
        center_xy=centers_mv,
    )

    arms = [
        {"name": "A0_stand_base_arm_45nm",  "skip_move": True,  "use_v33d_arm": False, "noise": stand_noise},
        {"name": "A1_stand_v33d_arm_45nm",  "skip_move": True,  "use_v33d_arm": True,  "noise": stand_noise},
        {"name": "A2_move_base_arm_45nm",   "skip_move": False, "use_v33d_arm": False, "noise": move_noise},
        {"name": "A3_move_v33d_arm_45nm",   "skip_move": False, "use_v33d_arm": True,  "noise": move_noise},
    ]

    all_cases = [c for _ in arms for c in sub64]
    all_plans = [p for _ in arms for p in clean_plans]
    all_noise = {k: np.concatenate([a["noise"][k] for a in arms], axis=0) for k in stand_noise.keys()}
    total_lanes = len(all_cases)
    skip_mask = torch.tensor([a["skip_move"] for a in arms for _ in range(n_sub)], dtype=torch.bool)
    v33d_arm_mask = torch.tensor([a["use_v33d_arm"] for a in arms for _ in range(n_sub)], dtype=torch.bool)

    cfg = make_task_cfg(total_lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = round(0.01 / float(args.physics_dt))
    cfg.episode_length_s = 12.0
    cfg.seed = args.seed
    cfg.sim.device = "cuda:0"

    MoveAndJumpSpikeEnv = build_move_and_jumpspike_env_class()
    env = MoveAndJumpSpikeEnv(
        cfg,
        cases=all_cases,
        reset_noise=all_noise,
        takeoff_plans=all_plans,
        skip_move_phase=False,
        jump_episode_length_s=6.5,  # enough for jump + full 3.5s recovery!
        goal_anchor_on_handoff=False,
        reset_history_on_handoff=True,
        residual_policy_checkpoint=source,
        g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device
    skip_mask = skip_mask.to(device)
    v33d_arm_mask = v33d_arm_mask.to(device)

    # Unlock real Go2 45.4 Nm actuators!
    act_state = configure_env_actuators(
        env,
        hw_unlocked=hj_params.hw_unlocked,
        hip_thigh_nm=hj_params.hip_thigh_nm,
        calf_nm=hj_params.calf_nm,
        hip_thigh_vel=hj_params.hip_thigh_vel,
        calf_vel=hj_params.calf_vel,
        leg_kp=hj_params.stand_kp,
        leg_kd=hj_params.stand_kd,
        piper_real_caps=False,  # Keep sim PiPER actuator first; audit real PiPER ratio explicitly!
    )

    # Load frozen V33d actor (for A1/A3 arm approach test)
    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained["actor"], strict=True)
    if policy_execution.get("arm_preparation_seconds") is not None:
        actor.configure_approach_gate(policy_execution["arm_preparation_seconds"])
    actor.eval()

    # Load verified loco_ppo_v2_polish
    loco_ckpt = MOVE_ROOT / "runs/loco_ppo_v2_polish/basic_locomotion_best.pt"
    loco_cfg = BasicLocomotionConfig(
        kp_x=2.40, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52,
        kp_y=2.40, kd_y=0.25, vy_max=0.46,
        kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85,
        deadband_pos_m=0.015, deadband_yaw_rad=0.020,
        ramp_delay_s=0.04, ramp_duration_s=0.18,
        walk_actor_gain=1.0, thigh_offset_rad=0.0,
        front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
        arm_prepose_mode="blend_near_target", arm_blend_radius_m=0.35,
        tol_pos_m=0.030, tol_yaw_rad=0.050, tol_vel_mps=0.10, settle_ticks=15,
        settle_leg_blend_alpha=0.0, move_timeout_s=5.5,
    )
    loco_pol = BasicLocomotionPolicy(
        total_lanes, device, cfg=loco_cfg, locomotion_checkpoint=loco_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )
    hj_legs = CleanStandingHighJumpLegs(total_lanes, device, hj_params)

    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    piper_real_tau_t = torch.tensor([30.0, 32.0, 25.0, 12.0, 12.0, 8.0], device=device)

    env.rally_records.clear()
    env.episode_records.clear()
    env._episode_has_stepped.zero_()
    env.episode_index.fill_(-1)
    obs, _ = wrapper.reset()

    # Initialize skip_move lanes directly in PHASE_JUMP_SPIKE at j_clock=1.96s (after 20ms stand settle)
    skip_ids = torch.where(skip_mask)[0]
    if skip_ids.numel():
        env.phase_mode[skip_ids] = PHASE_JUMP_SPIKE
        env.handoff_step[skip_ids] = 0
        env.move_arrived[skip_ids] = True
        env.move_timed_out[skip_ids] = False
        env.move_fall[skip_ids] = False
        env.move_duration_s[skip_ids] = 0.0
        env.handoff_pos_err_m[skip_ids] = 0.0
        env.handoff_yaw_err_deg[skip_ids] = 0.0
        env.handoff_vel_mps[skip_ids] = 0.0

    # Diagnostics per lane
    max_apex_z = torch.zeros(total_lanes, device=device)
    apex_t_jclock = torch.zeros(total_lanes, device=device)
    apex_x = torch.zeros(total_lanes, device=device)
    hit_event_t = torch.full((total_lanes,), float("nan"), device=device)
    peak_arm_ratio = torch.zeros(total_lanes, device=device)
    first_records: dict[int, dict] = {}
    recorded_end = 0

    t0_wall = time.perf_counter()
    max_ticks = 1150
    with torch.inference_mode():
        for tick in range(max_ticks):
            pub = obs["policy"] if hasattr(obs, "keys") else obs
            in_move = env.phase_mode == PHASE_MOVE

            # Phase 0: loco_ppo_v2_polish
            move_act = torch.zeros((total_lanes, 18), device=device, dtype=pub.dtype)
            kp_lane = torch.full((total_lanes,), hj_params.stand_kp, device=device)
            kd_lane = torch.full((total_lanes,), hj_params.stand_kd, device=device)

            if bool(in_move.any()):
                root_local = env.robot.data.root_link_pos_w - env.scene.env_origins
                root_xy = root_local[:, :2]
                root_yaw = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                move_act, minfo = loco_pol.act(
                    public_obs=pub,
                    root_xy=root_xy,
                    root_yaw=root_yaw,
                    target_xy=env._plan_move_target_xy,
                    target_yaw=env._plan_move_target_yaw,
                    default_joint_pos=default_q,
                    joint_limits=limits,
                    active_mask=in_move,
                )
                handoff = in_move & (minfo["settled_ready"] | minfo["timed_out"])
                if bool(handoff.any()):
                    h_ids = torch.where(handoff)[0]
                    env.trigger_handoff(
                        h_ids,
                        arrived=minfo["settled_ready"][h_ids],
                        timed_out=minfo["timed_out"][h_ids] & (~minfo["settled_ready"][h_ids]),
                        pos_err_m=minfo["pos_err_m"][h_ids],
                        yaw_err_rad=minfo["yaw_err_rad"][h_ids],
                        horiz_speed_mps=minfo["horiz_speed_mps"][h_ids],
                    )
                    hj_legs.reset(h_ids)
                    fresh = env._get_observations()["policy"]
                    pub = pub.clone()
                    pub[h_ids] = fresh[h_ids]

            # Phase 1: Clean Standing High-Jump Legs + G07 Causal IK Arm (+ optional V33d Approach arm residual)
            in_jump = env.phase_mode == PHASE_JUMP_SPIKE
            jump_act = move_act.clone()
            if bool(in_jump.any()):
                j_clock = env.current_jump_clock_s()
                jump_obs = make_clock_aligned_jump_obs(pub, j_clock, env.phase_mode, goal_time_s=env.goal_time_s)
                pre_launch = in_jump & (~env.launch_done) & (~env.observed_airborne)
                if bool(pre_launch.any()):
                    jump_obs[pre_launch, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device)

                # Run G07 base controller to get causal RK4 ball plan + exact 6-DoF IK arm target!
                rg = recovery_gate(env.rally, jump_obs, mode=rec_mode).reshape(-1, 1)
                rg = torch.where(in_jump[:, None], rg, torch.zeros_like(rg))
                clock_offset = torch.where(
                    in_jump, env.handoff_step.float() * env.step_dt - env._plan_t_handoff_init, torch.zeros_like(j_clock)
                )
                local_rel_t = env.rally.release_time - clock_offset
                v33d_res = actor._gated_distribution(jump_obs, rg, release_time=local_rel_t).loc.clamp(-1.0, 1.0)
                # Only apply V33d arm residual on A1/A3; zero leg residual (legs are driven cleanly by CleanStandingHighJumpLegs!)
                arm_res = torch.zeros_like(v33d_res)
                arm_res[:, 12:] = torch.where(v33d_arm_mask[:, None], v33d_res[:, 12:], torch.zeros_like(v33d_res[:, 12:]))
                g07_action = env._sm_residual_controller.apply_residual(
                    {"policy": jump_obs}, arm_res, default_q, limits
                ).detach()

                # Latch clean standing high-jump timing the instant G07 causal ball forecast completes!
                rc = env._sm_residual_controller.reference_controller
                newly_planned = in_jump & rc.planned & (~hj_legs.jump_triggered)
                if bool(newly_planned.any()):
                    np_ids = torch.where(newly_planned)[0]
                    hit_event_t[np_ids] = rc.event_time[np_ids]
                    hj_legs.latch_plan(np_ids, rc.event_time, j_clock, rc.target_offset_world)

                # Compute CleanStandingHighJumpLegs targets + phase-scheduled Kp/Kd
                q_leg, j_kp, j_kd, _ = hj_legs.compute(
                    jump_obs, j_clock, default_q, limits, released=(env.rally.had_contact & env.rally.released)
                )
                # Combine clean legs + G07 causal IK arm!
                q_comb = decode_norm_to_q(g07_action, limits)
                q_comb[:, :12] = q_leg
                jump_act = encode_q_to_norm(q_comb, limits)
                kp_lane = torch.where(in_jump, j_kp, kp_lane)
                kd_lane = torch.where(in_jump, j_kd, kd_lane)

                # Track apex stats on active jump lanes (before first episode ends)
                alive_first = in_jump & torch.tensor([i not in first_records for i in range(total_lanes)], device=device)
                bz = env.robot.data.root_link_pos_w[:, 2]
                better = alive_first & (bz > max_apex_z)
                max_apex_z = torch.where(better, bz, max_apex_z)
                apex_t_jclock = torch.where(better, j_clock, apex_t_jclock)
                apex_x = torch.where(better, env.robot.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0], apex_x)

            update_leg_pd_gains(env, act_state, kp_lane, kd_lane)
            final_act = torch.where(in_jump[:, None], jump_act, move_act)
            obs, _, dones, _ = wrapper.step(final_act)

            # Audit real PiPER torque ratio
            arm_tau = env.robot.data.applied_torque[:, env.joint_ids[12:]].abs()
            peak_arm_ratio = torch.maximum(peak_arm_ratio, (arm_tau / piper_real_tau_t[None, :]).amax(dim=1))

            if len(env.rally_records) > recorded_end:
                for row in env.rally_records[recorded_end:]:
                    eid = int(row["env_id"])
                    if eid not in first_records:
                        first_records[eid] = row
                recorded_end = len(env.rally_records)

            if len(first_records) >= total_lanes:
                break

    wall_s = time.perf_counter() - t0_wall
    print(f"\n[STEP 4A COMPLETE in {wall_s:.1f}s | {len(first_records)}/{total_lanes} episodes]", flush=True)

    out_summary = {"wall_s": round(wall_s, 1), "params": hj_params.to_dict(), "arms": {}}
    for a_idx, arm in enumerate(arms):
        s0, s1 = a_idx * n_sub, (a_idx + 1) * n_sub
        arm_recs = {i - s0: first_records[i] for i in range(s0, s1) if i in first_records}
        st = summarize_records(
            arm["name"], arm_recs, scoring_rel, scoring_str, wall_s, score_terminal_episode=score_terminal_episode
        )
        st.pop("episodes_detail", None)

        az = max_apex_z[s0:s1].cpu().numpy()
        ax = apex_x[s0:s1].cpu().numpy()
        at = apex_t_jclock[s0:s1].cpu().numpy()
        et = hit_event_t[s0:s1].cpu().numpy()
        dt_apex_hit = np.nanmedian(at - et)
        ar = float(peak_arm_ratio[s0:s1].median())
        c_pts = [r["contact_point_m"] for r in arm_recs.values() if r.get("had_contact") and r.get("contact_point_m") and np.isfinite(r["contact_point_m"][0])]
        med_c_xyz = np.round(np.median(c_pts, axis=0), 3).tolist() if c_pts else None

        st["med_apex_z"] = round(float(np.median(az)), 3)
        st["med_apex_x"] = round(float(np.median(ax)), 3)
        st["med_t_apex_minus_event_ms"] = round(float(dt_apex_hit * 1000.0), 1)
        st["med_piper_tau_ratio"] = round(ar, 2)
        st["med_contact_xyz"] = med_c_xyz
        out_summary["arms"][arm["name"]] = st
        n_ep = st["episodes"]
        print(
            f"  {arm['name']:24s} | mv={st['move_arrived']:2d}/{n_ep} f={st['move_falls']} | "
            f"qstr={st['qstr']:2d} frm={st['frm']:2d} bnet={st['bnet']:2d} loob={st['loob']:2d} woob={st['woob']:2d} low5={st['low5']:2d} rnet={st['rnet']} bg={st['bg']:2d} | "
            f"b_rel={st['b_rel']:2d} b_str={st['b_str']:2d} | REL_c5={st['rel_c5']:2d}/{n_ep} ({st['rel_c5_pct']:5.1f}%) "
            f"STR_c5={st['str_c5']:2d}/{n_ep} ({st['str_c5_pct']:5.1f}%) | "
            f"apex_z={st['med_apex_z']:.3f}m apex_x={st['med_apex_x']:.2f}m Δt={st['med_t_apex_minus_event_ms']:+.0f}ms arm={ar:.2f}x hit={med_c_xyz}",
            flush=True,
        )

    out_path = args.output / "step4a_summary.json"
    out_path.write_text(json.dumps(out_summary, indent=2))
    print(f"[SAVED] {out_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
