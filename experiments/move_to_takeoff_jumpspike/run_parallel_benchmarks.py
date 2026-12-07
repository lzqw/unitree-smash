#!/usr/bin/env python3
"""High-throughput paired 16 kHz (62.5 us) GPU PhysX benchmark runner.

Because 62.5 us PhysX (160 substeps/tick) is dominated by per-substep Python
dispatch overhead rather than GPU lane count, packing multiple 32-lane paired
ablation arms (128 lanes total) OR packing both full 128-case official FIXED128
benchmarks simultaneously (256 lanes total) gives 2x-4x wall-clock speedup with
100% identical exact 62.5 us physics and zero approximation!

Modes:
  - ``paired_handoff_ablation`` (160 lanes = 5 x 32 paired stratified FIXED128):
      * Group 0 (lanes   0.. 31): baseline_exact_v33d (zero-offset frozen reference)
      * Group 1 (lanes  32.. 63): th=0.00s neutral  (move to virtual anchor -> full frozen jump-spike)
      * Group 2 (lanes  64.. 95): th=1.40s blend    (move directly to x=0.40 -> 0.60s align -> jump-spike)
      * Group 3 (lanes  96..127): th=1.65s blend    (move directly to x=0.50 -> 0.35s align -> jump-spike)
      * Group 4 (lanes 128..159): th=1.90s blend    (move directly to x=0.595 -> 0.10s align -> jump-spike)
  - ``official_f128_combined`` (384 or 256 lanes):
      * Runs ALL 128 official FIXED128 cases for ``small_range_robot_f128`` AND
        ALL 128 official FIXED128 cases for ``shifted_ball_and_robot_f128``
        simultaneously in 256 parallel GPU PhysX lanes (plus optional 128-lane
        zero-offset ``baseline_exact_f128`` check, or separate).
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
from typing import Any

import numpy as np

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path(__file__).resolve().parent
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(HERE), str(REC_ROOT), str(REC_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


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
        write_selection_manifest,
    )
    from eval_move_and_jumpspike import (
        make_ball_shift_offsets,
        make_small_range_reset_noise,
        summarize_records,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("paired_handoff_ablation", "official_f128_combined"),
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path, default=CHAMPION_CHECKPOINT)
    parser.add_argument("--locomotion-ckpt", type=Path, required=True)
    parser.add_argument("--run-in-bridge-ckpt", type=Path, default=None)
    parser.add_argument("--g07-execution-root", type=Path, default=DEFAULT_G07_EXECUTION_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--t-handoff-init", type=float, default=2.00)
    parser.add_argument("--use-crouch-run-in", action="store_true")
    parser.add_argument("--align-yaw-to-nominal", action="store_true")
    parser.add_argument("--run-in-dist", type=float, default=0.26)
    parser.add_argument("--run-in-vx", type=float, default=0.28)
    parser.add_argument("--run-in-x-lead", type=float, default=0.008)
    parser.add_argument("--crouch-ramp-s", type=float, default=0.45)
    parser.add_argument("--reset-history-on-handoff", action="store_true")
    parser.add_argument("--no-goal-anchor", action="store_true")
    parser.add_argument(
        "--arm-prepose-mode",
        choices=("neutral", "prejump", "blend_near_target"),
        default="neutral",
    )
    parser.add_argument("--include-baseline-128", action="store_true")
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--physics-device", default="cuda:0")
    parser.add_argument("--episode-length-s", type=float, default=15.0)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    write_selection_manifest(args.output / "champion_selection.json")

    app_launcher = AppLauncher(args)
    _ = app_launcher.app

    import torch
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

    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy
    from move_and_jumpspike_env import (
        PHASE_JUMP_SPIKE,
        PHASE_MOVE,
        TwoStageMoveAndJumpSpikeController,
        build_move_and_jumpspike_env_class,
        shift_cases_xy,
    )
    from takeoff_planner import OptimalTakeoffPlanner

    torch.manual_seed(args.seed)
    exec_root = args.g07_execution_root.resolve()
    trained = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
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
        t_handoff_init_s=args.t_handoff_init,
        align_yaw_to_zero=(not args.align_yaw_to_nominal),
        physics_config_path=exec_root / "configs/shuttle_physics_v2.json",
    )

    groups: list[dict[str, Any]] = []
    if args.mode == "paired_handoff_ablation":
        # 32 stratified FIXED128 cases (16 Panel A + 16 Panel B), replicated across 5 paired groups = 160 lanes
        idx_a = np.linspace(0, 63, 16, dtype=int).tolist()
        idx_b = np.linspace(64, 127, 16, dtype=int).tolist()
        sub32_cases = [f128_cases[i] for i in idx_a + idx_b]
        n_sub = len(sub32_cases)

        # Group 0: zero-offset exact V33d baseline on the same 32 cases
        g0_plans = [planner.plan_from_shift(0.0, 0.0, t_handoff_init_s=0.0) for _ in range(n_sub)]
        g0_noise = zero_panel_reset_noise(n_sub, args.seed)
        groups.append(
            {
                "name": "baseline_exact_32",
                "cases": sub32_cases,
                "plans": g0_plans,
                "noise": g0_noise,
                "skip_move": True,
                "arm_mode": "neutral",
            }
        )

        # Groups 1..4: exact same 32 cases & exact same relative offsets around each mode's move target!
        for gname, th_s, arm_mode in [
            ("move_th000_neutral", 0.00, "neutral"),
            ("move_th140_blend", 1.40, "blend_near_target"),
            ("move_th165_blend", 1.65, "blend_near_target"),
            ("move_th190_blend", 1.90, "blend_near_target"),
        ]:
            gp = [planner.plan_from_shift(0.0, 0.0, t_handoff_init_s=th_s) for _ in range(n_sub)]
            centers = np.array([p.move_target_xy_m for p in gp], dtype=np.float32)
            gn = make_small_range_reset_noise(
                n_sub,
                seed=args.seed + 101,
                dx_range=(-0.50, 0.35),
                dy_range=(-0.50, 0.50),
                dyaw_deg_range=(-30.0, 30.0),
                center_xy=centers,
            )
            groups.append(
                {
                    "name": gname,
                    "cases": sub32_cases,
                    "plans": gp,
                    "noise": gn,
                    "skip_move": False,
                    "arm_mode": arm_mode,
                }
            )
    else:
        # official_f128_combined: full 128 FIXED128 small_range_robot + full 128 shifted_ball_and_robot (+ optional baseline_128)
        if args.include_baseline_128:
            g_base_plans = [planner.plan_from_shift(0.0, 0.0, t_handoff_init_s=0.0) for _ in range(128)]
            groups.append(
                {
                    "name": "baseline_exact_f128",
                    "cases": f128_cases,
                    "plans": g_base_plans,
                    "noise": zero_panel_reset_noise(128, args.seed),
                    "skip_move": True,
                    "arm_mode": "neutral",
                }
            )

        # Full 128 FIXED128 with diverse small-range robot initial poses
        plans_sr = [planner.plan_from_shift(0.0, 0.0, t_handoff_init_s=args.t_handoff_init) for _ in range(128)]
        if args.run_in_bridge_ckpt is not None:
            centers_sr = np.zeros((128, 2), dtype=np.float32)
        else:
            centers_sr = np.array([p.move_target_xy_m for p in plans_sr], dtype=np.float32)
        noise_sr = make_small_range_reset_noise(
            128,
            seed=args.seed + 202,
            dx_range=(-0.55, 0.35),
            dy_range=(-0.55, 0.55),
            dyaw_deg_range=(-30.0, 30.0),
            center_xy=centers_sr,
        )
        groups.append(
            {
                "name": "small_range_robot_f128",
                "cases": f128_cases,
                "plans": plans_sr,
                "noise": noise_sr,
                "skip_move": False,
                "arm_mode": args.arm_prepose_mode,
            }
        )

        # Full 128 FIXED128 with BOTH shifted court ball intercepts AND displaced robot starts
        ball_shifts = make_ball_shift_offsets(
            128,
            seed=args.seed + 303,
            ball_dx_range=(-0.30, 0.00),
            ball_dy_range=(-0.50, 0.50),
        )
        plans_sb = [
            planner.plan_from_shift(float(dx), float(dy), t_handoff_init_s=args.t_handoff_init)
            for dx, dy in ball_shifts
        ]
        shifted_cases = shift_cases_xy(f128_cases, plans_sb)
        if args.run_in_bridge_ckpt is not None:
            nom_center = np.zeros((128, 2), dtype=np.float32)
        else:
            nom_center = np.tile(
                np.array(
                    planner.plan_from_shift(0.0, 0.0, t_handoff_init_s=args.t_handoff_init).move_target_xy_m,
                    dtype=np.float32,
                ),
                (128, 1),
            )
        noise_sb = make_small_range_reset_noise(
            128,
            seed=args.seed + 404,
            dx_range=(-0.35, 0.25),
            dy_range=(-0.25, 0.25),
            dyaw_deg_range=(-25.0, 25.0),
            center_xy=nom_center,
        )
        groups.append(
            {
                "name": "shifted_ball_and_robot_f128",
                "cases": shifted_cases,
                "plans": plans_sb,
                "noise": noise_sb,
                "skip_move": False,
                "arm_mode": args.arm_prepose_mode,
            }
        )

    # Flatten all groups into one parallel GPU PhysX batch!
    all_cases = [c for g in groups for c in g["cases"]]
    all_plans = [p for g in groups for p in g["plans"]]
    all_noise = concat_reset_noises([g["noise"] for g in groups])
    total_lanes = len(all_cases)
    skip_mask_list = [g["skip_move"] for g in groups for _ in g["cases"]]
    arm_blend_mask_list = [g["arm_mode"] == "blend_near_target" for g in groups for _ in g["cases"]]

    cfg = make_task_cfg(total_lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.episode_length_s = float(args.episode_length_s)
    cfg.seed = args.seed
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
        goal_anchor_on_handoff=(not args.no_goal_anchor),
        goal_anchor_max_m=0.08,
        reset_history_on_handoff=bool(args.reset_history_on_handoff),
        residual_policy_checkpoint=source,
        g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    # Load and HARD-FREEZE champion Approach + Recovery + Base + Normalizer actor!
    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained["actor"], strict=True)
    if policy_execution.get("arm_preparation_seconds") is not None:
        actor.configure_approach_gate(policy_execution["arm_preparation_seconds"])
    frozen_guard = FrozenJumpSpikeGuard(actor, args.checkpoint)
    pre_audit = frozen_guard.verify(raise_on_mutation=True)
    log_line(
        f"[FROZEN GUARD] Champion={args.checkpoint.name} | total_lanes={total_lanes} "
        f"| groups={[g['name'] for g in groups]} | actor_sha={pre_audit.full_actor_sha256_before[:16]}"
    )

    # Per-lane arm prepose support for paired ablation
    loco_cfg = BasicLocomotionConfig(
        kp_x=2.40, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52,
        kp_y=2.40, kd_y=0.25, vy_max=0.46,
        kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85,
        deadband_pos_m=0.015, deadband_yaw_rad=0.020,
        ramp_delay_s=0.04, ramp_duration_s=0.18,
        walk_actor_gain=1.0, thigh_offset_rad=0.0,
        front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
        arm_prepose_mode=args.arm_prepose_mode,
        tol_pos_m=0.030, tol_yaw_rad=0.050, tol_vel_mps=0.12,
        settle_ticks=12, settle_leg_blend_alpha=0.0, move_timeout_s=7.5,
        use_crouch_run_in=bool(args.use_crouch_run_in),
        run_in_dist_m=float(args.run_in_dist),
        run_in_stage_tol_pos_m=0.038,
        run_in_stage_tol_yaw_rad=0.060,
        run_in_stage_tol_vel_mps=0.12,
        run_in_stage_ticks=6,
        run_in_vx_mps=float(args.run_in_vx),
        run_in_x_lead_m=float(args.run_in_x_lead),
        crouch_ramp_s=float(args.crouch_ramp_s),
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
    # Override _compute_arm_target for mixed neutral vs blend_near_target groups when needed
    arm_blend_mask_t = torch.tensor(arm_blend_mask_list, dtype=torch.bool, device=device)
    if bool(arm_blend_mask_t.any()) and not bool(arm_blend_mask_t.all()):
        def mixed_arm_target(actual_arm, default_arm, pos_err, err_yaw, arm_limits):
            c = locomotion_policy.cfg
            n = actual_arm.shape[0]
            neutral = default_arm[None, :].expand(n, -1)
            prejump = locomotion_policy.prejump_arm[None, :].expand(n, -1)
            dist_blend = (1.0 - pos_err / max(c.arm_blend_radius_m, 1e-4)).clamp(0.0, 1.0)
            yaw_ok = (err_yaw.abs() < 0.35).float()
            alpha = (dist_blend * yaw_ok * arm_blend_mask_t.float())[:, None]
            desired = torch.lerp(neutral, prejump, alpha)
            prev = torch.where(locomotion_policy.arm_cmd_init[:, None], locomotion_policy.last_arm_cmd, actual_arm)
            max_step = c.arm_rate_limit_rad_s * locomotion_policy.dt_s
            bounded = (prev + (desired - prev).clamp(-max_step, max_step)).clamp(arm_limits[:, 0], arm_limits[:, 1])
            locomotion_policy.last_arm_cmd.copy_(bounded.detach())
            locomotion_policy.arm_cmd_init[:] = True
            return bounded
        locomotion_policy._compute_arm_target = mixed_arm_target

    env._on_reset_callback = locomotion_policy.reset
    controller = TwoStageMoveAndJumpSpikeController(
        locomotion_policy=locomotion_policy,
        frozen_actor=actor,
        frozen_guard=frozen_guard,
        recovery_gate_mode=rec_mode,
    )

    env._episode_has_stepped.zero_()
    env.episode_index.fill_(-1)
    controller.reset()
    t0 = time.perf_counter()
    obs, _ = wrapper.reset()

    # Mark skip_move lanes directly in PHASE_JUMP_SPIKE at tick 0!
    skip_ids = torch.where(torch.tensor(skip_mask_list, dtype=torch.bool, device=device))[0]
    if skip_ids.numel():
        root_local = env.robot.data.root_link_pos_w[skip_ids] - env.scene.env_origins[skip_ids]
        env.phase_mode[skip_ids] = PHASE_JUMP_SPIKE
        env.handoff_step[skip_ids] = 0
        env.move_arrived[skip_ids] = True
        env.move_timed_out[skip_ids] = False
        env.move_fall[skip_ids] = False
        env.move_duration_s[skip_ids] = 0.0
        env.handoff_pos_err_m[skip_ids] = 0.0
        env.handoff_yaw_err_deg[skip_ids] = 0.0
        env.handoff_vel_mps[skip_ids] = 0.0
        env.handoff_root_xy[skip_ids] = root_local[:, :2]
        env.handoff_root_z[skip_ids] = root_local[:, 2]

    cursor = len(env.rally_records)
    first_rec: dict[int, dict[str, Any]] = {}

    with torch.inference_mode():
        p_obs = obs["policy"]
        for tick in range(max_ticks):
            act = controller.compute_action(env, p_obs)
            obs_n, _, _, _ = wrapper.step(act)
            p_obs = obs_n["policy"]
            for rec in env.rally_records[cursor:]:
                ln = int(rec["env_id"])
                if rec.get("episode_index", 0) == 0 and ln not in first_rec:
                    first_rec[ln] = rec
            cursor = len(env.rally_records)
            if (tick + 1) % 100 == 0:
                n_jump = int((env.phase_mode == PHASE_JUMP_SPIKE).sum().item())
                n_arr = int(env.move_arrived.sum().item())
                n_bg = int(env.body_ground_seen.sum().item())
                n_q = int((env.rally.legal_initial_contact & env.rally.string_hit & env.rally.airborne_string_hit).sum().item())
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

    # Slice per-group summaries cleanly
    out_summary: dict[str, Any] = {
        "mode": args.mode,
        "checkpoint": str(args.checkpoint.resolve()),
        "locomotion_ckpt": str(args.locomotion_ckpt.resolve()),
        "run_in_bridge_ckpt": str(args.run_in_bridge_ckpt.resolve()) if args.run_in_bridge_ckpt is not None else None,
        "panel_identity": f128_identity,
        "total_wall_s": round(dt, 1),
        "groups": {},
    }
    detailed: dict[str, Any] = dict(out_summary, groups={})

    offset = 0
    for g in groups:
        glen = len(g["cases"])
        g_recs = {i: first_rec[offset + i] for i in range(glen)}
        offset += glen
        gs = summarize_records(
            g["name"], g_recs, scoring_protocol_rel, scoring_protocol_str, dt,
            score_terminal_episode=score_terminal_episode,
        )
        detailed["groups"][g["name"]] = gs
        out_summary["groups"][g["name"]] = {k: v for k, v in gs.items() if k != "episodes_detail"}
        log_line(
            f"[{g['name']:28s}] arr={gs['move_arrived']:3d}/{glen} (fall={gs['move_falls']}, to={gs['move_timed_out']}) "
            f"dist={gs['mean_move_dist_m']:.2f}m t_mv={gs['mean_move_duration_s']:.2f}s "
            f"err={gs['mean_handoff_pos_err_cm']:4.1f}cm/{gs['mean_handoff_yaw_err_deg']:4.1f}deg "
            f"| qstr={gs['qstr']:3d} b_rel={gs['b_rel']:3d} rec={gs['rel_rec']:3d}/{gs['qstr']:3d} "
            f"| REL_c5={gs['rel_c5']:3d}/{glen} ({gs['rel_c5_pct']:5.2f}%) "
            f"| STR_c5={gs['str_c5']:3d}/{glen} ({gs['str_c5_pct']:5.2f}%) "
            f"| rnet={gs['rnet']} bg_q={gs['bg_q']} num_fail={gs['numerical_failures']}"
        )

    post_audit = frozen_guard.verify(raise_on_mutation=True)
    out_summary["frozen_weight_audit"] = post_audit.to_dict()
    detailed["frozen_weight_audit"] = post_audit.to_dict()
    (args.output / "frozen_weight_audit.json").write_text(json.dumps(post_audit.to_dict(), indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(out_summary, indent=2) + "\n")
    (args.output / "detailed_results.json").write_text(json.dumps(detailed, indent=2) + "\n")
    log_line(
        f"[FROZEN AUDIT PASSED] all_bitwise_unchanged={post_audit.all_bitwise_unchanged} | "
        f"all_requires_grad_false={post_audit.all_requires_grad_false} | "
        f"approach_sha={post_audit.approach_sha256_after[:16]} | recovery_sha={post_audit.recovery_sha256_after[:16]}"
    )
    os._exit(0)


if __name__ == "__main__":
    main()
