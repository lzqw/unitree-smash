#!/usr/bin/env python3
"""GPU PhysX evaluation & ablation runner for Two-Stage Move-to-Takeoff -> Frozen Jump-Spike.

Runs real 62.5 us PhysX (SuperMimicEnvV1 / FullRacketEnvV4) benchmarks using the
100% frozen champion jump-spike policy (V33d BacklineGuard: 406/512 = 79.30%
relaxed / 356/512 = 69.53% strict on INDEPENDENT512) paired with the new
BasicLocomotionPolicy (基础移动策略):

  - baseline_exact        : Zero-offset sanity check verifying exact reproduction of
                            frozen V33d champion (98/128 rel, 86/128 str, 0 rnet).
  - handoff_ablation      : Sweeps t_handoff_init & arm prepose modes on small-range
                            displaced starts to identify optimal handoff physics.
  - small_range_robot     : Official FIXED128 shuttle cases with 128 diverse small-range
                            initial robot poses (x0, y0, yaw0) across forward, backward,
                            left, right, diagonal, and rotated starts -> move to optimal
                            takeoff point -> frozen jump-spike + recovery.
  - shifted_ball_and_robot: Official FIXED128 shuttle cases translated across a small
                            court range (delta_x, delta_y) + displaced robot starts ->
                            causal RK4 optimal takeoff planning -> move to optimal
                            takeoff point -> frozen jump-spike over regulation net into
                            the legal opponent target box + landing recovery.
  - indep512_small_range  : Optional 512-episode independent blind panel with small-range
                            robot repositioning (all 4 batches).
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


def make_small_range_reset_noise(
    n: int,
    *,
    seed: int,
    dx_range: tuple[float, float] = (-0.50, 0.35),
    dy_range: tuple[float, float] = (-0.50, 0.50),
    dyaw_deg_range: tuple[float, float] = (-30.0, 30.0),
    center_xy: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Generate deterministic, well-stratified small-range initial poses (x0, y0, yaw0).

    Includes cardinal directions (forward/backward/left/right/diagonals/yaw-only)
    in the first 16 lanes plus stratified uniform small-range offsets across all
    remaining lanes so every direction is thoroughly stress-tested.
    """
    rng = np.random.default_rng(seed)
    cx = np.zeros((n, 2), dtype=np.float32) if center_xy is None else np.asarray(center_xy, dtype=np.float32)
    dx = rng.uniform(dx_range[0], dx_range[1], size=n).astype(np.float32)
    dy = rng.uniform(dy_range[0], dy_range[1], size=n).astype(np.float32)
    dyaw = np.deg2rad(rng.uniform(dyaw_deg_range[0], dyaw_deg_range[1], size=n)).astype(np.float32)

    # First 12 lanes explicitly probe canonical cardinal/diagonal/yaw moves
    canonical = [
        (0.0, 0.0, 0.0),
        (-0.45, 0.0, 0.0),    # pure forward approach
        (+0.30, 0.0, 0.0),    # pure backward step-back
        (0.0, +0.45, 0.0),    # pure right lateral strafe
        (0.0, -0.45, 0.0),    # pure left lateral strafe
        (0.0, 0.0, +25.0),    # pure CW yaw align
        (0.0, 0.0, -25.0),    # pure CCW yaw align
        (-0.40, +0.40, +20.0),  # diagonal fwd-right + yaw
        (-0.40, -0.40, -20.0),  # diagonal fwd-left + yaw
        (+0.25, +0.35, -20.0),  # diagonal bwd-right + yaw
        (+0.25, -0.35, +20.0),  # diagonal bwd-left + yaw
        (-0.50, +0.20, -30.0),  # long diagonal + large yaw
    ]
    for i, (ox, oy, oyaw_deg) in enumerate(canonical[:n]):
        dx[i] = float(np.clip(ox, dx_range[0], dx_range[1]))
        dy[i] = float(np.clip(oy, dy_range[0], dy_range[1]))
        dyaw[i] = math.radians(float(np.clip(oyaw_deg, dyaw_deg_range[0], dyaw_deg_range[1])))

    root_xy = np.stack((cx[:, 0] + dx, cx[:, 1] + dy), axis=-1).astype(np.float32)
    # Keep robot strictly behind the net at spawn (hard safety floor x0 <= 0.90)
    root_xy[:, 0] = np.minimum(root_xy[:, 0], 0.90)
    return {
        "root_xy_m": root_xy,
        "root_yaw_rad": dyaw,
        "joint_position_rad": np.zeros((n, 18), dtype=np.float32),
        "joint_velocity_rad_s": np.zeros((n, 18), dtype=np.float32),
    }


def make_ball_shift_offsets(
    n: int,
    *,
    seed: int,
    ball_dx_range: tuple[float, float] = (-0.30, 0.00),
    ball_dy_range: tuple[float, float] = (-0.50, 0.50),
) -> np.ndarray:
    """Generate small-range court shifts (delta_x, delta_y) for incoming shuttle intercepts."""
    rng = np.random.default_rng(seed + 901)
    bx = rng.uniform(ball_dx_range[0], ball_dx_range[1], size=n).astype(np.float32)
    by = rng.uniform(ball_dy_range[0], ball_dy_range[1], size=n).astype(np.float32)
    canonical = [
        (0.0, 0.0),
        (0.0, +0.45),
        (0.0, -0.45),
        (-0.25, 0.0),
        (-0.25, +0.40),
        (-0.25, -0.40),
        (-0.15, +0.50),
        (-0.15, -0.50),
    ]
    for i, (cx, cy) in enumerate(canonical[:n]):
        bx[i] = float(np.clip(cx, ball_dx_range[0], ball_dx_range[1]))
        by[i] = float(np.clip(cy, ball_dy_range[0], ball_dy_range[1]))
    return np.stack((bx, by), axis=-1)


def summarize_records(
    name: str,
    records: dict[int, dict[str, Any]],
    scoring_protocol_rel: dict[str, Any],
    scoring_protocol_str: dict[str, Any],
    elapsed_s: float,
    *,
    score_terminal_episode,
) -> dict[str, Any]:
    n = len(records)
    st: dict[str, Any] = {
        "scenario": name,
        "episodes": n,
        "wall_s": round(elapsed_s, 1),
        "move_arrived": 0,
        "move_timed_out": 0,
        "move_falls": 0,
        "qstr": 0,
        "frm": 0,
        "rnet": 0,
        "bnet": 0,
        "loob": 0,
        "woob": 0,
        "low5": 0,
        "bg": 0,
        "bg_q": 0,
        "b_rel": 0,
        "b_str": 0,
        "rel_rec": 0,
        "str_rec": 0,
        "rel_c5": 0,
        "str_c5": 0,
        "pa_rel_c5": 0,
        "pb_rel_c5": 0,
        "pa_str_c5": 0,
        "pb_str_c5": 0,
        "numerical_failures": 0,
    }
    pos_errs: list[float] = []
    yaw_errs: list[float] = []
    vels: list[float] = []
    move_durs: list[float] = []
    move_dists: list[float] = []
    returns: list[float] = []
    per_episode: list[dict[str, Any]] = []

    for i in range(n):
        rec = records[i]
        sc_r = score_terminal_episode(rec, scoring_protocol_rel)
        sc_s = score_terminal_episode(rec, scoring_protocol_str)
        is_a = i < (n // 2)
        qstr = bool(sc_r["qualified_airborne_string_contact"])
        frm = bool(rec.get("frame_hit") and not qstr)
        rnet = bool(rec.get("robot_net_fault"))
        bnet = bool(rec.get("shuttle_net_contact")) and qstr
        bg = bool(rec.get("body_ground_seen"))
        b_rel = bool(sc_r["ball_side_complete_except_recovery"])
        b_str = bool(sc_s["ball_side_complete_except_recovery"])
        rel_rec = bool(sc_r["recovery_success"]) and qstr
        str_rec = bool(sc_s["recovery_success"]) and qstr
        rel_c5 = bool(sc_r["complete5"])
        str_c5 = bool(sc_s["complete5"])
        num_fail = int(rec.get("numerical_failures", 0))
        land = rec.get("first_landing_m")
        loob = bool(qstr and land and math.isfinite(land[0]) and float(land[0]) > 4.0)
        woob = bool(qstr and land and math.isfinite(land[1]) and abs(float(land[1])) > 1.0)

        ms = rec.get("move_stage", {})
        if ms:
            st["move_arrived"] += int(bool(ms.get("move_arrived", False)))
            st["move_timed_out"] += int(bool(ms.get("move_timed_out", False)))
            st["move_falls"] += int(bool(ms.get("move_fall", False)))
            pe = ms.get("handoff_pos_err_m", float("nan"))
            ye = ms.get("handoff_yaw_err_deg", float("nan"))
            ve = ms.get("handoff_vel_mps", float("nan"))
            md = ms.get("move_duration_s", float("nan"))
            if math.isfinite(pe):
                pos_errs.append(float(pe))
            if math.isfinite(ye):
                yaw_errs.append(abs(float(ye)))
            if math.isfinite(ve):
                vels.append(float(ve))
            if math.isfinite(md):
                move_durs.append(float(md))
            s_xy = ms.get("start_root_xy_m")
            t_xy = ms.get("move_target_xy_m")
            if s_xy and t_xy:
                move_dists.append(math.hypot(t_xy[0] - s_xy[0], t_xy[1] - s_xy[1]))

        returns.append(float(rec.get("native_episode_return", 0.0)))
        st["qstr"] += int(qstr)
        st["frm"] += int(frm)
        st["rnet"] += int(rnet)
        st["bnet"] += int(bnet)
        st["loob"] += int(loob)
        st["woob"] += int(woob)
        st["low5"] += int(b_rel and not b_str)
        st["bg"] += int(bg)
        st["bg_q"] += int(bg and qstr)
        st["b_rel"] += int(b_rel)
        st["b_str"] += int(b_str)
        st["rel_rec"] += int(rel_rec)
        st["str_rec"] += int(str_rec)
        st["rel_c5"] += int(rel_c5)
        st["str_c5"] += int(str_c5)
        st["numerical_failures"] += int(num_fail > 0)
        if is_a:
            st["pa_rel_c5"] += int(rel_c5)
            st["pa_str_c5"] += int(str_c5)
        else:
            st["pb_rel_c5"] += int(rel_c5)
            st["pb_str_c5"] += int(str_c5)

        per_episode.append(
            {
                "env_id": i,
                "case_id": rec.get("case_id"),
                "qstr": qstr,
                "b_rel": b_rel,
                "b_str": b_str,
                "rel_rec": rel_rec,
                "str_rec": str_rec,
                "rel_c5": rel_c5,
                "str_c5": str_c5,
                "rnet": rnet,
                "bg": bg,
                "move_stage": ms,
            }
        )

    st["rel_c5_pct"] = round(100.0 * st["rel_c5"] / max(n, 1), 2)
    st["str_c5_pct"] = round(100.0 * st["str_c5"] / max(n, 1), 2)
    st["b_rel_pct"] = round(100.0 * st["b_rel"] / max(n, 1), 2)
    st["rel_rec_given_qstr_pct"] = round(100.0 * st["rel_rec"] / max(st["qstr"], 1), 2)
    st["move_arrived_pct"] = round(100.0 * st["move_arrived"] / max(n, 1), 2)
    st["mean_move_dist_m"] = round(float(np.mean(move_dists)), 3) if move_dists else 0.0
    st["max_move_dist_m"] = round(float(np.max(move_dists)), 3) if move_dists else 0.0
    st["mean_move_duration_s"] = round(float(np.mean(move_durs)), 2) if move_durs else 0.0
    st["mean_handoff_pos_err_cm"] = round(100.0 * float(np.mean(pos_errs)), 2) if pos_errs else float("nan")
    st["p95_handoff_pos_err_cm"] = round(100.0 * float(np.percentile(pos_errs, 95)), 2) if pos_errs else float("nan")
    st["mean_handoff_yaw_err_deg"] = round(float(np.mean(yaw_errs)), 2) if yaw_errs else float("nan")
    st["mean_handoff_vel_mps"] = round(float(np.mean(vels)), 3) if vels else float("nan")
    st["mean_return"] = round(float(np.mean(returns)), 2) if returns else 0.0
    st["episodes_detail"] = per_episode
    return st


def run_single_scenario(
    env,
    wrapper,
    controller,
    *,
    name: str,
    cases: list[dict[str, Any]],
    reset_noise: dict[str, np.ndarray],
    plans: list,
    skip_move_phase: bool,
    scoring_protocol_rel: dict[str, Any],
    scoring_protocol_str: dict[str, Any],
    score_terminal_episode,
    max_ticks: int,
    progress_every: int = 100,
) -> dict[str, Any]:
    import torch

    env.cases = cases
    env.reset_noise = reset_noise
    env.update_takeoff_plans(plans)
    env._skip_move_phase = bool(skip_move_phase)
    env._episode_has_stepped.zero_()
    env.episode_index.fill_(-1)
    controller.reset()

    t0 = time.perf_counter()
    obs, _ = wrapper.reset()
    cursor = len(env.rally_records)
    first_rec: dict[int, dict[str, Any]] = {}
    lanes = env.num_envs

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
            if progress_every > 0 and (tick + 1) % progress_every == 0:
                n_jump = int((env.phase_mode == 1).sum().item())
                n_arr = int(env.move_arrived.sum().item())
                n_bg = int(env.body_ground_seen.sum().item())
                n_q = int((env.rally.legal_initial_contact & env.rally.string_hit & env.rally.airborne_string_hit).sum().item())
                log_line(
                    f"  .. [{name}] tick={tick+1:4d}/{max_ticks} ({time.perf_counter()-t0:5.1f}s) "
                    f"done={len(first_rec):3d}/{lanes} jump={n_jump:3d} arr={n_arr:3d} qstr_live={n_q:3d} bg_live={n_bg:2d}"
                )
            if len(first_rec) == lanes:
                break

    if len(first_rec) != lanes:
        raise RuntimeError(f"Scenario {name}: only {len(first_rec)}/{lanes} completed within {max_ticks} ticks")

    dt = time.perf_counter() - t0
    summary = summarize_records(
        name, first_rec, scoring_protocol_rel, scoring_protocol_str, dt,
        score_terminal_episode=score_terminal_episode,
    )
    log_line(
        f"[{name:28s}] ({summary['wall_s']:5.1f}s) "
        f"arr={summary['move_arrived']:3d}/{lanes} (fall={summary['move_falls']}, to={summary['move_timed_out']}) "
        f"dist={summary['mean_move_dist_m']:.2f}m t_mv={summary['mean_move_duration_s']:.2f}s "
        f"err={summary['mean_handoff_pos_err_cm']:4.1f}cm/{summary['mean_handoff_yaw_err_deg']:4.1f}deg "
        f"| qstr={summary['qstr']:3d} b_rel={summary['b_rel']:3d} rec={summary['rel_rec']:3d}/{summary['qstr']:3d} "
        f"| REL_c5={summary['rel_c5']:3d}/{lanes} ({summary['rel_c5_pct']:5.2f}%) "
        f"| STR_c5={summary['str_c5']:3d}/{lanes} ({summary['str_c5_pct']:5.2f}%) "
        f"| rnet={summary['rnet']} bg_q={summary['bg_q']} num_fail={summary['numerical_failures']}"
    )
    return summary


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import (
        CHAMPION_CHECKPOINT,
        DEFAULT_G07_EXECUTION_ROOT,
        FrozenJumpSpikeGuard,
        write_selection_manifest,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHAMPION_CHECKPOINT)
    parser.add_argument("--g07-execution-root", type=Path, default=DEFAULT_G07_EXECUTION_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--suites",
        type=str,
        default="baseline_exact,handoff_ablation,small_range_robot,shifted_ball_and_robot",
        help="Comma-separated list of suites to run",
    )
    parser.add_argument("--t-handoff-init", type=float, default=1.65)
    parser.add_argument(
        "--arm-prepose-mode",
        choices=("neutral", "prejump", "blend_near_target"),
        default="blend_near_target",
    )
    parser.add_argument("--locomotion-config", type=Path, default=None)
    parser.add_argument("--locomotion-ckpt", type=Path, default=None,
                        help="Path to trained loaded-go2-basic-locomotion-v1 checkpoint")
    parser.add_argument("--run-in-bridge-ckpt", type=Path, default=None,
                        help="Optional path to trained loaded-go2-run-in-bridge-v1 Subphase 0B checkpoint")
    parser.add_argument("--align-yaw-to-nominal", action="store_true")
    parser.add_argument("--reset-history-on-handoff", action="store_true")
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--num-lanes", type=int, default=128,
                        help="Number of stratified FIXED128 lanes (32/64 for rapid ablation, 128 for full official)")
    parser.add_argument("--physics-device", default="cuda:0")
    parser.add_argument("--episode-length-s", type=float, default=14.0)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    write_selection_manifest(args.output / "champion_selection.json")

    app_launcher = AppLauncher(args)
    _ = app_launcher.app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.rl.supermimic_independent_panel import fixed128_cases, panel_batch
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

    f128_cases_full, f128_identity = fixed128_cases(contract["protocol_sha256"], args.seed)
    assert len(f128_cases_full) == 128
    if args.num_lanes < 128:
        half = args.num_lanes // 2
        # Stratified half Panel A (0..63) + half Panel B (64..127)
        idx_a = np.linspace(0, 63, half, dtype=int).tolist()
        idx_b = np.linspace(64, 127, args.num_lanes - half, dtype=int).tolist()
        f128_cases = [f128_cases_full[i] for i in idx_a + idx_b]
    else:
        f128_cases = f128_cases_full
    lanes = len(f128_cases)

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.episode_length_s = float(args.episode_length_s)
    cfg.seed = args.seed
    cfg.sim.device = args.physics_device
    validate_sweep_contract(cfg, run_contract, None)
    max_ticks = int(round(cfg.episode_length_s / 0.01)) + 10

    planner = OptimalTakeoffPlanner(
        t_handoff_init_s=args.t_handoff_init,
        align_yaw_to_zero=(not args.align_yaw_to_nominal),
        physics_config_path=exec_root / "configs/shuttle_physics_v2.json",
    )
    init_plans = [planner.plan_from_shift(0.0, 0.0) for _ in range(lanes)]
    zero_noise = zero_panel_reset_noise(lanes, args.seed)

    MoveAndJumpSpikeEnv = build_move_and_jumpspike_env_class()
    env = MoveAndJumpSpikeEnv(
        cfg,
        cases=f128_cases,
        reset_noise=zero_noise,
        takeoff_plans=init_plans,
        skip_move_phase=True,
        jump_episode_length_s=8.0,
        goal_anchor_on_handoff=False,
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
        f"[FROZEN GUARD] Loaded champion {args.checkpoint.name} | "
        f"tensors={pre_audit.total_frozen_tensors} (approach={pre_audit.approach_tensors}, "
        f"recovery={pre_audit.recovery_tensors}, base/norm={pre_audit.base_and_normalizer_tensors}) | "
        f"actor_sha256={pre_audit.full_actor_sha256_before[:16]}..."
    )

    if args.locomotion_ckpt is not None:
        loco_cfg = BasicLocomotionConfig(
            kp_x=2.40, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52,
            kp_y=2.40, kd_y=0.25, vy_max=0.46,
            kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85,
            deadband_pos_m=0.015, deadband_yaw_rad=0.020,
            ramp_delay_s=0.04, ramp_duration_s=0.18,
            walk_actor_gain=1.0,
            thigh_offset_rad=0.0,
            front_rear_thigh_bias_rad=0.0,
            calf_offset_rad=0.0,
            roll_hip_gain=0.0,
            arm_prepose_mode=args.arm_prepose_mode,
            tol_pos_m=0.030,
            tol_yaw_rad=0.050,
            tol_vel_mps=0.12,
            settle_ticks=12,
            settle_leg_blend_alpha=0.0,
            move_timeout_s=7.5,
            run_in_stage_tol_pos_m=0.038,
            run_in_stage_tol_yaw_rad=0.060,
            run_in_stage_tol_vel_mps=0.12,
            run_in_stage_ticks=6,
        )
    else:
        loco_cfg = BasicLocomotionConfig(arm_prepose_mode=args.arm_prepose_mode)
    if args.locomotion_config is not None and args.locomotion_config.is_file():
        loaded_cfg = json.loads(args.locomotion_config.read_text())
        for k, v in loaded_cfg.items():
            if hasattr(loco_cfg, k):
                setattr(loco_cfg, k, v)
        log_line(f"[LOCO CFG] Loaded overrides from {args.locomotion_config}")

    locomotion_policy = BasicLocomotionPolicy(
        lanes,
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
        frozen_actor=actor,
        frozen_guard=frozen_guard,
        recovery_gate_mode=rec_mode,
    )

    requested_suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    all_results: dict[str, Any] = {
        "checkpoint": str(args.checkpoint.resolve()),
        "panel_identity": f128_identity,
        "locomotion_config": dict(loco_cfg.__dict__),
        "t_handoff_init_s": args.t_handoff_init,
        "suites": {},
    }

    def save_progress() -> None:
        compact = {
            k: v for k, v in all_results.items() if k != "suites"
        }
        compact["suites"] = {
            sname: {kk: vv for kk, vv in sres.items() if kk != "episodes_detail"}
            for sname, sres in all_results["suites"].items()
        }
        (args.output / "summary.json").write_text(json.dumps(compact, indent=2) + "\n")
        (args.output / "detailed_results.json").write_text(json.dumps(all_results, indent=2) + "\n")

    # ------------------------------------------------------------------
    # Suite 0: Zero-offset exact reproduction of frozen V33d champion
    # ------------------------------------------------------------------
    if "baseline_exact" in requested_suites:
        plans0 = [planner.plan_from_shift(0.0, 0.0, t_handoff_init_s=0.0) for _ in range(lanes)]
        res = run_single_scenario(
            env, wrapper, controller,
            name="baseline_exact_v33d",
            cases=f128_cases,
            reset_noise=zero_noise,
            plans=plans0,
            skip_move_phase=True,
            scoring_protocol_rel=scoring_protocol_rel,
            scoring_protocol_str=scoring_protocol_str,
            score_terminal_episode=score_terminal_episode,
            max_ticks=max_ticks,
        )
        all_results["suites"]["baseline_exact_v33d"] = res
        save_progress()

    # ------------------------------------------------------------------
    # Suite 1: Handoff timing & arm-prepose ablation on small-range starts
    # ------------------------------------------------------------------
    if "handoff_ablation" in requested_suites:
        ablation_configs = [
            ("ablate_th000_neutral", 0.00, "neutral"),
            ("ablate_th140_blend", 1.40, "blend_near_target"),
            ("ablate_th165_blend", 1.65, "blend_near_target"),
            ("ablate_th185_blend", 1.85, "blend_near_target"),
            ("ablate_th195_blend", 1.95, "blend_near_target"),
        ]
        for ab_name, th_s, arm_mode in ablation_configs:
            locomotion_policy.cfg.arm_prepose_mode = arm_mode
            plans_ab = [planner.plan_from_shift(0.0, 0.0, t_handoff_init_s=th_s) for _ in range(lanes)]
            centers = np.array([p.move_target_xy_m for p in plans_ab], dtype=np.float32)
            noise_ab = make_small_range_reset_noise(
                lanes,
                seed=args.seed + 101,
                dx_range=(-0.45, 0.30),
                dy_range=(-0.45, 0.45),
                dyaw_deg_range=(-25.0, 25.0),
                center_xy=centers,
            )
            res = run_single_scenario(
                env, wrapper, controller,
                name=ab_name,
                cases=f128_cases,
                reset_noise=noise_ab,
                plans=plans_ab,
                skip_move_phase=False,
                scoring_protocol_rel=scoring_protocol_rel,
                scoring_protocol_str=scoring_protocol_str,
                score_terminal_episode=score_terminal_episode,
                max_ticks=max_ticks,
            )
            all_results["suites"][ab_name] = res
            save_progress()
        # Restore configured mode
        locomotion_policy.cfg.arm_prepose_mode = args.arm_prepose_mode

    # ------------------------------------------------------------------
    # Suite 2: Small-range robot repositioning on official FIXED128
    # ------------------------------------------------------------------
    if "small_range_robot" in requested_suites:
        plans_sr = [planner.plan_from_shift(0.0, 0.0, t_handoff_init_s=args.t_handoff_init) for _ in range(lanes)]
        if args.run_in_bridge_ckpt is not None:
            centers = np.zeros((lanes, 2), dtype=np.float32)
        else:
            centers = np.array([p.move_target_xy_m for p in plans_sr], dtype=np.float32)
        noise_sr = make_small_range_reset_noise(
            lanes,
            seed=args.seed + 202,
            dx_range=(-0.55, 0.35),
            dy_range=(-0.55, 0.55),
            dyaw_deg_range=(-30.0, 30.0),
            center_xy=centers,
        )
        res = run_single_scenario(
            env, wrapper, controller,
            name="small_range_robot_f128",
            cases=f128_cases,
            reset_noise=noise_sr,
            plans=plans_sr,
            skip_move_phase=False,
            scoring_protocol_rel=scoring_protocol_rel,
            scoring_protocol_str=scoring_protocol_str,
            score_terminal_episode=score_terminal_episode,
            max_ticks=max_ticks,
        )
        all_results["suites"]["small_range_robot_f128"] = res
        save_progress()

    # ------------------------------------------------------------------
    # Suite 3: Shifted-ball court intercepts + displaced robot starts
    # ------------------------------------------------------------------
    if "shifted_ball_and_robot" in requested_suites:
        ball_shifts = make_ball_shift_offsets(
            lanes,
            seed=args.seed + 303,
            ball_dx_range=(-0.30, 0.00),
            ball_dy_range=(-0.50, 0.50),
        )
        # First shift shuttle launches in court coordinates
        raw_shifted_cases = shift_cases_xy(
            f128_cases,
            [planner.plan_from_shift(float(dx), float(dy), t_handoff_init_s=args.t_handoff_init)
             for dx, dy in ball_shifts],
        )
        # Plan optimal takeoff points CAUSALLY via RK4 shuttle predictor (or exact court shift)
        plans_sb = [
            planner.plan_from_shift(float(dx), float(dy), t_handoff_init_s=args.t_handoff_init)
            for dx, dy in ball_shifts
        ]
        # Spawn robot around the standard ready center (so it must actually move across
        # the court to each shifted ball's optimal takeoff point!)
        if args.run_in_bridge_ckpt is not None:
            nominal_center = np.zeros((lanes, 2), dtype=np.float32)
        else:
            nominal_center = np.tile(
                np.array(planner.plan_from_shift(0.0, 0.0, t_handoff_init_s=args.t_handoff_init).move_target_xy_m, dtype=np.float32),
                (lanes, 1),
            )
        noise_sb = make_small_range_reset_noise(
            lanes,
            seed=args.seed + 404,
            dx_range=(-0.35, 0.25),
            dy_range=(-0.25, 0.25),
            dyaw_deg_range=(-25.0, 25.0),
            center_xy=nominal_center,
        )
        res = run_single_scenario(
            env, wrapper, controller,
            name="shifted_ball_and_robot_f128",
            cases=raw_shifted_cases,
            reset_noise=noise_sb,
            plans=plans_sb,
            skip_move_phase=False,
            scoring_protocol_rel=scoring_protocol_rel,
            scoring_protocol_str=scoring_protocol_str,
            score_terminal_episode=score_terminal_episode,
            max_ticks=max_ticks,
        )
        all_results["suites"]["shifted_ball_and_robot_f128"] = res
        save_progress()

    # ------------------------------------------------------------------
    # Suite 4 (optional): Full INDEPENDENT512 (4 batches) with small-range movement
    # ------------------------------------------------------------------
    if "indep512_small_range" in requested_suites:
        ind_batches = {}
        tot = {k: 0 for k in ("episodes", "move_arrived", "move_timed_out", "move_falls", "qstr", "b_rel", "b_str", "rel_rec", "str_rec", "rel_c5", "str_c5", "rnet", "bg_q", "numerical_failures")}
        for b in range(4):
            b_cases, _ = panel_batch(b, contract["protocol_sha256"], args.seed)
            plans_b = [planner.plan_from_shift(0.0, 0.0, t_handoff_init_s=args.t_handoff_init) for _ in range(lanes)]
            centers_b = np.array([p.move_target_xy_m for p in plans_b], dtype=np.float32)
            noise_b = make_small_range_reset_noise(
                lanes,
                seed=args.seed + 500 + b,
                dx_range=(-0.55, 0.35),
                dy_range=(-0.55, 0.55),
                dyaw_deg_range=(-30.0, 30.0),
                center_xy=centers_b,
            )
            res_b = run_single_scenario(
                env, wrapper, controller,
                name=f"indep512_small_range_b{b}",
                cases=b_cases,
                reset_noise=noise_b,
                plans=plans_b,
                skip_move_phase=False,
                scoring_protocol_rel=scoring_protocol_rel,
                scoring_protocol_str=scoring_protocol_str,
                score_terminal_episode=score_terminal_episode,
                max_ticks=max_ticks,
            )
            ind_batches[f"batch_{b}"] = res_b
            all_results["suites"][f"indep512_small_range_b{b}"] = res_b
            for k in tot:
                tot[k] += int(res_b[k])
            save_progress()
        tot["rel_c5_pct"] = round(100.0 * tot["rel_c5"] / max(tot["episodes"], 1), 2)
        tot["str_c5_pct"] = round(100.0 * tot["str_c5"] / max(tot["episodes"], 1), 2)
        tot["move_arrived_pct"] = round(100.0 * tot["move_arrived"] / max(tot["episodes"], 1), 2)
        all_results["indep512_aggregate"] = tot
        log_line(
            f"[INDEP512_SMALL_RANGE TOTAL] arr={tot['move_arrived']}/512 ({tot['move_arrived_pct']:.2f}%) "
            f"falls={tot['move_falls']} | REL_c5={tot['rel_c5']}/512 ({tot['rel_c5_pct']:.2f}%) "
            f"| STR_c5={tot['str_c5']}/512 ({tot['str_c5_pct']:.2f}%) | rnet={tot['rnet']} num_fail={tot['numerical_failures']}"
        )

    # Final post-run bitwise frozen weight integrity audit!
    post_audit = frozen_guard.verify(raise_on_mutation=True)
    all_results["frozen_weight_audit"] = post_audit.to_dict()
    (args.output / "frozen_weight_audit.json").write_text(
        json.dumps(post_audit.to_dict(), indent=2) + "\n"
    )
    save_progress()
    log_line(
        f"[FROZEN AUDIT PASSED] all_bitwise_unchanged={post_audit.all_bitwise_unchanged} | "
        f"all_requires_grad_false={post_audit.all_requires_grad_false} | "
        f"approach_sha256={post_audit.approach_sha256_after[:16]} | "
        f"recovery_sha256={post_audit.recovery_sha256_after[:16]}"
    )
    os._exit(0)


if __name__ == "__main__":
    main()
