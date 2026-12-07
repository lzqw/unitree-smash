#!/usr/bin/env python3
"""Fast GPU PhysX omnidirectional locomotion stress test & parameter tuner for BasicLocomotionPolicy.

Tests loaded Go2 + PiPER + Racket movement across 32 diverse small-range
initial offsets (forward, backward, left strafe, right strafe, 4 diagonals,
CW/CCW yaw turns, and combined SE(2) offsets up to ~0.75 m & ±40 deg) at
physics_dt = 0.001 s (~16x faster than 62.5 us ball-contact physics) so
omnidirectional locomotion gains, payload offsets, and settling criteria can
be verified and tuned in ~15 seconds per sweep before full 62.5 us end-to-end
jump-spike validation.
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

import numpy as np

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path(__file__).resolve().parent
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(HERE), str(REC_ROOT), str(REC_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def build_omnidirectional_test_grid(n: int = 32, target_xy=(0.50, 0.01)) -> tuple[dict[str, np.ndarray], list[str]]:
    """32 diverse small-range SE(2) test cases covering every direction and yaw."""
    # (label, dx_from_target, dy_from_target, dyaw_deg)
    specs = [
        ("zero_0", 0.00, 0.00, 0.0),
        ("fwd_25", -0.25, 0.00, 0.0),
        ("fwd_50", -0.50, 0.00, 0.0),
        ("fwd_70", -0.70, 0.00, 0.0),
        ("bwd_20", +0.20, 0.00, 0.0),
        ("bwd_35", +0.35, 0.00, 0.0),
        ("bwd_50", +0.50, 0.00, 0.0),
        ("left_25", 0.00, -0.25, 0.0),
        ("left_45", 0.00, -0.45, 0.0),
        ("left_60", 0.00, -0.60, 0.0),
        ("right_25", 0.00, +0.25, 0.0),
        ("right_45", 0.00, +0.45, 0.0),
        ("right_60", 0.00, +0.60, 0.0),
        ("yaw_p15", 0.00, 0.00, +15.0),
        ("yaw_m15", 0.00, 0.00, -15.0),
        ("yaw_p30", 0.00, 0.00, +30.0),
        ("yaw_m30", 0.00, 0.00, -30.0),
        ("yaw_p45", 0.00, 0.00, +45.0),
        ("yaw_m45", 0.00, 0.00, -45.0),
        ("diag_fl_40", -0.40, -0.40, 0.0),
        ("diag_fr_40", -0.40, +0.40, 0.0),
        ("diag_bl_30", +0.30, -0.35, 0.0),
        ("diag_br_30", +0.30, +0.35, 0.0),
        ("se2_fl_yp25", -0.45, -0.35, +25.0),
        ("se2_fr_ym25", -0.45, +0.35, -25.0),
        ("se2_fl_ym30", -0.50, -0.40, -30.0),
        ("se2_fr_yp30", -0.50, +0.40, +30.0),
        ("se2_bl_yp20", +0.25, -0.40, +20.0),
        ("se2_br_ym20", +0.25, +0.40, -20.0),
        ("se2_bl_ym30", +0.30, -0.30, -30.0),
        ("se2_br_yp30", +0.30, +0.30, +30.0),
        ("se2_long_65", -0.55, +0.45, -35.0),
    ]
    specs = specs[:n]
    tx, ty = float(target_xy[0]), float(target_xy[1])
    root_xy = np.array([[tx + s[1], ty + s[2]] for s in specs], dtype=np.float32)
    root_yaw = np.deg2rad(np.array([s[3] for s in specs], dtype=np.float32))
    labels = [s[0] for s in specs]
    noise = {
        "root_xy_m": root_xy,
        "root_yaw_rad": root_yaw,
        "joint_position_rad": np.zeros((len(specs), 18), dtype=np.float32),
        "joint_velocity_rad_s": np.zeros((len(specs), 18), dtype=np.float32),
    }
    return noise, labels


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--locomotion-ckpt", type=Path, default=None)
    parser.add_argument("--g07-execution-root", type=Path, default=DEFAULT_G07_EXECUTION_ROOT)
    parser.add_argument("--physics-dt", type=float, default=0.001)
    parser.add_argument("--move-seconds", type=float, default=5.5)
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--physics-device", default="cuda:0")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app_launcher = AppLauncher(args)
    _ = app_launcher.app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.tasks.stand.full_racket_env_v4 import full_racket_cfg
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1

    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from takeoff_planner import OptimalTakeoffPlanner

    exec_root = args.g07_execution_root.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    n = 32
    planner = OptimalTakeoffPlanner(t_handoff_init_s=1.65)
    plan0 = planner.plan_from_shift(0.0, 0.0)
    noise, labels = build_omnidirectional_test_grid(n, target_xy=plan0.move_target_xy_m)

    cfg = full_racket_cfg(num_envs=n, physics_dt=args.physics_dt)
    cfg.scene.env_spacing = 0.0
    cfg.ground_size_m = (64.0, 64.0, 0.1)
    cfg.episode_length_s = float(args.move_seconds) + 0.5
    cfg.sim.device = args.physics_device
    cfg.seed = args.seed

    class LocoOnlyEnv(SuperMimicEnvV1, FrozenPanelEnv):
        def _pre_physics_step(self, actions):
            # Apply direct normalized full-range targets; never launch shuttle
            self.action_delta.copy_((actions.clamp(-1.0, 1.0) - self.last_action).square().sum(1))
            self._record_action(actions)
            limits = self.robot.data.joint_pos_limits[:, self.joint_ids]
            targets = limits[..., 0] + 0.5 * (self.last_action + 1.0) * (limits[..., 1] - limits[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = targets

    env = LocoOnlyEnv(cfg, cases=None, reset_noise=noise)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device
    default_q = env.robot.data.default_joint_pos[0, env.joint_ids].clone()
    limits = env.robot.data.joint_pos_limits[0, env.joint_ids].clone()
    target_xy = torch.tensor(plan0.move_target_xy_m, dtype=torch.float32, device=device)[None].expand(n, -1)
    target_yaw = torch.full((n,), plan0.move_target_yaw_rad, dtype=torch.float32, device=device)

    if args.locomotion_ckpt is not None:
        candidates = [
            (
                "ppo_neutral_smooth",
                BasicLocomotionConfig(
                    kp_x=1.80, kd_x=0.20, vx_max_fwd=0.65, vx_max_bwd=0.48,
                    kp_y=1.80, kd_y=0.20, vy_max=0.42,
                    kp_yaw=2.00, kd_yaw=0.18, wz_max=0.75,
                    ramp_delay_s=0.04, ramp_duration_s=0.18,
                    walk_actor_gain=1.0, thigh_offset_rad=0.0,
                    front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
                    arm_prepose_mode="neutral",
                    tol_pos_m=0.040, tol_yaw_rad=0.065, tol_vel_mps=0.14, settle_ticks=12,
                    settle_leg_blend_alpha=0.0,
                ),
            ),
            (
                "ppo_brisk_neutral",
                BasicLocomotionConfig(
                    kp_x=2.20, kd_x=0.22, vx_max_fwd=0.75, vx_max_bwd=0.55,
                    kp_y=2.20, kd_y=0.22, vy_max=0.48,
                    kp_yaw=2.40, kd_yaw=0.20, wz_max=0.85,
                    ramp_delay_s=0.04, ramp_duration_s=0.18,
                    walk_actor_gain=1.0, thigh_offset_rad=0.0,
                    front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
                    arm_prepose_mode="neutral",
                    tol_pos_m=0.040, tol_yaw_rad=0.065, tol_vel_mps=0.14, settle_ticks=12,
                    settle_leg_blend_alpha=0.0,
                ),
            ),
            (
                "ppo_brisk_blend_arm",
                BasicLocomotionConfig(
                    kp_x=2.20, kd_x=0.22, vx_max_fwd=0.75, vx_max_bwd=0.55,
                    kp_y=2.20, kd_y=0.22, vy_max=0.48,
                    kp_yaw=2.40, kd_yaw=0.20, wz_max=0.85,
                    ramp_delay_s=0.04, ramp_duration_s=0.18,
                    walk_actor_gain=1.0, thigh_offset_rad=0.0,
                    front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
                    arm_prepose_mode="blend_near_target", arm_blend_radius_m=0.30,
                    tol_pos_m=0.040, tol_yaw_rad=0.065, tol_vel_mps=0.14, settle_ticks=12,
                    settle_leg_blend_alpha=0.0,
                ),
            ),
            (
                "ppo_tight_25mm",
                BasicLocomotionConfig(
                    kp_x=2.40, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52,
                    kp_y=2.40, kd_y=0.25, vy_max=0.46,
                    kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85,
                    deadband_pos_m=0.015, deadband_yaw_rad=0.020,
                    ramp_delay_s=0.04, ramp_duration_s=0.18,
                    walk_actor_gain=1.0, thigh_offset_rad=0.0,
                    front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
                    arm_prepose_mode="neutral",
                    tol_pos_m=0.030, tol_yaw_rad=0.050, tol_vel_mps=0.12, settle_ticks=12,
                    settle_leg_blend_alpha=0.0,
                ),
            ),
        ]
    else:
        candidates = [
            (
                "c0_walk_seed_exact",
                BasicLocomotionConfig(
                    kp_x=2.00, kd_x=0.15, vx_max_fwd=0.52, vx_max_bwd=0.38,
                    kp_y=1.80, kd_y=0.20, vy_max=0.35,
                    kp_yaw=2.00, kd_yaw=0.15, wz_max=0.65,
                    ramp_delay_s=0.15, ramp_duration_s=0.30,
                    walk_actor_gain=0.9264, thigh_offset_rad=0.2234,
                    front_rear_thigh_bias_rad=-0.0255, calf_offset_rad=-0.0756,
                    roll_hip_gain=-0.4383,
                    arm_prepose_mode="neutral",
                    tol_pos_m=0.045, tol_yaw_rad=0.075, tol_vel_mps=0.15, settle_ticks=12,
                    settle_leg_blend_alpha=0.0,
                ),
            ),
        ]

    steps = int(round(args.move_seconds / 0.01))
    all_out = {}

    for cname, lcfg in candidates:
        t0 = time.perf_counter()
        pol = BasicLocomotionPolicy(
            n, device, cfg=lcfg,
            locomotion_checkpoint=args.locomotion_ckpt,
            manifest_path=exec_root / "configs/g07_go2_walk_transfer.json",
            execution_root=exec_root,
        )
        env._episode_has_stepped.zero_()
        env.episode_index.fill_(-1)
        obs, _ = wrapper.reset()
        arrived_tick = torch.full((n,), -1, dtype=torch.long, device=device)
        arrived_pos_err = torch.full((n,), float("nan"), device=device)
        arrived_yaw_err = torch.full((n,), float("nan"), device=device)
        arrived_vel = torch.full((n,), float("nan"), device=device)
        arrived_z = torch.full((n,), float("nan"), device=device)
        fallen = torch.zeros(n, dtype=torch.bool, device=device)

        with torch.inference_mode():
            p_obs = obs["policy"]
            for tick in range(steps):
                root_local = env.robot.data.root_link_pos_w - env.scene.env_origins
                root_xy = root_local[:, :2]
                root_yaw = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                act, info = pol.act(
                    public_obs=p_obs,
                    root_xy=root_xy,
                    root_yaw=root_yaw,
                    target_xy=target_xy,
                    target_yaw=target_yaw,
                    default_joint_pos=default_q,
                    joint_limits=limits,
                )
                obs_n, _, _, _ = wrapper.step(act)
                p_obs = obs_n["policy"]
                fallen |= env.body_ground_seen | (env.robot.data.root_pos_w[:, 2] < 0.12)
                newly = info["settled_ready"] & (arrived_tick < 0)
                if bool(newly.any()):
                    arrived_tick[newly] = tick + 1
                    arrived_pos_err[newly] = info["pos_err_m"][newly]
                    arrived_yaw_err[newly] = torch.rad2deg(info["yaw_err_rad"][newly]).abs()
                    arrived_vel[newly] = info["horiz_speed_mps"][newly]
                    arrived_z[newly] = root_local[newly, 2]
                if bool(((arrived_tick >= 0) | fallen).all()):
                    break

        # Final stats for any unarrived lanes
        root_local = env.robot.data.root_link_pos_w - env.scene.env_origins
        final_pos_err = (target_xy - root_local[:, :2]).norm(dim=-1)
        final_yaw_err = torch.rad2deg(
            torch.atan2(
                torch.sin(target_yaw - yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)),
                torch.cos(target_yaw - yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)),
            )
        ).abs()

        arr_mask = (arrived_tick >= 0) & (~fallen)
        n_arr = int(arr_mask.sum().item())
        n_fall = int(fallen.sum().item())
        mean_t = float(arrived_tick[arr_mask].float().mean().item() * 0.01) if n_arr else float("nan")
        mean_pe = float(arrived_pos_err[arr_mask].mean().item() * 100.0) if n_arr else float("nan")
        mean_ye = float(arrived_yaw_err[arr_mask].mean().item()) if n_arr else float("nan")
        mean_z = float(arrived_z[arr_mask].mean().item()) if n_arr else float("nan")
        dt = time.perf_counter() - t0
        print(
            f"[{cname:24s}] ({dt:4.1f}s) arrived={n_arr:2d}/{n} falls={n_fall:2d} "
            f"mean_t={mean_t:4.2f}s pos_err={mean_pe:4.2f}cm yaw_err={mean_ye:4.2f}deg z={mean_z:.3f}m",
            flush=True,
        )
        per_case = []
        for i in range(n):
            per_case.append(
                {
                    "label": labels[i],
                    "arrived": bool(arr_mask[i]),
                    "fallen": bool(fallen[i]),
                    "t_s": round(float(arrived_tick[i].item()) * 0.01, 2) if arrived_tick[i] >= 0 else None,
                    "pos_err_cm": round(float((arrived_pos_err[i] if arr_mask[i] else final_pos_err[i]).item()) * 100.0, 2),
                    "yaw_err_deg": round(float((arrived_yaw_err[i] if arr_mask[i] else final_yaw_err[i]).item()), 2),
                }
            )
        failed_cases = [c for c in per_case if not c["arrived"]]
        if failed_cases:
            print("   unarrived/fallen:", [(c["label"], c["fallen"], c["pos_err_cm"], c["yaw_err_deg"]) for c in failed_cases[:8]], flush=True)
        all_out[cname] = {
            "config": dict(lcfg.__dict__),
            "arrived": n_arr,
            "total": n,
            "falls": n_fall,
            "mean_time_s": round(mean_t, 3) if math.isfinite(mean_t) else None,
            "mean_pos_err_cm": round(mean_pe, 2) if math.isfinite(mean_pe) else None,
            "mean_yaw_err_deg": round(mean_ye, 2) if math.isfinite(mean_ye) else None,
            "mean_z_m": round(mean_z, 3) if math.isfinite(mean_z) else None,
            "cases": per_case,
        }

    (args.output / "locomotion_sweep.json").write_text(json.dumps(all_out, indent=2) + "\n")
    os._exit(0)


if __name__ == "__main__":
    main()
