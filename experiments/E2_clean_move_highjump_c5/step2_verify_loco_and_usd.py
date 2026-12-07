#!/usr/bin/env python3
"""Step 2 Diagnostic: Verify exact USD mass (20.71 kg) and benchmark all user-trained
locomotion checkpoints (`v2_polish`, `v3_velgate`, `v3_exact`, `v3_entry`) under both
standard (23.5 Nm) and real-hardware (45.4 Nm calf) actuators, including harsh
initial-state perturbations (XY + Yaw + joint angle + initial velocity noise).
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

MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(MOVE_ROOT), str(REC_ROOT), str(REC_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def build_stress_grid(n: int = 32, target_xy=(0.50, 0.01), perturbed: bool = False):
    from eval_locomotion_only import build_omnidirectional_test_grid

    noise, labels = build_omnidirectional_test_grid(n, target_xy=target_xy)
    if perturbed:
        rng = np.random.default_rng(20261201)
        # Add harsh initial joint angle noise (±0.12 rad legs, ±0.08 rad arm) and joint vel (±0.5 rad/s)
        q_noise = np.zeros((n, 18), dtype=np.float32)
        q_noise[:, :12] = rng.uniform(-0.12, 0.12, size=(n, 12))
        q_noise[:, 12:] = rng.uniform(-0.08, 0.08, size=(n, 6))
        qd_noise = np.zeros((n, 18), dtype=np.float32)
        qd_noise[:, :12] = rng.uniform(-0.5, 0.5, size=(n, 12))
        noise["joint_position_rad"] = q_noise
        noise["joint_velocity_rad_s"] = qd_noise
    return noise, labels


def main():
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physics-dt", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=882072)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.tasks.stand.full_racket_env_v4 import full_racket_cfg
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz, roll_pitch_from_projected_gravity

    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    n = 32
    target_xy_tuple = (0.50, 0.00)
    noise_clean, labels = build_stress_grid(n, target_xy=target_xy_tuple, perturbed=False)
    noise_pert, _ = build_stress_grid(n, target_xy=target_xy_tuple, perturbed=True)

    cfg = full_racket_cfg(num_envs=n, physics_dt=args.physics_dt)
    cfg.scene.env_spacing = 0.0
    cfg.ground_size_m = (64.0, 64.0, 0.1)
    cfg.episode_length_s = 6.0
    cfg.sim.device = "cuda:0"
    cfg.seed = args.seed

    class LocoDiagEnv(SuperMimicEnvV1, FrozenPanelEnv):
        def _pre_physics_step(self, actions):
            self.action_delta.copy_((actions.clamp(-1.0, 1.0) - self.last_action).square().sum(1))
            self._record_action(actions)
            limits = self.robot.data.joint_pos_limits[:, self.joint_ids]
            targets = limits[..., 0] + 0.5 * (self.last_action + 1.0) * (limits[..., 1] - limits[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = targets

    env = LocoDiagEnv(cfg, cases=None, reset_noise=noise_clean)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    # 1. Measure exact PhysX total mass & joint limits
    masses_cpu = env.robot.root_physx_view.get_masses()[0].cpu().numpy()
    body_names = list(env.robot.body_names)
    total_mass_kg = float(masses_cpu.sum())
    print(f"\n[USD MASS AUDIT] {cfg.robot.spawn.usd_path}")
    print(f"  Total PhysX mass = {total_mass_kg:.4f} kg across {len(body_names)} bodies")
    for bn, bm in zip(body_names, masses_cpu):
        if bm > 0.05:
            print(f"    {bn:24s}: {bm:.4f} kg")

    default_q = env.robot.data.default_joint_pos[0, env.joint_ids].clone()
    limits = env.robot.data.joint_pos_limits[0, env.joint_ids].clone()
    print(f"\n[JOINT LIMITS & DEFAULTS]")
    jnames = [env.robot.joint_names[i] for i in env.joint_ids]
    for idx, jn in enumerate(jnames):
        print(f"  [{idx:2d}] {jn:16s} default={float(default_q[idx]):+.3f}  range=[{float(limits[idx,0]):+.3f}, {float(limits[idx,1]):+.3f}]")

    target_xy = torch.tensor(target_xy_tuple, dtype=torch.float32, device=device)[None].expand(n, -1)
    target_yaw = torch.zeros(n, dtype=torch.float32, device=device)

    all_dev = torch.arange(n, dtype=torch.long, device=device)
    eff_base = env.robot.data.joint_effort_limits.clone()
    kp_base = env.robot.data.joint_stiffness.clone()
    kd_base = env.robot.data.joint_damping.clone()
    leg_ids = list(env.joint_ids[:12])
    calf_ids = list(env.joint_ids[8:12])
    hip_thigh_ids = list(env.joint_ids[:8])
    arm_ids = list(env.joint_ids[12:])

    def set_actuators(mode: str):
        eff = eff_base.clone()
        kp = kp_base.clone()
        kd = kd_base.clone()
        if mode == "hw_45nm_kp25":
            eff[:, hip_thigh_ids] = 23.7
            eff[:, calf_ids] = 45.4
        elif mode == "hw_45nm_kp35":
            eff[:, hip_thigh_ids] = 23.7
            eff[:, calf_ids] = 45.4
            kp[:, leg_ids] = 35.0
            kd[:, leg_ids] = 1.0
        env.robot.write_joint_effort_limit_to_sim(eff, env_ids=all_dev)
        env.robot.write_joint_stiffness_to_sim(kp, env_ids=all_dev)
        env.robot.write_joint_damping_to_sim(kd, env_ids=all_dev)
        leg_act = env.robot.actuators.get("legs")
        if leg_act is not None:
            if hasattr(leg_act, "effort_limit_sim") and leg_act.effort_limit_sim is not None:
                leg_act.effort_limit_sim.copy_(eff[:, leg_act.joint_indices])
            if hasattr(leg_act, "effort_limit") and leg_act.effort_limit is not None:
                leg_act.effort_limit.copy_(eff[:, leg_act.joint_indices])
            if hasattr(leg_act, "stiffness") and leg_act.stiffness is not None:
                leg_act.stiffness.copy_(kp[:, leg_act.joint_indices])
            if hasattr(leg_act, "damping") and leg_act.damping is not None:
                leg_act.damping.copy_(kd[:, leg_act.joint_indices])

    ckpts = [
        ("v2_polish", MOVE_ROOT / "runs/loco_ppo_v2_polish/basic_locomotion_best.pt"),
        ("v3_velgate", MOVE_ROOT / "runs/loco_ppo_v3_velgate/basic_locomotion_best.pt"),
        ("v3_exact", MOVE_ROOT / "runs/loco_ppo_v3_exact/basic_locomotion_best.pt"),
        ("v3_entry", MOVE_ROOT / "runs/loco_ppo_v3_entry/basic_locomotion_best.pt"),
    ]

    tests = [
        ("v2_polish", "sim_23nm_kp25", False),
        ("v2_polish", "sim_23nm_kp25", True),
        ("v2_polish", "hw_45nm_kp25", True),
        ("v2_polish", "hw_45nm_kp35", True),
        ("v3_velgate", "sim_23nm_kp25", False),
        ("v3_velgate", "hw_45nm_kp25", True),
        ("v3_exact", "sim_23nm_kp25", False),
        ("v3_entry", "sim_23nm_kp25", False),
    ]
    ckpt_map = dict(ckpts)

    results = {}
    steps = 500  # 5.0 s
    print("\n[LOCOMOTION BENCHMARK (32 omnidirectional SE(2) cases up to 0.70 m, ±45 deg)]")
    for cname, act_mode, is_pert in tests:
        cpath = ckpt_map[cname]
        if not cpath.is_file():
            continue
        set_actuators(act_mode)
        env.reset_noise = noise_pert if is_pert else noise_clean

        lcfg = BasicLocomotionConfig(
            kp_x=2.40, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52,
            kp_y=2.40, kd_y=0.25, vy_max=0.46,
            kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85,
            deadband_pos_m=0.015, deadband_yaw_rad=0.020,
            ramp_delay_s=0.04, ramp_duration_s=0.18,
            walk_actor_gain=1.0, thigh_offset_rad=0.0,
            front_rear_thigh_bias_rad=0.0, calf_offset_rad=0.0, roll_hip_gain=0.0,
            arm_prepose_mode="neutral",
            tol_pos_m=0.030, tol_yaw_rad=0.050, tol_vel_mps=0.10, settle_ticks=15,
            settle_leg_blend_alpha=0.0,
        )
        pol = BasicLocomotionPolicy(
            n, device, cfg=lcfg,
            locomotion_checkpoint=cpath,
            manifest_path=exec_root / "configs/g07_go2_walk_transfer.json",
            execution_root=exec_root,
        )
        env._episode_has_stepped.zero_()
        env.episode_index.fill_(-1)
        obs, _ = wrapper.reset()

        arrived_tick = torch.full((n,), -1, dtype=torch.long, device=device)
        arr_pos = torch.full((n,), float("nan"), device=device)
        arr_yaw = torch.full((n,), float("nan"), device=device)
        arr_vel = torch.full((n,), float("nan"), device=device)
        arr_z = torch.full((n,), float("nan"), device=device)
        arr_tilt = torch.full((n,), float("nan"), device=device)
        fallen = torch.zeros(n, dtype=torch.bool, device=device)
        max_hip_thigh_tau = 0.0
        max_calf_tau = 0.0
        max_arm_tau = 0.0

        t0 = time.perf_counter()
        with torch.inference_mode():
            for tick in range(steps):
                root_local = env.robot.data.root_link_pos_w - env.scene.env_origins
                root_xy = root_local[:, :2]
                root_yaw = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                pub = obs["policy"] if hasattr(obs, "keys") else obs
                act, info = pol.act(
                    public_obs=pub,
                    root_xy=root_xy,
                    root_yaw=root_yaw,
                    target_xy=target_xy,
                    target_yaw=target_yaw,
                    default_joint_pos=default_q,
                    joint_limits=limits,
                )
                obs, _, dones, _ = wrapper.step(act)
                pub_next = obs["policy"] if hasattr(obs, "keys") else obs
                tau = env.robot.data.applied_torque[:, env.joint_ids].abs()
                max_hip_thigh_tau = max(max_hip_thigh_tau, float(tau[:, :8].max()))
                max_calf_tau = max(max_calf_tau, float(tau[:, 8:12].max()))
                max_arm_tau = max(max_arm_tau, float(tau[:, 12:].max()))
                fallen |= env.body_ground_seen | (dones.bool() & (env.episode_length_buf < steps - 2))
                newly = info["settled_ready"] & (arrived_tick < 0)
                if bool(newly.any()):
                    arrived_tick[newly] = tick
                    arr_pos[newly] = info["pos_err_m"][newly]
                    arr_yaw[newly] = torch.rad2deg(info["yaw_err_rad"][newly].abs())
                    arr_vel[newly] = info["horiz_speed_mps"][newly]
                    arr_z[newly] = root_local[newly, 2]
                    rl, pt = roll_pitch_from_projected_gravity(pub_next[newly, 6:9])
                    arr_tilt[newly] = torch.rad2deg(torch.hypot(rl, pt))
                if bool((arrived_tick >= 0).all()):
                    break
        dt_wall = time.perf_counter() - t0
        arr_ok = arrived_tick >= 0
        key = f"{cname}__{act_mode}__{'pert' if is_pert else 'clean'}"
        rec = {
            "arrived": int(arr_ok.sum()),
            "total": n,
            "falls": int(fallen.sum()),
            "mean_time_s": round(float(arrived_tick[arr_ok].float().mean() * 0.01), 2) if arr_ok.any() else None,
            "max_time_s": round(float(arrived_tick[arr_ok].float().max() * 0.01), 2) if arr_ok.any() else None,
            "mean_pos_cm": round(float(arr_pos[arr_ok].mean() * 100.0), 2) if arr_ok.any() else None,
            "p95_pos_cm": round(float(torch.quantile(arr_pos[arr_ok], 0.95) * 100.0), 2) if arr_ok.any() else None,
            "mean_yaw_deg": round(float(arr_yaw[arr_ok].mean()), 2) if arr_ok.any() else None,
            "mean_vel_mps": round(float(arr_vel[arr_ok].mean()), 3) if arr_ok.any() else None,
            "mean_z_cm": round(float(arr_z[arr_ok].mean() * 100.0), 2) if arr_ok.any() else None,
            "mean_tilt_deg": round(float(arr_tilt[arr_ok].mean()), 2) if arr_ok.any() else None,
            "max_hip_thigh_tau_nm": round(max_hip_thigh_tau, 2),
            "max_calf_tau_nm": round(max_calf_tau, 2),
            "max_arm_tau_nm": round(max_arm_tau, 2),
            "wall_s": round(dt_wall, 1),
        }
        results[key] = rec
        print(
            f"  {key:38s} | arr={rec['arrived']:2d}/32 fall={rec['falls']} | "
            f"t={rec['mean_time_s']}s (max {rec['max_time_s']}s) | "
            f"pos={rec['mean_pos_cm']}cm (p95={rec['p95_pos_cm']}cm) yaw={rec['mean_yaw_deg']}° "
            f"v={rec['mean_vel_mps']} z={rec['mean_z_cm']}cm tilt={rec['mean_tilt_deg']}° | "
            f"tau(ht/c/arm)={rec['max_hip_thigh_tau_nm']}/{rec['max_calf_tau_nm']}/{rec['max_arm_tau_nm']}Nm"
        )

    out = {"total_mass_kg": total_mass_kg, "results": results}
    (args.output / "loco_and_usd_audit.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {args.output / 'loco_and_usd_audit.json'}")
    os._exit(0)


if __name__ == "__main__":
    main()
