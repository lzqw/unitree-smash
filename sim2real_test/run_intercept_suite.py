#!/usr/bin/env python3
"""Route B1 PhysX Verification Suite: Triggered & 3D Target-Adaptive Overhead Interception.

Evaluates the real-robot-calibrated `stage4_triggered_intercept` controller (`leg_kp=35, leg_kd=1.0`,
matching real Go2+PiPER runs `dded4f01`) coupled end-to-end with:
  - `ShuttlecockTrajectoryPredictor` (RK4 quadratic aerodynamic drag, real feathered v_term=6.8 m/s)
  - `solve_safe_overhead_strike` (pure-NumPy bounded collision-free IK with pre-takeoff J1 pre-aim)
  - `InterceptTriggerScheduler` (live countdown + lead-time synchronized launch)

Tests 6 diverse 3D overhead targets (center, left, right, high, low, high-diagonal) across
Nominal and Combined Sim-to-Real stress profiles on `quadsmash_full_racket_v4_r3.usd` in PhysX.
Measures zero-fall rate, hardware safety envelope, 3D spatial strike accuracy, 4D moving-shuttlecock
miss distance (against the 9.15 x 11.65 cm string face), and exact launch-to-hit lead time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher


INTERCEPT_TARGETS: list[tuple[str, tuple[float, float, float]]] = [
    ("center", (0.32, 0.00, 1.24)),
    ("left_16cm", (0.30, 0.16, 1.24)),
    ("right_16cm", (0.30, -0.16, 1.24)),
    ("high_138cm", (0.26, 0.00, 1.38)),
    ("low_108cm", (0.38, 0.00, 1.08)),
    ("diag_high_left", (0.26, 0.14, 1.32)),
]


def _quat_to_roll_pitch_deg(quat_wxyz):
    import numpy as np

    w, x, y, z = quat_wxyz[..., 0], quat_wxyz[..., 1], quat_wxyz[..., 2], quat_wxyz[..., 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    return np.rad2deg(roll), np.rad2deg(pitch)


def _solve_ball_initial_vel(predictor, start_xyz, target_xyz, flight_s: float):
    import numpy as np

    p0 = np.asarray(start_xyz, dtype=np.float64)
    tgt = np.asarray(target_xyz, dtype=np.float64)
    v = (tgt - p0) / flight_s
    v[2] += 0.5 * 9.81 * flight_s
    for _ in range(18):
        _, ps, _ = predictor.propagate(p0, v, horizon_s=flight_s, dt_s=0.005)
        err = tgt - ps[-1]
        if float(np.linalg.norm(err)) < 0.003:
            break
        v = v + (err / flight_s) * 1.15
    return v


def _render_report(rep: dict[str, Any]) -> str:
    ov = rep["overall"]
    lines = [
        "# QuadSmash Route B1 (外部触发 + 三维目标自适应高空拦截) PhysX 仿真验证报告",
        "",
        f"- **控制阶段**：`{rep['stage_name']}`（复用真机 `dded4f01` 实测零摔倒参数：`Kp={rep['leg_kp']}, Kd={rep['leg_kd']}`，零训练）",
        f"- **物理引擎**：Isaac Lab PhysX `{rep['physics_hz']} Hz` (`physics_dt={rep['physics_dt_s']}s`)，100 Hz 控制周期",
        f"- **仿真资产**：`{rep['asset_usd']}`（SHA256 `{rep['asset_sha256'][:16]}...`）",
        f"- **提前量配置**：`lead_time_s = {rep['lead_time_s']:.3f} s`（实测起跳触发→最接近目标中位耗时 `{ov['median_measured_lead_s']:.3f} s`）",
        f"- **球拍网面半轴**：`9.15 cm × 11.65 cm`（全拍面宽 18.3 cm × 长 23.3 cm）",
        "",
        "## 1. 总体通过率汇总",
        "",
        "| 核心指标 | 实测结果 | 判定 |",
        "|---|---:|---|",
        f"| **零摔倒率（跨 6 类三维目标 × Sim-to-Real 压测）** | **{ov['zero_fall_count']}/{ov['total_lanes']} ({100*ov['zero_fall_rate']:.1f}%)** | {'PASS' if ov['zero_fall_rate'] >= 0.99 else 'WARN'} |",
        f"| **严格零机身触地率** | **{ov['no_body_contact_count']}/{ov['total_lanes']} ({100*ov['no_body_contact_rate']:.1f}%)** | {'PASS' if ov['no_body_contact_rate'] >= 0.95 else 'WARN'} |",
        f"| **硬件安全包络零报警率（Go2 + PiPER）** | **{ov['hw_clean_count']}/{ov['total_lanes']} ({100*ov['hw_clean_rate']:.1f}%)** | {'PASS' if ov['hw_clean_rate'] >= 0.99 else 'WARN'} |",
        f"| **三维目标空间最小拍心误差（均值 / 最大）** | `{ov['mean_spatial_miss_cm']:.1f} cm / {ov['max_spatial_miss_cm']:.1f} cm` | {'PASS' if ov['mean_spatial_miss_cm'] < 9.15 else 'WARN'} |",
        f"| **动态气动来球 4D 时空最小拍心距（均值 / 拍面内命中率 ≤11.65cm）** | `{ov['mean_ball_miss_cm']:.1f} cm` / **{ov['ball_face_hit_count']}/{ov['total_lanes']} ({100*ov['ball_face_hit_rate']:.1f}%)** | {'PASS' if ov['ball_face_hit_rate'] >= 0.80 else 'WARN'} |",
        f"| **最差着陆后倾角 / 终态均值倾角** | `{ov['worst_post_tilt_deg']:.1f}°` / `{ov['mean_end_tilt_deg']:.1f}°` | {'PASS' if ov['worst_post_tilt_deg'] < 25.0 else 'WARN'} |",
        f"| **PiPER 最大力矩比（对比真机 30/32/25/12/12/8 Nm）** | `{ov['max_piper_torque_ratio']:.2f}x` | {'PASS' if ov['max_piper_torque_ratio'] < 1.0 else 'WARN'} |",
        "",
        "## 2. 六类三维目标明细（含气动羽毛球触发预测）",
        "",
        "| 目标类别 | 目标坐标 (m) | 工况 | 零摔倒 | 预瞄 J1 | 3D空间拍心误差 | 4D来球拍心距 | 实测Lead耗时 | 峰值拍速 | 终态倾角 | 硬件报警 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rep["rows"]:
        fl = "无" if not row["hw_flags"] else ", ".join(row["hw_flags"])
        lines.append(
            f"| **{row['target_name']}** | `({row['target_xyz'][0]:.2f}, {row['target_xyz'][1]:+.2f}, {row['target_xyz'][2]:.2f})` | "
            f"`{row['profile']}` | {'PASS' if row['zero_fall'] else 'FAIL'} | "
            f"`{row['pre_aim_j1_deg']:+.1f}°` | `{row['spatial_miss_cm']:.1f} cm` | `{row['ball_miss_cm']:.1f} cm` | "
            f"`{row['measured_lead_s']:.2f} s` | `{row['racket_peak_speed_mps']:.1f} m/s` | "
            f"`{row['end_tilt_deg']:.1f}°` (max `{row['post_tilt_max_deg']:.1f}°`) | {fl} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics-dt", type=float, default=0.002, help="0.002=500Hz, 0.0005=2kHz.")
    parser.add_argument("--lead-time-s", type=float, default=0.55, help="Scheduler launch-to-hit lead time (s).")
    parser.add_argument("--profiles", default="nominal,real_combined_sim2real")
    parser.add_argument("--reps", type=int, default=2, help="Repetitions per (target, profile).")
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--report-md", type=Path, default=ROOT / "sim2real_test/reports/route_b1_intercept_REPORT.md")
    parser.add_argument("--report-json", type=Path, default=ROOT / "sim2real_test/reports/route_b1_intercept_summary.json")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    import numpy as np
    from sim2real_test.domain_gap import LatencyDelayBuffer, Sim2RealSensorPerturber, default_sim2real_profiles
    from sim2real_test.hardware_contract import PIPER_REAL_TORQUE_ENVELOPE_NM, audit_hardware_feasibility
    from sim2real_test.intercept_planner import (
        InterceptTriggerScheduler,
        ShuttleDragConfig,
        ShuttlecockTrajectoryPredictor,
    )
    from sim2real_test.safe_motion_controller import (
        DEFAULT_FULL_RACKET_USD,
        SafeMotionFlowController,
        get_commissioning_stages,
    )

    stage_name = "stage4_triggered_intercept"
    stage_cfg = get_commissioning_stages()[stage_name]
    all_profiles = {p.name: p for p in default_sim2real_profiles()}
    prof_names = [s.strip() for s in args.profiles.split(",") if s.strip()]
    profiles = [all_profiles[n] for n in prof_names]
    reps = int(args.reps)

    # Build lane table: (target_name, target_xyz, profile, rep_idx)
    lane_specs: list[dict[str, Any]] = []
    for p_idx, prof in enumerate(profiles):
        for t_name, t_xyz in INTERCEPT_TARGETS:
            for r_i in range(reps):
                lane_specs.append(
                    {
                        "lane": len(lane_specs),
                        "profile_idx": p_idx,
                        "profile": prof,
                        "target_name": t_name,
                        "target_xyz": t_xyz,
                        "rep": r_i,
                    }
                )
    total_lanes = len(lane_specs)
    print(
        f"[ROUTE_B1] Launching PhysX ({round(1.0 / args.physics_dt)} Hz) | lanes={total_lanes} "
        f"| Kp={stage_cfg.leg_kp}, Kd={stage_cfg.leg_kd} | lead_time={args.lead_time_s:.3f}s",
        flush=True,
    )

    app = AppLauncher(args).app
    try:
        import torch
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from quadsmash.tasks.stand.jump_env import JumpEnv, JumpEnvCfg

        usd_path = DEFAULT_FULL_RACKET_USD.resolve()
        asset_sha256 = hashlib.sha256(usd_path.read_bytes()).hexdigest()

        # Total rollout: 0.70s pre-stand + ball flight arrival at t=1.80s (launch ~1.30s) + 3.60s recovery = 5.20s
        T = 520
        t_ball_launch = 0.70
        ball_flight_s = 1.10
        t_ball_hit = t_ball_launch + ball_flight_s  # 1.80 s

        cfg = JumpEnvCfg()
        cfg.scene.num_envs = total_lanes
        cfg.seed = int(args.seed)
        cfg.sim.device = "cuda:0"
        cfg.sim.dt = float(args.physics_dt)
        cfg.decimation = cfg.sim.render_interval = round(0.01 / float(args.physics_dt))
        cfg.episode_length_s = T * 0.01 + 0.25
        cfg.robot.spawn.usd_path = str(usd_path)

        class DirectTargetJumpEnv(JumpEnv):
            direct_joint_targets_18: torch.Tensor | None = None

            def _pre_physics_step(self, actions):
                if self.direct_joint_targets_18 is not None:
                    self._record_action(actions)
                    self.targets.copy_(self.robot.data.default_joint_pos)
                    self.targets[:, self.joint_ids] = self.direct_joint_targets_18
                    limits = self.robot.data.joint_pos_limits
                    self.targets.clamp_(min=limits[:, :, 0], max=limits[:, :, 1])
                    return
                super()._pre_physics_step(actions)

        env = DirectTargetJumpEnv(cfg)
        wrapper = RslRlVecEnvWrapper(env, clip_actions=1.0)
        obs, _ = wrapper.reset()

        joint_ids = list(env.joint_ids)
        leg_ids = joint_ids[:12]
        arm_ids = joint_ids[12:]
        default_q18 = env.robot.data.default_joint_pos[0, joint_ids].clone()
        limits_18_t = env.robot.data.joint_pos_limits[0, joint_ids].clone()
        limits_18 = limits_18_t.detach().cpu().numpy().copy()
        base_body_id = env.robot.find_bodies("^base$")[0][0]

        # Resolve foot-only PhysX shape ranges for friction mismatch
        foot_shape_ranges = []
        shapes_per_body = []
        for link_path in env.robot.root_physx_view.link_paths[0]:
            lview = env.robot._physics_sim_view.create_rigid_body_view(link_path)
            shapes_per_body.append(int(lview.max_shapes))
        if sum(shapes_per_body) == int(env.robot.root_physx_view.max_shapes):
            for fid in env.foot_ids:
                s0 = sum(shapes_per_body[: int(fid)])
                foot_shape_ranges.append((s0, s0 + shapes_per_body[int(fid)]))

        # Match REAL-ROBOT calibrated gains (Kp=35, Kd=1.0) + per-profile domain gap
        stiff = env.robot.data.joint_stiffness.clone()
        damp = env.robot.data.joint_damping.clone()
        eff = env.robot.data.joint_effort_limits.clone()
        stiff[:, leg_ids] = float(stage_cfg.leg_kp)
        damp[:, leg_ids] = float(stage_cfg.leg_kd)
        masses = env.robot.root_physx_view.get_masses().clone()
        inertias = env.robot.root_physx_view.get_inertias().clone()
        materials = env.robot.root_physx_view.get_material_properties().clone()
        all_cpu = torch.arange(total_lanes, dtype=torch.int32, device="cpu")
        all_dev = torch.arange(total_lanes, dtype=torch.long, device=env.device)

        push_force_vec = torch.zeros(total_lanes, dtype=torch.float32, device=env.device)
        push_ticks_vec = torch.ones(total_lanes, dtype=torch.long, device=env.device)
        push_sign_vec = torch.ones(total_lanes, dtype=torch.float32, device=env.device)

        rng_np = np.random.default_rng(int(args.seed))
        lanes_per_prof = len(INTERCEPT_TARGETS) * reps
        for p_idx, prof in enumerate(profiles):
            sl = slice(p_idx * lanes_per_prof, (p_idx + 1) * lanes_per_prof)
            if prof.body_mass_scale == 1.0 and prof.leg_kp_scale == 1.0 and prof.foot_friction_scale == 1.0:
                m_scale = torch.ones((lanes_per_prof, 1), device="cpu")
                kp_s = torch.ones((lanes_per_prof, 1), device=env.device)
                kd_s = torch.ones((lanes_per_prof, 1), device=env.device)
                ef_s = torch.ones((lanes_per_prof, 1), device=env.device)
                fr_s = torch.ones((lanes_per_prof, 1), device="cpu")
            else:
                m_scale = torch.tensor(rng_np.uniform(prof.body_mass_scale - 0.015, prof.body_mass_scale + 0.015, (lanes_per_prof, 1)), dtype=torch.float32)
                kp_s = torch.tensor(rng_np.uniform(prof.leg_kp_scale - 0.03, prof.leg_kp_scale + 0.03, (lanes_per_prof, 1)), dtype=torch.float32, device=env.device)
                kd_s = torch.tensor(rng_np.uniform(prof.leg_kd_scale - 0.04, prof.leg_kd_scale + 0.04, (lanes_per_prof, 1)), dtype=torch.float32, device=env.device)
                ef_s = torch.tensor(rng_np.uniform(prof.leg_effort_scale - 0.02, min(1.0, prof.leg_effort_scale + 0.02), (lanes_per_prof, 1)), dtype=torch.float32, device=env.device)
                fr_s = torch.tensor(rng_np.uniform(max(0.55, prof.foot_friction_scale - 0.06), prof.foot_friction_scale + 0.06, (lanes_per_prof, 1)), dtype=torch.float32)
            stiff[sl, leg_ids] *= kp_s
            damp[sl, leg_ids] *= kd_s
            eff[sl, leg_ids] *= ef_s
            stiff[sl, arm_ids] *= prof.arm_kp_scale
            damp[sl, arm_ids] *= prof.arm_kd_scale
            eff[sl, arm_ids] *= prof.arm_effort_scale
            masses[sl] *= m_scale
            inertias[sl] *= m_scale[:, :, None]
            if prof.foot_friction_scale != 1.0:
                for fs0, fs1 in foot_shape_ranges:
                    materials[sl, fs0:fs1, 0] = (materials[sl, fs0:fs1, 0] * fr_s).clamp(0.1, 2.0)
                    materials[sl, fs0:fs1, 1] = (materials[sl, fs0:fs1, 1] * fr_s).clamp(0.1, 2.0)
            push_force_vec[sl] = float(prof.landing_push_force_n)
            push_ticks_vec[sl] = max(1, round(prof.landing_push_duration_s / 0.01))
            push_sign_vec[sl] = torch.where((torch.arange(lanes_per_prof, device=env.device) % 2) == 0, 1.0, -1.0)

        env.robot.write_joint_stiffness_to_sim(stiff, env_ids=all_dev)
        env.robot.write_joint_damping_to_sim(damp, env_ids=all_dev)
        env.robot.write_joint_effort_limit_to_sim(eff, env_ids=all_dev)
        env.robot.root_physx_view.set_masses(masses, all_cpu)
        env.robot.root_physx_view.set_inertias(inertias, all_cpu)
        env.robot.root_physx_view.set_material_properties(materials, all_cpu)

        # Build per-lane aerodynamic shuttlecock trajectories + real Route B1 schedulers + controllers
        drag_cfg = ShuttleDragConfig.from_terminal_velocity(6.8)
        ball_predictor_truth = ShuttlecockTrajectoryPredictor(drag_cfg)
        controllers: list[SafeMotionFlowController] = []
        schedulers: list[InterceptTriggerScheduler] = []
        ball_pos_traj = np.zeros((T, total_lanes, 3), dtype=np.float64)
        ball_vel_traj = np.zeros((T, total_lanes, 3), dtype=np.float64)
        launch_wall_t = np.full(total_lanes, -1.0, dtype=np.float64)
        launched_flag = np.zeros(total_lanes, dtype=np.bool_)
        pre_aim_rad = np.zeros((total_lanes, 6), dtype=np.float64)
        default_q18_np = default_q18.detach().cpu().numpy().astype(np.float64)

        for spec in lane_specs:
            lane = spec["lane"]
            ctrl = SafeMotionFlowController(
                stage_cfg,
                num_envs=1,
                device="cpu",
                default_q18=default_q18_np,
                limits_18x2=limits_18,
                start_from_ready_arm=False,
            )
            ctrl.reset()
            controllers.append(ctrl)
            pre_aim_rad[lane] = default_q18_np[12:].copy()

            sched = InterceptTriggerScheduler(
                lead_time_s=float(args.lead_time_s),
                default_target_xyz=(0.32, 0.0, 1.24),
                predictor=ShuttlecockTrajectoryPredictor(drag_cfg),
            )
            schedulers.append(sched)

            # Launch aerodynamic shuttlecock from x=3.10 m toward target_xyz arriving at t=t_ball_hit
            start_p = np.array([3.10, spec["target_xyz"][1] * 0.4, 1.55], dtype=np.float64)
            v0 = _solve_ball_initial_vel(ball_predictor_truth, start_p, spec["target_xyz"], ball_flight_s)
            ts_b, ps_b, vs_b = ball_predictor_truth.propagate(start_p, v0, horizon_s=1.80, dt_s=0.01)
            for tick in range(T):
                wt = tick * 0.01
                if wt < t_ball_launch:
                    ball_pos_traj[tick, lane] = start_p
                    ball_vel_traj[tick, lane] = v0
                else:
                    idx = min(len(ps_b) - 1, int(round((wt - t_ball_launch) / 0.01)))
                    ball_pos_traj[tick, lane] = ps_b[idx]
                    ball_vel_traj[tick, lane] = vs_b[idx]

        obs, _ = wrapper.reset()
        perturbers = [Sim2RealSensorPerturber(p, lanes_per_prof, env.device, seed=int(args.seed) + 100 * i) for i, p in enumerate(profiles)]
        delays = [LatencyDelayBuffer(p.action_delay_ticks) for p in profiles]

        rec_root_pos = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_racket_pos = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_rspd = np.zeros((T, total_lanes), dtype=np.float32)
        rec_tilt = np.zeros((T, total_lanes), dtype=np.float32)
        rec_feet = np.zeros((T, total_lanes, 4), dtype=np.bool_)
        rec_fall = np.zeros((T, total_lanes), dtype=np.bool_)
        rec_q = np.zeros((T, total_lanes, 18), dtype=np.float32)
        rec_qd = np.zeros((T, total_lanes, 18), dtype=np.float32)
        rec_tau = np.zeros((T, total_lanes, 18), dtype=np.float32)
        rec_qt = np.zeros((T, total_lanes, 18), dtype=np.float32)
        reset_seen = np.zeros(total_lanes, dtype=np.bool_)

        push_rem = torch.zeros(total_lanes, dtype=torch.long, device=env.device)
        push_trig = torch.zeros(total_lanes, dtype=torch.bool, device=env.device)
        has_push_lane = push_force_vec > 0.0
        zero_forces = torch.zeros((total_lanes, 1, 3), dtype=torch.float32, device=env.device)
        zero_torques = torch.zeros((total_lanes, 1, 3), dtype=torch.float32, device=env.device)

        t0 = time.monotonic()
        with torch.inference_mode():
            for tick in range(T):
                wall_t = tick * 0.01
                clean = obs["policy"]
                pert = clean.clone()
                for p_idx, prof in enumerate(profiles):
                    if not prof.is_nominal():
                        sl = slice(p_idx * lanes_per_prof, (p_idx + 1) * lanes_per_prof)
                        pert[sl] = perturbers[p_idx].perturb(clean[sl])
                pert_np = pert.detach().cpu().numpy().astype(np.float64)

                q_cmd_np = np.zeros((total_lanes, 18), dtype=np.float64)
                act_np = np.zeros((total_lanes, 18), dtype=np.float64)

                for lane in range(total_lanes):
                    ctrl = controllers[lane]
                    sched = schedulers[lane]

                    # Feed live shuttlecock stream (30 Hz) during flight until launch!
                    if (not launched_flag[lane]) and (wall_t >= t_ball_launch + 0.05) and (tick % 3 == 0):
                        # Add mild sensor noise on combined profile (1.5 cm pos, 0.08 m/s vel)
                        prof = lane_specs[lane]["profile"]
                        p_meas = ball_pos_traj[tick, lane].copy()
                        v_meas = ball_vel_traj[tick, lane].copy()
                        if not prof.is_nominal():
                            p_meas += rng_np.normal(0.0, 0.015, size=3)
                            v_meas += rng_np.normal(0.0, 0.08, size=3)
                        sched.handle_ball_state(wall_t, pos_xyz=p_meas, vel_xyz=v_meas, source="sim_ball")

                    if (not launched_flag[lane]) and sched.poll_launch(wall_t):
                        launched_flag[lane] = True
                        launch_wall_t[lane] = wall_t
                        plan = sched.state.arm_plan
                        assert plan is not None
                        ctrl.apply_arm_targets_deg(plan.q_ready_deg, plan.q_ready_deg, plan.q_smash_deg)
                        ctrl.reset_integrators()
                        ctrl.sync_arm_cmd_rad(pre_aim_rad[lane])

                    if not launched_flag[lane]:
                        # ARMED_WAIT / COUNTDOWN: smooth pre-aim toward q_ready_deg while holding calm stand
                        plan = sched.state.arm_plan
                        des_ready = np.clip(np.deg2rad(plan.q_ready_deg), ctrl._np_arm_lo, ctrl._np_arm_hi)
                        step_lim = 2.0 * 0.01 if wall_t < 0.70 else 1.2 * 0.01
                        pre_aim_rad[lane] = np.clip(
                            pre_aim_rad[lane] + np.clip(des_ready - pre_aim_rad[lane], -step_lim, step_lim),
                            ctrl._np_arm_lo,
                            ctrl._np_arm_hi,
                        )
                        pre_deg = tuple(float(x) for x in np.rad2deg(pre_aim_rad[lane]))
                        ctrl.apply_arm_targets_deg(pre_deg, pre_deg, plan.q_smash_deg)
                        ctrl.sync_arm_cmd_rad(pre_aim_rad[lane])
                        sim_t_eff = min(0.70, wall_t)
                    else:
                        sim_t_eff = float(ctrl.t_crouch0_s) + (wall_t - float(launch_wall_t[lane]))

                    q18, act18 = ctrl.step_numpy(pert_np[lane], sim_t_eff)
                    q_cmd_np[lane] = q18
                    act_np[lane] = act18

                q_cmd_18 = torch.as_tensor(q_cmd_np, dtype=torch.float32, device=env.device)
                act = torch.as_tensor(act_np, dtype=torch.float32, device=env.device)

                delayed_q18 = q_cmd_18.clone()
                for p_idx, prof in enumerate(profiles):
                    if prof.action_delay_ticks > 0:
                        sl = slice(p_idx * lanes_per_prof, (p_idx + 1) * lanes_per_prof)
                        delayed_q18[sl] = delays[p_idx].push_and_pop(q_cmd_18[sl])

                # Apply landing lateral push perturbation on stressed profile
                in_rec = torch.tensor(
                    [bool(launched_flag[i] and (wall_t - launch_wall_t[i]) >= (controllers[i].t_rec_s - controllers[i].t_crouch0_s)) for i in range(total_lanes)],
                    device=env.device,
                )
                just_push = has_push_lane & env.observed_airborne_seen & env.observed_foot_contact.any(1) & (~push_trig) & in_rec
                if just_push.any():
                    push_trig |= just_push
                    push_rem[just_push] = push_ticks_vec[just_push]
                active_push = push_rem > 0
                if active_push.any():
                    forces = zero_forces.clone()
                    forces[:, 0, 1] = torch.where(active_push, push_sign_vec * push_force_vec, 0.0)
                    env.robot.set_external_force_and_torque(forces, zero_torques, body_ids=[base_body_id], is_global=True)
                    push_rem = (push_rem - 1).clamp_min(0)
                else:
                    env.robot.set_external_force_and_torque(zero_forces, zero_torques, body_ids=[base_body_id], is_global=True)

                d = env.robot.data
                origins = env.scene.env_origins
                rec_root_pos[tick] = (d.root_link_pos_w - origins).cpu().numpy()
                rec_racket_pos[tick] = (d.body_link_pos_w[:, env.racket_body_id] - origins).cpu().numpy()
                rec_rspd[tick] = d.body_link_lin_vel_w[:, env.racket_body_id].norm(dim=-1).cpu().numpy()
                roll_d, pitch_d = _quat_to_roll_pitch_deg(d.root_link_quat_w.cpu().numpy())
                rec_tilt[tick] = np.maximum(np.abs(roll_d), np.abs(pitch_d))
                rec_feet[tick] = env.observed_foot_contact.cpu().numpy()
                rec_fall[tick] = env.body_ground_seen.cpu().numpy()
                rec_q[tick] = d.joint_pos[:, joint_ids].cpu().numpy()
                rec_qd[tick] = d.joint_vel[:, joint_ids].cpu().numpy()
                rec_tau[tick] = d.applied_torque[:, joint_ids].cpu().numpy()

                env.direct_joint_targets_18 = delayed_q18
                obs, _, dones, _ = wrapper.step(act)
                if tick < T - 2:
                    reset_seen |= dones.cpu().numpy().astype(bool)
                rec_qt[tick] = env.targets[:, joint_ids].cpu().numpy()

                if tick % 100 == 0 or tick == T - 1:
                    print(f"[ROUTE_B1] PhysX tick {tick + 1}/{T} ({time.monotonic() - t0:.1f}s)", flush=True)

        # Aggregate per-lane metrics
        rows: list[dict[str, Any]] = []
        for spec in lane_specs:
            lane = spec["lane"]
            tgt = np.asarray(spec["target_xyz"], dtype=np.float64)
            t_l = float(launch_wall_t[lane])
            assert t_l > 0.0, f"Lane {lane} never launched!"
            tk_l = int(round(t_l * 100.0))
            tk_sw0 = min(T - 1, tk_l + 20)
            tk_sw1 = min(T, tk_l + 85)
            tk_post = min(T - 10, tk_l + 150)

            r_win = rec_racket_pos[tk_sw0:tk_sw1, lane]
            b_win = ball_pos_traj[tk_sw0:tk_sw1, lane]
            spatial_dists = np.linalg.norm(r_win - tgt[None, :], axis=1)
            ball_dists = np.linalg.norm(r_win - b_win, axis=1)
            best_sp_i = int(np.argmin(spatial_dists))
            best_b_i = int(np.argmin(ball_dists))
            spatial_miss_m = float(spatial_dists[best_sp_i])
            ball_miss_m = float(ball_dists[best_b_i])
            measured_lead_s = float((tk_sw0 + best_sp_i) * 0.01 - t_l)

            r_spd_peak = float(rec_rspd[tk_l:min(T, tk_l + 100), lane].max())
            end_z = float(rec_root_pos[-60:, lane, 2].mean())
            end_tilt = float(rec_tilt[-60:, lane].mean())
            post_tilt_max = float(rec_tilt[tk_post:, lane].max())
            body_ground = bool(rec_fall[:, lane].any())
            had_reset = bool(reset_seen[lane])
            zero_fall = (not had_reset) and (post_tilt_max < 25.0) and (end_z >= 0.20)

            audit = audit_hardware_feasibility(
                rec_q[:, lane],
                rec_qd[:, lane],
                rec_tau[:, lane],
                rec_qt[:, lane],
                limits_18,
            )
            piper_ratio = float(np.max(np.abs(rec_tau[:, lane, 12:]) / PIPER_REAL_TORQUE_ENVELOPE_NM[None, :]))
            plan = schedulers[lane].state.arm_plan
            risk_flags = list(audit["sim2real_risk_flags"])

            rows.append(
                {
                    "lane": lane,
                    "target_name": spec["target_name"],
                    "target_xyz": list(spec["target_xyz"]),
                    "profile": spec["profile"].name,
                    "rep": spec["rep"],
                    "launch_t_s": round(t_l, 3),
                    "measured_lead_s": round(measured_lead_s, 3),
                    "pre_aim_j1_deg": round(float(plan.q_smash_deg[0]), 2) if plan else 0.0,
                    "spatial_miss_cm": round(spatial_miss_m * 100.0, 2),
                    "ball_miss_cm": round(ball_miss_m * 100.0, 2),
                    "ball_within_racket_face": bool(ball_miss_m <= 0.1165),
                    "racket_peak_speed_mps": round(r_spd_peak, 2),
                    "end_z_m": round(end_z, 3),
                    "end_tilt_deg": round(end_tilt, 2),
                    "post_tilt_max_deg": round(post_tilt_max, 2),
                    "body_ground_seen": body_ground,
                    "zero_fall": zero_fall,
                    "piper_torque_ratio": round(piper_ratio, 3),
                    "hw_clean": bool(len(risk_flags) == 0),
                    "hw_flags": risk_flags,
                }
            )

        zf = sum(1 for r in rows if r["zero_fall"])
        nbc = sum(1 for r in rows if not r["body_ground_seen"])
        hwc = sum(1 for r in rows if r["hw_clean"])
        bfh = sum(1 for r in rows if r["ball_within_racket_face"])

        summary = {
            "schema": "quadsmash-route-b1-intercept-report-v1",
            "stage_name": stage_name,
            "leg_kp": float(stage_cfg.leg_kp),
            "leg_kd": float(stage_cfg.leg_kd),
            "physics_dt_s": float(args.physics_dt),
            "physics_hz": round(1.0 / float(args.physics_dt)),
            "lead_time_s": float(args.lead_time_s),
            "asset_usd": str(usd_path),
            "asset_sha256": asset_sha256,
            "overall": {
                "total_lanes": total_lanes,
                "zero_fall_count": zf,
                "zero_fall_rate": zf / total_lanes,
                "no_body_contact_count": nbc,
                "no_body_contact_rate": nbc / total_lanes,
                "hw_clean_count": hwc,
                "hw_clean_rate": hwc / total_lanes,
                "ball_face_hit_count": bfh,
                "ball_face_hit_rate": bfh / total_lanes,
                "mean_spatial_miss_cm": round(float(np.mean([r["spatial_miss_cm"] for r in rows])), 2),
                "max_spatial_miss_cm": round(float(np.max([r["spatial_miss_cm"] for r in rows])), 2),
                "mean_ball_miss_cm": round(float(np.mean([r["ball_miss_cm"] for r in rows])), 2),
                "median_measured_lead_s": round(float(np.median([r["measured_lead_s"] for r in rows])), 3),
                "mean_end_tilt_deg": round(float(np.mean([r["end_tilt_deg"] for r in rows])), 2),
                "worst_post_tilt_deg": round(float(np.max([r["post_tilt_max_deg"] for r in rows])), 2),
                "max_piper_torque_ratio": round(float(np.max([r["piper_torque_ratio"] for r in rows])), 3),
            },
            "rows": rows,
        }

        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(_render_report(summary))
        print(f"[ROUTE_B1] Report written: {args.report_md}", flush=True)
        print(json.dumps(summary["overall"], indent=2), flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
