#!/usr/bin/env python3
"""Run the ball-free Real-Robot Safe Motion-Flow Sim-to-Real suite in Isaac Lab PhysX.

Verifies that Unitree Go2 (12-DoF) + AgileX PiPER (6-DoF) + Full Badminton Racket can
reliably complete the entire Stand Ready -> Jump Takeoff -> Airborne Overhead Racket Swing
-> Cushioned Landing -> Calm Upright Recovery sequence WITHOUT falling and WITHOUT any
external shuttlecock tracker, across all 4 Sim-to-Real domain-gap profiles.

Zero training: loads frozen pretrained G04 elite parameters from disk, exports full
hardware audit + dry-run Go2/PiPER packets + exact 28-body measured USD/NPZ traces for
headed Isaac Sim 6.0.1 RTX playback & video recording.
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


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _quat_to_roll_pitch_deg(quat_wxyz):
    import numpy as np

    w, x, y, z = quat_wxyz[..., 0], quat_wxyz[..., 1], quat_wxyz[..., 2], quat_wxyz[..., 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    return np.rad2deg(roll), np.rad2deg(pitch)


def _render_markdown_report(report: dict[str, Any]) -> str:
    stage = report["stage"]
    prov = report["provenance"]
    lat = report["latency_benchmark"]
    agg = report["overall"]
    lines = [
        "# QuadSmash (Go2 + PiPER + Racket) 真机安全动作流 Sim-to-Real 测试报告（无球零摔倒版）",
        "",
        f"- **测试阶段**：`{stage['stage_name']}` — {stage['label_zh']}",
        f"- **是否训练**：`False`（零训练，直接复用既有 G04 精英参数 `{prov['source_artifact']}`，SHA256 `{prov['sha256'][:16]}...`）",
        f"- **仿真资产**：`{report['asset_usd']}`（SHA256 `{report['asset_sha256'][:16]}...`）",
        f"- **物理步长**：`physics_dt = {report['physics_dt_s']} s`（{round(1.0 / report['physics_dt_s'])} Hz PhysX），控制周期 `10 ms`（100 Hz）",
        f"- **总测试回合**：`{agg['total_trials']}`（{len(report['profiles'])} 级 Sim-to-Real 工况 × 每工况 {report['trials_per_profile']} 次随机扰动）",
        f"- **板载传感依赖**：仅依赖 Go2 IMU（重力/角速度）与 12 路腿部编码器，**完全不依赖视觉追球或击球触发**。",
        "",
        "## 1. 总体真机安全性汇总",
        "",
        "| 指标 | 实测结果 | 真机判定 |",
        "|---|---:|---|",
        f"| **零摔倒率（全程无翻倒、落地后持续直立）** | **{agg['zero_fall_count']}/{agg['total_trials']} ({100.0 * agg['zero_fall_rate']:.1f}%)** | {'PASS' if agg['zero_fall_rate'] >= 0.99 else 'WARN'} |",
        f"| **严格零机身触地率（`body_ground_seen=False`）** | **{agg['no_body_contact_count']}/{agg['total_trials']} ({100.0 * agg['no_body_contact_rate']:.1f}%)** | {'PASS' if agg['no_body_contact_rate'] >= 0.90 else 'WARN'} |",
        f"| **完整四足腾空起跳率** | **{agg['jump_success_count']}/{agg['total_trials']} ({100.0 * agg['jump_success_rate']:.1f}%)** | {'PASS' if agg['jump_success_rate'] >= 0.90 else 'WARN'} |",
        f"| **空中高位挥拍完成率（臂角跨度 ≥ 70°）** | **{agg['swing_success_count']}/{agg['total_trials']} ({100.0 * agg['swing_success_rate']:.1f}%)** | {'PASS' if agg['swing_success_rate'] >= 0.99 else 'WARN'} |",
        f"| **硬件安全包络零报警率（Go2 + PiPER）** | **{agg['hardware_clean_count']}/{agg['total_trials']} ({100.0 * agg['hardware_clean_rate']:.1f}%)** | {'PASS' if agg['hardware_clean_rate'] >= 0.99 else 'WARN'} |",
        f"| **全程最差落地后机身倾角** | `{agg['worst_post_landing_tilt_deg']:.1f}°`（E-stop 阈值 35°） | {'PASS' if agg['worst_post_landing_tilt_deg'] < 25.0 else ('WARN' if agg['worst_post_landing_tilt_deg'] < 35.0 else 'FAIL')} |",
        f"| **100 Hz CPU 单步推理延迟（P50 / P99）** | `{lat['cpu']['p50_ms']:.3f} ms / {lat['cpu']['p99_ms']:.3f} ms`（预算 10.0 ms） | {'PASS' if lat['cpu']['realtime_100hz_ready'] else 'FAIL'} |",
        "",
        "## 2. 四级 Sim-to-Real 现实差距压测明细",
        "",
        "| Sim-to-Real 工况 | 零摔倒 | 严格零机身触地 | 起跳成功 | 峰值高度 / 滞空 | 挥拍幅度 / 最高拍高 / 拍速 | 终态站高 / 倾角 | PiPER 最大力矩比 | 静站腿力矩 | 硬件报警 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for p in report["profiles"]:
        m = p["metrics"]
        flags_str = "无 (`[]`)" if not p["all_risk_flags"] else ", ".join(p["all_risk_flags"])
        lines.append(
            f"| **{p['label_zh']}** (`{p['name']}`) | "
            f"{m['zero_fall_count']}/{m['trials']} ({100*m['zero_fall_rate']:.0f}%) | "
            f"{m['no_body_contact_count']}/{m['trials']} ({100*m['no_body_contact_rate']:.0f}%) | "
            f"{m['jump_success_count']}/{m['trials']} ({100*m['jump_success_rate']:.0f}%) | "
            f"{m['mean_peak_z_m']:.3f}m / {m['mean_airborne_s']:.2f}s | "
            f"{m['mean_arm_span_deg']:.0f}° / {m['mean_racket_peak_z_m']:.2f}m / {m['mean_racket_peak_speed_mps']:.2f}m/s | "
            f"{m['mean_end_z_m']:.3f}m / {m['mean_end_tilt_deg']:.1f}° (max {m['max_post_landing_tilt_deg']:.1f}°) | "
            f"{m['max_piper_real_torque_ratio']:.2f}x | "
            f"{m['max_hold_leg_torque_nm']:.1f} Nm | "
            f"{flags_str} |"
        )
    lines.extend(
        [
            "",
            "## 3. 真机分阶段联调与安全上机清单",
            "",
            "1. **挂保护绳 / 龙门架准备**：首次上机必须使用松弛保护绳（起跳留足 30 cm 余量，倾角超限时承重防摔），并准备物理急停遥控。",
            "2. **阶段 1（机械臂空载/原地站立挥拍）**：运行 `real_robot_test_runner.py --stage stage1_arm_only`，核对 PiPER 固件 `S-V1.9-0` 零偏（`q_sdk = q_model - [0, +2°, -2°, 0, 0, 0]`）、J1..J6 转向极性及球拍与 Go2 机身净空。",
            "3. **阶段 2（低幅缓冲小跳）**：运行 `--stage stage2_gentle_hop`，验证 Go2 SDK2 `FR/FL/RR/RL` 12 电机顺序、着陆阻尼与 4 足回正。",
            "4. **阶段 3（完整起跳-空中挥拍-落地恢复）**：运行 `--stage stage3_full_motion`，执行完整无球动作流程，实时由 `RealRobotSafetyGuard` 监控机身倾角（站立 >35° / 腾空 >55°）、电机温度（≥65°C）、状态超时（>100ms）并在异常或 `Ctrl+C` 时立即切换 Go2 阻尼保护 + PiPER 原位保持。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        default="stage3_full_motion",
        choices=("stage1_arm_only", "stage2_gentle_hop", "stage3_full_motion"),
        help="Real-robot commissioning stage to evaluate.",
    )
    parser.add_argument("--trials-per-profile", type=int, default=16, help="Randomized trials per Sim-to-Real profile.")
    parser.add_argument("--physics-dt", type=float, default=0.002, help="PhysX timestep (0.002=500Hz, 0.0005=2kHz).")
    parser.add_argument("--max-ticks", type=int, default=450, help="100 Hz control ticks per rollout (450 = 4.5s).")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--profiles",
        default="nominal,real_sensors_latency,real_dynamics_mismatch,real_combined_sim2real",
        help="Comma-separated Sim-to-Real stress profiles.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output directory for report, traces, and USD.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    from sim2real_test.domain_gap import LatencyDelayBuffer, Sim2RealSensorPerturber, default_sim2real_profiles
    from sim2real_test.hardware_contract import (
        PIPER_REAL_TORQUE_ENVELOPE_NM,
        audit_hardware_feasibility,
        build_hardware_packet,
    )
    from sim2real_test.safe_motion_controller import (
        DEFAULT_FULL_RACKET_USD,
        SafeMotionFlowController,
        benchmark_safe_motion_latency,
        get_commissioning_stages,
    )

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_cfg = get_commissioning_stages()[args.stage]
    all_profiles = {p.name: p for p in default_sim2real_profiles()}
    prof_names = [s.strip() for s in args.profiles.split(",") if s.strip()]
    profiles = [all_profiles[name] for name in prof_names]
    n_rep = int(args.trials_per_profile)
    total_lanes = len(profiles) * n_rep

    # 1. Pure-CPU 100 Hz real-time latency benchmark (before Isaac Lab boots)
    cpu_bench = benchmark_safe_motion_latency(args.stage, device="cpu", warmup_iters=30, measure_iters=300)
    print(
        f"[SAFE_MOTION] CPU 100Hz latency: p50={cpu_bench['p50_ms']:.3f}ms, p99={cpu_bench['p99_ms']:.3f}ms "
        f"(budget=10.0ms, ready={cpu_bench['realtime_100hz_ready']})",
        flush=True,
    )

    # 2. Boot Isaac Lab headless PhysX
    app = AppLauncher(args).app
    try:
        import numpy as np
        import omni.usd
        import torch
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from quadsmash.tasks.stand.jump_env import JumpEnv, JumpEnvCfg

        usd_path = DEFAULT_FULL_RACKET_USD.resolve()
        asset_sha256 = hashlib.sha256(usd_path.read_bytes()).hexdigest()

        cfg = JumpEnvCfg()
        cfg.scene.num_envs = total_lanes
        cfg.seed = int(args.seed)
        cfg.sim.device = "cuda:0"
        cfg.sim.dt = float(args.physics_dt)
        cfg.decimation = cfg.sim.render_interval = round(0.01 / float(args.physics_dt))
        cfg.episode_length_s = float(args.max_ticks) * 0.01 + 0.15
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

        # Export clean base USD scene for Isaac Sim 6.0.1 headed RTX rendering
        base_scene_usd = out_dir / "base_scene.usd"
        omni.usd.get_context().get_stage().Export(str(base_scene_usd))
        print(f"[SAFE_MOTION] Exported base USD scene: {base_scene_usd}", flush=True)

        joint_ids = list(env.joint_ids)
        leg_ids = joint_ids[:12]
        arm_ids = joint_ids[12:]
        default_q18 = env.robot.data.default_joint_pos[0, joint_ids].clone()
        limits_18_t = env.robot.data.joint_pos_limits[0, joint_ids].clone()
        limits_18 = limits_18_t.detach().cpu().numpy().copy()
        base_body_id = env.robot.find_bodies("^base$")[0][0]
        body_names = list(env.robot.body_names)
        body_sensor_names = list(env.body_ground_contact.body_names)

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

        # Apply per-profile randomized dynamics mismatch in a single batched pass
        stiff = env.robot.data.joint_stiffness.clone()
        damp = env.robot.data.joint_damping.clone()
        eff = env.robot.data.joint_effort_limits.clone()
        masses = env.robot.root_physx_view.get_masses().clone()
        inertias = env.robot.root_physx_view.get_inertias().clone()
        materials = env.robot.root_physx_view.get_material_properties().clone()
        all_cpu = torch.arange(total_lanes, dtype=torch.int32, device="cpu")
        all_dev = torch.arange(total_lanes, dtype=torch.long, device=env.device)

        push_force_vec = torch.zeros(total_lanes, dtype=torch.float32, device=env.device)
        push_ticks_vec = torch.ones(total_lanes, dtype=torch.long, device=env.device)
        push_sign_vec = torch.ones(total_lanes, dtype=torch.float32, device=env.device)

        rng_np = np.random.default_rng(int(args.seed))
        for p_idx, prof in enumerate(profiles):
            sl = slice(p_idx * n_rep, (p_idx + 1) * n_rep)
            if prof.body_mass_scale == 1.0 and prof.leg_kp_scale == 1.0 and prof.foot_friction_scale == 1.0:
                m_scale = torch.ones((n_rep, 1), device="cpu")
                kp_s = torch.ones((n_rep, 1), device=env.device)
                kd_s = torch.ones((n_rep, 1), device=env.device)
                ef_s = torch.ones((n_rep, 1), device=env.device)
                fr_s = torch.ones((n_rep, 1), device="cpu")
            else:
                m_scale = torch.tensor(rng_np.uniform(prof.body_mass_scale - 0.015, prof.body_mass_scale + 0.015, (n_rep, 1)), dtype=torch.float32)
                kp_s = torch.tensor(rng_np.uniform(prof.leg_kp_scale - 0.03, prof.leg_kp_scale + 0.03, (n_rep, 1)), dtype=torch.float32, device=env.device)
                kd_s = torch.tensor(rng_np.uniform(prof.leg_kd_scale - 0.04, prof.leg_kd_scale + 0.04, (n_rep, 1)), dtype=torch.float32, device=env.device)
                ef_s = torch.tensor(rng_np.uniform(prof.leg_effort_scale - 0.02, min(1.0, prof.leg_effort_scale + 0.02), (n_rep, 1)), dtype=torch.float32, device=env.device)
                fr_s = torch.tensor(rng_np.uniform(max(0.55, prof.foot_friction_scale - 0.06), prof.foot_friction_scale + 0.06, (n_rep, 1)), dtype=torch.float32)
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
            push_sign_vec[sl] = torch.where((torch.arange(n_rep, device=env.device) % 2) == 0, 1.0, -1.0)

        env.robot.write_joint_stiffness_to_sim(stiff, env_ids=all_dev)
        env.robot.write_joint_damping_to_sim(damp, env_ids=all_dev)
        env.robot.write_joint_effort_limit_to_sim(eff, env_ids=all_dev)
        env.robot.root_physx_view.set_masses(masses, all_cpu)
        env.robot.root_physx_view.set_inertias(inertias, all_cpu)
        env.robot.root_physx_view.set_material_properties(materials, all_cpu)

        controller = SafeMotionFlowController(
            stage_cfg,
            num_envs=total_lanes,
            device=env.device,
            default_q18=default_q18,
            limits_18x2=limits_18_t,
        )
        obs, _ = wrapper.reset()
        controller.reset()

        perturbers = [Sim2RealSensorPerturber(p, n_rep, env.device, seed=int(args.seed) + 100 * i) for i, p in enumerate(profiles)]
        delays = [LatencyDelayBuffer(p.action_delay_ticks) for p in profiles]

        T = int(args.max_ticks)
        n_bodies = len(body_names)
        times_s = np.arange(T, dtype=np.float32) * 0.01
        rec_body_pos = np.zeros((T, total_lanes, n_bodies, 3), dtype=np.float32)
        rec_body_quat = np.zeros((T, total_lanes, n_bodies, 4), dtype=np.float32)
        rec_root_pos = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_tilt = np.zeros((T, total_lanes), dtype=np.float32)
        rec_roll = np.zeros((T, total_lanes), dtype=np.float32)
        rec_pitch = np.zeros((T, total_lanes), dtype=np.float32)
        rec_rspd = np.zeros((T, total_lanes), dtype=np.float32)
        rec_rz = np.zeros((T, total_lanes), dtype=np.float32)
        rec_feet = np.zeros((T, total_lanes, 4), dtype=np.bool_)
        rec_fall = np.zeros((T, total_lanes), dtype=np.bool_)
        rec_gate = np.zeros((T, total_lanes), dtype=np.bool_)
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

        t_start = time.monotonic()
        with torch.inference_mode():
            for tick in range(T):
                sim_t = tick * 0.01
                clean = obs["policy"]
                pert = clean.clone()
                for p_idx, prof in enumerate(profiles):
                    if not prof.is_nominal():
                        sl = slice(p_idx * n_rep, (p_idx + 1) * n_rep)
                        pert[sl] = perturbers[p_idx].perturb(clean[sl])

                q_cmd_18, act = controller.step(pert, sim_t)

                delayed_q18 = q_cmd_18.clone()
                for p_idx, prof in enumerate(profiles):
                    if prof.action_delay_ticks > 0:
                        sl = slice(p_idx * n_rep, (p_idx + 1) * n_rep)
                        delayed_q18[sl] = delays[p_idx].push_and_pop(q_cmd_18[sl])

                just_push = has_push_lane & env.observed_airborne_seen & env.observed_foot_contact.any(1) & (~push_trig) & (sim_t >= controller.t_rec_s)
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
                origins = env.scene.env_origins  # (N, 3)
                rec_body_pos[tick] = (d.body_link_pos_w - origins[:, None, :]).cpu().numpy()
                rec_body_quat[tick] = d.body_link_quat_w.cpu().numpy()
                rec_root_pos[tick] = (d.root_link_pos_w - origins).cpu().numpy()
                roll_d, pitch_d = _quat_to_roll_pitch_deg(d.root_link_quat_w.cpu().numpy())
                rec_roll[tick] = roll_d
                rec_pitch[tick] = pitch_d
                rec_tilt[tick] = np.maximum(np.abs(roll_d), np.abs(pitch_d))
                rec_rspd[tick] = d.body_link_lin_vel_w[:, env.racket_body_id].norm(dim=-1).cpu().numpy()
                rec_rz[tick] = (d.body_link_pos_w[:, env.racket_body_id, 2] - origins[:, 2]).cpu().numpy()
                rec_feet[tick] = env.observed_foot_contact.cpu().numpy()
                rec_fall[tick] = env.body_ground_seen.cpu().numpy()
                rec_gate[tick] = sim_t >= controller.t_rec_s
                rec_q[tick] = d.joint_pos[:, joint_ids].cpu().numpy()
                rec_qd[tick] = d.joint_vel[:, joint_ids].cpu().numpy()
                rec_tau[tick] = d.applied_torque[:, joint_ids].cpu().numpy()

                env.direct_joint_targets_18 = delayed_q18
                obs, _, dones, _ = wrapper.step(act)
                if tick < T - 2:
                    reset_seen |= dones.cpu().numpy().astype(bool)
                rec_qt[tick] = env.targets[:, joint_ids].cpu().numpy()

                if tick % 100 == 0 or tick == T - 1:
                    print(f"[SAFE_MOTION] PhysX tick {tick + 1}/{T} ({time.monotonic() - t_start:.1f}s)", flush=True)

        env.robot.set_external_force_and_torque(zero_forces, zero_torques, body_ids=[base_body_id], is_global=True)

        # 3. Aggregate metrics, hardware audit, dry-run packet serialization, and showcase trace exports
        profile_reports: list[dict[str, Any]] = []
        recording_manifest: dict[str, Any] = {
            "schema": "quadsmash-sim2real-recording-manifest-v2",
            "mode": "safe_motion_nofall",
            "ball_free": True,
            "stage": stage_cfg.to_dict(),
            "preset": {"name": f"safe_motion_{stage_cfg.stage_name}", "training_performed": False},
            "base_scene_usd": str(base_scene_usd),
            "traces": {},
        }

        tot_zero_fall = tot_nf = tot_jmp = tot_sw = tot_hw_clean = 0
        worst_post_tilt = 0.0
        dry_run_packets: list[dict[str, Any]] = []

        for p_idx, prof in enumerate(profiles):
            sl = slice(p_idx * n_rep, (p_idx + 1) * n_rep)
            lanes = list(range(p_idx * n_rep, (p_idx + 1) * n_rep))
            lane_rows: list[dict[str, Any]] = []
            all_flags: set[str] = set()
            max_piper_ratio = 0.0

            for local_i, lane in enumerate(lanes):
                feet_sum = rec_feet[:, lane].sum(axis=-1)
                push_tick0 = max(80, int(round(controller.t_push0_s * 100.0)))
                air_s = float((feet_sum[push_tick0:250] == 0).sum() * 0.01)
                z_peak = float(rec_root_pos[push_tick0:250, lane, 2].max())
                z_start = float(rec_root_pos[40, lane, 2])
                com_rise = z_peak - z_start
                r_spd_peak = float(rec_rspd[80:260, lane].max())
                r_z_peak = float(rec_rz[80:260, lane].max())
                arm_span_deg = float(np.rad2deg(rec_q[:, lane, 12:].ptp(axis=0)).max())
                end_z = float(rec_root_pos[-60:, lane, 2].mean())
                end_tilt = float(rec_tilt[-60:, lane].mean())
                post_tilt_max = float(rec_tilt[220:, lane].max())
                body_ground = bool(rec_fall[:, lane].any())
                had_reset = bool(reset_seen[lane])
                zero_fall = (not had_reset) and (post_tilt_max < 25.0) and (end_z >= 0.20)
                no_body_contact = (not had_reset) and (not body_ground)
                jump_ok = (not stage_cfg.enable_jump) or ((z_peak >= 0.35) and (air_s >= 0.14) and (not had_reset))
                swing_ok = (not stage_cfg.enable_swing) or (arm_span_deg >= 70.0)

                hw = audit_hardware_feasibility(
                    rec_q[:, lane],
                    rec_qd[:, lane],
                    rec_tau[:, lane],
                    rec_qt[:, lane],
                    limits_18,
                )
                all_flags.update(hw["sim2real_risk_flags"])
                lane_piper_ratio = max(hw["piper_arm"]["per_joint_real_torque_ratio"].values())
                max_piper_ratio = max(max_piper_ratio, lane_piper_ratio)
                hold_leg_tau = float(np.abs(rec_tau[-60:, lane, :12]).max())

                # Exact event timestamps for keyframe extraction in headed Isaac Sim video
                air_idx = np.where(feet_sum[push_tick0:250] == 0)[0]
                takeoff_t = float(times_s[push_tick0 + air_idx[0]]) if len(air_idx) else float(controller.t_takeoff_s)
                landing_t = (
                    float(times_s[min(T - 1, push_tick0 + air_idx[-1] + 1)])
                    if len(air_idx)
                    else float(controller.t_takeoff_s + 0.26)
                )
                smash_idx = int(push_tick0 + np.argmax(rec_rspd[push_tick0:250, lane]))
                smash_t = float(times_s[smash_idx])

                lane_rows.append(
                    {
                        "lane": lane,
                        "trial_id": f"{prof.name}_t{local_i:02d}",
                        "zero_fall": zero_fall,
                        "no_body_contact": no_body_contact,
                        "body_ground_seen": body_ground,
                        "reset_seen": had_reset,
                        "jump_ok": jump_ok,
                        "swing_ok": swing_ok,
                        "peak_z_m": round(z_peak, 4),
                        "total_com_rise_m": round(com_rise, 4),
                        "airborne_s": round(air_s, 3),
                        "takeoff_time_s": round(takeoff_t, 3),
                        "contact_time_s": round(smash_t, 3),
                        "landing_time_s": round(landing_t, 3),
                        "racket_peak_speed_mps": round(r_spd_peak, 3),
                        "racket_peak_z_m": round(r_z_peak, 3),
                        "arm_span_deg": round(arm_span_deg, 1),
                        "end_z_m": round(end_z, 4),
                        "end_tilt_deg": round(end_tilt, 2),
                        "post_landing_max_tilt_deg": round(post_tilt_max, 2),
                        "hold_leg_torque_nm": round(hold_leg_tau, 2),
                        "piper_real_torque_ratio": round(lane_piper_ratio, 3),
                        "hardware_envelope_clean": hw["hardware_envelope_clean"],
                        "sim2real_risk_flags": hw["sim2real_risk_flags"],
                        "hardware_audit": hw,
                        # Compatibility keys for record_headed_isaac_sim.py
                        "complete5": bool(zero_fall and no_body_contact and jump_ok and swing_ok and hw["hardware_envelope_clean"]),
                        "relaxed_recovery": bool(zero_fall),
                        "strict_recovery_s": round(max(0.0, float(times_s[-1]) - landing_t), 2) if zero_fall else 0.0,
                        "outgoing_speed_mps": 0.0,
                    }
                )

            # Pick cleanest showcase lane for this profile
            best_row = max(
                lane_rows,
                key=lambda r: (
                    int(r["complete5"]),
                    int(r["no_body_contact"]),
                    int(r["zero_fall"]),
                    int(r["jump_ok"]),
                    -r["post_landing_max_tilt_deg"],
                    r["peak_z_m"],
                ),
            )
            best_lane = int(best_row["lane"])

            # Save measured 28-body trace NPZ for Isaac Sim 6.0.1 headed playback
            trace_npz = out_dir / f"trace_{prof.name}.npz"
            # Dummy far-below-ground shuttle array so NPZ schema stays backwards-compatible
            hidden_shuttle_pos = np.tile(np.array([[0.0, 0.0, -10.0]], dtype=np.float32), (T, 1))
            hidden_shuttle_quat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (T, 1))
            # Precompute bilingual phase labels for every frame
            labels_en = []
            labels_zh = []
            for tk in range(T):
                pen, pzh = controller.phase_at_time(float(times_s[tk]))
                if bool(rec_fall[tk, best_lane]):
                    pen, pzh = "FAULT_BODY_GROUND", "警告：非足端触地"
                labels_en.append(pen)
                labels_zh.append(pzh)

            np.savez_compressed(
                trace_npz,
                times_s=times_s,
                body_names=np.asarray(body_names),
                body_pos_w=rec_body_pos[:, best_lane],
                body_quat_w=rec_body_quat[:, best_lane],
                root_pos_w=rec_root_pos[:, best_lane],
                shuttle_pos_w=hidden_shuttle_pos,
                shuttle_quat_w=hidden_shuttle_quat,
                racket_speed_mps=rec_rspd[:, best_lane],
                racket_z_m=rec_rz[:, best_lane],
                foot_contact=rec_feet[:, best_lane],
                tilt_deg=rec_tilt[:, best_lane],
                roll_deg=rec_roll[:, best_lane],
                pitch_deg=rec_pitch[:, best_lane],
                joint_pos=rec_q[:, best_lane],
                joint_vel=rec_qd[:, best_lane],
                joint_torque=rec_tau[:, best_lane],
                joint_target=rec_qt[:, best_lane],
                recovery_gate=rec_gate[:, best_lane],
                had_contact=np.zeros(T, dtype=np.bool_),
                body_ground_seen=rec_fall[:, best_lane],
                phase_labels_en=np.asarray(labels_en),
                phase_labels_zh=np.asarray(labels_zh),
            )
            recording_manifest["traces"][prof.name] = {
                "profile_name": prof.name,
                "label_zh": prof.label_zh,
                "case_id": best_row["trial_id"],
                "trace_npz": str(trace_npz),
                "summary": {k: v for k, v in best_row.items() if k != "hardware_audit"},
            }

            # Export 100 Hz Go2 SDK2 + PiPER S-V1.9-0 dry-run packets for the nominal showcase lane
            if p_idx == 0:
                prev_q = None
                for tk in range(0, T, 5):  # sample every 50 ms (90 packets covering the full cycle)
                    pkt = build_hardware_packet(
                        tick=tk,
                        time_s=float(times_s[tk]),
                        target_q_18=rec_qt[tk, best_lane],
                        joint_limits_18x2=limits_18,
                        prev_target_q_18=prev_q,
                        phase_name=labels_en[tk],
                        recovery_gate_active=bool(rec_gate[tk, best_lane]),
                        arm_max_slew_rad_s=stage_cfg.arm_max_speed_rad_s + 0.5,
                    )
                    prev_q = rec_qt[tk, best_lane]
                    dry_run_packets.append(pkt.__dict__)

            zf_c = sum(int(r["zero_fall"]) for r in lane_rows)
            nf_c = sum(int(r["no_body_contact"]) for r in lane_rows)
            jm_c = sum(int(r["jump_ok"]) for r in lane_rows)
            sw_c = sum(int(r["swing_ok"]) for r in lane_rows)
            hw_c = sum(int(r["hardware_envelope_clean"]) for r in lane_rows)
            p_max_tilt = max(r["post_landing_max_tilt_deg"] for r in lane_rows)
            worst_post_tilt = max(worst_post_tilt, p_max_tilt)

            tot_zero_fall += zf_c
            tot_nf += nf_c
            tot_jmp += jm_c
            tot_sw += sw_c
            tot_hw_clean += hw_c

            p_metrics = {
                "trials": n_rep,
                "zero_fall_count": zf_c,
                "zero_fall_rate": round(zf_c / n_rep, 4),
                "no_body_contact_count": nf_c,
                "no_body_contact_rate": round(nf_c / n_rep, 4),
                "jump_success_count": jm_c,
                "jump_success_rate": round(jm_c / n_rep, 4),
                "swing_success_count": sw_c,
                "swing_success_rate": round(sw_c / n_rep, 4),
                "hardware_clean_count": hw_c,
                "hardware_clean_rate": round(hw_c / n_rep, 4),
                "mean_peak_z_m": round(float(np.mean([r["peak_z_m"] for r in lane_rows])), 4),
                "mean_airborne_s": round(float(np.mean([r["airborne_s"] for r in lane_rows])), 3),
                "mean_arm_span_deg": round(float(np.mean([r["arm_span_deg"] for r in lane_rows])), 1),
                "mean_racket_peak_z_m": round(float(np.mean([r["racket_peak_z_m"] for r in lane_rows])), 3),
                "mean_racket_peak_speed_mps": round(float(np.mean([r["racket_peak_speed_mps"] for r in lane_rows])), 3),
                "mean_end_z_m": round(float(np.mean([r["end_z_m"] for r in lane_rows])), 4),
                "mean_end_tilt_deg": round(float(np.mean([r["end_tilt_deg"] for r in lane_rows])), 2),
                "max_post_landing_tilt_deg": round(p_max_tilt, 2),
                "max_piper_real_torque_ratio": round(max_piper_ratio, 3),
                "max_hold_leg_torque_nm": round(max(r["hold_leg_torque_nm"] for r in lane_rows), 2),
            }
            print(
                f"[SAFE_MOTION] {prof.name:24s} | ZERO_FALL={zf_c:2d}/{n_rep} | NO_BODY={nf_c:2d}/{n_rep} | "
                f"JUMP={jm_c:2d}/{n_rep} | SWING={sw_c:2d}/{n_rep} | HW_CLEAN={hw_c:2d}/{n_rep} | "
                f"z={p_metrics['mean_peak_z_m']:.3f}m air={p_metrics['mean_airborne_s']:.2f}s "
                f"endz={p_metrics['mean_end_z_m']:.3f}m endTilt={p_metrics['mean_end_tilt_deg']:.1f}deg "
                f"(max={p_max_tilt:.1f}deg) armRatio={max_piper_ratio:.2f}x flags={sorted(all_flags)}",
                flush=True,
            )
            profile_reports.append(
                {
                    "name": prof.name,
                    "label_zh": prof.label_zh,
                    "profile": prof.to_dict(),
                    "metrics": p_metrics,
                    "all_risk_flags": sorted(all_flags),
                    "showcase_trial": best_row["trial_id"],
                    "trials": [{k: v for k, v in r.items() if k != "hardware_audit"} for r in lane_rows],
                }
            )

        report = {
            "schema": "quadsmash-safe-motion-sim2real-report-v1",
            "mode": "safe_motion_nofall",
            "ball_free": True,
            "stage": stage_cfg.to_dict(),
            "provenance": controller.provenance,
            "asset_usd": str(usd_path),
            "asset_sha256": asset_sha256,
            "physics_dt_s": float(args.physics_dt),
            "trials_per_profile": n_rep,
            "latency_benchmark": {"cpu": cpu_bench},
            "overall": {
                "total_trials": total_lanes,
                "zero_fall_count": tot_zero_fall,
                "zero_fall_rate": round(tot_zero_fall / total_lanes, 4),
                "no_body_contact_count": tot_nf,
                "no_body_contact_rate": round(tot_nf / total_lanes, 4),
                "jump_success_count": tot_jmp,
                "jump_success_rate": round(tot_jmp / total_lanes, 4),
                "swing_success_count": tot_sw,
                "swing_success_rate": round(tot_sw / total_lanes, 4),
                "hardware_clean_count": tot_hw_clean,
                "hardware_clean_rate": round(tot_hw_clean / total_lanes, 4),
                "worst_post_landing_tilt_deg": round(worst_post_tilt, 2),
            },
            "profiles": profile_reports,
        }

        _write_json(out_dir / "sim2real_report.json", report)
        _write_json(out_dir / "recording_manifest.json", recording_manifest)
        _write_json(out_dir / "hardware_dry_run_packets.json", {"packets": dry_run_packets})
        (out_dir / "REPORT.md").write_text(_render_markdown_report(report), encoding="utf-8")
        print(
            f"[SAFE_MOTION] DONE! Report: {out_dir / 'REPORT.md'} | "
            f"ZERO_FALL={tot_zero_fall}/{total_lanes}, NO_BODY={tot_nf}/{total_lanes}, HW_CLEAN={tot_hw_clean}/{total_lanes}",
            flush=True,
        )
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
