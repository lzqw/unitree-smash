#!/usr/bin/env python3
"""Test Engineering 2: 20.71 kg Full-Load Unleashed Hardware-Limit PhysX Sim-to-Real Suite.

Evaluates `stage7a_unleashed_safe` and `stage7b_limit_max` under 100% real hardware limits
on `quadsmash_full_racket_v4_r3.usd` (exact 20.71 kg mass — Go2 EDU + MountPlate + PiPER + Racket):
  - Unitree Go2 EDU real limits: hip=23.7 Nm @ 30 rad/s, thigh=23.7 Nm @ 30 rad/s,
    calf=45.4 Nm @ 15.7 rad/s (belt/linkage spec verified from real Go2 v2 `tau_est` logs).
  - AgileX PiPER S-V1.9-0 real limits: [30, 32, 25, 12, 12, 8] Nm @ [3.14, 3.14, 3.14, 3.92, 3.92, 3.92] rad/s.
  - Both `q_cmd` and Go2 `LowCmd` feedforward torque `tau_ff` pass through the exact same
    `LatencyDelayBuffer` (simulating real Ethernet/DDS packet delay identically on `q` and `tau`).
  - Optional `--back-emf` mode enables realistic BLDC speed-torque voltage derating inside PhysX
    (linearly derating calf torque above 9.5 rad/s toward 15.7 rad/s and hip/thigh above 18 rad/s toward 30 rad/s).

Exports:
  - `sim2real_report.json` & `REPORT.md` (and optional mirror copies to `sim2real_test/reports/`).
  - `base_scene.usd`, exact 28-body `trace_<key>.npz`, and `recording_manifest.json` directly
    consumable by `sim2real_test/record_headed_isaac_sim.py` (Isaac Sim 6.0.1 headed RTX recorder).
"""
from __future__ import annotations

import argparse
import hashlib
import json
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

DEFAULT_STAGES = ["stage7a_unleashed_safe", "stage7b_limit_max"]
DEFAULT_PROFILES = [
    "nominal",
    "real_sensors_latency",
    "real_dynamics_mismatch",
    "real_combined_sim2real",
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


def _render_report(rep: dict[str, Any]) -> str:
    ov = rep["overall"]
    bemf_note = "开启（真实 BLDC 反电动势高速降额）" if rep["back_emf_enabled"] else "关闭（恒定电机峰值力矩包络）"
    lines = [
        f"# QuadSmash 测试工程 2：20.71 kg 满载解除人工限制 Sim-to-Real 验证报告 ({rep['physics_hz']} Hz)",
        "",
        f"- **物理引擎**：Isaac Lab PhysX `{rep['physics_hz']} Hz` (`physics_dt={rep['physics_dt_s']}s`)，100 Hz 控制周期（每步同步下发 `q`, `Kp`, `Kd`, `tau_ff` 并施加相同 DDS 通信延迟）",
        f"- **仿真资产与精确总重**：`{rep['asset_usd']}`（SHA256 `{rep['asset_sha256'][:16]}...`，实测 28 刚体总质量 **`{rep['measured_total_mass_kg']:.4f} kg`**）",
        f"- **严格真机物理上限（零作弊）**：Go2 EDU `hip/thigh=23.7 Nm @ 30 rad/s`, `calf=45.4 Nm @ 15.7 rad/s`；PiPER `[30, 32, 25, 12, 12, 8] Nm @ [3.14..3.92] rad/s`",
        f"- **反电动势高速降额**：{bemf_note}",
        f"- **零训练声明**：`training_performed = False`（纯 NumPy 复现冻结冠军 `V33d BacklineGuard` + 前腿领先编码器门控前馈 + 零反弹缓冲落地）",
        f"- **覆盖压测工况**：`{', '.join(rep['profiles'])}` × `{rep['trials_per_profile']}` 独立随机试次/工况 = **`{ov['total_lanes']}` 车道**",
        "",
        "## 1. 总体安全与硬件洁净率",
        "",
        "| 核心指标 | 实测结果 | 判定 |",
        "|---|---:|---|",
        f"| **零摔倒率** | **{ov['zero_fall_count']}/{ov['total_lanes']} ({100 * ov['zero_fall_rate']:.1f}%)** | {'PASS' if ov['zero_fall_rate'] >= 0.999 else 'FAIL'} |",
        f"| **严格零机身触地率** | **{ov['no_body_contact_count']}/{ov['total_lanes']} ({100 * ov['no_body_contact_rate']:.1f}%)** | {'PASS' if ov['no_body_contact_rate'] >= 0.999 else 'WARN'} |",
        f"| **硬件包络零报警率（Go2 + PiPER <1.0x + 限位余量 ≥0.01 rad）** | **{ov['hw_clean_count']}/{ov['total_lanes']} ({100 * ov['hw_clean_rate']:.1f}%)** | {'PASS' if ov['hw_clean_rate'] >= 0.999 else 'FAIL'} |",
        f"| **PiPER 最大 6 轴力矩比** | `{ov['max_piper_torque_ratio']:.3f}x` | {'PASS' if ov['max_piper_torque_ratio'] < 1.0 else 'FAIL'} |",
        f"| **全关节最小机械限位余量** | `{ov['min_limit_margin_rad']:+.4f} rad` | {'PASS' if ov['min_limit_margin_rad'] >= 0.01 else 'FAIL'} |",
        f"| **最差着陆后倾角 / 终态均值倾角** | `{ov['worst_post_tilt_deg']:.1f}°` / `{ov['mean_end_tilt_deg']:.1f}°` | {'PASS' if ov['worst_post_tilt_deg'] < 15.0 else 'WARN'} |",
        "",
        "## 2. 分阶段汇总对比（跨全部压测工况）",
        "",
        "| 阶段 | 零摔倒 | 零机身触地 | 硬件洁净 | 机身最高 z (均值/峰值) | 四脚齐离地 (均值/峰值) | 腾空时长 | 拍心最高 z | 拍顶估算 | 最差着陆倾角 | PiPER最大力矩比 | 最小限位余量 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for grp in rep["stage_summary"]:
        lines.append(
            f"| **{grp['stage']}** | **{grp['zero_fall_count']}/{grp['count']}** | "
            f"**{grp['no_body_contact_count']}/{grp['count']}** | **{grp['hw_clean_count']}/{grp['count']}** | "
            f"`{grp['mean_base_z_m']:.3f} / {grp['max_base_z_m']:.3f} m` | "
            f"**`{grp['mean_foot_clear_cm']:.1f} / {grp['max_foot_clear_cm']:.1f} cm`** | "
            f"`{grp['mean_airtime_s']:.2f} s` | `{grp['mean_racket_z_m']:.2f} m` | "
            f"`{grp['mean_racket_z_m'] + 0.12:.2f} m` | `{grp['worst_post_tilt_deg']:.1f}°` | "
            f"`{grp['max_piper_torque_ratio']:.2f}x` | `{grp['min_limit_margin_rad']:+.3f} rad` |"
        )

    lines.extend(
        [
            "",
            "## 3. 分阶段 × 分工况汇总",
            "",
            "| 阶段 | 压测工况 | 零摔倒 | 硬件洁净 | 机身最高 z | 四脚齐离地 | 腾空 s | 拍心最高 z | 空中 Pitch 范围 | 最差着陆倾角 | 终态倾角 | 小腿峰值 Nm | PiPER 力矩比 | 最小限位余量 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for g in rep["profile_summary"]:
        lines.append(
            f"| `{g['stage']}` | `{g['profile']}` | **{g['zero_fall_count']}/{g['count']}** | "
            f"**{g['hw_clean_count']}/{g['count']}** | `{g['mean_base_z_m']:.3f}m` | "
            f"**`{g['mean_foot_clear_cm']:.1f}cm`** | `{g['mean_airtime_s']:.2f}s` | "
            f"`{g['mean_racket_z_m']:.2f}m` | `[{g['air_pitch_min_deg']:+.1f}°, {g['air_pitch_max_deg']:+.1f}°]` | "
            f"`{g['worst_post_tilt_deg']:.1f}°` | `{g['mean_end_tilt_deg']:.1f}°` | "
            f"`{g['max_calf_tau_nm']:.1f}` | `{g['max_piper_torque_ratio']:.2f}x` | `{g['min_limit_margin_rad']:+.3f}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics-dt", type=float, default=0.002, help="0.002=500Hz, 0.0005=2000Hz.")
    parser.add_argument("--stages", default=",".join(DEFAULT_STAGES))
    parser.add_argument("--profiles", default=",".join(DEFAULT_PROFILES))
    parser.add_argument("--trials-per-profile", type=int, default=4)
    parser.add_argument("--duration-s", type=float, default=4.8)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument(
        "--back-emf",
        action="store_true",
        help="Enable realistic BLDC speed-torque back-EMF voltage derating on Go2 legs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "sim2real_runs/20261201_test_eng2_unleashed",
        help="Run directory for base_scene.usd, traces, recording_manifest.json, and reports.",
    )
    parser.add_argument(
        "--export-traces",
        action="store_true",
        help="Export base_scene.usd, 28-body trace_*.npz, and recording_manifest.json for headed Isaac Sim 6.0.1.",
    )
    parser.add_argument("--report-md", type=Path, default=None, help="Optional extra mirror path for REPORT.md.")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional extra mirror path for summary JSON.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    import numpy as np
    from sim2real_test.domain_gap import LatencyDelayBuffer, Sim2RealSensorPerturber, default_sim2real_profiles
    from sim2real_test.hardware_contract import (
        GO2_EDU_REAL_TORQUE_LIMIT_12_NM,
        GO2_EDU_REAL_VEL_LIMIT_12_RAD_S,
        PIPER_REAL_TORQUE_ENVELOPE_NM,
        PIPER_REAL_VEL_LIMIT_RAD_S,
        audit_hardware_feasibility,
    )
    from sim2real_test.rl_hybrid_controller import RLV33dHybridController, get_rl_hybrid_stages
    from sim2real_test.safe_motion_controller import DEFAULT_FULL_RACKET_USD

    stage_names = [s.strip() for s in args.stages.split(",") if s.strip()]
    prof_names = [s.strip() for s in args.profiles.split(",") if s.strip()]
    n_rep = max(1, int(args.trials_per_profile))
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_profiles = {p.name: p for p in default_sim2real_profiles()}
    profiles = [all_profiles[n] for n in prof_names]
    rl_stages = get_rl_hybrid_stages()
    for sn in stage_names:
        if sn not in rl_stages:
            raise KeyError(f"Unknown RL hybrid stage {sn!r}; expected one of {sorted(rl_stages)}")

    # Group lanes contiguously by profile so Sim2RealSensorPerturber & LatencyDelayBuffer slice cleanly.
    lane_specs: list[dict[str, Any]] = []
    for p_idx, prof in enumerate(profiles):
        for st_name in stage_names:
            for t_idx in range(n_rep):
                lane_specs.append(
                    {
                        "lane": len(lane_specs),
                        "profile_idx": p_idx,
                        "profile": prof,
                        "stage": st_name,
                        "trial_idx": t_idx,
                        "trial_id": f"{st_name}_{prof.name}_t{t_idx:02d}",
                    }
                )
    total_lanes = len(lane_specs)
    lanes_per_prof = len(stage_names) * n_rep
    print(
        f"[TEST_ENG2] Launching PhysX ({round(1.0 / args.physics_dt)} Hz, back_emf={args.back_emf}) | "
        f"lanes={total_lanes} | stages={stage_names} | profiles={prof_names} | trials/prof={n_rep}",
        flush=True,
    )

    app = AppLauncher(args).app
    try:
        import omni.usd
        import torch
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from quadsmash.tasks.stand.jump_env import JumpEnv, JumpEnvCfg

        usd_path = DEFAULT_FULL_RACKET_USD.resolve()
        asset_sha256 = hashlib.sha256(usd_path.read_bytes()).hexdigest()
        T = int(round(float(args.duration_s) / 0.01))

        cfg = JumpEnvCfg()
        cfg.scene.num_envs = total_lanes
        cfg.seed = int(args.seed)
        cfg.sim.device = "cuda:0"
        cfg.sim.dt = float(args.physics_dt)
        cfg.decimation = cfg.sim.render_interval = round(0.01 / float(args.physics_dt))
        cfg.episode_length_s = T * 0.01 + 0.30
        cfg.robot.spawn.usd_path = str(usd_path)

        class HardwareFaithfulJumpEnv(JumpEnv):
            direct_joint_targets_18: torch.Tensor | None = None
            direct_joint_efforts_18: torch.Tensor | None = None

            def _pre_physics_step(self, actions):
                if self.direct_joint_targets_18 is not None:
                    self._record_action(actions)
                    self.targets.copy_(self.robot.data.default_joint_pos)
                    self.targets[:, self.joint_ids] = self.direct_joint_targets_18
                    limits = self.robot.data.joint_pos_limits
                    self.targets.clamp_(min=limits[:, :, 0], max=limits[:, :, 1])
                    return
                super()._pre_physics_step(actions)

            def _apply_action(self):
                self.robot.set_joint_position_target(self.targets)
                if self.direct_joint_efforts_18 is not None:
                    eff_full = torch.zeros_like(self.targets)
                    eff_full[:, self.joint_ids] = self.direct_joint_efforts_18
                    self.robot.set_joint_effort_target(eff_full)

        env = HardwareFaithfulJumpEnv(cfg)
        wrapper = RslRlVecEnvWrapper(env, clip_actions=1.0)
        obs, _ = wrapper.reset()

        base_scene_usd = out_dir / "base_scene.usd"
        if args.export_traces:
            omni.usd.get_context().get_stage().Export(str(base_scene_usd))
            print(f"[TEST_ENG2] Exported base USD scene: {base_scene_usd}", flush=True)

        joint_ids = list(env.joint_ids)
        leg_ids = joint_ids[0:12]
        arm_ids = joint_ids[12:18]
        all_dev = torch.arange(total_lanes, dtype=torch.long, device=env.device)
        all_cpu = torch.arange(total_lanes, dtype=torch.int32, device="cpu")
        base_body_id = env.robot.find_bodies("^base$")[0][0]
        body_names = list(env.robot.body_names)

        default_q18_np = env.robot.data.default_joint_pos[0, joint_ids].detach().cpu().numpy().astype(np.float64)
        limits_18 = env.robot.data.joint_pos_limits[0, joint_ids].detach().cpu().numpy().astype(np.float64)

        foot_shape_ranges = []
        shapes_per_body = []
        for link_path in env.robot.root_physx_view.link_paths[0]:
            lview = env.robot._physics_sim_view.create_rigid_body_view(link_path)
            shapes_per_body.append(int(lview.max_shapes))
        if sum(shapes_per_body) == int(env.robot.root_physx_view.max_shapes):
            for fid in env.foot_ids:
                s0 = sum(shapes_per_body[: int(fid)])
                foot_shape_ranges.append((s0, s0 + shapes_per_body[int(fid)]))

        # Measure exact unperturbed 28-body asset mass (20.7100 kg)
        masses_nom = env.robot.root_physx_view.get_masses().clone()
        measured_total_mass_kg = float(masses_nom[0].sum().item())
        print(
            f"[TEST_ENG2] Verified asset mass = {measured_total_mass_kg:.4f} kg across {len(body_names)} rigid bodies",
            flush=True,
        )

        # Enforce 100% real Go2 EDU + real PiPER torque and velocity limits inside PhysX!
        eff_base = env.robot.data.joint_effort_limits.clone()
        eff_base[:, leg_ids] = torch.as_tensor(GO2_EDU_REAL_TORQUE_LIMIT_12_NM, dtype=torch.float32, device=env.device)
        eff_base[:, arm_ids] = torch.as_tensor(PIPER_REAL_TORQUE_ENVELOPE_NM, dtype=torch.float32, device=env.device)

        vel_lim = env.robot.data.joint_vel_limits.clone()
        vel_lim[:, leg_ids] = torch.as_tensor(GO2_EDU_REAL_VEL_LIMIT_12_RAD_S, dtype=torch.float32, device=env.device)
        vel_lim[:, arm_ids] = torch.as_tensor(PIPER_REAL_VEL_LIMIT_RAD_S, dtype=torch.float32, device=env.device)

        stiff_base = env.robot.data.joint_stiffness.clone()
        damp_base = env.robot.data.joint_damping.clone()
        masses = masses_nom.clone()
        inertias = env.robot.root_physx_view.get_inertias().clone()
        materials = env.robot.root_physx_view.get_material_properties().clone()

        leg_kp_scale_lane = torch.ones((total_lanes, 1), dtype=torch.float32, device=env.device)
        leg_kd_scale_lane = torch.ones((total_lanes, 1), dtype=torch.float32, device=env.device)
        push_force_vec = torch.zeros(total_lanes, dtype=torch.float32, device=env.device)
        push_ticks_vec = torch.ones(total_lanes, dtype=torch.long, device=env.device)
        push_sign_vec = torch.ones(total_lanes, dtype=torch.float32, device=env.device)

        rng_np = np.random.default_rng(int(args.seed))
        for p_idx, prof in enumerate(profiles):
            sl = slice(p_idx * lanes_per_prof, (p_idx + 1) * lanes_per_prof)
            if prof.body_mass_scale != 1.0 or prof.leg_kp_scale != 1.0 or prof.foot_friction_scale != 1.0:
                m_scale = torch.tensor(
                    rng_np.uniform(prof.body_mass_scale - 0.015, prof.body_mass_scale + 0.015, (lanes_per_prof, 1)),
                    dtype=torch.float32,
                )
                kp_s = torch.tensor(
                    rng_np.uniform(prof.leg_kp_scale - 0.03, prof.leg_kp_scale + 0.03, (lanes_per_prof, 1)),
                    dtype=torch.float32,
                    device=env.device,
                )
                kd_s = torch.tensor(
                    rng_np.uniform(prof.leg_kd_scale - 0.04, prof.leg_kd_scale + 0.04, (lanes_per_prof, 1)),
                    dtype=torch.float32,
                    device=env.device,
                )
                ef_s = torch.tensor(
                    rng_np.uniform(prof.leg_effort_scale - 0.02, min(1.0, prof.leg_effort_scale + 0.02), (lanes_per_prof, 1)),
                    dtype=torch.float32,
                    device=env.device,
                )
                fr_s = torch.tensor(
                    rng_np.uniform(max(0.55, prof.foot_friction_scale - 0.06), prof.foot_friction_scale + 0.06, (lanes_per_prof, 1)),
                    dtype=torch.float32,
                )
                leg_kp_scale_lane[sl] = kp_s
                leg_kd_scale_lane[sl] = kd_s
                eff_base[sl, leg_ids] *= ef_s
                stiff_base[sl, arm_ids] *= prof.arm_kp_scale
                damp_base[sl, arm_ids] *= prof.arm_kd_scale
                eff_base[sl, arm_ids] *= prof.arm_effort_scale
                masses[sl] *= m_scale
                inertias[sl] *= m_scale[:, :, None]
                for fs0, fs1 in foot_shape_ranges:
                    materials[sl, fs0:fs1, 0] = (materials[sl, fs0:fs1, 0] * fr_s).clamp(0.1, 2.0)
                    materials[sl, fs0:fs1, 1] = (materials[sl, fs0:fs1, 1] * fr_s).clamp(0.1, 2.0)
                push_force_vec[sl] = float(prof.landing_push_force_n)
                push_ticks_vec[sl] = max(1, round(prof.landing_push_duration_s / 0.01))
                push_sign_vec[sl] = torch.where((torch.arange(lanes_per_prof, device=env.device) % 2) == 0, 1.0, -1.0)

        def _sync_effort_limits(eff_tensor: torch.Tensor) -> None:
            env.robot.write_joint_effort_limit_to_sim(eff_tensor, env_ids=all_dev)
            for act_obj in env.robot.actuators.values():
                if hasattr(act_obj, "effort_limit_sim") and act_obj.effort_limit_sim is not None:
                    act_obj.effort_limit_sim.copy_(eff_tensor[:, act_obj.joint_indices])
                if hasattr(act_obj, "effort_limit") and act_obj.effort_limit is not None:
                    act_obj.effort_limit.copy_(eff_tensor[:, act_obj.joint_indices])

        _sync_effort_limits(eff_base)
        env.robot.write_joint_velocity_limit_to_sim(vel_lim, env_ids=all_dev)
        env.robot.root_physx_view.set_masses(masses, all_cpu)
        env.robot.root_physx_view.set_inertias(inertias, all_cpu)
        env.robot.root_physx_view.set_material_properties(materials, all_cpu)

        # Build controllers per lane (pure-NumPy production class!)
        controllers = [
            RLV33dHybridController(
                rl_stages[spec["stage"]],
                default_q18=default_q18_np,
                limits_18x2=limits_18,
                start_from_ready_arm=False,
            )
            for spec in lane_specs
        ]
        for ct in controllers:
            ct.reset()

        obs, _ = wrapper.reset()
        perturbers = [
            Sim2RealSensorPerturber(p, lanes_per_prof, env.device, seed=int(args.seed) + 100 * i)
            for i, p in enumerate(profiles)
        ]
        # Delay BOTH q_cmd and tau_ff identically (exact same Go2 LowCmd Ethernet/DDS frame!)
        q_delays = [LatencyDelayBuffer(p.action_delay_ticks) for p in profiles]
        ff_delays = [LatencyDelayBuffer(p.action_delay_ticks) for p in profiles]

        n_bodies = len(body_names)
        times_s = np.arange(T, dtype=np.float32) * 0.01
        rec_body_pos = np.zeros((T, total_lanes, n_bodies, 3), dtype=np.float32) if args.export_traces else None
        rec_body_quat = np.zeros((T, total_lanes, n_bodies, 4), dtype=np.float32) if args.export_traces else None
        rec_root_pos = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_foot_z = np.zeros((T, total_lanes, 4), dtype=np.float32)
        rec_racket_pos = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_rspd = np.zeros((T, total_lanes), dtype=np.float32)
        rec_roll = np.zeros((T, total_lanes), dtype=np.float32)
        rec_pitch = np.zeros((T, total_lanes), dtype=np.float32)
        rec_tilt = np.zeros((T, total_lanes), dtype=np.float32)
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
        prev_kp_vec: np.ndarray | None = None
        prev_kd_vec: np.ndarray | None = None

        # Back-EMF knee speed thresholds (rad/s) for Go2 BLDC actuators
        bemf_knee_vel = torch.tensor(
            [18.0] * 8 + [9.5] * 4, dtype=torch.float32, device=env.device
        )[None, :]
        bemf_max_vel = torch.tensor(
            [30.0] * 8 + [15.7] * 4, dtype=torch.float32, device=env.device
        )[None, :]

        t0 = time.monotonic()
        with torch.inference_mode():
            for tick in range(T):
                sim_t = tick * 0.01
                clean = obs["policy"]
                pert = clean.clone()
                for p_idx, prof in enumerate(profiles):
                    if not prof.is_nominal():
                        sl = slice(p_idx * lanes_per_prof, (p_idx + 1) * lanes_per_prof)
                        pert[sl] = perturbers[p_idx].perturb(clean[sl])
                pert_np = pert.detach().cpu().numpy().astype(np.float64)

                q_cmd_np = np.zeros((total_lanes, 18), dtype=np.float64)
                tau_ff_np = np.zeros((total_lanes, 18), dtype=np.float64)
                act_np = np.zeros((total_lanes, 18), dtype=np.float64)
                kp_vec = np.zeros(total_lanes, dtype=np.float32)
                kd_vec = np.zeros(total_lanes, dtype=np.float32)

                for lane, ctrl in enumerate(controllers):
                    q18, act18 = ctrl.step_numpy(pert_np[lane], sim_t)
                    q_cmd_np[lane] = q18
                    act_np[lane] = act18
                    tau_ff_np[lane, :12] = ctrl.compute_leg_feedforward_nm(pert_np[lane], sim_t)
                    kp_l, kd_l = ctrl.current_leg_gains(sim_t)
                    kp_vec[lane] = kp_l
                    kd_vec[lane] = kd_l

                if (
                    prev_kp_vec is None
                    or float(np.max(np.abs(kp_vec - prev_kp_vec))) > 1e-4
                    or float(np.max(np.abs(kd_vec - prev_kd_vec))) > 1e-4
                ):
                    stiff_cur = stiff_base.clone()
                    damp_cur = damp_base.clone()
                    stiff_cur[:, leg_ids] = (
                        torch.as_tensor(kp_vec, dtype=torch.float32, device=env.device)[:, None] * leg_kp_scale_lane
                    )
                    damp_cur[:, leg_ids] = (
                        torch.as_tensor(kd_vec, dtype=torch.float32, device=env.device)[:, None] * leg_kd_scale_lane
                    )
                    env.robot.write_joint_stiffness_to_sim(stiff_cur, env_ids=all_dev)
                    env.robot.write_joint_damping_to_sim(damp_cur, env_ids=all_dev)
                    prev_kp_vec = kp_vec.copy()
                    prev_kd_vec = kd_vec.copy()

                if args.back_emf:
                    # Physically accurate 4-quadrant PMSM/BLDC back-EMF model:
                    # Back-EMF opposes MOTORING (tau_des * qd > 0) above knee speed, while
                    # BRAKING / landing shock absorption (tau_des * qd <= 0) keeps full rated torque.
                    q_legs = env.robot.data.joint_pos[:, leg_ids]
                    qd_legs = env.robot.data.joint_vel[:, leg_ids]
                    kp_cur = torch.as_tensor(kp_vec, dtype=torch.float32, device=env.device)[:, None] * leg_kp_scale_lane
                    kd_cur = torch.as_tensor(kd_vec, dtype=torch.float32, device=env.device)[:, None] * leg_kd_scale_lane
                    q_cmd_leg_t = torch.as_tensor(q_cmd_np[:, :12], dtype=torch.float32, device=env.device)
                    ff_leg_t = torch.as_tensor(tau_ff_np[:, :12], dtype=torch.float32, device=env.device)
                    tau_des = kp_cur * (q_cmd_leg_t - q_legs) - kd_cur * qd_legs + ff_leg_t
                    motoring = (tau_des * qd_legs) > 0.0
                    derate_motor = (
                        1.0 - ((qd_legs.abs() - bemf_knee_vel) / (bemf_max_vel - bemf_knee_vel)).clamp(0.0, 0.90)
                    ).clamp(0.10, 1.0)
                    derate = torch.where(motoring, derate_motor, torch.ones_like(derate_motor))
                    eff_cur = eff_base.clone()
                    eff_cur[:, leg_ids] = eff_base[:, leg_ids] * derate
                    _sync_effort_limits(eff_cur)

                q_cmd_t = torch.as_tensor(q_cmd_np, dtype=torch.float32, device=env.device)
                tau_ff_t = torch.as_tensor(tau_ff_np, dtype=torch.float32, device=env.device)
                act_t = torch.as_tensor(act_np, dtype=torch.float32, device=env.device)

                delayed_q = q_cmd_t.clone()
                delayed_ff = tau_ff_t.clone()
                for p_idx, prof in enumerate(profiles):
                    if prof.action_delay_ticks > 0:
                        sl = slice(p_idx * lanes_per_prof, (p_idx + 1) * lanes_per_prof)
                        delayed_q[sl] = q_delays[p_idx].push_and_pop(q_cmd_t[sl])
                        delayed_ff[sl] = ff_delays[p_idx].push_and_pop(tau_ff_t[sl])

                in_rec = torch.tensor(
                    [bool(sim_t >= controllers[i].t_rec_s) for i in range(total_lanes)],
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
                if args.export_traces and rec_body_pos is not None and rec_body_quat is not None:
                    rec_body_pos[tick] = (d.body_link_pos_w - origins[:, None, :]).cpu().numpy()
                    rec_body_quat[tick] = d.body_link_quat_w.cpu().numpy()
                rec_root_pos[tick] = (d.root_link_pos_w - origins).cpu().numpy()
                rec_foot_z[tick] = d.body_link_pos_w[:, env.foot_ids, 2].cpu().numpy()
                rec_racket_pos[tick] = (d.body_link_pos_w[:, env.racket_body_id] - origins).cpu().numpy()
                rec_rspd[tick] = d.body_link_lin_vel_w[:, env.racket_body_id].norm(dim=-1).cpu().numpy()
                roll_d, pitch_d = _quat_to_roll_pitch_deg(d.root_link_quat_w.cpu().numpy())
                rec_roll[tick] = roll_d
                rec_pitch[tick] = pitch_d
                rec_tilt[tick] = np.maximum(np.abs(roll_d), np.abs(pitch_d))
                rec_feet[tick] = env.observed_foot_contact.cpu().numpy()
                rec_fall[tick] = env.body_ground_seen.cpu().numpy()
                rec_gate[tick] = in_rec.cpu().numpy()
                rec_q[tick] = d.joint_pos[:, joint_ids].cpu().numpy()
                rec_qd[tick] = d.joint_vel[:, joint_ids].cpu().numpy()
                rec_tau[tick] = d.applied_torque[:, joint_ids].cpu().numpy()

                env.direct_joint_targets_18 = delayed_q
                env.direct_joint_efforts_18 = delayed_ff
                obs, _, dones, _ = wrapper.step(act_t)
                if tick < T - 2:
                    reset_seen |= dones.cpu().numpy().astype(bool)
                rec_qt[tick] = env.targets[:, joint_ids].cpu().numpy()

                if tick % 120 == 0 or tick == T - 1:
                    print(f"[TEST_ENG2] PhysX tick {tick + 1}/{T} ({time.monotonic() - t0:.1f}s)", flush=True)

        # Aggregate per-lane metrics
        rows: list[dict[str, Any]] = []
        for spec in lane_specs:
            lane = spec["lane"]
            ctrl = controllers[lane]
            tilt = rec_tilt[:, lane]
            all_off = (~rec_feet[:, lane]).all(axis=1)
            raw_air = np.where(all_off & (np.arange(T) >= 100) & (np.arange(T) <= 270))[0]
            # Pick the longest contiguous airborne segment (ignores any 1-tick fast-drop crouch unweight)
            if len(raw_air) > 0:
                splits = np.where(np.diff(raw_air) > 2)[0] + 1
                segs = np.split(raw_air, splits)
                air_ticks = max(segs, key=len)
            else:
                air_ticks = raw_air
            airtime_s = float(len(air_ticks) * 0.01)

            foot_rest_z = float(np.median(rec_foot_z[40:60, lane]))
            foot_min4_z = rec_foot_z[:, lane].min(axis=1)
            foot_clear_max_cm = max(0.0, float((foot_min4_z[85:270].max() - foot_rest_z) * 100.0))

            base_z_max_m = float(rec_root_pos[80:270, lane, 2].max())
            racket_z_max_m = float(rec_racket_pos[80:270, lane, 2].max())
            r_spd_peak = float(rec_rspd[80:270, lane].max())
            arm_span_deg = float(np.rad2deg(rec_q[80:270, lane, 12:].ptp(axis=0).max()))

            if len(air_ticks) > 0:
                takeoff_t = float(times_s[int(air_ticks[0])])
                landing_t = float(times_s[min(T - 1, int(air_ticks[-1]) + 1)])
                air_pitch_min = float(rec_pitch[air_ticks, lane].min())
                air_pitch_max = float(rec_pitch[air_ticks, lane].max())
                air_roll_max = float(np.abs(rec_roll[air_ticks, lane]).max())
                tk_post = min(T - 20, int(air_ticks[-1]) + 75)
            else:
                takeoff_t = float(ctrl.t_takeoff_s)
                landing_t = float(ctrl.t_takeoff_s + 0.45)
                air_pitch_min = air_pitch_max = air_roll_max = 0.0
                tk_post = min(T - 20, int(round((ctrl.t_rec_s + 0.75) * 100.0)))

            apex_idx = int(80 + np.argmax(rec_root_pos[80:270, lane, 2]))
            smash_t = float(times_s[apex_idx])
            post_tilt_max = float(tilt[tk_post:].max())
            end_tilt = float(tilt[-60:].mean())
            end_z = float(rec_root_pos[-60:, lane, 2].mean())
            body_ground = bool(rec_fall[:, lane].any())
            had_reset = bool(reset_seen[lane])
            zero_fall = (not had_reset) and (not body_ground) and (post_tilt_max < 20.0) and (end_z >= 0.20)

            audit = audit_hardware_feasibility(
                rec_q[:, lane],
                rec_qd[:, lane],
                rec_tau[:, lane],
                rec_qt[:, lane],
                limits_18,
                go2_torque_limits_12=GO2_EDU_REAL_TORQUE_LIMIT_12_NM,
            )
            piper_ratios = np.max(np.abs(rec_tau[:, lane, 12:]) / PIPER_REAL_TORQUE_ENVELOPE_NM[None, :], axis=0)
            piper_ratio = float(piper_ratios.max())
            risk_flags = list(audit["sim2real_risk_flags"])
            if piper_ratio >= 1.0 and "piper_joint_torque_ge_1.0x" not in risk_flags:
                risk_flags.append(f"piper_joint_torque_ge_1.0x({piper_ratio:.2f}x)")

            go2_calf_tau_max = float(np.abs(rec_tau[:, lane, 8:12]).max())
            go2_thigh_tau_max = float(np.abs(rec_tau[:, lane, 4:8]).max())
            go2_calf_vel_max = float(np.abs(rec_qd[:, lane, 8:12]).max())

            rows.append(
                {
                    "lane": lane,
                    "trial_id": spec["trial_id"],
                    "stage": spec["stage"],
                    "profile": spec["profile"].name,
                    "profile_label_zh": spec["profile"].label_zh,
                    "base_z_max_m": round(base_z_max_m, 3),
                    "peak_z_m": round(base_z_max_m, 3),
                    "foot_clear_max_cm": round(foot_clear_max_cm, 1),
                    "airtime_s": round(airtime_s, 2),
                    "airborne_s": round(airtime_s, 2),
                    "takeoff_time_s": round(takeoff_t, 3),
                    "contact_time_s": round(smash_t, 3),
                    "landing_time_s": round(landing_t, 3),
                    "racket_z_max_m": round(racket_z_max_m, 3),
                    "racket_peak_z_m": round(racket_z_max_m, 3),
                    "racket_peak_speed_mps": round(r_spd_peak, 2),
                    "arm_span_deg": round(arm_span_deg, 1),
                    "air_pitch_min_deg": round(air_pitch_min, 1),
                    "air_pitch_max_deg": round(air_pitch_max, 1),
                    "air_roll_max_deg": round(air_roll_max, 1),
                    "post_tilt_max_deg": round(post_tilt_max, 2),
                    "end_tilt_deg": round(end_tilt, 2),
                    "end_z_m": round(end_z, 3),
                    "body_ground_seen": body_ground,
                    "no_body_contact": not body_ground,
                    "had_reset": had_reset,
                    "zero_fall": zero_fall,
                    "go2_calf_tau_max_nm": round(go2_calf_tau_max, 1),
                    "go2_thigh_tau_max_nm": round(go2_thigh_tau_max, 1),
                    "go2_calf_vel_max_rad_s": round(go2_calf_vel_max, 2),
                    "piper_torque_ratio": round(piper_ratio, 3),
                    "piper_per_joint_ratio": [round(float(x), 3) for x in piper_ratios],
                    "min_limit_margin_rad": round(float(audit["min_joint_limit_margin_rad"]), 4),
                    "hw_clean": bool(len(risk_flags) == 0),
                    "hardware_envelope_clean": bool(len(risk_flags) == 0),
                    "hw_flags": risk_flags,
                    "complete5": bool(zero_fall and (not body_ground) and (len(risk_flags) == 0)),
                    "relaxed_recovery": bool(zero_fall),
                    "strict_recovery_s": round(max(0.0, float(times_s[-1]) - landing_t), 2) if zero_fall else 0.0,
                    "outgoing_speed_mps": 0.0,
                }
            )

        # Export 28-body traces & recording_manifest.json for Isaac Sim 6.0.1 headed RTX recording
        recording_manifest: dict[str, Any] = {
            "schema": "quadsmash-safe-motion-recording-manifest-v1",
            "mode": "safe_motion_nofall",
            "ball_free": True,
            "hud_title_prefix": "QuadSmash 测试工程2 (20.71kg 满载高跳)",
            "hud_footer": (
                "Isaac Sim 6.0.1 Headed RTX | 20.71kg Go2 EDU (23.7/45.4Nm) + PiPER Real Limits | Zero Training"
            ),
            "base_scene_usd": str(base_scene_usd),
            "preset": {"name": "test_eng2_unleashed_stage7"},
            "traces": {},
        }
        if args.export_traces and rec_body_pos is not None and rec_body_quat is not None:
            hidden_shuttle_pos = np.tile(np.array([[0.0, 0.0, -10.0]], dtype=np.float32), (T, 1))
            hidden_shuttle_quat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (T, 1))
            # Pick best clean showcase lane for each (stage, profile)
            for st_name in stage_names:
                for prof in profiles:
                    sub = [r for r in rows if r["stage"] == st_name and r["profile"] == prof.name]
                    if not sub:
                        continue
                    best_row = max(
                        sub,
                        key=lambda r: (
                            int(r["zero_fall"]),
                            int(r["hw_clean"]),
                            int(r["no_body_contact"]),
                            r["foot_clear_max_cm"],
                            -r["post_tilt_max_deg"],
                        ),
                    )
                    best_lane = int(best_row["lane"])
                    ctrl = controllers[best_lane]
                    key = f"{st_name}__{prof.name}"
                    trace_npz = out_dir / f"trace_{key}.npz"
                    labels_en = []
                    labels_zh = []
                    for tk in range(T):
                        pen, pzh = ctrl.phase_at_time(float(times_s[tk]))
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
                        racket_z_m=rec_racket_pos[:, best_lane, 2],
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
                    stage_short = "阶段7B 物理极限" if "7b" in st_name else "阶段7A 安全高跳"
                    prof_short = {
                        "nominal": "标称基线",
                        "real_sensors_latency": "传感延迟",
                        "real_dynamics_mismatch": "动力学偏移",
                        "real_combined_sim2real": "综合压测",
                    }.get(prof.name, prof.label_zh)
                    recording_manifest["traces"][key] = {
                        "profile_name": key,
                        "label_zh": f"{stage_short} · {prof_short}",
                        "case_id": best_row["trial_id"],
                        "trace_npz": str(trace_npz),
                        "summary": dict(best_row),
                    }
            (out_dir / "recording_manifest.json").write_text(
                json.dumps(recording_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(f"[TEST_ENG2] Wrote recording_manifest.json ({len(recording_manifest['traces'])} traces)", flush=True)

        stage_summary: list[dict[str, Any]] = []
        for st_name in stage_names:
            sub = [r for r in rows if r["stage"] == st_name]
            stage_summary.append(
                {
                    "stage": st_name,
                    "count": len(sub),
                    "zero_fall_count": sum(1 for r in sub if r["zero_fall"]),
                    "no_body_contact_count": sum(1 for r in sub if r["no_body_contact"]),
                    "hw_clean_count": sum(1 for r in sub if r["hw_clean"]),
                    "mean_base_z_m": round(float(np.mean([r["base_z_max_m"] for r in sub])), 3),
                    "max_base_z_m": round(float(np.max([r["base_z_max_m"] for r in sub])), 3),
                    "mean_foot_clear_cm": round(float(np.mean([r["foot_clear_max_cm"] for r in sub])), 1),
                    "max_foot_clear_cm": round(float(np.max([r["foot_clear_max_cm"] for r in sub])), 1),
                    "mean_airtime_s": round(float(np.mean([r["airtime_s"] for r in sub])), 2),
                    "mean_racket_z_m": round(float(np.mean([r["racket_z_max_m"] for r in sub])), 3),
                    "max_racket_z_m": round(float(np.max([r["racket_z_max_m"] for r in sub])), 3),
                    "worst_post_tilt_deg": round(float(np.max([r["post_tilt_max_deg"] for r in sub])), 2),
                    "mean_end_tilt_deg": round(float(np.mean([r["end_tilt_deg"] for r in sub])), 2),
                    "max_piper_torque_ratio": round(float(np.max([r["piper_torque_ratio"] for r in sub])), 3),
                    "min_limit_margin_rad": round(float(np.min([r["min_limit_margin_rad"] for r in sub])), 4),
                }
            )

        profile_summary: list[dict[str, Any]] = []
        for st_name in stage_names:
            for prof_name in prof_names:
                sub = [r for r in rows if r["stage"] == st_name and r["profile"] == prof_name]
                profile_summary.append(
                    {
                        "stage": st_name,
                        "profile": prof_name,
                        "count": len(sub),
                        "zero_fall_count": sum(1 for r in sub if r["zero_fall"]),
                        "hw_clean_count": sum(1 for r in sub if r["hw_clean"]),
                        "mean_base_z_m": round(float(np.mean([r["base_z_max_m"] for r in sub])), 3),
                        "mean_foot_clear_cm": round(float(np.mean([r["foot_clear_max_cm"] for r in sub])), 1),
                        "mean_airtime_s": round(float(np.mean([r["airtime_s"] for r in sub])), 2),
                        "mean_racket_z_m": round(float(np.mean([r["racket_z_max_m"] for r in sub])), 3),
                        "air_pitch_min_deg": round(float(np.min([r["air_pitch_min_deg"] for r in sub])), 1),
                        "air_pitch_max_deg": round(float(np.max([r["air_pitch_max_deg"] for r in sub])), 1),
                        "worst_post_tilt_deg": round(float(np.max([r["post_tilt_max_deg"] for r in sub])), 2),
                        "mean_end_tilt_deg": round(float(np.mean([r["end_tilt_deg"] for r in sub])), 2),
                        "max_calf_tau_nm": round(float(np.max([r["go2_calf_tau_max_nm"] for r in sub])), 1),
                        "max_piper_torque_ratio": round(float(np.max([r["piper_torque_ratio"] for r in sub])), 3),
                        "min_limit_margin_rad": round(float(np.min([r["min_limit_margin_rad"] for r in sub])), 4),
                    }
                )

        zf = sum(1 for r in rows if r["zero_fall"])
        nbc = sum(1 for r in rows if r["no_body_contact"])
        hwc = sum(1 for r in rows if r["hw_clean"])
        report = {
            "schema": "quadsmash-test-eng2-unleashed-report-v1",
            "training_performed": False,
            "physics_dt_s": float(args.physics_dt),
            "physics_hz": round(1.0 / float(args.physics_dt)),
            "back_emf_enabled": bool(args.back_emf),
            "asset_usd": str(usd_path),
            "asset_sha256": asset_sha256,
            "measured_total_mass_kg": round(measured_total_mass_kg, 4),
            "stages": stage_names,
            "profiles": prof_names,
            "trials_per_profile": n_rep,
            "overall": {
                "total_lanes": total_lanes,
                "zero_fall_count": zf,
                "zero_fall_rate": round(zf / total_lanes, 4),
                "no_body_contact_count": nbc,
                "no_body_contact_rate": round(nbc / total_lanes, 4),
                "hw_clean_count": hwc,
                "hw_clean_rate": round(hwc / total_lanes, 4),
                "worst_post_tilt_deg": round(float(np.max([r["post_tilt_max_deg"] for r in rows])), 2),
                "mean_end_tilt_deg": round(float(np.mean([r["end_tilt_deg"] for r in rows])), 2),
                "max_piper_torque_ratio": round(float(np.max([r["piper_torque_ratio"] for r in rows])), 3),
                "min_limit_margin_rad": round(float(np.min([r["min_limit_margin_rad"] for r in rows])), 4),
            },
            "stage_summary": stage_summary,
            "profile_summary": profile_summary,
            "rows": rows,
        }

        md_text = _render_report(report)
        (out_dir / "sim2real_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        (out_dir / "REPORT.md").write_text(md_text, encoding="utf-8")
        if args.report_json is not None:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        if args.report_md is not None:
            args.report_md.parent.mkdir(parents=True, exist_ok=True)
            args.report_md.write_text(md_text, encoding="utf-8")

        print(f"[TEST_ENG2] Report written: {out_dir / 'REPORT.md'}", flush=True)
        print(json.dumps(report["overall"], indent=2), flush=True)
        for g in stage_summary:
            print(
                f"  {g['stage']:24s} | ZF={g['zero_fall_count']:2d}/{g['count']} | NBC={g['no_body_contact_count']:2d}/{g['count']} "
                f"| HWC={g['hw_clean_count']:2d}/{g['count']} | z={g['mean_base_z_m']:.3f}/{g['max_base_z_m']:.3f}m "
                f"| foot={g['mean_foot_clear_cm']:4.1f}/{g['max_foot_clear_cm']:4.1f}cm | air={g['mean_airtime_s']:.2f}s "
                f"| rk={g['mean_racket_z_m']:.2f}/{g['max_racket_z_m']:.2f}m | post={g['worst_post_tilt_deg']:4.1f}deg "
                f"| piper={g['max_piper_torque_ratio']:.2f}x | marg={g['min_limit_margin_rad']:+.3f}",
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
