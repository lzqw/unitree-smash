#!/usr/bin/env python3
"""PhysX Sim-to-Real Verification Suite for High-Jump Plan A & Plan B (Zero Training).

Verifies BOTH high-jump plans head-to-head in Isaac Lab PhysX on `quadsmash_full_racket_v4_r3.usd`:
  - Plan A (`SafeMotionFlowController` athletic ladder):
      * `stage5a_high_jump` (90% crouch/extension + dynamic push Kp 38->35 + enhanced tuck + 0g swing)
      * `stage5b_max_jump`  (96% full stroke + dynamic push Kp 40->35 + deep tuck + 0g swing)
  - Plan B (`RLV33dHybridController` pure-NumPy frozen V33d BacklineGuard RL hybrid):
      * `stage6a_rl_v33d_safe` (72% V33d RL stroke, Kp=28/Kd=0.7 -> verified zero-fall landing catch)
      * `stage6b_rl_v33d_max`  (80% V33d RL stroke, Kp=28/Kd=0.7 -> verified zero-fall landing catch)

Tests across ALL 4 Sim-to-Real stress profiles (`nominal`, `real_sensors_latency`,
`real_dynamics_mismatch`, `real_combined_sim2real`) AND BOTH Go2 calf torque specs:
  - `calf=23.5 Nm` (conservative USD actuator model)
  - `calf=45.4 Nm` (real Unitree Go2 calf belt/linkage torque verified from real v2 `tau_est` logs)

Evaluates zero-fall rate, strict zero-body-contact rate, hardware-clean envelope (<1.0x PiPER
torque across all 6 joints, zero risk flags), peak base height, all-4-feet ground clearance,
airtime, peak racket center height, airborne attitude stability, and settled upright tilt.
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


DEFAULT_STAGES = [
    "stage5a_high_jump",
    "stage5b_max_jump",
    "stage6a_rl_v33d_safe",
    "stage6b_rl_v33d_max",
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
    lines = [
        f"# QuadSmash 高跳方案A & 方案B PhysX Sim-to-Real 压测验证报告 ({rep['physics_hz']} Hz)",
        "",
        f"- **物理引擎**：Isaac Lab PhysX `{rep['physics_hz']} Hz` (`physics_dt={rep['physics_dt_s']}s`)，100 Hz 控制周期（动态下发每步 `Kp/Kd`）",
        f"- **仿真资产**：`{rep['asset_usd']}`（SHA256 `{rep['asset_sha256'][:16]}...`）",
        f"- **零训练声明**：`training_performed = False`（方案A 复用冻结 G04 精英；方案B 复用冻结冠军 `V33d BacklineGuard` RL 轨迹）",
        f"- **覆盖工况**：`{', '.join(rep['profiles'])}` × Go2 小腿力矩模型 `{rep['calf_torque_models_nm']} Nm`",
        "",
        "## 1. 总体安全通过率",
        "",
        "| 核心安全与硬件指标 | 实测结果 | 判定 |",
        "|---|---:|---|",
        f"| **零摔倒率（全部阶段 × 全部压测工况 × 双小腿模型）** | **{ov['zero_fall_count']}/{ov['total_lanes']} ({100*ov['zero_fall_rate']:.1f}%)** | {'PASS' if ov['zero_fall_rate'] >= 0.999 else 'FAIL'} |",
        f"| **严格零机身触地率** | **{ov['no_body_contact_count']}/{ov['total_lanes']} ({100*ov['no_body_contact_rate']:.1f}%)** | {'PASS' if ov['no_body_contact_rate'] >= 0.999 else 'WARN'} |",
        f"| **硬件安全包络零报警率（Go2 + PiPER <1.0x）** | **{ov['hw_clean_count']}/{ov['total_lanes']} ({100*ov['hw_clean_rate']:.1f}%)** | {'PASS' if ov['hw_clean_rate'] >= 0.999 else 'FAIL'} |",
        f"| **PiPER 最大6轴力矩比（对比真机 30/32/25/12/12/8 Nm）** | `{ov['max_piper_torque_ratio']:.2f}x` | {'PASS' if ov['max_piper_torque_ratio'] < 1.0 else 'FAIL'} |",
        f"| **最差着陆后倾角 / 终态均值倾角** | `{ov['worst_post_tilt_deg']:.1f}°` / `{ov['mean_end_tilt_deg']:.1f}°` | {'PASS' if ov['worst_post_tilt_deg'] < 25.0 else 'WARN'} |",
        "",
        "## 2. 各阶段跨压测汇总对比（按 Go2 小腿力矩模型分组）",
        "",
        "| 阶段 | 方案 | 小腿模型 | 零摔倒 | 硬件洁净 | 机身最高 z | 四脚齐离地 | 腾空时长 | 拍心最高 z | 拍顶估算 | 最差着陆倾角 | PiPER最大力矩比 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for grp in rep["stage_summary"]:
        plan_tag = "方案B (V33d RL)" if grp["stage"].startswith("stage6") else "方案A (高跳阶梯)"
        lines.append(
            f"| **{grp['stage']}** | {plan_tag} | `{grp['calf_limit_nm']:.1f} Nm` | "
            f"**{grp['zero_fall_count']}/{grp['count']}** | **{grp['hw_clean_count']}/{grp['count']}** | "
            f"`{grp['mean_base_z_m']:.3f} m` | **`{grp['mean_foot_clear_cm']:.1f} cm`** | "
            f"`{grp['mean_airtime_s']:.2f} s` | `{grp['mean_racket_z_m']:.2f} m` | "
            f"`{grp['mean_racket_z_m'] + 0.12:.2f} m` | `{grp['worst_post_tilt_deg']:.1f}°` | "
            f"`{grp['max_piper_torque_ratio']:.2f}x` |"
        )

    lines.extend(
        [
            "",
            "## 3. 全量车道明细",
            "",
            "| 阶段 | 小腿模型 | 压测工况 | 零摔倒 | 机身最高z | 四脚离地 | 腾空s | 拍心最高z | 空中Pitch范围 | 着陆最大倾角 | 终态倾角 | 小腿峰值Nm | PiPER力矩比 | 硬件报警 |",
            "|---|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for r in rep["rows"]:
        fl = "无" if not r["hw_flags"] else ", ".join(r["hw_flags"])
        lines.append(
            f"| `{r['stage']}` | `{r['calf_limit_nm']:.1f}` | `{r['profile']}` | "
            f"{'PASS' if r['zero_fall'] else 'FAIL'} | `{r['base_z_max_m']:.3f}m` | "
            f"`{r['foot_clear_max_cm']:.1f}cm` | `{r['airtime_s']:.2f}s` | `{r['racket_z_max_m']:.2f}m` | "
            f"`[{r['air_pitch_min_deg']:+.1f}°, {r['air_pitch_max_deg']:+.1f}°]` | "
            f"`{r['post_tilt_max_deg']:.1f}°` | `{r['end_tilt_deg']:.1f}°` | "
            f"`{r['go2_calf_tau_max_nm']:.1f}` | `{r['piper_torque_ratio']:.2f}x` | {fl} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics-dt", type=float, default=0.002, help="0.002=500Hz, 0.0005=2kHz.")
    parser.add_argument("--stages", default=",".join(DEFAULT_STAGES))
    parser.add_argument(
        "--profiles",
        default="nominal,real_sensors_latency,real_dynamics_mismatch,real_combined_sim2real",
    )
    parser.add_argument("--calf-limits", default="23.5,45.4", help="Comma-separated Go2 calf effort limits (Nm).")
    parser.add_argument("--duration-s", type=float, default=4.5)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--report-md", type=Path, default=ROOT / "sim2real_test/reports/high_jump_planAB_REPORT.md")
    parser.add_argument("--report-json", type=Path, default=ROOT / "sim2real_test/reports/high_jump_planAB_summary.json")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    import numpy as np
    from sim2real_test.domain_gap import LatencyDelayBuffer, Sim2RealSensorPerturber, default_sim2real_profiles
    from sim2real_test.hardware_contract import PIPER_REAL_TORQUE_ENVELOPE_NM, audit_hardware_feasibility
    from sim2real_test.rl_hybrid_controller import RLV33dHybridController, get_rl_hybrid_stages
    from sim2real_test.safe_motion_controller import (
        DEFAULT_FULL_RACKET_USD,
        SafeMotionFlowController,
        get_commissioning_stages,
    )

    stage_names = [s.strip() for s in args.stages.split(",") if s.strip()]
    prof_names = [s.strip() for s in args.profiles.split(",") if s.strip()]
    calf_limits = [float(x.strip()) for x in args.calf_limits.split(",") if x.strip()]

    all_profiles = {p.name: p for p in default_sim2real_profiles()}
    profiles = [all_profiles[n] for n in prof_names]
    comm_stages = get_commissioning_stages()
    rl_stages = get_rl_hybrid_stages()

    # Lane table grouped by profile so Sim2RealSensorPerturber & LatencyDelayBuffer slice contiguously
    lane_specs: list[dict[str, Any]] = []
    for p_idx, prof in enumerate(profiles):
        for calf_nm in calf_limits:
            for st_name in stage_names:
                lane_specs.append(
                    {
                        "lane": len(lane_specs),
                        "profile_idx": p_idx,
                        "profile": prof,
                        "calf_limit_nm": calf_nm,
                        "stage": st_name,
                    }
                )
    total_lanes = len(lane_specs)
    lanes_per_prof = len(calf_limits) * len(stage_names)
    print(
        f"[HIGH_JUMP_SUITE] Launching PhysX ({round(1.0 / args.physics_dt)} Hz) | lanes={total_lanes} "
        f"| stages={stage_names} | profiles={prof_names} | calf_limits={calf_limits}",
        flush=True,
    )

    app = AppLauncher(args).app
    try:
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
        calf_ids = joint_ids[8:12]
        arm_ids = joint_ids[12:]
        default_q18_np = env.robot.data.default_joint_pos[0, joint_ids].detach().cpu().numpy().astype(np.float64)
        limits_18 = env.robot.data.joint_pos_limits[0, joint_ids].detach().cpu().numpy().astype(np.float64)
        base_body_id = env.robot.find_bodies("^base$")[0][0]

        foot_shape_ranges = []
        shapes_per_body = []
        for link_path in env.robot.root_physx_view.link_paths[0]:
            lview = env.robot._physics_sim_view.create_rigid_body_view(link_path)
            shapes_per_body.append(int(lview.max_shapes))
        if sum(shapes_per_body) == int(env.robot.root_physx_view.max_shapes):
            for fid in env.foot_ids:
                s0 = sum(shapes_per_body[: int(fid)])
                foot_shape_ranges.append((s0, s0 + shapes_per_body[int(fid)]))

        # Build per-lane controllers (both Plan A and Plan B)
        controllers: list[Any] = []
        for spec in lane_specs:
            st_name = spec["stage"]
            if st_name in rl_stages:
                ctrl = RLV33dHybridController(
                    rl_stages[st_name],
                    default_q18=default_q18_np,
                    limits_18x2=limits_18,
                    start_from_ready_arm=False,
                )
            else:
                ctrl = SafeMotionFlowController(
                    comm_stages[st_name],
                    num_envs=1,
                    device="cpu",
                    default_q18=default_q18_np,
                    limits_18x2=limits_18,
                    start_from_ready_arm=False,
                )
            ctrl.reset()
            controllers.append(ctrl)

        # Initialize actuator parameters + domain gap scaling per lane
        stiff_base = env.robot.data.joint_stiffness.clone()
        damp_base = env.robot.data.joint_damping.clone()
        eff = env.robot.data.joint_effort_limits.clone()
        masses = env.robot.root_physx_view.get_masses().clone()
        inertias = env.robot.root_physx_view.get_inertias().clone()
        materials = env.robot.root_physx_view.get_material_properties().clone()
        all_cpu = torch.arange(total_lanes, dtype=torch.int32, device="cpu")
        all_dev = torch.arange(total_lanes, dtype=torch.long, device=env.device)

        leg_kp_scale_lane = torch.ones((total_lanes, 1), dtype=torch.float32, device=env.device)
        leg_kd_scale_lane = torch.ones((total_lanes, 1), dtype=torch.float32, device=env.device)
        push_force_vec = torch.zeros(total_lanes, dtype=torch.float32, device=env.device)
        push_ticks_vec = torch.ones(total_lanes, dtype=torch.long, device=env.device)
        push_sign_vec = torch.ones(total_lanes, dtype=torch.float32, device=env.device)

        # Apply per-lane calf torque model (23.5 Nm vs 45.4 Nm real Go2 calf linkage)
        for spec in lane_specs:
            lane = spec["lane"]
            eff[lane, calf_ids] = float(spec["calf_limit_nm"])

        rng_np = np.random.default_rng(int(args.seed))
        for p_idx, prof in enumerate(profiles):
            sl = slice(p_idx * lanes_per_prof, (p_idx + 1) * lanes_per_prof)
            if prof.body_mass_scale == 1.0 and prof.leg_kp_scale == 1.0 and prof.foot_friction_scale == 1.0:
                m_scale = torch.ones((lanes_per_prof, 1), device="cpu")
                kp_s = torch.ones((lanes_per_prof, 1), device=env.device)
                kd_s = torch.ones((lanes_per_prof, 1), device=env.device)
                ef_s = torch.ones((lanes_per_prof, 1), device=env.device)
                fr_s = torch.ones((lanes_per_prof, 1), device="cpu")
            else:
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
            eff[sl, leg_ids] *= ef_s
            stiff_base[sl, arm_ids] *= prof.arm_kp_scale
            damp_base[sl, arm_ids] *= prof.arm_kd_scale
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

        env.robot.write_joint_effort_limit_to_sim(eff, env_ids=all_dev)
        # Sync Isaac Lab ImplicitActuator cached effort limit so d.applied_torque reports true 45.4 Nm calf torque!
        leg_act = env.robot.actuators.get("legs")
        if leg_act is not None:
            if hasattr(leg_act, "effort_limit_sim") and leg_act.effort_limit_sim is not None:
                leg_act.effort_limit_sim.copy_(eff[:, leg_act.joint_indices])
            if hasattr(leg_act, "effort_limit") and leg_act.effort_limit is not None:
                leg_act.effort_limit.copy_(eff[:, leg_act.joint_indices])
        env.robot.root_physx_view.set_masses(masses, all_cpu)
        env.robot.root_physx_view.set_inertias(inertias, all_cpu)
        env.robot.root_physx_view.set_material_properties(materials, all_cpu)

        obs, _ = wrapper.reset()
        perturbers = [
            Sim2RealSensorPerturber(p, lanes_per_prof, env.device, seed=int(args.seed) + 100 * i)
            for i, p in enumerate(profiles)
        ]
        delays = [LatencyDelayBuffer(p.action_delay_ticks) for p in profiles]

        rec_root_pos = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_foot_z = np.zeros((T, total_lanes, 4), dtype=np.float32)
        rec_racket_pos = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_rspd = np.zeros((T, total_lanes), dtype=np.float32)
        rec_roll = np.zeros((T, total_lanes), dtype=np.float32)
        rec_pitch = np.zeros((T, total_lanes), dtype=np.float32)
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
        prev_kp_vec: np.ndarray | None = None
        prev_kd_vec: np.ndarray | None = None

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
                act_np = np.zeros((total_lanes, 18), dtype=np.float64)
                kp_vec = np.zeros(total_lanes, dtype=np.float32)
                kd_vec = np.zeros(total_lanes, dtype=np.float32)

                for lane in range(total_lanes):
                    ctrl = controllers[lane]
                    q18, act18 = ctrl.step_numpy(pert_np[lane], sim_t)
                    q_cmd_np[lane] = q18
                    act_np[lane] = act18
                    kp_l, kd_l = ctrl.current_leg_gains(sim_t)
                    kp_vec[lane] = kp_l
                    kd_vec[lane] = kd_l

                # Write dynamic per-tick Go2 leg Kp/Kd whenever any lane updates gains
                if (
                    prev_kp_vec is None
                    or float(np.max(np.abs(kp_vec - prev_kp_vec))) > 1e-4
                    or float(np.max(np.abs(kd_vec - prev_kd_vec))) > 1e-4
                ):
                    stiff_cur = stiff_base.clone()
                    damp_cur = damp_base.clone()
                    kp_t = torch.as_tensor(kp_vec, dtype=torch.float32, device=env.device)[:, None] * leg_kp_scale_lane
                    kd_t = torch.as_tensor(kd_vec, dtype=torch.float32, device=env.device)[:, None] * leg_kd_scale_lane
                    stiff_cur[:, leg_ids] = kp_t
                    damp_cur[:, leg_ids] = kd_t
                    env.robot.write_joint_stiffness_to_sim(stiff_cur, env_ids=all_dev)
                    env.robot.write_joint_damping_to_sim(damp_cur, env_ids=all_dev)
                    prev_kp_vec = kp_vec.copy()
                    prev_kd_vec = kd_vec.copy()

                q_cmd_18 = torch.as_tensor(q_cmd_np, dtype=torch.float32, device=env.device)
                act = torch.as_tensor(act_np, dtype=torch.float32, device=env.device)

                delayed_q18 = q_cmd_18.clone()
                for p_idx, prof in enumerate(profiles):
                    if prof.action_delay_ticks > 0:
                        sl = slice(p_idx * lanes_per_prof, (p_idx + 1) * lanes_per_prof)
                        delayed_q18[sl] = delays[p_idx].push_and_pop(q_cmd_18[sl])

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
                rec_root_pos[tick] = (d.root_link_pos_w - origins).cpu().numpy()
                rec_foot_z[tick] = d.body_link_pos_w[:, env.foot_ids, 2].cpu().numpy()
                rec_racket_pos[tick] = (d.body_link_pos_w[:, env.racket_body_id] - origins).cpu().numpy()
                rec_rspd[tick] = d.body_link_lin_vel_w[:, env.racket_body_id].norm(dim=-1).cpu().numpy()
                roll_d, pitch_d = _quat_to_roll_pitch_deg(d.root_link_quat_w.cpu().numpy())
                rec_roll[tick] = roll_d
                rec_pitch[tick] = pitch_d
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
                    print(f"[HIGH_JUMP_SUITE] PhysX tick {tick + 1}/{T} ({time.monotonic() - t0:.1f}s)", flush=True)

        # Aggregate metrics per lane
        rows: list[dict[str, Any]] = []
        for spec in lane_specs:
            lane = spec["lane"]
            ctrl = controllers[lane]
            tilt = np.maximum(np.abs(rec_roll[:, lane]), np.abs(rec_pitch[:, lane]))
            all_off = (~rec_feet[:, lane]).all(axis=1)
            air_ticks = np.where(all_off & (np.arange(T) >= 90) & (np.arange(T) <= 220))[0]
            airtime_s = float(len(air_ticks) * 0.01)

            # Resting foot center height while calmly standing (t=0.40..0.60s)
            foot_rest_z = float(np.median(rec_foot_z[40:60, lane]))
            foot_min4_z = rec_foot_z[:, lane].min(axis=1)
            foot_clear_max_cm = max(0.0, float((foot_min4_z[90:220].max() - foot_rest_z) * 100.0))

            base_z_max_m = float(rec_root_pos[80:220, lane, 2].max())
            racket_z_max_m = float(rec_racket_pos[80:220, lane, 2].max())
            r_spd_peak = float(rec_rspd[80:220, lane].max())

            if len(air_ticks) > 0:
                air_pitch_min = float(rec_pitch[air_ticks, lane].min())
                air_pitch_max = float(rec_pitch[air_ticks, lane].max())
                air_roll_max = float(np.abs(rec_roll[air_ticks, lane]).max())
                tk_post = min(T - 20, int(air_ticks[-1]) + 75)
            else:
                air_pitch_min = air_pitch_max = air_roll_max = 0.0
                tk_post = min(T - 20, int(round((ctrl.t_rec_s + 0.75) * 100.0)))

            post_tilt_max = float(tilt[tk_post:].max())
            end_tilt = float(tilt[-60:].mean())
            end_z = float(rec_root_pos[-60:, lane, 2].mean())
            body_ground = bool(rec_fall[:, lane].any())
            had_reset = bool(reset_seen[lane])
            zero_fall = (not had_reset) and (not body_ground) and (post_tilt_max < 25.0) and (end_z >= 0.20)

            audit = audit_hardware_feasibility(
                rec_q[:, lane],
                rec_qd[:, lane],
                rec_tau[:, lane],
                rec_qt[:, lane],
                limits_18,
            )
            piper_ratio_seq = np.max(np.abs(rec_tau[:, lane, 12:]) / PIPER_REAL_TORQUE_ENVELOPE_NM[None, :], axis=1)
            piper_ratios = np.max(np.abs(rec_tau[:, lane, 12:]) / PIPER_REAL_TORQUE_ENVELOPE_NM[None, :], axis=0)
            piper_ratio = float(piper_ratios.max())
            t_piper_peak_s = float(int(np.argmax(piper_ratio_seq)) * 0.01)
            bg_ticks = np.where(rec_fall[:, lane])[0]
            t_bg_first_s = float(int(bg_ticks[0]) * 0.01) if len(bg_ticks) > 0 else -1.0
            risk_flags = list(audit["sim2real_risk_flags"])
            if piper_ratio >= 1.0 and "piper_joint_torque_ge_1.0x" not in risk_flags:
                risk_flags.append(f"piper_joint_torque_ge_1.0x({piper_ratio:.2f}x)")

            go2_calf_tau_max = float(np.abs(rec_tau[:, lane, 8:12]).max())
            go2_thigh_tau_max = float(np.abs(rec_tau[:, lane, 4:8]).max())

            rows.append(
                {
                    "lane": lane,
                    "stage": spec["stage"],
                    "calf_limit_nm": float(spec["calf_limit_nm"]),
                    "profile": spec["profile"].name,
                    "base_z_max_m": round(base_z_max_m, 3),
                    "foot_clear_max_cm": round(foot_clear_max_cm, 1),
                    "airtime_s": round(airtime_s, 2),
                    "racket_z_max_m": round(racket_z_max_m, 3),
                    "racket_peak_speed_mps": round(r_spd_peak, 2),
                    "air_pitch_min_deg": round(air_pitch_min, 1),
                    "air_pitch_max_deg": round(air_pitch_max, 1),
                    "air_roll_max_deg": round(air_roll_max, 1),
                    "post_tilt_max_deg": round(post_tilt_max, 2),
                    "end_tilt_deg": round(end_tilt, 2),
                    "end_z_m": round(end_z, 3),
                    "body_ground_seen": body_ground,
                    "t_bg_first_s": round(t_bg_first_s, 2),
                    "had_reset": had_reset,
                    "zero_fall": zero_fall,
                    "go2_calf_tau_max_nm": round(go2_calf_tau_max, 1),
                    "go2_thigh_tau_max_nm": round(go2_thigh_tau_max, 1),
                    "piper_torque_ratio": round(piper_ratio, 3),
                    "t_piper_peak_s": round(t_piper_peak_s, 2),
                    "piper_per_joint_ratio": [round(float(x), 3) for x in piper_ratios],
                    "min_limit_margin_rad": round(float(audit["min_joint_limit_margin_rad"]), 4),
                    "hw_clean": bool(len(risk_flags) == 0),
                    "hw_flags": risk_flags,
                }
            )

        stage_summary: list[dict[str, Any]] = []
        for st_name in stage_names:
            for calf_nm in calf_limits:
                sub = [r for r in rows if r["stage"] == st_name and abs(r["calf_limit_nm"] - calf_nm) < 1e-6]
                stage_summary.append(
                    {
                        "stage": st_name,
                        "calf_limit_nm": calf_nm,
                        "count": len(sub),
                        "zero_fall_count": sum(1 for r in sub if r["zero_fall"]),
                        "hw_clean_count": sum(1 for r in sub if r["hw_clean"]),
                        "mean_base_z_m": round(float(np.mean([r["base_z_max_m"] for r in sub])), 3),
                        "mean_foot_clear_cm": round(float(np.mean([r["foot_clear_max_cm"] for r in sub])), 1),
                        "mean_airtime_s": round(float(np.mean([r["airtime_s"] for r in sub])), 2),
                        "mean_racket_z_m": round(float(np.mean([r["racket_z_max_m"] for r in sub])), 3),
                        "worst_post_tilt_deg": round(float(np.max([r["post_tilt_max_deg"] for r in sub])), 2),
                        "max_piper_torque_ratio": round(float(np.max([r["piper_torque_ratio"] for r in sub])), 3),
                    }
                )

        zf = sum(1 for r in rows if r["zero_fall"])
        nbc = sum(1 for r in rows if not r["body_ground_seen"])
        hwc = sum(1 for r in rows if r["hw_clean"])
        summary = {
            "schema": "quadsmash-high-jump-planAB-report-v1",
            "training_performed": False,
            "physics_dt_s": float(args.physics_dt),
            "physics_hz": round(1.0 / float(args.physics_dt)),
            "asset_usd": str(usd_path),
            "asset_sha256": asset_sha256,
            "stages": stage_names,
            "profiles": prof_names,
            "calf_torque_models_nm": calf_limits,
            "overall": {
                "total_lanes": total_lanes,
                "zero_fall_count": zf,
                "zero_fall_rate": zf / total_lanes,
                "no_body_contact_count": nbc,
                "no_body_contact_rate": nbc / total_lanes,
                "hw_clean_count": hwc,
                "hw_clean_rate": hwc / total_lanes,
                "worst_post_tilt_deg": round(float(np.max([r["post_tilt_max_deg"] for r in rows])), 2),
                "mean_end_tilt_deg": round(float(np.mean([r["end_tilt_deg"] for r in rows])), 2),
                "max_piper_torque_ratio": round(float(np.max([r["piper_torque_ratio"] for r in rows])), 3),
            },
            "stage_summary": stage_summary,
            "rows": rows,
        }

        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(_render_report(summary))
        print(f"[HIGH_JUMP_SUITE] Report written: {args.report_md}", flush=True)
        print(json.dumps(summary["overall"], indent=2), flush=True)
        for g in stage_summary:
            print(
                f"  {g['stage']:22s} @{g['calf_limit_nm']:4.1f}Nm | ZF={g['zero_fall_count']}/{g['count']} "
                f"| HWC={g['hw_clean_count']}/{g['count']} | z={g['mean_base_z_m']:.3f}m | foot={g['mean_foot_clear_cm']:4.1f}cm "
                f"| air={g['mean_airtime_s']:.2f}s | rk={g['mean_racket_z_m']:.2f}m | post={g['worst_post_tilt_deg']:4.1f}deg "
                f"| piper={g['max_piper_torque_ratio']:.2f}x",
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
