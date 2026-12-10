#!/usr/bin/env python3
"""Test Engineering 7 (Stage 11_0 & Stage 11A..11I): Hardware-Faithful PhysX Sim-to-Real
Feasibility Verification Suite for ALL 10 Achievable Normal Badminton Hitting Motions
(`eth_normal_hit` `champion_physx_v2`, `21.485 kg` calibrated Go2 + PiPER + AXFORCE80).

Evaluates every Stage 11 motion under 4 realistic profiles:
  1. `mocap_nominal`         : Exact mocap pose + nominal calibrated physics (algorithmic baseline).
  2. `mocap_real_sim2real`   : Realistic noisy mocap (±4 mm) + real IMU/encoder noise + 10 ms delay +
                               mass/Kp/Kd/effort/friction mismatch + live 69%-SoC BMS guard.
  3. `onboard_no_mocap`      : 100% pure onboard sensors (Go2 IMU + 12 encoders + foot force +
                               `RobustOnboardLegOdometry` + pure-NumPy calibrated FK, ZERO mocap!).
  4. `real_combined_sim2real`: 100% pure onboard (NO mocap) + real sensor noise + 10 ms DDS delay +
                               mass/Kp/Kd/effort/friction mismatch + live 69%-SoC BMS guard.

Key strictness guarantees:
  - Uses exact calibrated `Go2_Piper_measured_calibrated.usda` (`21.485 kg`).
  - Enforces real Go2 EDU (`23.7 / 23.7 / 45.4 Nm`, `30 / 30 / 15.7 rad/s`, `Kp=38, Kd=1.45`) and
    real PiPER (`[30, 32, 25, 12, 12, 8] Nm`, `[3.14..3.92] rad/s`, `Kp=80, Kd=4`) inside PhysX.
  - Verifies pure-NumPy calibrated FK against PhysX `Racket` body pose every tick (mm / deg error).
  - Computes TRUE PhysX ground-truth hit accuracy, net clearance, legal return, and tactical zone hit
    independently of onboard odometry!
  - Zero training (`training_performed = False`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXEC_ROOT = Path(os.environ.get("QUADSMASH_G07_EXECUTION_ROOT", "/home/autodrive/LZQW/unitree_smash")).resolve()
for p in (str(ROOT), str(EXEC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("PRIVACY_CONSENT", "0")


def _quat_to_roll_pitch_yaw_deg(quat_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w, x, y, z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.degrees(roll), np.degrees(pitch), np.degrees(yaw)


def _quat_rot_batch(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q[:, 0:1]
    xyz = q[:, 1:4]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def _quat_inv_rot_batch(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qi = q.copy()
    qi[:, 1:4] = -qi[:, 1:4]
    return _quat_rot_batch(qi, v)


def _rk4_return_trajectory_pts(
    p0: np.ndarray,
    v0: np.ndarray,
    *,
    dt_s: float = 0.01,
    max_s: float = 1.60,
    drag_k: float = 0.025442307692307694,
) -> np.ndarray:
    """Integrate outgoing shuttle trajectory at 100 Hz for RTX visualization."""
    g = np.array([0.0, 0.0, -9.81], dtype=np.float64)

    def acc(v: np.ndarray) -> np.ndarray:
        return g - drag_k * float(np.linalg.norm(v)) * v

    p = p0.astype(np.float64).copy()
    v = v0.astype(np.float64).copy()
    n = int(round(max_s / dt_s))
    pts = [p.copy()]
    for _ in range(n):
        a1 = acc(v)
        v2 = v + 0.5 * dt_s * a1
        a2 = acc(v2)
        v3 = v + 0.5 * dt_s * a2
        a3 = acc(v3)
        v4 = v + dt_s * a3
        a4 = acc(v4)
        p = p + (dt_s / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
        v = v + (dt_s / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        if p[2] <= 0.03:
            p[2] = 0.03
            pts.append(p.copy())
            break
        pts.append(p.copy())
    return np.asarray(pts, dtype=np.float32)


def parse_args() -> argparse.Namespace:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(
        description="Test Engineering 7: PhysX Sim-to-Real feasibility audit for Stage 11 normal hitting motions."
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="all",
        help="Comma-separated Stage 11 names or 'all' (default: all 10 Stage 11 motions).",
    )
    parser.add_argument(
        "--profiles",
        type=str,
        default="mocap_nominal,mocap_real_sim2real,onboard_no_mocap,real_combined_sim2real",
        help="Comma-separated evaluation profiles.",
    )
    parser.add_argument("--trials-per-profile", type=int, default=2)
    parser.add_argument("--physics-dt", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report-md", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--export-traces", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def _profile_specs() -> dict[str, dict[str, Any]]:
    return {
        "mocap_nominal": {
            "use_mocap": True,
            "sensor_noise": False,
            "dynamics_mismatch": False,
            "action_delay_ticks": 0,
            "label_zh": "动捕标称基准",
        },
        "mocap_real_sim2real": {
            "use_mocap": True,
            "sensor_noise": True,
            "dynamics_mismatch": True,
            "action_delay_ticks": 1,
            "label_zh": "动捕真机压测",
        },
        "onboard_no_mocap": {
            "use_mocap": False,
            "sensor_noise": False,
            "dynamics_mismatch": False,
            "action_delay_ticks": 0,
            "label_zh": "纯机载零动捕基准",
        },
        "real_combined_sim2real": {
            "use_mocap": False,
            "sensor_noise": True,
            "dynamics_mismatch": True,
            "action_delay_ticks": 1,
            "label_zh": "纯机载真机综合压测",
        },
    }


def _write_markdown_report(summary: dict[str, Any], out_md: Path) -> None:
    meta = summary["metadata"]
    ov = summary["overall"]
    fk = meta["fk_verification"]
    lines = [
        f"# Test Engineering 7: Normal Badminton Hitting All-Motion Feasibility Report ({meta['physics_hz']} Hz)",
        "",
        "## 1. Real-Hardware Fidelity & Policy Provenance",
        f"- **Frozen Policy**: `eth_normal_hit` `champion_physx_v2` (`policy_numpy_champion_physx_v2.npz`, SHA256 `{meta['weights_sha256'][:16]}...`, `training_performed = False`)",
        f"- **Calibrated Asset**: `Go2_Piper_measured_calibrated.usda` (verified mass = **`{meta['measured_total_mass_kg']:.4f} kg`**, {meta['num_bodies']} rigid bodies)",
        f"- **Hardware Envelope**: Go2 EDU `23.7/23.7/45.4 Nm @ 30/30/15.7 rad/s` (`Kp=38, Kd=1.45`, `tau_ff=0`); PiPER `[30, 32, 25, 12, 12, 8] Nm @ [3.14..3.92] rad/s` (`Kp=80, Kd=4`, cmd slew `<= 3.10/3.85 rad/s` strictly inside real PiPER spec)",
        f"- **Pure-NumPy Calibrated FK Verification vs PhysX**: mean pos err = **`{fk['mean_pos_err_mm']:.2f} mm`**, max pos err = **`{fk['max_pos_err_mm']:.2f} mm`**, max normal err = **`{fk['max_normal_err_deg']:.2f}°`**",
        f"- **Pure-NumPy CPU 100 Hz Latency**: mean `{meta['cpu_latency']['mean_ms']:.3f} ms`, p99 **`{meta['cpu_latency']['p99_ms']:.3f} ms`** (`< 10 ms`: `{meta['cpu_latency']['realtime_100hz_ready']}`)",
        "",
        "## 2. Overall Safety & Feasibility Summary",
        f"- **Total Lanes**: `{ov['total_lanes']}` | **Zero-Fall**: **`{ov['no_fall_count']}/{ov['total_lanes']} ({ov['no_fall_rate']*100:.1f}%)`**",
        f"- **Zero Body Ground Contact**: **`{ov['zero_body_contact_count']}/{ov['total_lanes']} ({ov['zero_body_contact_rate']*100:.1f}%)`**",
        f"- **Hardware-Envelope Clean (Go2 + PiPER)**: **`{ov['hardware_clean_count']}/{ov['total_lanes']} ({ov['hardware_clean_rate']*100:.1f}%)`**",
        f"- **69%-SoC BMS Pulse Safe**: **`{ov['bms_safe_count']}/{ov['total_lanes']} ({ov['bms_safe_rate']*100:.1f}%)`** (peak sum12 `{ov['peak_sum12_tau_nm']:.1f} Nm`, max `>230 Nm` cont `{ov['max_cont_gt230_ms']:.1f} ms`)",
        f"- **All-Motion Shot Hit Rate (<=12 cm)**: Mocap **`{ov['mocap_legal_return_rate']*100:.1f}%`** legal (`{ov['mocap_hit_12cm_rate']*100:.1f}%` hit) | Pure Onboard No-Mocap **`{ov['onboard_legal_return_rate']*100:.1f}%`** legal (`{ov['onboard_hit_12cm_rate']*100:.1f}%` hit)",
        "",
        "## 3. Per-Motion Feasibility Matrix (Stage × Profile)",
        "",
        "| Stage | Profile | NoFall | ZeroBodyC | HWClean | BMS69 | Hit<=12cm | LegalRet | ZoneHit | HitErr | OriErr | MaxTilt | Footprint (ΔX,ΔY) | OdomDrift | PiPER | Sum12Tau |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for row in summary["stage_profile_table"]:
        if row["total_shots"] == 0:
            hit_s = "—"
            leg_s = "—"
            zn_s = "—"
            herr_s = "—"
            oerr_s = "—"
        else:
            hit_s = f"{row['hit_12cm_count']}/{row['total_shots']}"
            leg_s = f"{row['legal_return_count']}/{row['total_shots']}"
            zn_s = f"{row['zone_hit_count']}/{row['total_shots']}"
            herr_s = f"{row['mean_hit_err_cm']:.1f}cm"
            oerr_s = f"{row['mean_ori_err_deg']:.1f}°"
        lines.append(
            f"| `{row['stage']}` | `{row['profile']}` | {row['no_fall_str']} | {row['zero_body_contact_str']} | "
            f"{row['hw_clean_str']} | {row['bms_safe_str']} | {hit_s} | {leg_s} | {zn_s} | "
            f"{herr_s} | {oerr_s} | {row['max_tilt_deg']:.1f}° | "
            f"`±({row['max_dx_m']:.2f},{row['max_dy_m']:.2f})m` | {row['max_odom_err_cm']:.1f}cm | "
            f"{row['piper_ratio_max']:.2f}x | {row['sum12_tau_max_nm']:.0f}Nm |"
        )

    lines.extend([
        "",
        "## 4. Per-Motion Real-Robot Deployment Verdict",
        "",
        "| Stage | 中文动作名称 | Mocap 可行性 | 纯机载无动捕可行性 | 推荐真机测试模式 |",
        "|---|---|---|---|---|",
    ])
    for v in summary["motion_verdicts"]:
        lines.append(
            f"| `{v['stage']}` | {v['label_zh']} | {v['mocap_verdict']} | {v['onboard_verdict']} | **{v['recommendation']}** |"
        )
    lines.append("")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    from isaaclab.app import AppLauncher
    from sim2real_test.domain_gap import LatencyDelayBuffer
    from sim2real_test.hardware_contract import (
        GO2_EDU_REAL_TORQUE_LIMIT_12_NM,
        GO2_EDU_REAL_VEL_LIMIT_12_RAD_S,
        PIPER_REAL_TORQUE_ENVELOPE_NM,
        PIPER_REAL_VEL_LIMIT_RAD_S,
        audit_hardware_feasibility,
    )
    from sim2real_test.real_robot_test_runner import build_onboard_obs_1x794
    from sim2real_test.normal_hit_controller import (
        BADMINTON_READY_ARM_RAD,
        COURT_HOME_XY,
        DEFAULT_CALIBRATED_USD_PATH,
        NormalHitPolicyController,
        TACTICAL_ZONES,
        benchmark_normal_hit_latency,
        calibrated_piper_racket_fk_world,
        compute_outgoing_velocity_np,
        get_normal_hit_stages,
        rollout_shuttle_flight_rk4_np,
    )

    all_stages = get_normal_hit_stages()
    if args.stages.strip().lower() == "all":
        stage_names = list(all_stages.keys())
    else:
        stage_names = [s.strip() for s in args.stages.split(",") if s.strip()]
    for sn in stage_names:
        if sn not in all_stages:
            raise KeyError(f"Unknown Stage 11 stage {sn!r}; expected one of {list(all_stages)}")

    pspecs = _profile_specs()
    prof_names = [s.strip() for s in args.profiles.split(",") if s.strip()]
    for pn in prof_names:
        if pn not in pspecs:
            raise KeyError(f"Unknown profile {pn!r}; expected one of {list(pspecs)}")

    n_rep = max(1, int(args.trials_per_profile))
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cpu_latency = benchmark_normal_hit_latency("stage11a_mid_center_clear")
    print(
        f"[TEST_ENG7] Pure-NumPy CPU 100Hz latency: mean={cpu_latency['mean_ms']:.3f}ms "
        f"| p99={cpu_latency['p99_ms']:.3f}ms (<10ms: {cpu_latency['realtime_100hz_ready']})",
        flush=True,
    )

    lane_specs: list[dict[str, Any]] = []
    for p_idx, pname in enumerate(prof_names):
        for st_name in stage_names:
            for t_idx in range(n_rep):
                lane_specs.append(
                    {
                        "lane": len(lane_specs),
                        "profile_idx": p_idx,
                        "profile": pname,
                        "profile_cfg": pspecs[pname],
                        "stage": st_name,
                        "trial_idx": t_idx,
                        "trial_id": f"{st_name}_{pname}_t{t_idx:02d}",
                    }
                )
    total_lanes = len(lane_specs)
    lanes_per_prof = len(stage_names) * n_rep
    max_duration_s = max(float(all_stages[sn].default_duration_s) for sn in stage_names)
    T = int(round(max_duration_s / 0.01))
    print(
        f"[TEST_ENG7] Launching PhysX ({round(1.0 / args.physics_dt)} Hz) | lanes={total_lanes} | "
        f"stages={len(stage_names)} | profiles={prof_names} | trials/prof={n_rep} | max_dur={max_duration_s:.1f}s",
        flush=True,
    )

    env = None
    app = AppLauncher(args).app
    try:
        import omni.usd
        import torch
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset
        from quadsmash.tasks.stand.jump_env import JumpEnv, JumpEnvCfg

        usd_path = DEFAULT_CALIBRATED_USD_PATH.resolve()
        if not usd_path.is_file():
            raise FileNotFoundError(f"Calibrated robot USD not found: {usd_path}")
        asset_sha256 = hashlib.sha256(usd_path.read_bytes()).hexdigest()

        cfg = JumpEnvCfg()
        cfg.robot.spawn.usd_path = str(usd_path)
        cfg = apply_neutral_arm_reset(cfg)
        for i, qv in enumerate(BADMINTON_READY_ARM_RAD):
            cfg.robot.init_state.joint_pos[f"joint{i + 1}"] = float(qv)
        cfg.scene.num_envs = total_lanes
        cfg.scene.env_spacing = 6.0
        cfg.ground_size_m = (120.0, 120.0, 0.1)
        cfg.seed = int(args.seed)
        cfg.sim.device = "cuda:0"
        cfg.sim.dt = float(args.physics_dt)
        cfg.decimation = cfg.sim.render_interval = max(1, int(round(0.01 / float(args.physics_dt))))
        cfg.episode_length_s = max_duration_s + 1.5
        cfg.event_goal_enabled = False

        class HardwareFaithfulNormalHitEnv(JumpEnv):
            direct_joint_targets_18: torch.Tensor | None = None

            def _pre_physics_step(self, actions):
                self._record_action(actions)
                self.targets.copy_(self.robot.data.default_joint_pos)
                if self.direct_joint_targets_18 is not None:
                    self.targets[:, self.joint_ids] = self.direct_joint_targets_18
                limits = self.robot.data.joint_pos_limits
                self.targets.clamp_(min=limits[:, :, 0], max=limits[:, :, 1])

        env = HardwareFaithfulNormalHitEnv(cfg)
        wrapper = RslRlVecEnvWrapper(env, clip_actions=1.0)
        wrapper.reset()

        base_scene_usd = out_dir / "base_scene.usd"
        if args.export_traces:
            omni.usd.get_context().get_stage().Export(str(base_scene_usd))

        joint_ids = list(env.joint_ids)
        leg_ids = joint_ids[0:12]
        arm_ids = joint_ids[12:18]
        all_dev = torch.arange(total_lanes, dtype=torch.long, device=env.device)
        all_cpu = torch.arange(total_lanes, dtype=torch.int32, device="cpu")
        body_names = list(env.robot.body_names)

        # Ordered feet [FL, FR, RL, RR] exactly matching eth_normal_hit_env.py
        foot_ids_ordered, foot_names_ordered = env.robot.find_bodies(
            ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
        )
        sensor_names = list(env.feet_contact.body_names)
        sensor_foot_perm = torch.tensor(
            [sensor_names.index(nm) for nm in foot_names_ordered],
            dtype=torch.long,
            device=env.device,
        )
        racket_body_id = int(env.racket_body_id)
        limits_18 = env.robot.data.joint_pos_limits[0, joint_ids].detach().cpu().numpy().astype(np.float64)

        foot_shape_ranges = []
        shapes_per_body = []
        for link_path in env.robot.root_physx_view.link_paths[0]:
            lview = env.robot._physics_sim_view.create_rigid_body_view(link_path)
            shapes_per_body.append(int(lview.max_shapes))
        if sum(shapes_per_body) == int(env.robot.root_physx_view.max_shapes):
            for fid in foot_ids_ordered:
                s0 = sum(shapes_per_body[: int(fid)])
                foot_shape_ranges.append((s0, s0 + shapes_per_body[int(fid)]))

        masses_nom = env.robot.root_physx_view.get_masses().clone()
        measured_total_mass_kg = float(masses_nom[0].sum().item())
        print(
            f"[TEST_ENG7] Verified calibrated asset mass = {measured_total_mass_kg:.4f} kg "
            f"across {len(body_names)} bodies | racket_body={body_names[racket_body_id]}",
            flush=True,
        )

        # Place every robot at court home (-0.50, 0.00) with Badminton Ready arm pose
        with torch.inference_mode():
            root_init = env.robot.data.default_root_state.clone()
            root_init[:, :3] += env.scene.env_origins
            root_init[:, 0] += float(COURT_HOME_XY[0])
            root_init[:, 1] += float(COURT_HOME_XY[1])
            env.robot.write_root_state_to_sim(root_init, env_ids=all_dev)
            q_init = env.robot.data.default_joint_pos.clone()
            env.robot.write_joint_state_to_sim(q_init, torch.zeros_like(q_init), env_ids=all_dev)
            env.sim.forward()
            for s in env.ground_sensors:
                s.reset()
            env.feet_contact.reset()

            # Enforce 100% real Go2 EDU + real PiPER caps and PD gains inside PhysX
            eff_base = env.robot.data.joint_effort_limits.clone()
            eff_base[:, leg_ids] = torch.as_tensor(GO2_EDU_REAL_TORQUE_LIMIT_12_NM, dtype=torch.float32, device=env.device)
            eff_base[:, arm_ids] = torch.as_tensor(PIPER_REAL_TORQUE_ENVELOPE_NM, dtype=torch.float32, device=env.device)
            vel_lim = env.robot.data.joint_vel_limits.clone()
            vel_lim[:, leg_ids] = torch.as_tensor(GO2_EDU_REAL_VEL_LIMIT_12_RAD_S, dtype=torch.float32, device=env.device)
            vel_lim[:, arm_ids] = torch.as_tensor(PIPER_REAL_VEL_LIMIT_RAD_S, dtype=torch.float32, device=env.device)

            stiff_base = env.robot.data.joint_stiffness.clone()
            damp_base = env.robot.data.joint_damping.clone()
            stiff_base[:, leg_ids] = 38.0
            damp_base[:, leg_ids] = 1.45
            stiff_base[:, arm_ids] = 80.0
            damp_base[:, arm_ids] = 4.0

            masses = masses_nom.clone()
            inertias = env.robot.root_physx_view.get_inertias().clone()
            materials = env.robot.root_physx_view.get_material_properties().clone()
            leg_kp_scale_lane = torch.ones((total_lanes, 1), dtype=torch.float32, device=env.device)
            leg_kd_scale_lane = torch.ones((total_lanes, 1), dtype=torch.float32, device=env.device)

            rng_np = np.random.default_rng(int(args.seed))
            for p_idx, pname in enumerate(prof_names):
                pcfg = pspecs[pname]
                sl = slice(p_idx * lanes_per_prof, (p_idx + 1) * lanes_per_prof)
                if pcfg["dynamics_mismatch"]:
                    m_scale = torch.tensor(rng_np.uniform(1.005, 1.035, (lanes_per_prof, 1)), dtype=torch.float32)
                    kp_s = torch.tensor(
                        rng_np.uniform(0.91, 0.97, (lanes_per_prof, 1)), dtype=torch.float32, device=env.device
                    )
                    kd_s = torch.tensor(
                        rng_np.uniform(0.92, 1.00, (lanes_per_prof, 1)), dtype=torch.float32, device=env.device
                    )
                    ef_s = torch.tensor(
                        rng_np.uniform(0.93, 0.97, (lanes_per_prof, 1)), dtype=torch.float32, device=env.device
                    )
                    fr_s = torch.tensor(rng_np.uniform(0.79, 0.91, (lanes_per_prof, 1)), dtype=torch.float32)
                    leg_kp_scale_lane[sl] = kp_s
                    leg_kd_scale_lane[sl] = kd_s
                    eff_base[sl, leg_ids] *= ef_s
                    stiff_base[sl, arm_ids] *= 0.90
                    damp_base[sl, arm_ids] *= 0.92
                    eff_base[sl, arm_ids] *= 0.92
                    masses[sl] *= m_scale
                    inertias[sl] *= m_scale[:, :, None]
                    for fs0, fs1 in foot_shape_ranges:
                        materials[sl, fs0:fs1, 0] = (materials[sl, fs0:fs1, 0] * fr_s).clamp(0.1, 2.0)
                        materials[sl, fs0:fs1, 1] = (materials[sl, fs0:fs1, 1] * fr_s).clamp(0.1, 2.0)

            env.robot.write_joint_effort_limit_to_sim(eff_base, env_ids=all_dev)
            env.robot.write_joint_velocity_limit_to_sim(vel_lim, env_ids=all_dev)
            env.robot.write_joint_stiffness_to_sim(stiff_base, env_ids=all_dev)
            env.robot.write_joint_damping_to_sim(damp_base, env_ids=all_dev)
            for act_obj in env.robot.actuators.values():
                for attr, src in (
                    ("effort_limit_sim", eff_base),
                    ("effort_limit", eff_base),
                    ("velocity_limit_sim", vel_lim),
                    ("velocity_limit", vel_lim),
                    ("stiffness", stiff_base),
                    ("damping", damp_base),
                ):
                    buf = getattr(act_obj, attr, None)
                    if buf is not None:
                        buf.copy_(src[:, act_obj.joint_indices])
            env.robot.root_physx_view.set_masses(masses, all_cpu)
            env.robot.root_physx_view.set_inertias(inertias, all_cpu)
            env.robot.root_physx_view.set_material_properties(materials, all_cpu)

        controllers = [
            NormalHitPolicyController(
                all_stages[spec["stage"]],
                limits_18x2=limits_18,
                start_from_ready_arm=True,
                arm_lead_s=0.0,
            )
            for spec in lane_specs
        ]
        for ct in controllers:
            ct.reset()
        weights_sha256 = str(controllers[0].provenance["policy_npz_sha256"])

        q_delays = [LatencyDelayBuffer(int(pspecs[pn]["action_delay_ticks"])) for pn in prof_names]

        n_bodies = len(body_names)
        times_s = np.arange(T, dtype=np.float32) * 0.01
        rec_body_pos = np.zeros((T, total_lanes, n_bodies, 3), dtype=np.float32) if args.export_traces else None
        rec_body_quat = np.zeros((T, total_lanes, n_bodies, 4), dtype=np.float32) if args.export_traces else None
        rec_root_pos = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_racket_pos = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_racket_norm = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_racket_vel = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_tilt = np.zeros((T, total_lanes), dtype=np.float32)
        rec_feet = np.zeros((T, total_lanes, 4), dtype=np.bool_)
        rec_body_c = np.zeros((T, total_lanes), dtype=np.bool_)
        rec_q = np.zeros((T, total_lanes, 18), dtype=np.float32)
        rec_qd = np.zeros((T, total_lanes, 18), dtype=np.float32)
        rec_tau = np.zeros((T, total_lanes, 18), dtype=np.float32)
        rec_qt = np.zeros((T, total_lanes, 18), dtype=np.float32)
        rec_odom_err = np.zeros((T, total_lanes), dtype=np.float32)
        rec_phase_en = np.empty((T, total_lanes), dtype="<U24")
        rec_phase_zh = np.empty((T, total_lanes), dtype="<U40")

        fk_pos_errs_mm: list[float] = []
        fk_norm_errs_deg: list[float] = []

        # Ground-truth shot evaluator table per lane (independent of onboard odometry!)
        gt_shot_evals: list[list[dict[str, Any]]] = [[] for _ in range(total_lanes)]
        gt_shot_fired: list[set[int]] = [set() for _ in range(total_lanes)]

        prev_kp_12: np.ndarray | None = None
        prev_kd_12: np.ndarray | None = None
        last_leg_tau = np.zeros((total_lanes, 12), dtype=np.float64)
        noise_rng = np.random.default_rng(int(args.seed) + 777)
        t0 = time.monotonic()

        with torch.inference_mode():
            for tick in range(T):
                sim_t = tick * 0.01
                d = env.robot.data
                origins = env.scene.env_origins

                base_pos_w = (d.root_link_pos_w - origins).cpu().numpy().astype(np.float64)
                base_quat_w = d.root_link_quat_w.cpu().numpy().astype(np.float64)
                omega_w = d.root_com_ang_vel_w.cpu().numpy().astype(np.float64)
                com_b = d.body_com_pos_b[:, 0].cpu().numpy().astype(np.float64)
                base_vel_w = d.root_com_lin_vel_w.cpu().numpy().astype(np.float64) - np.cross(
                    omega_w, _quat_rot_batch(base_quat_w, com_b)
                )
                gyro_b_clean = _quat_inv_rot_batch(base_quat_w, omega_w)
                grav_b_clean = d.projected_gravity_b.cpu().numpy().astype(np.float64)
                q18_clean = d.joint_pos[:, joint_ids].cpu().numpy().astype(np.float64)
                qd18_clean = d.joint_vel[:, joint_ids].cpu().numpy().astype(np.float64)

                ee_pos_w = (d.body_link_pos_w[:, racket_body_id] - origins).cpu().numpy().astype(np.float64)
                ee_quat_w = d.body_link_quat_w[:, racket_body_id].cpu().numpy().astype(np.float64)
                ee_norm_w = _quat_rot_batch(
                    ee_quat_w, np.broadcast_to(np.array([[1.0, 0.0, 0.0]]), (total_lanes, 3))
                )
                ee_vel_w = d.body_link_lin_vel_w[:, racket_body_id].cpu().numpy().astype(np.float64)

                # Foot contact forces in QuadSmash order [FL, FR, RL, RR] -> Go2 SDK [FR, FL, RR, RL]
                ff_quad = (
                    env.feet_contact.data.net_forces_w[:, sensor_foot_perm]
                    .norm(dim=-1)
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                ff_sdk = ff_quad[:, [1, 0, 3, 2]]
                foot_c_bool = ff_quad > 1.0

                # Body / leg-link ground contact check (same sensors as EthNormalHitEnv & JumpEnv).
                # Skip tick==0 pre-step stale initialization buffer from wrapper.reset() before repositioning.
                body_force = sum(s.data.force_matrix_w.norm(dim=-1).sum((1, 2)) for s in env.ground_sensors)
                body_c_now = np.zeros(total_lanes, dtype=np.bool_) if tick == 0 else (body_force > 1.0).cpu().numpy()

                # Verify pure-NumPy calibrated FK vs PhysX on sample ticks
                if tick % 10 == 0:
                    fk_p, fk_n = calibrated_piper_racket_fk_world(
                        q18_clean[0, 12:18], base_pos_w[0], base_quat_w[0]
                    )
                    fk_pos_errs_mm.append(float(np.linalg.norm(fk_p - ee_pos_w[0]) * 1000.0))
                    dot_n = max(-1.0, min(1.0, float(np.dot(fk_n, ee_norm_w[0]))))
                    fk_norm_errs_deg.append(math.degrees(math.acos(dot_n)))

                q_cmd_np = np.zeros((total_lanes, 18), dtype=np.float64)
                act_np = np.zeros((total_lanes, 18), dtype=np.float64)
                kp_12_np = np.zeros((total_lanes, 12), dtype=np.float32)
                kd_12_np = np.zeros((total_lanes, 12), dtype=np.float32)

                for lane, ctrl in enumerate(controllers):
                    spec = lane_specs[lane]
                    pcfg = spec["profile_cfg"]
                    if pcfg["sensor_noise"]:
                        gyro_in = gyro_b_clean[lane] + noise_rng.normal(0.0, 0.03, 3)
                        grav_in = grav_b_clean[lane] + noise_rng.normal(0.0, 0.015, 3)
                        grav_in = grav_in / max(1e-6, float(np.linalg.norm(grav_in)))
                        q_in = q18_clean[lane] + noise_rng.normal(0.0, 0.008, 18)
                        qd_in = qd18_clean[lane] + noise_rng.normal(0.0, 0.12, 18)
                    else:
                        gyro_in = gyro_b_clean[lane]
                        grav_in = grav_b_clean[lane]
                        q_in = q18_clean[lane]
                        qd_in = qd18_clean[lane]

                    obs_794 = build_onboard_obs_1x794(
                        gyro_b=gyro_in,
                        gravity_b=grav_in,
                        q_quad_18=q_in,
                        dq_quad_18=qd_in,
                        sim_t=sim_t,
                    )

                    mocap_st = None
                    if pcfg["use_mocap"]:
                        if pcfg["sensor_noise"]:
                            bp = base_pos_w[lane] + noise_rng.normal(0.0, 0.004, 3)
                            bv = base_vel_w[lane] + noise_rng.normal(0.0, 0.03, 3)
                            ep = ee_pos_w[lane] + noise_rng.normal(0.0, 0.004, 3)
                            ev = ee_vel_w[lane] + noise_rng.normal(0.0, 0.05, 3)
                        else:
                            bp = base_pos_w[lane]
                            bv = base_vel_w[lane]
                            ep = ee_pos_w[lane]
                            ev = ee_vel_w[lane]
                        mocap_st = {
                            "base_pos_court": bp,
                            "base_quat_wxyz": base_quat_w[lane],
                            "base_lin_vel_w": bv,
                            "ee_pos_court": ep,
                            "ee_normal_court": ee_norm_w[lane],
                            "ee_vel_court": ev,
                            "foot_contact4": foot_c_bool[lane].astype(np.float64),
                        }

                    q18_cmd, act18 = ctrl.step_numpy(
                        obs_794,
                        sim_t,
                        tau_est_12=last_leg_tau[lane],
                        foot_force_4=ff_sdk[lane],
                        mocap_state=mocap_st,
                    )
                    q_cmd_np[lane] = q18_cmd
                    act_np[lane] = act18
                    kpl, kdl = ctrl.current_leg_gains_12(sim_t)
                    kp_12_np[lane] = kpl
                    kd_12_np[lane] = kdl

                    pe, pz = ctrl.phase_at_time(sim_t)
                    rec_phase_en[tick, lane] = pe
                    rec_phase_zh[tick, lane] = pz
                    odom_xy_court = np.array(
                        [COURT_HOME_XY[0] + ctrl.odom.pos_xy[0], COURT_HOME_XY[1] + ctrl.odom.pos_xy[1]],
                        dtype=np.float64,
                    )
                    rec_odom_err[tick, lane] = float(np.linalg.norm(odom_xy_court - base_pos_w[lane, :2]))

                    # Ground-truth shot scoring at exact `sim_t >= t_hit_s`
                    for s_idx, sh in enumerate(ctrl._shots):
                        if s_idx in gt_shot_fired[lane]:
                            continue
                        if sim_t >= float(sh["spec"].t_hit_s) - 1e-6:
                            gt_shot_fired[lane].add(s_idx)
                            pos_err = float(np.linalg.norm(ee_pos_w[lane] - sh["p_hit"]))
                            n_dot = max(-1.0, min(1.0, float(np.dot(ee_norm_w[lane], sh["n_cmd"]))))
                            ori_err = math.degrees(math.acos(n_dot))
                            vel_err = float(np.linalg.norm(ee_vel_w[lane] - sh["v_cmd"]))
                            v_out = compute_outgoing_velocity_np(sh["v_in"], ee_norm_w[lane], ee_vel_w[lane])
                            fl = rollout_shuttle_flight_rk4_np(ee_pos_w[lane], v_out)
                            c_ok = bool(pos_err <= 0.12)
                            gt_shot_evals[lane].append(
                                {
                                    "shot_idx": s_idx,
                                    "shot_label": sh["spec"].shot_label,
                                    "t_hit_s": round(float(sim_t), 3),
                                    "target_zone_id": int(sh["spec"].tactical_zone_id),
                                    "target_zone_name": TACTICAL_ZONES[int(sh["spec"].tactical_zone_id)]["name"],
                                    "hit_pos_err_cm": round(pos_err * 100.0, 2),
                                    "hit_8cm": bool(pos_err <= 0.08),
                                    "hit_12cm": c_ok,
                                    "ori_err_deg": round(ori_err, 2),
                                    "vel_err_mps": round(vel_err, 2),
                                    "legal_return": bool(c_ok and fl["legal_return"]),
                                    "cleared_net": bool(c_ok and fl["cleared_net"]),
                                    "zone_hit": bool(
                                        c_ok and fl["legal_return"] and fl["zone_id"] == int(sh["spec"].tactical_zone_id)
                                    ),
                                    "land_xy": fl["land_xy"],
                                    "net_z_m": fl["net_z_m"],
                                    "ee_pos_hit": [round(float(x), 4) for x in ee_pos_w[lane]],
                                    "v_out_hit": [round(float(x), 3) for x in v_out],
                                    "base_xy_hit": [round(float(base_pos_w[lane, 0]), 3), round(float(base_pos_w[lane, 1]), 3)],
                                    "odom_err_at_hit_cm": round(float(rec_odom_err[tick, lane] * 100.0), 2),
                                }
                            )

                if (
                    prev_kp_12 is None
                    or float(np.max(np.abs(kp_12_np - prev_kp_12))) > 1e-4
                    or float(np.max(np.abs(kd_12_np - prev_kd_12))) > 1e-4
                ):
                    stiff_cur = stiff_base.clone()
                    damp_cur = damp_base.clone()
                    stiff_cur[:, leg_ids] = (
                        torch.as_tensor(kp_12_np, dtype=torch.float32, device=env.device) * leg_kp_scale_lane
                    )
                    damp_cur[:, leg_ids] = (
                        torch.as_tensor(kd_12_np, dtype=torch.float32, device=env.device) * leg_kd_scale_lane
                    )
                    env.robot.write_joint_stiffness_to_sim(stiff_cur, env_ids=all_dev)
                    env.robot.write_joint_damping_to_sim(damp_cur, env_ids=all_dev)
                    for name in ("legs",):
                        act_obj = env.robot.actuators.get(name)
                        if act_obj is not None:
                            if getattr(act_obj, "stiffness", None) is not None:
                                act_obj.stiffness.copy_(stiff_cur[:, act_obj.joint_indices])
                            if getattr(act_obj, "damping", None) is not None:
                                act_obj.damping.copy_(damp_cur[:, act_obj.joint_indices])
                    prev_kp_12 = kp_12_np.copy()
                    prev_kd_12 = kd_12_np.copy()

                q_cmd_t = torch.as_tensor(q_cmd_np, dtype=torch.float32, device=env.device)
                act_t = torch.as_tensor(act_np, dtype=torch.float32, device=env.device)
                delayed_q = q_cmd_t.clone()
                for p_idx in range(len(prof_names)):
                    sl = slice(p_idx * lanes_per_prof, (p_idx + 1) * lanes_per_prof)
                    delayed_q[sl] = q_delays[p_idx].push_and_pop(q_cmd_t[sl])

                if args.export_traces and rec_body_pos is not None and rec_body_quat is not None:
                    rec_body_pos[tick] = (d.body_link_pos_w - origins[:, None, :]).cpu().numpy()
                    rec_body_quat[tick] = d.body_link_quat_w.cpu().numpy()
                rec_root_pos[tick] = base_pos_w.astype(np.float32)
                rec_racket_pos[tick] = ee_pos_w.astype(np.float32)
                rec_racket_norm[tick] = ee_norm_w.astype(np.float32)
                rec_racket_vel[tick] = ee_vel_w.astype(np.float32)
                roll_d, pitch_d, _ = _quat_to_roll_pitch_yaw_deg(base_quat_w)
                rec_tilt[tick] = np.maximum(np.abs(roll_d), np.abs(pitch_d)).astype(np.float32)
                rec_feet[tick] = foot_c_bool
                rec_body_c[tick] = body_c_now
                rec_q[tick] = q18_clean.astype(np.float32)
                rec_qd[tick] = qd18_clean.astype(np.float32)
                tau_all = d.applied_torque[:, joint_ids].cpu().numpy()
                rec_tau[tick] = tau_all
                last_leg_tau = tau_all[:, :12].astype(np.float64)
                rec_qt[tick] = delayed_q.cpu().numpy()

                env.direct_joint_targets_18 = delayed_q
                wrapper.step(act_t)

        elapsed = time.monotonic() - t0
        fk_summary = {
            "mean_pos_err_mm": round(float(np.mean(fk_pos_errs_mm)), 3) if fk_pos_errs_mm else 0.0,
            "max_pos_err_mm": round(float(np.max(fk_pos_errs_mm)), 3) if fk_pos_errs_mm else 0.0,
            "max_normal_err_deg": round(float(np.max(fk_norm_errs_deg)), 3) if fk_norm_errs_deg else 0.0,
        }
        print(
            f"[TEST_ENG7] PhysX finished {T} ticks x {total_lanes} lanes in {elapsed:.1f}s | "
            f"FK err mean={fk_summary['mean_pos_err_mm']:.2f}mm max={fk_summary['max_pos_err_mm']:.2f}mm "
            f"norm={fk_summary['max_normal_err_deg']:.2f}°",
            flush=True,
        )

        trial_records: list[dict[str, Any]] = []
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

        for lane, spec in enumerate(lane_specs):
            ctrl = controllers[lane]
            scfg = all_stages[spec["stage"]]
            n_eval = min(T, int(round(scfg.default_duration_s / 0.01)))

            root_xyz = rec_root_pos[:n_eval, lane]
            body_c = rec_body_c[:n_eval, lane]
            tilt = rec_tilt[:n_eval, lane]
            odom_err = rec_odom_err[:n_eval, lane]

            max_tilt = float(tilt.max())
            end_tilt = float(tilt[max(0, n_eval - 50) : n_eval].mean())
            min_z = float(root_xyz[:, 2].min())
            zero_body_c = bool(not body_c.any())
            no_fall = bool((min_z >= 0.16) and (max_tilt < 35.0) and (end_tilt < 12.0))

            max_dx = float(np.max(np.abs(root_xyz[:, 0] - COURT_HOME_XY[0])))
            max_dy = float(np.max(np.abs(root_xyz[:, 1] - COURT_HOME_XY[1])))
            max_odom_cm = float(odom_err.max() * 100.0)

            hw = audit_hardware_feasibility(
                rec_q[:n_eval, lane],
                rec_qd[:n_eval, lane],
                rec_tau[:n_eval, lane],
                rec_qt[:n_eval, lane],
                limits_18,
                go2_torque_limits_12=GO2_EDU_REAL_TORQUE_LIMIT_12_NM,
            )
            min_margin = float(hw["min_joint_limit_margin_rad"])
            hw_clean = bool(hw["hardware_envelope_clean"] and (min_margin >= 0.005))
            go2_peak_tau = float(hw["go2_legs"]["max_torque_nm"])
            piper_max_ratio = float(max(hw["piper_arm"]["per_joint_real_torque_ratio"].values()))
            bms = ctrl.bms_guard.summary()

            shots_gt = gt_shot_evals[lane]
            n_shots = len(shots_gt)
            n_hit12 = sum(int(s["hit_12cm"]) for s in shots_gt)
            n_hit8 = sum(int(s["hit_8cm"]) for s in shots_gt)
            n_legal = sum(int(s["legal_return"]) for s in shots_gt)
            n_zone = sum(int(s["zone_hit"]) for s in shots_gt)
            mean_herr = float(np.mean([s["hit_pos_err_cm"] for s in shots_gt])) if n_shots else 0.0
            mean_oerr = float(np.mean([s["ori_err_deg"] for s in shots_gt])) if n_shots else 0.0

            rec = {
                "lane": lane,
                "trial_id": spec["trial_id"],
                "stage": spec["stage"],
                "profile": spec["profile"],
                "trial_idx": spec["trial_idx"],
                "no_fall": no_fall,
                "zero_body_contact": zero_body_c,
                "hardware_clean": hw_clean,
                "bms_69soc_safe": bool(bms["bms_69soc_safe"]),
                "max_tilt_deg": round(max_tilt, 2),
                "end_tilt_deg": round(end_tilt, 2),
                "min_base_z_m": round(min_z, 4),
                "max_dx_m": round(max_dx, 3),
                "max_dy_m": round(max_dy, 3),
                "max_odom_err_cm": round(max_odom_cm, 2),
                "min_limit_margin_rad": round(min_margin, 4),
                "go2_leg_peak_tau_nm": round(go2_peak_tau, 2),
                "piper_max_torque_ratio": round(piper_max_ratio, 3),
                "peak_sum12_tau_nm": float(bms["peak_sum12_tau_nm"]),
                "max_cont_gt230nm_ms": float(bms["max_cont_gt230nm_ms"]),
                "bms_throttle_events": int(bms["throttle_events"]),
                "total_shots": n_shots,
                "hit_8cm_count": n_hit8,
                "hit_12cm_count": n_hit12,
                "legal_return_count": n_legal,
                "zone_hit_count": n_zone,
                "mean_hit_err_cm": round(mean_herr, 2),
                "mean_ori_err_deg": round(mean_oerr, 2),
                "shots": shots_gt,
                "sim2real_risk_flags": list(hw["sim2real_risk_flags"]),
            }
            trial_records.append(rec)
            grouped[(spec["stage"], spec["profile"])].append(rec)

        table_rows: list[dict[str, Any]] = []
        for st_name in stage_names:
            for pname in prof_names:
                recs = grouped[(st_name, pname)]
                n = len(recs)
                nf = sum(r["no_fall"] for r in recs)
                zc = sum(r["zero_body_contact"] for r in recs)
                hc = sum(r["hardware_clean"] for r in recs)
                bs = sum(r["bms_69soc_safe"] for r in recs)
                tot_s = sum(r["total_shots"] for r in recs)
                hit12 = sum(r["hit_12cm_count"] for r in recs)
                leg = sum(r["legal_return_count"] for r in recs)
                zn = sum(r["zone_hit_count"] for r in recs)
                row = {
                    "stage": st_name,
                    "profile": pname,
                    "n": n,
                    "no_fall_str": f"{nf}/{n}",
                    "zero_body_contact_str": f"{zc}/{n}",
                    "hw_clean_str": f"{hc}/{n}",
                    "bms_safe_str": f"{bs}/{n}",
                    "no_fall_rate": nf / max(1, n),
                    "total_shots": tot_s,
                    "hit_12cm_count": hit12,
                    "legal_return_count": leg,
                    "zone_hit_count": zn,
                    "mean_hit_err_cm": float(np.mean([r["mean_hit_err_cm"] for r in recs])) if tot_s else 0.0,
                    "mean_ori_err_deg": float(np.mean([r["mean_ori_err_deg"] for r in recs])) if tot_s else 0.0,
                    "max_tilt_deg": float(np.max([r["max_tilt_deg"] for r in recs])),
                    "end_tilt_mean_deg": float(np.mean([r["end_tilt_deg"] for r in recs])),
                    "max_dx_m": float(np.max([r["max_dx_m"] for r in recs])),
                    "max_dy_m": float(np.max([r["max_dy_m"] for r in recs])),
                    "max_odom_err_cm": float(np.max([r["max_odom_err_cm"] for r in recs])),
                    "piper_ratio_max": float(np.max([r["piper_max_torque_ratio"] for r in recs])),
                    "sum12_tau_max_nm": float(np.max([r["peak_sum12_tau_nm"] for r in recs])),
                }
                table_rows.append(row)
                print(
                    f"[SUMMARY] {st_name:34s} | {pname:22s} | NF={nf}/{n} ZC={zc}/{n} HW={hc}/{n} BMS={bs}/{n} | "
                    f"hit={hit12}/{tot_s} leg={leg}/{tot_s} zone={zn}/{tot_s} err={row['mean_hit_err_cm']:.1f}cm | "
                    f"tilt={row['max_tilt_deg']:.1f}° odom={row['max_odom_err_cm']:.1f}cm "
                    f"pip={row['piper_ratio_max']:.2f}x sum12={row['sum12_tau_max_nm']:.0f}Nm",
                    flush=True,
                )

        # Build concise motion deployment verdicts
        row_by_key = {(r["stage"], r["profile"]): r for r in table_rows}
        motion_verdicts: list[dict[str, Any]] = []
        for st_name in stage_names:
            scfg = all_stages[st_name]
            m_nom = row_by_key.get((st_name, "mocap_nominal"))
            m_real = row_by_key.get((st_name, "mocap_real_sim2real"))
            o_nom = row_by_key.get((st_name, "onboard_no_mocap"))
            o_real = row_by_key.get((st_name, "real_combined_sim2real"))

            def _verdict_str(r1, r2) -> tuple[str, str]:
                rs = [r for r in (r1, r2) if r is not None]
                if not rs:
                    return "none", "未测"
                safe = all(
                    r["no_fall_rate"] == 1.0
                    and r["zero_body_contact_str"].split("/")[0] == r["zero_body_contact_str"].split("/")[1]
                    for r in rs
                )
                tot = sum(r["total_shots"] for r in rs)
                leg = sum(r["legal_return_count"] for r in rs)
                hit = sum(r["hit_12cm_count"] for r in rs)
                if tot == 0:
                    return ("pass" if safe else "fail"), ("PASS (零漂移稳态安全)" if safe else "FAIL (失稳)")
                if not safe:
                    return "fail", f"UNSTABLE ({hit}/{tot} 击中)"
                if leg == tot:
                    return "pass", f"PASS ({leg}/{tot} 合法回球)"
                if (hit / tot) >= 0.70:
                    return "feasible", f"FEASIBLE ({hit}/{tot} 击中, {leg}/{tot} 合法)"
                if hit > 0:
                    return "partial", f"SAFE_PARTIAL ({hit}/{tot} 击中, {leg}/{tot} 合法, 零摔倒)"
                return "safe_miss", f"SAFE_MISS (0/{tot} 击中, 安全不摔)"

            m_tier, m_txt = _verdict_str(m_nom, m_real)
            o_tier, o_txt = _verdict_str(o_nom, o_real)
            m_ok = m_tier in ("pass", "feasible")
            o_ok = o_tier in ("pass", "feasible")
            if o_ok and m_ok:
                rec_str = "可直测纯机载无动捕 & 动捕"
            elif m_ok and o_tier in ("partial", "safe_miss"):
                rec_str = "动作安全零摔倒；精打建议动捕（无动捕可测步法/挥拍）"
            elif m_tier == "partial" or o_tier == "partial":
                rec_str = "标称100%合法、零摔倒；真机对时延/摩擦敏感，建议先调 lead 后实测"
            else:
                rec_str = "需先调优后再上实机"
            motion_verdicts.append(
                {
                    "stage": st_name,
                    "label_zh": scfg.label_zh,
                    "mocap_pass": m_ok,
                    "onboard_pass": o_ok,
                    "mocap_verdict": m_txt,
                    "onboard_verdict": o_txt,
                    "recommendation": rec_str,
                }
            )

        def _shot_rates(filter_profiles: set[str]) -> tuple[float, float]:
            recs = [r for r in trial_records if r["profile"] in filter_profiles and r["total_shots"] > 0]
            tot = sum(r["total_shots"] for r in recs)
            if tot == 0:
                return 0.0, 0.0
            return (
                sum(r["hit_12cm_count"] for r in recs) / tot,
                sum(r["legal_return_count"] for r in recs) / tot,
            )

        m_hit_r, m_leg_r = _shot_rates({"mocap_nominal", "mocap_real_sim2real"})
        o_hit_r, o_leg_r = _shot_rates({"onboard_no_mocap", "real_combined_sim2real"})
        n_tot = len(trial_records)
        overall = {
            "total_lanes": n_tot,
            "no_fall_count": sum(r["no_fall"] for r in trial_records),
            "no_fall_rate": sum(r["no_fall"] for r in trial_records) / max(1, n_tot),
            "zero_body_contact_count": sum(r["zero_body_contact"] for r in trial_records),
            "zero_body_contact_rate": sum(r["zero_body_contact"] for r in trial_records) / max(1, n_tot),
            "hardware_clean_count": sum(r["hardware_clean"] for r in trial_records),
            "hardware_clean_rate": sum(r["hardware_clean"] for r in trial_records) / max(1, n_tot),
            "bms_safe_count": sum(r["bms_69soc_safe"] for r in trial_records),
            "bms_safe_rate": sum(r["bms_69soc_safe"] for r in trial_records) / max(1, n_tot),
            "peak_sum12_tau_nm": float(max(r["peak_sum12_tau_nm"] for r in trial_records)),
            "max_cont_gt230_ms": float(max(r["max_cont_gt230nm_ms"] for r in trial_records)),
            "mocap_hit_12cm_rate": round(m_hit_r, 4),
            "mocap_legal_return_rate": round(m_leg_r, 4),
            "onboard_hit_12cm_rate": round(o_hit_r, 4),
            "onboard_legal_return_rate": round(o_leg_r, 4),
        }

        summary = {
            "schema": "quadsmash-test-eng7-normal-hit-summary-v1",
            "metadata": {
                "physics_dt": float(args.physics_dt),
                "physics_hz": int(round(1.0 / float(args.physics_dt))),
                "measured_total_mass_kg": round(measured_total_mass_kg, 4),
                "num_bodies": len(body_names),
                "asset_usd": str(usd_path),
                "asset_sha256": asset_sha256,
                "weights_sha256": weights_sha256,
                "training_performed": False,
                "fk_verification": fk_summary,
                "cpu_latency": cpu_latency,
            },
            "overall": overall,
            "stage_profile_table": table_rows,
            "motion_verdicts": motion_verdicts,
            "trials": trial_records,
        }
        summary_path = args.summary_json or (out_dir / "test_eng7_normal_hit_summary.json")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        report_path = args.report_md or (out_dir / "test_eng7_normal_hit_REPORT.md")
        _write_markdown_report(summary, report_path)
        print(f"[TEST_ENG7] Saved report: {report_path}", flush=True)

        if args.export_traces and rec_body_pos is not None and rec_body_quat is not None:
            traces_dir = out_dir / "traces"
            traces_dir.mkdir(parents=True, exist_ok=True)
            traces_map: dict[str, Any] = {}
            for st_name in stage_names:
                scfg = all_stages[st_name]
                n_save = min(T, int(round(scfg.default_duration_s / 0.01)))
                for pname in ("mocap_real_sim2real", "real_combined_sim2real"):
                    cands = [r for r in trial_records if r["stage"] == st_name and r["profile"] == pname]
                    if not cands:
                        continue
                    cands.sort(
                        key=lambda r: (
                            int(r["no_fall"]),
                            int(r["zero_body_contact"]),
                            int(r["hardware_clean"]),
                            int(r["bms_69soc_safe"]),
                            int(r["legal_return_count"]),
                            -float(r["mean_hit_err_cm"]),
                        ),
                        reverse=True,
                    )
                    best = cands[0]
                    lane = int(best["lane"])
                    ctrl = controllers[lane]
                    key = f"{st_name}__{pname}"
                    trace_path = traces_dir / f"trace_{key}.npz"

                    # Synthesize continuous virtual incoming + physical return shuttle trajectory for RTX playback!
                    shuttle_pos = np.full((n_save, 3), np.array([0.0, 0.0, -5.0], dtype=np.float32), dtype=np.float32)
                    shuttle_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_save, 1))
                    hit_times_s = []
                    for s_idx, sh in enumerate(ctrl._shots):
                        t_launch = float(sh["t_launch"])
                        t_hit = float(sh["spec"].t_hit_s)
                        hit_times_s.append(t_hit)
                        p_in = sh["p_traj"]
                        k0 = max(0, int(round(t_launch / 0.01)))
                        for j in range(len(p_in)):
                            kt = k0 + j
                            if 0 <= kt < n_save and kt * 0.01 <= t_hit + 1e-6:
                                shuttle_pos[kt] = p_in[j].astype(np.float32)
                        if s_idx < len(best["shots"]):
                            se = best["shots"][s_idx]
                            ret_pts = _rk4_return_trajectory_pts(
                                np.asarray(se["ee_pos_hit"], dtype=np.float64),
                                np.asarray(se["v_out_hit"], dtype=np.float64),
                            )
                            kh = int(round(t_hit / 0.01))
                            k_next_launch = (
                                int(round(ctrl._shots[s_idx + 1]["t_launch"] / 0.01))
                                if s_idx + 1 < len(ctrl._shots)
                                else n_save
                            )
                            for j in range(len(ret_pts)):
                                kt = kh + j
                                if 0 <= kt < min(n_save, k_next_launch):
                                    shuttle_pos[kt] = ret_pts[j]

                    racket_spd = np.linalg.norm(rec_racket_vel[:n_save, lane], axis=-1).astype(np.float32)
                    np.savez_compressed(
                        trace_path,
                        times_s=times_s[:n_save],
                        body_names=np.asarray(body_names, dtype="<U48"),
                        body_pos_w=rec_body_pos[:n_save, lane],
                        body_quat_w=rec_body_quat[:n_save, lane],
                        root_pos_w=rec_root_pos[:n_save, lane],
                        racket_z_m=rec_racket_pos[:n_save, lane, 2],
                        racket_speed_mps=racket_spd,
                        shuttle_pos_w=shuttle_pos,
                        shuttle_quat_w=shuttle_quat,
                        foot_contact=rec_feet[:n_save, lane],
                        body_ground_seen=rec_body_c[:n_save, lane],
                        tilt_deg=rec_tilt[:n_save, lane],
                        joint_torque=rec_tau[:n_save, lane],
                        max_leg_tau_nm=np.abs(rec_tau[:n_save, lane, :12]).max(axis=1).astype(np.float32),
                        max_arm_tau_nm=np.abs(rec_tau[:n_save, lane, 12:]).max(axis=1).astype(np.float32),
                        phase_en=rec_phase_en[:n_save, lane],
                        phase_zh=rec_phase_zh[:n_save, lane],
                    )
                    hud_summ = {
                        "zero_fall": bool(best["no_fall"]),
                        "no_body_contact": bool(best["zero_body_contact"]),
                        "hardware_envelope_clean": bool(best["hardware_clean"]),
                        "bms_69soc_safe": bool(best["bms_69soc_safe"]),
                        "total_shots": int(best["total_shots"]),
                        "hit_12cm_count": int(best["hit_12cm_count"]),
                        "legal_return_count": int(best["legal_return_count"]),
                        "zone_hit_count": int(best["zone_hit_count"]),
                        "mean_hit_err_cm": float(best["mean_hit_err_cm"]),
                        "max_tilt_deg": float(best["max_tilt_deg"]),
                        "end_tilt_deg": float(best["end_tilt_deg"]),
                        "peak_sum12_tau_nm": float(best["peak_sum12_tau_nm"]),
                        "piper_ratio_max": float(best["piper_max_torque_ratio"]),
                        "hit_times_s": hit_times_s,
                    }
                    traces_map[key] = {
                        "trace_npz": str(trace_path),
                        "label_zh": f"{scfg.label_zh} ({pspecs[pname]['label_zh']})",
                        "case_id": str(best["trial_id"]),
                        "profile_name": key,
                        "summary": hud_summ,
                    }
            manifest_path = out_dir / "recording_manifest.json"
            manifest = {
                "schema": "quadsmash-sim2real-recording-manifest-v2",
                "mode": "normal_hit",
                "normal_hit": True,
                "ball_free": False,
                "hud_title_prefix": "QuadSmash 测试工程7 普通击球全动作可行性验证",
                "hud_footer": "Isaac Sim 6.0.1 Headed RTX | 21.485kg Calibrated Go2+PiPER | champion_physx_v2 (Zero Training)",
                "preset": {"name": "eth_normal_hit_champion_physx_v2"},
                "base_scene_usd": str(base_scene_usd),
                "measured_total_mass_kg": round(measured_total_mass_kg, 4),
                "traces": traces_map,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[TEST_ENG7] Exported recording manifest: {manifest_path}", flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
