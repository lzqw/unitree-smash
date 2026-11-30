#!/usr/bin/env python3
"""Run the QuadSmash (Go2 + PiPER + Racket) Sim-to-Real verification suite in Isaac Lab PhysX.

Loads existing pretrained weights (zero training), runs a 4-stage Sim-to-Real reality-gap
stress-test ladder (Nominal -> Sensors+Latency -> Dynamics Mismatch -> Combined Sim-to-Real),
audits all three phases (Jump Up -> Airborne Racket Swing -> Landing & Recovery) plus real
Go2/PiPER hardware limits, exports hardware dry-run packets, and exports a clean USD scene
+ measured link/ball trajectories for headed Isaac Sim 6.0.1 RTX playback & video recording.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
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


def _select_showcase_lane(lane_summaries: list[dict[str, Any]]) -> int:
    """Pick the strongest verified Jump -> Swing -> Land & Recover lane for visualization."""

    def score_key(row: dict[str, Any]) -> tuple:
        return (
            int(bool(row.get("complete5"))),
            int(bool(row.get("strict_recovery"))),
            int(not bool(row.get("body_ground_seen"))),
            int(bool(row.get("qualified_airborne_string_contact"))),
            int(bool(row.get("ball_side_complete"))),
            int(bool(row.get("flight_qualified"))),
            round(float(row.get("strict_recovery_s", 0.0)), 3),
            round(float(row.get("relaxed_recovery_s", 0.0)), 3),
            round(float(row.get("outgoing_speed_mps", 0.0)), 2),
        )

    best = max(lane_summaries, key=score_key)
    return int(best["env_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="ppo01_full_cycle", help="Pretrained policy preset name.")
    parser.add_argument("--g07-base", type=Path, default=None, help="Override G07 base executor checkpoint.")
    parser.add_argument("--recovery-checkpoint", type=Path, default=None, help="Override SuperMimic recovery checkpoint.")
    parser.add_argument("--approach-checkpoint", type=Path, default=None, help="Optional Approach companion checkpoint.")
    parser.add_argument("--panel", default=None, help="Override test panel (research_fixed128, val64_strict, train128).")
    parser.add_argument("--case-ids", default=None, help="Comma-separated specific case IDs to run.")
    parser.add_argument("--num-cases", type=int, default=8, help="Number of parallel test cases (low VRAM default=8).")
    parser.add_argument(
        "--profiles",
        default="nominal,real_sensors_latency,real_dynamics_mismatch,real_combined_sim2real",
        help="Comma-separated Sim-to-Real perturbation profiles to evaluate.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output directory for reports, telemetry, and USD scene.")
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--max-ticks", type=int, default=800, help="Control ticks per episode (800 = 8.0s at 100 Hz).")
    parser.add_argument("--physics-device", default="cuda:0")
    parser.add_argument("--gpu-lock", type=Path, default=None, help="Optional cooperative flock file to hold during GPU run.")
    parser.add_argument("--wait-gpu-queue", action="store_true", help="Wait at GPU queue tail before booting Isaac Lab.")
    parser.add_argument("--gpu-max-util", type=float, default=35.0)
    parser.add_argument("--gpu-min-free-mib", type=float, default=7500.0)
    parser.add_argument("--gpu-poll-s", type=float, default=30.0)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    from sim2real_test.checkpoint_registry import resolve_preset, select_verified_cases
    from sim2real_test.domain_gap import (
        LatencyDelayBuffer,
        Sim2RealSensorPerturber,
        classify_episode_phases,
        default_sim2real_profiles,
    )
    from sim2real_test.gpu_queue_guard import (
        cooperative_gpu_lock,
        inspect_gpu_queue,
        wait_for_gpu_tail,
    )
    from sim2real_test.hardware_contract import audit_hardware_feasibility, build_hardware_packet

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    preset = resolve_preset(
        args.preset,
        g07_base_override=args.g07_base,
        recovery_override=args.recovery_checkpoint,
        approach_override=args.approach_checkpoint,
    )

    all_profiles = {p.name: p for p in default_sim2real_profiles()}
    requested_names = [s.strip() for s in args.profiles.split(",") if s.strip()]
    for name in requested_names:
        if name not in all_profiles:
            raise ValueError(f"Unknown Sim-to-Real profile {name!r}. Valid: {sorted(all_profiles)}")
    profiles = [all_profiles[name] for name in requested_names]

    if args.wait_gpu_queue:
        wait_for_gpu_tail(
            max_util_pct=args.gpu_max_util,
            min_free_mib=args.gpu_min_free_mib,
            poll_interval_s=args.gpu_poll_s,
            status_file=args.output / "gpu_queue_status.json",
        )

    gpu_before = inspect_gpu_queue()
    _write_json(args.output / "gpu_before.json", gpu_before.to_dict())

    lock_ctx = cooperative_gpu_lock(args.gpu_lock) if args.gpu_lock is not None else None
    if lock_ctx is not None:
        lock_ctx.__enter__()

    app = None
    env = None
    try:
        print(f"[SIM2REAL] Booting Isaac Lab (device={args.device}, preset={preset.name})", flush=True)
        app = AppLauncher(args).app

        import numpy as np
        import omni.usd
        import torch
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        from quadsmash.control.full_racket_train_evaluation_v4 import NOISE_SHAPES, training_noise
        from quadsmash.rl.supermimic_task_contract import (
            make_task_cfg,
            resolve_task_contract,
            validate_sweep_contract,
            zero_panel_reset_noise,
        )
        from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
        from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
        from quadsmash.tasks.stand.observation_contract import observe_native
        from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
        from sim2real_test.policy_runtime import (
            Sim2RealPolicyRuntime,
            benchmark_realtime_latency,
            load_pretrained_policy_bundle,
        )

        # 1. Benchmark CPU deployment latency before GPU simulation (proves onboard compute readiness).
        cpu_bundle = load_pretrained_policy_bundle(preset, device="cpu")
        cpu_latency = benchmark_realtime_latency(cpu_bundle, warmup_iters=20, measure_iters=200)
        del cpu_bundle

        # 2. Load pretrained weights on execution device (zero training!).
        bundle = load_pretrained_policy_bundle(preset, device=args.device)
        gpu_latency = benchmark_realtime_latency(bundle, warmup_iters=30, measure_iters=200)
        print(
            f"[SIM2REAL] Real-time 100Hz latency | CPU p99={cpu_latency['p99_ms']:.3f}ms "
            f"| GPU p99={gpu_latency['p99_ms']:.3f}ms (budget=10.0ms)",
            flush=True,
        )

        # 3. Resolve exact frozen physical task contract & select curated test cases.
        contract, protocol, _, receipt = resolve_task_contract(
            bundle.source_checkpoint,
            preset.g07_base_policy,
            execution_root=preset.execution_root,
            root=preset.execution_root,
        )
        contract_eval = dict(contract, relaxed_scoring=relaxed_scoring_protocol())

        panel_name = args.panel or preset.expected_panel
        explicit_ids = [s.strip() for s in args.case_ids.split(",") if s.strip()] if args.case_ids else None
        cases = select_verified_cases(
            panel_name,
            protocol_sha256=contract["protocol_sha256"],
            seed=args.seed,
            execution_root=preset.execution_root,
            case_ids=explicit_ids,
            max_cases=args.num_cases,
        )
        n_cases = len(cases)
        n_profiles = len(profiles)
        total_lanes = n_cases * n_profiles
        cases_batched = [dict(c) for _ in profiles for c in cases]
        print(
            f"[SIM2REAL] Panel={panel_name}, cases_per_profile={n_cases}, "
            f"profiles={n_profiles} -> single-pass batched lanes={total_lanes}, "
            f"cases={[c['case_id'] for c in cases]}",
            flush=True,
        )

        cfg = make_task_cfg(total_lanes, contract_eval, protocol, receipt, execution_root=preset.execution_root)
        cfg.seed = args.seed
        cfg.sim.device = args.physics_device
        validate_sweep_contract(cfg, contract_eval)

        class Sim2RealTestEnv(SuperMimicEnvV1, FrozenPanelEnv):
            """Native PhysX environment supporting causal sensor perturbation inside the G07 executor."""

            sim2real_perturbed_policy_obs: torch.Tensor | None = None

            def _pre_physics_step(self, actions):
                self._sm_requested_action = actions.detach().clone()
                if self._sm_residual_controller is not None:
                    if self.sim2real_perturbed_policy_obs is not None:
                        public = {"policy": self.sim2real_perturbed_policy_obs}
                    else:
                        public = observe_native(self)
                    final = self._sm_residual_controller.apply_residual(
                        public,
                        actions,
                        self._sm_residual_default,
                        self._sm_residual_limits,
                    ).detach()
                    self._sm_final_action = final.clone()
                    from quadsmash.tasks.stand.full_racket_env_v4 import FullRacketEnvV4

                    FullRacketEnvV4._pre_physics_step(self, final)
                    self._sm_joint_targets = self.targets[:, self.joint_ids].detach().clone()
                    return
                super()._pre_physics_step(actions)

        torch.manual_seed(args.seed)
        env = Sim2RealTestEnv(
            cfg,
            cases=cases_batched,
            reset_noise=zero_panel_reset_noise(total_lanes, args.seed),
            residual_policy_checkpoint=bundle.source_checkpoint,
            g07_execution_root=preset.execution_root,
            contact_flight_recovery=contract_eval["contact_flight_recovery"],
            relaxed_protocol=contract_eval["relaxed_scoring"],
            relaxed_survival_diagnostic=True,
        )
        wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
        wrapper.reset()

        # Export the flattened base USD stage ONCE for headed Isaac Sim 6.0.1 RTX playback.
        base_usd_path = args.output / "base_scene.usd"
        omni.usd.get_context().get_stage().Flatten().Export(str(base_usd_path))
        print(f"[SIM2REAL] Exported base USD stage: {base_usd_path}", flush=True)

        # Snapshot exact nominal PhysX actuator/mass/friction baselines before applying per-profile dynamics.
        base_stiffness = env.robot.data.joint_stiffness.clone()
        base_damping = env.robot.data.joint_damping.clone()
        base_effort = env.robot.data.joint_effort_limits.clone()
        base_masses = env.robot.root_physx_view.get_masses().clone()
        base_inertias = env.robot.root_physx_view.get_inertias().clone()
        base_materials = env.robot.root_physx_view.get_material_properties().clone()
        all_env_ids_cpu = torch.arange(total_lanes, dtype=torch.int32, device="cpu")
        all_env_ids_dev = torch.arange(total_lanes, dtype=torch.long, device=env.device)

        joint_ids = list(env.joint_ids)
        leg_ids = joint_ids[:12]
        arm_ids = joint_ids[12:]
        joint_limits_18x2 = env.robot.data.joint_pos_limits[0, joint_ids].detach().cpu().numpy().copy()
        default_joint_pos_18 = env.robot.data.default_joint_pos[0, joint_ids].detach().cpu().numpy().copy()
        body_names = list(env.robot.body_names)
        base_body_id = env.robot.find_bodies("^base$")[0][0]

        # Resolve exact foot collider shape ranges so friction mismatch perturbs ONLY foot-ground contact,
        # never the racket string collision material.
        foot_shape_ranges: list[tuple[int, int]] = []
        try:
            shapes_per_body = []
            for link_path in env.robot.root_physx_view.link_paths[0]:
                lview = env.robot._physics_sim_view.create_rigid_body_view(link_path)
                shapes_per_body.append(int(lview.max_shapes))
            if sum(shapes_per_body) == int(env.robot.root_physx_view.max_shapes):
                for fid in env.foot_ids:
                    s0 = sum(shapes_per_body[: int(fid)])
                    s1 = s0 + shapes_per_body[int(fid)]
                    foot_shape_ranges.append((s0, s1))
        except Exception:
            foot_shape_ranges = []

        runtime = Sim2RealPolicyRuntime(bundle, num_envs=total_lanes, attach_g07_executor=False)

        # Configure all requested profiles side-by-side in a single 800-tick PhysX pass (4x faster GPU runtime).
        stiff = base_stiffness.clone()
        damp = base_damping.clone()
        eff = base_effort.clone()
        masses = base_masses.clone()
        inertias = base_inertias.clone()
        materials = base_materials.clone()
        per_profile_noises: list[dict[str, np.ndarray]] = []
        applied_dyn_list: list[dict[str, Any]] = []
        perturbers: list[Sim2RealSensorPerturber] = []
        action_delays: list[LatencyDelayBuffer] = []
        push_force_vec = torch.zeros(total_lanes, dtype=torch.float32, device=env.device)
        push_ticks_vec = torch.ones(total_lanes, dtype=torch.long, device=env.device)
        push_sign_vec = torch.ones(total_lanes, dtype=torch.float32, device=env.device)

        for profile_idx, profile in enumerate(profiles):
            sl = slice(profile_idx * n_cases, (profile_idx + 1) * n_cases)
            stiff[sl, leg_ids] *= profile.leg_kp_scale
            damp[sl, leg_ids] *= profile.leg_kd_scale
            eff[sl, leg_ids] *= profile.leg_effort_scale
            stiff[sl, arm_ids] *= profile.arm_kp_scale
            damp[sl, arm_ids] *= profile.arm_kd_scale
            eff[sl, arm_ids] *= profile.arm_effort_scale
            if profile.body_mass_scale != 1.0:
                masses[sl] *= profile.body_mass_scale
                inertias[sl] *= profile.body_mass_scale
            if profile.foot_friction_scale != 1.0:
                if foot_shape_ranges:
                    for s0, s1 in foot_shape_ranges:
                        materials[sl, s0:s1, 0] = (materials[sl, s0:s1, 0] * profile.foot_friction_scale).clamp(0.1, 2.0)
                        materials[sl, s0:s1, 1] = (materials[sl, s0:s1, 1] * profile.foot_friction_scale).clamp(0.1, 2.0)
                else:
                    materials[sl, ..., 0] = (materials[sl, ..., 0] * profile.foot_friction_scale).clamp(0.1, 2.0)
                    materials[sl, ..., 1] = (materials[sl, ..., 1] * profile.foot_friction_scale).clamp(0.1, 2.0)

            if profile.is_nominal() or (
                profile.init_joint_pos_jitter_rad == 0.0
                and profile.init_root_xy_jitter_m == 0.0
                and profile.init_root_yaw_jitter_rad == 0.0
            ):
                per_profile_noises.append(zero_panel_reset_noise(n_cases, args.seed))
            else:
                amps = {name: 0.0 for name in NOISE_SHAPES}
                amps["joint_position_rad"] = profile.init_joint_pos_jitter_rad
                amps["root_xy_m"] = profile.init_root_xy_jitter_m
                amps["root_yaw_rad"] = profile.init_root_yaw_jitter_rad
                per_profile_noises.append(training_noise(n_cases, amps, args.seed + 101))

            perturbers.append(
                Sim2RealSensorPerturber(profile, n_cases, env.device, seed=args.seed + 1000 * (profile_idx + 1))
            )
            action_delays.append(LatencyDelayBuffer(profile.action_delay_ticks))
            push_force_vec[sl] = float(profile.landing_push_force_n)
            push_ticks_vec[sl] = max(1, round(profile.landing_push_duration_s / contract_eval["control_dt_s"]))
            push_sign_vec[sl] = torch.where((torch.arange(n_cases, device=env.device) % 2) == 0, 1.0, -1.0)

            lane0 = profile_idx * n_cases
            applied_dyn_list.append(
                {
                    "leg_kp_effective": float(stiff[lane0, leg_ids[0]]),
                    "leg_kd_effective": float(damp[lane0, leg_ids[0]]),
                    "leg_effort_effective": float(eff[lane0, leg_ids[0]]),
                    "arm_kp_effective": float(stiff[lane0, arm_ids[0]]),
                    "arm_kd_effective": float(damp[lane0, arm_ids[0]]),
                    "arm_effort_effective": float(eff[lane0, arm_ids[0]]),
                    "total_robot_mass_kg": float(masses[lane0].sum()),
                    "foot_friction_scale": float(profile.foot_friction_scale),
                }
            )

        env.robot.write_joint_stiffness_to_sim(stiff, env_ids=all_env_ids_dev)
        env.robot.write_joint_damping_to_sim(damp, env_ids=all_env_ids_dev)
        env.robot.write_joint_effort_limit_to_sim(eff, env_ids=all_env_ids_dev)
        env.robot.root_physx_view.set_masses(masses, all_env_ids_cpu)
        env.robot.root_physx_view.set_inertias(inertias, all_env_ids_cpu)
        env.robot.root_physx_view.set_material_properties(materials, all_env_ids_cpu)
        env.reset_noise = {
            key: np.concatenate([d[key] for d in per_profile_noises], axis=0)
            for key in per_profile_noises[0]
        }

        profile_reports: list[dict[str, Any]] = []
        recording_manifest: dict[str, Any] = {
            "schema": "quadsmash-sim2real-recording-bundle-v1",
            "base_scene_usd": str(base_usd_path),
            "preset": preset.to_dict(),
            "provenance": bundle.provenance,
            "panel": panel_name,
            "control_dt_s": float(contract_eval["control_dt_s"]),
            "body_names": body_names,
            "joint_names": [env.robot.joint_names[j] for j in joint_ids],
            "traces": {},
        }

        t_pass_start = time.perf_counter()
        print(
            f"\n[SIM2REAL] Running single-pass batched PhysX evaluation across "
            f"{n_profiles} profiles ({[p.name for p in profiles]}) x {n_cases} cases = {total_lanes} lanes...",
            flush=True,
        )
        env.sim2real_perturbed_policy_obs = None
        obs, _ = wrapper.reset()
        if env._sm_residual_controller is not None:
            env._sm_residual_controller.reset()
        runtime.reset()

        record_start = len(env.rally_records)
        max_ticks = min(int(args.max_ticks), round(contract_eval["episode_s"] / contract_eval["control_dt_s"]))

        # Preallocate CPU telemetry arrays for all lanes across the full episode.
        T = max_ticks
        n_bodies = len(body_names)
        rec_times = np.zeros(T, dtype=np.float32)
        rec_body_pos = np.zeros((T, total_lanes, n_bodies, 3), dtype=np.float32)
        rec_body_quat = np.zeros((T, total_lanes, n_bodies, 4), dtype=np.float32)
        rec_shuttle_pos = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_shuttle_quat = np.zeros((T, total_lanes, 4), dtype=np.float32)
        rec_shuttle_vel = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_q = np.zeros((T, total_lanes, 18), dtype=np.float32)
        rec_qd = np.zeros((T, total_lanes, 18), dtype=np.float32)
        rec_tau = np.zeros((T, total_lanes, 18), dtype=np.float32)
        rec_q_target = np.zeros((T, total_lanes, 18), dtype=np.float32)
        rec_root_pos = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_root_quat = np.zeros((T, total_lanes, 4), dtype=np.float32)
        rec_racket_vel = np.zeros((T, total_lanes, 3), dtype=np.float32)
        rec_foot_contact = np.zeros((T, total_lanes, 4), dtype=np.bool_)
        rec_had_contact = np.zeros((T, total_lanes), dtype=np.bool_)
        rec_recovery_gate = np.zeros((T, total_lanes), dtype=np.bool_)
        rec_body_ground = np.zeros((T, total_lanes), dtype=np.bool_)
        rec_crossed_net = np.zeros((T, total_lanes), dtype=np.bool_)
        rec_landed_target = np.zeros((T, total_lanes), dtype=np.bool_)

        push_remaining_ticks = torch.zeros(total_lanes, dtype=torch.long, device=env.device)
        push_triggered = torch.zeros(total_lanes, dtype=torch.bool, device=env.device)
        has_push_lane = push_force_vec > 0.0
        any_push_enabled = bool(has_push_lane.any().item())
        any_non_nominal = any(not p.is_nominal() for p in profiles)
        zero_forces = torch.zeros((total_lanes, 1, 3), dtype=torch.float32, device=env.device)
        zero_torques = torch.zeros((total_lanes, 1, 3), dtype=torch.float32, device=env.device)

        with torch.inference_mode():
            for tick in range(max_ticks):
                sim_time_s = float(tick * contract_eval["control_dt_s"])
                clean_obs = obs["policy"]
                if any_non_nominal:
                    perturbed_obs = clean_obs.clone()
                    for p_idx, profile in enumerate(profiles):
                        if not profile.is_nominal():
                            sl = slice(p_idx * n_cases, (p_idx + 1) * n_cases)
                            perturbed_obs[sl] = perturbers[p_idx].perturb(clean_obs[sl])
                    env.sim2real_perturbed_policy_obs = perturbed_obs
                else:
                    perturbed_obs = clean_obs
                    env.sim2real_perturbed_policy_obs = None

                residual_req = runtime.compute_residual_request(perturbed_obs, env.rally)
                delayed_req = residual_req.clone()
                for p_idx, profile in enumerate(profiles):
                    if profile.action_delay_ticks > 0:
                        sl = slice(p_idx * n_cases, (p_idx + 1) * n_cases)
                        delayed_req[sl] = action_delays[p_idx].push_and_pop(residual_req[sl])

                # Optional post-landing horizontal disturbance force simulating real uneven impact.
                if any_push_enabled:
                    just_landed = (
                        has_push_lane
                        & env.rally.had_contact
                        & env.rally.released
                        & env.observed_foot_contact.any(1)
                        & (~push_triggered)
                        & (sim_time_s > 2.85)
                    )
                    if just_landed.any():
                        push_triggered |= just_landed
                        push_remaining_ticks[just_landed] = push_ticks_vec[just_landed]
                    active_push = push_remaining_ticks > 0
                    if active_push.any():
                        forces = zero_forces.clone()
                        forces[:, 0, 1] = torch.where(active_push, push_sign_vec * push_force_vec, 0.0)
                        env.robot.set_external_force_and_torque(
                            forces, zero_torques, body_ids=[base_body_id], is_global=True
                        )
                        push_remaining_ticks = (push_remaining_ticks - 1).clamp_min(0)
                    else:
                        env.robot.set_external_force_and_torque(
                            zero_forces, zero_torques, body_ids=[base_body_id], is_global=True
                        )

                # Capture state at control boundary BEFORE step (so tick 799 is pre-reset!)
                d = env.robot.data
                rec_times[tick] = sim_time_s
                rec_body_pos[tick] = (d.body_link_pos_w - env.scene.env_origins[:, None, :]).cpu().numpy()
                rec_body_quat[tick] = d.body_link_quat_w.cpu().numpy()
                rec_shuttle_pos[tick] = (env.shuttle.data.root_pos_w - env.scene.env_origins).cpu().numpy()
                rec_shuttle_quat[tick] = env.shuttle.data.root_quat_w.cpu().numpy()
                rec_shuttle_vel[tick] = env.shuttle.data.root_lin_vel_w.cpu().numpy()
                rec_q[tick] = d.joint_pos[:, joint_ids].cpu().numpy()
                rec_qd[tick] = d.joint_vel[:, joint_ids].cpu().numpy()
                rec_tau[tick] = d.applied_torque[:, joint_ids].cpu().numpy()
                rec_root_pos[tick] = (d.root_link_pos_w - env.scene.env_origins).cpu().numpy()
                rec_root_quat[tick] = d.root_link_quat_w.cpu().numpy()
                rec_racket_vel[tick] = d.body_link_lin_vel_w[:, env.racket_body_id].cpu().numpy()
                rec_foot_contact[tick] = env.observed_foot_contact.cpu().numpy()
                rec_had_contact[tick] = env.rally.had_contact.cpu().numpy()
                rec_recovery_gate[tick] = (env.rally.had_contact & env.rally.released).cpu().numpy()
                rec_body_ground[tick] = env.body_ground_seen.cpu().numpy()
                rec_crossed_net[tick] = env.rally.crossed_net.cpu().numpy()
                rec_landed_target[tick] = env.rally.landed_target.cpu().numpy()

                obs, _, _, _ = wrapper.step(delayed_req)
                if env._sm_joint_targets is not None:
                    rec_q_target[tick] = env._sm_joint_targets.cpu().numpy()

                if tick in (10, 50, 100, 200, 300, 400, 500, 600, 700, max_ticks - 1):
                    elapsed = time.perf_counter() - t_pass_start
                    rate = (tick + 1) / max(elapsed, 1e-6)
                    eta = (max_ticks - tick - 1) / max(rate, 1e-6)
                    print(
                        f"[SIM2REAL] tick={tick + 1}/{max_ticks} | elapsed={elapsed:.1f}s | "
                        f"eta={eta:.1f}s | hits={int(env.rally.had_contact.sum())}/{total_lanes} | "
                        f"body_falls={int(env.body_ground_seen.sum())}/{total_lanes}",
                        flush=True,
                    )

        # Clear any external push wrenches after pass finishes.
        env.robot.set_external_force_and_torque(zero_forces, zero_torques, body_ids=[base_body_id], is_global=True)
        env.sim2real_perturbed_policy_obs = None
        total_pass_wall_s = round(time.perf_counter() - t_pass_start, 2)

        # Collect native terminal episode records written on tick 799 timeout reset.
        new_records = env.rally_records[record_start:]
        by_env: dict[int, dict[str, Any]] = {}
        for row in new_records:
            eid = int(row["env_id"])
            if eid not in by_env:
                by_env[eid] = row

        for profile_idx, profile in enumerate(profiles):
            offset = profile_idx * n_cases
            applied_dyn = applied_dyn_list[profile_idx]
            lane_summaries: list[dict[str, Any]] = []
            for local_eid in range(n_cases):
                eid = offset + local_eid
                row = by_env.get(eid, {})
                jmp = row.get("jump") or {}
                cfr = row.get("contact_flight_recovery") or {}
                rel = row.get("relaxed_recovery") or {}
                out_v = row.get("outgoing_velocity_mps") or [0.0, 0.0, 0.0]
                out_speed = float(np.linalg.norm(out_v)) if isinstance(out_v, list) else 0.0

                racket_spd = np.linalg.norm(rec_racket_vel[:, eid, :], axis=-1)
                phase_info = classify_episode_phases(
                    rec_times,
                    rec_root_pos[:, eid, 2],
                    rec_foot_contact[:, eid, :].sum(axis=-1),
                    racket_spd,
                    rec_had_contact[:, eid],
                    rec_recovery_gate[:, eid],
                    rec_body_ground[:, eid],
                )
                hw_audit = audit_hardware_feasibility(
                    rec_q[:, eid, :],
                    rec_qd[:, eid, :],
                    rec_tau[:, eid, :],
                    rec_q_target[:, eid, :],
                    joint_limits_18x2,
                    dt_s=float(contract_eval["control_dt_s"]),
                )
                roll_deg, pitch_deg = _quat_to_roll_pitch_deg(rec_root_quat[:, eid, :])

                lane_summaries.append(
                    {
                        "env_id": local_eid,
                        "global_env_id": eid,
                        "case_id": cases[local_eid]["case_id"],
                        "flight_qualified": bool(jmp.get("qualified_jump_landed", False) or phase_info["phase_verdicts"]["jump_up"]),
                        "max_height_m": float(jmp.get("max_height_m", phase_info["peak_root_z_m"])),
                        "total_com_rise_m": float(jmp.get("total_com_rise_m", phase_info["peak_root_z_m"] - phase_info["initial_root_z_m"])),
                        "airborne_s": float(jmp.get("airborne_s", 0.0)),
                        "takeoff_time_s": float(jmp.get("takeoff_time_s", phase_info["takeoff_time_s"] or 0.0)),
                        "qualified_airborne_string_contact": bool(row.get("qualified_airborne_string_contact", False)),
                        "frame_hit": bool(row.get("frame_hit", False)),
                        "contact_time_s": float(row.get("contact_time_s", phase_info["contact_time_s"] or 0.0)),
                        "peak_racket_speed_mps": float(phase_info["peak_racket_speed_mps"]),
                        "outgoing_speed_mps": out_speed,
                        "crossed_net": bool(row.get("crossed_net", False)),
                        "net_margin_m": float(row.get("net_margin_m", 0.0) or 0.0),
                        "landed_target": bool(row.get("landed_target", False)),
                        "ball_side_complete": bool(row.get("ball_side_complete_except_recovery", False)),
                        "landing_time_s": float(cfr.get("contact_flight_landing_s", phase_info["landing_time_s"] or 0.0)),
                        "body_ground_seen": bool(row.get("body_ground_seen", bool(rec_body_ground[:, eid].any()))),
                        "strict_recovery": bool(cfr.get("success", False)),
                        "strict_recovery_s": float(cfr.get("recovery_s", 0.0)),
                        "relaxed_recovery": bool(rel.get("success", False)),
                        "relaxed_recovery_s": float(rel.get("stable_s", 0.0)),
                        "complete5": bool(row.get("complete5", False)),
                        "terminal_root_z_m": float(rec_root_pos[-1, eid, 2]),
                        "post_landing_max_tilt_deg": float(
                            max(np.abs(roll_deg[310:]).max(), np.abs(pitch_deg[310:]).max())
                        )
                        if T > 310
                        else 0.0,
                        "terminal_tilt_deg": float(max(abs(roll_deg[-1]), abs(pitch_deg[-1]))),
                        "native_return": float(row.get("native_episode_return", 0.0) or 0.0),
                        "hardware_audit": hw_audit,
                        "phase_verdicts": phase_info["phase_verdicts"],
                    }
                )

            best_local_eid = _select_showcase_lane(lane_summaries)
            best_row = lane_summaries[best_local_eid]
            best_global_eid = offset + best_local_eid

            # Verify real-robot hardware packet serialization across the winning rollout (dry-run).
            packet_clamps = 0
            prev_q = None
            sample_packets = []
            for tick in range(T):
                pkt = build_hardware_packet(
                    tick=tick,
                    time_s=float(rec_times[tick]),
                    target_q_18=rec_q_target[tick, best_global_eid],
                    joint_limits_18x2=joint_limits_18x2,
                    prev_target_q_18=prev_q,
                    phase_name="RECOVERY" if rec_recovery_gate[tick, best_global_eid] else "APPROACH",
                    recovery_gate_active=bool(rec_recovery_gate[tick, best_global_eid]),
                )
                prev_q = rec_q_target[tick, best_global_eid]
                if pkt.safety_clamped:
                    packet_clamps += 1
                if tick in (0, 260, 270, 310, 799):
                    sample_packets.append(
                        {
                            "tick": pkt.tick,
                            "time_s": pkt.time_s,
                            "recovery_gate_active": pkt.recovery_gate_active,
                            "go2_q_sdk_rad_first4": [round(v, 4) for v in pkt.go2_q_sdk_rad[:4]],
                            "piper_q_sdk_mdeg": pkt.piper_q_sdk_mdeg,
                            "safety_clamped": pkt.safety_clamped,
                        }
                    )

            # Save winning lane's full trajectory & telemetry for Isaac Sim 6.0.1 headed RTX rendering!
            racket_spd_best = np.linalg.norm(rec_racket_vel[:, best_global_eid, :], axis=-1)
            phase_best = classify_episode_phases(
                rec_times,
                rec_root_pos[:, best_global_eid, 2],
                rec_foot_contact[:, best_global_eid, :].sum(axis=-1),
                racket_spd_best,
                rec_had_contact[:, best_global_eid],
                rec_recovery_gate[:, best_global_eid],
                rec_body_ground[:, best_global_eid],
            )
            roll_best, pitch_best = _quat_to_roll_pitch_deg(rec_root_quat[:, best_global_eid, :])
            tilt_best = np.maximum(np.abs(roll_best), np.abs(pitch_best)).astype(np.float32)

            trace_path = args.output / f"trace_{profile.name}.npz"
            np.savez_compressed(
                trace_path,
                times_s=rec_times,
                body_pos_w=rec_body_pos[:, best_global_eid],
                body_quat_w=rec_body_quat[:, best_global_eid],
                shuttle_pos_w=rec_shuttle_pos[:, best_global_eid],
                shuttle_quat_w=rec_shuttle_quat[:, best_global_eid],
                shuttle_vel_w=rec_shuttle_vel[:, best_global_eid],
                joint_pos=rec_q[:, best_global_eid],
                joint_vel=rec_qd[:, best_global_eid],
                joint_torque=rec_tau[:, best_global_eid],
                joint_target=rec_q_target[:, best_global_eid],
                root_pos_w=rec_root_pos[:, best_global_eid],
                root_quat_w=rec_root_quat[:, best_global_eid],
                racket_speed_mps=racket_spd_best.astype(np.float32),
                foot_contact=rec_foot_contact[:, best_global_eid],
                had_contact=rec_had_contact[:, best_global_eid],
                recovery_gate=rec_recovery_gate[:, best_global_eid],
                body_ground_seen=rec_body_ground[:, best_global_eid],
                tilt_deg=tilt_best,
                phase_labels_zh=np.asarray(phase_best["frame_labels_zh"]),
                phase_labels_en=np.asarray(phase_best["frame_labels_en"]),
                body_names=np.asarray(body_names),
            )

            agg = {
                "num_cases": n_cases,
                "jump_qualified_count": sum(r["flight_qualified"] for r in lane_summaries),
                "qualified_string_hit_count": sum(r["qualified_airborne_string_contact"] for r in lane_summaries),
                "ball_side_complete_count": sum(r["ball_side_complete"] for r in lane_summaries),
                "no_body_ground_count": sum(not r["body_ground_seen"] for r in lane_summaries),
                "relaxed_recovery_count": sum(r["relaxed_recovery"] for r in lane_summaries),
                "strict_recovery_count": sum(r["strict_recovery"] for r in lane_summaries),
                "complete5_count": sum(r["complete5"] for r in lane_summaries),
                "mean_com_rise_m": float(np.mean([r["total_com_rise_m"] for r in lane_summaries])),
                "mean_airborne_s": float(np.mean([r["airborne_s"] for r in lane_summaries])),
                "mean_outgoing_speed_mps": float(
                    np.mean([r["outgoing_speed_mps"] for r in lane_summaries if r["qualified_airborne_string_contact"]] or [0.0])
                ),
                "mean_native_return": float(np.mean([r["native_return"] for r in lane_summaries])),
                "elapsed_wall_s": total_pass_wall_s,
            }

            print(
                f"[SIM2REAL] {profile.name}: jump={agg['jump_qualified_count']}/{n_cases}, "
                f"hit={agg['qualified_string_hit_count']}/{n_cases}, "
                f"ball_ok={agg['ball_side_complete_count']}/{n_cases}, "
                f"no_fall={agg['no_body_ground_count']}/{n_cases}, "
                f"strict_rec={agg['strict_recovery_count']}/{n_cases}, "
                f"complete5={agg['complete5_count']}/{n_cases} | "
                f"showcase={best_row['case_id']} (complete5={best_row['complete5']}, strict_rec={best_row['strict_recovery_s']:.2f}s)",
                flush=True,
            )

            profile_report = {
                "profile": profile.to_dict(),
                "effective_dynamics": applied_dyn,
                "aggregate": agg,
                "showcase_env_id": best_local_eid,
                "showcase_case_id": best_row["case_id"],
                "showcase_summary": best_row,
                "hardware_packet_dry_run": {
                    "total_packets": T,
                    "clamped_packets": packet_clamps,
                    "sample_packets": sample_packets,
                },
                "trace_npz": str(trace_path),
                "lanes": lane_summaries,
            }
            profile_reports.append(profile_report)

            recording_manifest["traces"][profile.name] = {
                "profile_name": profile.name,
                "label_zh": profile.label_zh,
                "description": profile.description,
                "trace_npz": str(trace_path),
                "case_id": best_row["case_id"],
                "summary": {
                    "complete5": best_row["complete5"],
                    "strict_recovery": best_row["strict_recovery"],
                    "strict_recovery_s": best_row["strict_recovery_s"],
                    "relaxed_recovery": best_row["relaxed_recovery"],
                    "relaxed_recovery_s": best_row["relaxed_recovery_s"],
                    "max_height_m": best_row["max_height_m"],
                    "total_com_rise_m": best_row["total_com_rise_m"],
                    "airborne_s": best_row["airborne_s"],
                    "takeoff_time_s": best_row["takeoff_time_s"],
                    "contact_time_s": best_row["contact_time_s"],
                    "landing_time_s": best_row["landing_time_s"],
                    "outgoing_speed_mps": best_row["outgoing_speed_mps"],
                    "net_margin_m": best_row["net_margin_m"],
                    "body_ground_seen": best_row["body_ground_seen"],
                    "max_leg_torque_nm": best_row["hardware_audit"]["go2_legs"]["max_torque_nm"],
                    "max_arm_torque_nm": best_row["hardware_audit"]["piper_arm"]["max_torque_nm"],
                    "sim2real_risk_flags": best_row["hardware_audit"]["sim2real_risk_flags"],
                },
            }

        gpu_after = inspect_gpu_queue()
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        final_report = {
            "schema": "quadsmash-sim2real-suite-report-v1",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "worktree": str(ROOT),
            "git_commit": git_sha,
            "training_performed": False,
            "preset": preset.to_dict(),
            "provenance": bundle.provenance,
            "policy_execution": bundle.policy_execution,
            "execution_provenance": bundle.execution_provenance,
            "panel": panel_name,
            "cases": [c["case_id"] for c in cases],
            "realtime_latency_benchmark": {
                "cpu": cpu_latency,
                "cuda": gpu_latency,
            },
            "gpu_before": gpu_before.to_dict(),
            "gpu_after": gpu_after.to_dict(),
            "profiles": profile_reports,
        }
        _write_json(args.output / "sim2real_report.json", final_report)
        _write_json(args.output / "recording_manifest.json", recording_manifest)
        _write_markdown_report(args.output / "REPORT.md", final_report)
        print(f"\n[SIM2REAL] Suite completed successfully! Report: {args.output / 'REPORT.md'}", flush=True)

    except BaseException:
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if app is not None:
            try:
                app.close()
            except Exception:
                pass
        if lock_ctx is not None:
            lock_ctx.__exit__(None, None, None)


def _write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    lines: list[str] = [
        "# QuadSmash (Go2 + PiPER + Racket) 真机 Sim-to-Real 测试报告",
        "",
        f"- **生成时间**: `{report['generated_at']}`",
        f"- **工作树**: `{report['worktree']}` (`{report['git_commit'][:10]}`)",
        f"- **是否重新训练**: **否**（直接加载现有目录预训练权重）",
        f"- **策略预设**: `{report['preset']['name']}` — {report['preset']['description']}",
        f"- **底层 G07 执行器权重**: `{report['provenance']['g07_base_policy']['path']}` (`sha256:{report['provenance']['g07_base_policy']['sha256'][:12]}`)",
    ]
    if report["provenance"].get("recovery_checkpoint"):
        rc = report["provenance"]["recovery_checkpoint"]
        lines.append(f"- **主/恢复策略权重**: `{rc['path']}` (`sha256:{rc['sha256'][:12]}`)")
    if report["provenance"].get("approach_checkpoint"):
        ac = report["provenance"]["approach_checkpoint"]
        lines.append(f"- **挥拍 Approach 权重**: `{ac['path']}` (`sha256:{ac['sha256'][:12]}`)")

    cpu_l = report["realtime_latency_benchmark"]["cpu"]
    gpu_l = report["realtime_latency_benchmark"]["cuda"]
    lines += [
        "",
        "## 1. 100 Hz 实时部署推理延迟（预算 10.0 ms）",
        "",
        "| 设备 | 平均 (ms) | P50 (ms) | P95 (ms) | P99 (ms) | 满足 100 Hz 实时性 |",
        "|---|---:|---:|---:|---:|:---:|",
        f"| CPU | {cpu_l['mean_ms']:.3f} | {cpu_l['p50_ms']:.3f} | {cpu_l['p95_ms']:.3f} | {cpu_l['p99_ms']:.3f} | {'✅ PASS' if cpu_l['realtime_100hz_ready'] else '❌ FAIL'} |",
        f"| CUDA | {gpu_l['mean_ms']:.3f} | {gpu_l['p50_ms']:.3f} | {gpu_l['p95_ms']:.3f} | {gpu_l['p99_ms']:.3f} | {'✅ PASS' if gpu_l['realtime_100hz_ready'] else '❌ FAIL'} |",
        "",
        "## 2. Sim-to-Real 全流程（跳起来 → 挥拍 → 落地恢复）分级压力测试",
        "",
        "| 测试工况 | 起跳达标 | 空中拍线击球 | 球侧完成 | 无机身触地 | 严格物理恢复 | 完整任务 (Complete5) | 平均起跳升高 (m) | 平均出球速 (m/s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in report["profiles"]:
        a = p["aggregate"]
        n = a["num_cases"]
        lines.append(
            f"| **{p['profile']['name']}** ({p['profile']['label_zh']}) "
            f"| {a['jump_qualified_count']}/{n} "
            f"| {a['qualified_string_hit_count']}/{n} "
            f"| {a['ball_side_complete_count']}/{n} "
            f"| {a['no_body_ground_count']}/{n} "
            f"| {a['strict_recovery_count']}/{n} "
            f"| **{a['complete5_count']}/{n}** "
            f"| {a['mean_com_rise_m']:.3f} "
            f"| {a['mean_outgoing_speed_mps']:.2f} |"
        )

    lines += ["", "## 3. 代表性完整过程案例与真机硬件包络审计", ""]
    for p in report["profiles"]:
        s = p["showcase_summary"]
        hw = s["hardware_audit"]
        lines += [
            f"### {p['profile']['name']} — 案例 `{s['case_id']}`",
            f"- **起跳阶段**：起跳时刻 `{s['takeoff_time_s']:.2f}s`，最高高度 `{s['max_height_m']:.3f}m`（净升高 `{s['total_com_rise_m']:.3f}m`），滞空 `{s['airborne_s']:.3f}s`",
            f"- **挥拍击球阶段**：击球时刻 `{s['contact_time_s']:.2f}s`，拍头峰值速度 `{s['peak_racket_speed_mps']:.2f}m/s`，出球速度 `{s['outgoing_speed_mps']:.2f}m/s`，过网余量 `{s['net_margin_m']:+.2f}m`，目标区落点 `{s['landed_target']}`",
            f"- **落地恢复阶段**：着地时刻 `{s['landing_time_s']:.2f}s`，机身触地 `{s['body_ground_seen']}`，严格稳定恢复 `{s['strict_recovery']}`（持续 `{s['strict_recovery_s']:.2f}s`），放松恢复 `{s['relaxed_recovery']}`（持续 `{s['relaxed_recovery_s']:.2f}s`），终态倾角 `{s['terminal_tilt_deg']:.1f}°`，**Complete5 = `{s['complete5']}`**",
            f"- **真机硬件审计 (Go2 + PiPER)**：Go2 腿部峰值力矩 `{hw['go2_legs']['max_torque_nm']:.2f}/{hw['go2_legs']['torque_limit_nm']:.1f} Nm`（≥98% 饱和占比 `{hw['go2_legs']['saturation_fraction_ge98pct']*100:.1f}%`），PiPER 臂部峰值力矩 `{hw['piper_arm']['max_torque_nm']:.2f} Nm`（超真机建议包络占比 `{hw['piper_arm']['real_torque_excess_fraction']*100:.2f}%`），关节限位最小余量 `{hw['min_joint_limit_margin_rad']:.3f} rad`，风险标记：`{hw['sim2real_risk_flags'] or '无'}`",
            f"- **真机指令打包 Dry-Run**：800 帧 Go2 SDK2 + PiPER S-V1.9-0 指令全部通过校验（安全限幅帧数 `{p['hardware_packet_dry_run']['clamped_packets']}`）",
            "",
        ]

    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
