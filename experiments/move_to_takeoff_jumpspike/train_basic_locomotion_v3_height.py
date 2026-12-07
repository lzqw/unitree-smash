#!/usr/bin/env python3
"""Train Entry-State-Conditioned Omnidirectional Basic Locomotion Actor (v3) for Go2 + PiPER + Racket.

Warm-starts from the verified 100%-arrival 50D ``loco_ppo_v2_polish`` actor and
extends input to 51D by adding a smooth ``crouch_mode in [0.0, 1.0]`` feature:
  - ``crouch_mode = 0.0`` (high stance, z ~ 0.305 m, 55% of commands):
    Preserves crisp 100%-arrival omnidirectional small-range movement (forward,
    backward, lateral strafe, diagonals, ±yaw rotation, static stand) around
    ``default_q``.
  - ``crouch_mode = 1.0`` (pre-takeoff crouch run-in, z ~ 0.215 m, 45% of commands):
    Smoothly shifts the joint action center from ``default_q`` to the measured
    wide-splayed pre-takeoff stance ``Q_ENTRY_200_SYM`` (extracted from the
    frozen V33d champion at t=2.00s) while gliding forward at vx in [0.20, 0.36] m/s
    with pre-jump ready arm posture and ZERO body-ground contact.
  - Smooth mid-episode ``0.0 -> 1.0`` ramps (over 0.45 s) are explicitly trained
    so the transition from omnidirectional approach (Subphase 0A) into crouch
    run-in (Subphase 0B) is rock-solid and seamlessly delivers the robot into
    the verified t=2.00s robustness basin of the 100% frozen V33d jump-spike
    policy (completely bypassing G07's fragile 2.0s blind walk!).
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
for p in (str(HERE), str(REC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

# Measured wide-splayed pre-takeoff crouch stance of frozen V33d at t=2.00s
# (slightly symmetrized front thighs for clean symmetric forward trotting at z~0.215m)
Q_ENTRY_200_SYM = (
    0.450, -0.340,  0.350, -0.300,   # FL, FR, RL, RR hips (wide stable stance)
    1.120,  1.050,  1.460,  1.440,   # FL, FR, RL, RR thighs
    -1.920, -1.960, -1.760, -1.680,  # FL, FR, RL, RR calves
)
Q_ENTRY_200_EXACT = (
    0.546, -0.357,  0.356, -0.299,
    1.307,  0.652,  1.511,  1.474,
    -1.883, -2.024, -1.776, -1.635,
)


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from basic_locomotion_policy import DEFAULT_NEUTRAL_ARM_RAD, PREJUMP_READY_ARM_RAD
    from train_basic_locomotion_ppo import build_locomotion_actor_critic_classes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmstart-50d", type=Path, default=None)
    parser.add_argument("--resume-51d", type=Path, default=None)
    parser.add_argument("--g07-execution-root", type=Path, default=DEFAULT_G07_EXECUTION_ROOT)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=220)
    parser.add_argument("--steps-per-iter", type=int, default=24)
    parser.add_argument("--physics-dt", type=float, default=0.002)
    parser.add_argument("--control-dt", type=float, default=0.02)
    parser.add_argument("--action-scale", type=float, default=0.30)
    parser.add_argument("--gait-freq-hz", type=float, default=2.2)
    parser.add_argument("--lr", type=float, default=4.5e-4)
    parser.add_argument("--ent-coef", type=float, default=0.0004)
    parser.add_argument("--seed", type=int, default=882072)
    parser.add_argument("--physics-device", default="cuda:0")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app_launcher = AppLauncher(args)
    _ = app_launcher.app

    import torch
    from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi
    from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset, load_racket
    from quadsmash.tasks.stand.jump_env import JumpEnv, JumpEnvCfg
    from quadsmash.tasks.stand.observation_contract import inverse_rotate

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    exec_root = args.g07_execution_root.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)
    racket = load_racket()

    cfg = JumpEnvCfg()
    cfg.robot.spawn.usd_path = str(exec_root / racket["output_asset"])
    cfg = apply_neutral_arm_reset(cfg)
    cfg.scene.num_envs = int(args.num_envs)
    cfg.scene.env_spacing = 0.0
    cfg.ground_size_m = (128.0, 128.0, 0.1)
    cfg.sim.device = args.physics_device
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = int(round(args.control_dt / args.physics_dt))
    cfg.sim.render_interval = cfg.decimation
    cfg.episode_length_s = 10.0
    cfg.event_goal_enabled = False
    cfg.seed = args.seed

    neutral_arm_t = torch.tensor(DEFAULT_NEUTRAL_ARM_RAD, dtype=torch.float32, device=args.physics_device)
    prejump_arm_t = torch.tensor(PREJUMP_READY_ARM_RAD, dtype=torch.float32, device=args.physics_device)
    q_entry_ref_t = torch.tensor(Q_ENTRY_200_EXACT, dtype=torch.float32, device=args.physics_device)
    # Exact projected gravity at t=2.00s (roll=-2.7 deg, pitch=+2.3 deg -> g_b=[+0.040, +0.047, -0.998])
    g_entry_ref_xy = torch.tensor([0.040, 0.047], dtype=torch.float32, device=args.physics_device)
    obs_dim = 51

    class EntryCondLocomotionTrainEnv(JumpEnv):
        def __init__(self, env_cfg):
            self._loco_ready = False
            super().__init__(env_cfg)
            n, dev = self.num_envs, self.device
            self.final_observation = torch.zeros((n, obs_dim), device=dev)
            self.default_q18 = self.robot.data.default_joint_pos[0, self.joint_ids].clone()
            self.limits18 = self.robot.data.joint_pos_limits[0, self.joint_ids].clone()
            self.action_scale = float(args.action_scale)
            self.gait_freq_hz = float(args.gait_freq_hz)
            self.vel_cmd = torch.zeros((n, 3), device=dev)
            self.target_mode = torch.zeros(n, device=dev)    # 0.0 = high stance, 1.0 = crouch run-in
            self.crouch_mode = torch.zeros(n, device=dev)    # smoothly slewed toward target_mode
            self.target_z = torch.full((n,), 0.305, device=dev)
            self.cmd_timer = torch.zeros(n, device=dev)
            self.gait_phase = torch.zeros(n, device=dev)
            self.arm_target_6 = neutral_arm_t[None].repeat(n, 1)
            self.prev_act12 = torch.zeros((n, 12), device=dev)
            self.prev_prev_act12 = torch.zeros((n, 12), device=dev)
            self.body_contact_now = torch.zeros(n, dtype=torch.bool, device=dev)
            self.foot_ids_ordered, self.foot_names_ordered = self.robot.find_bodies(
                ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
            )
            sensor_names = list(self.feet_contact.body_names)
            self.sensor_foot_perm = torch.tensor(
                [sensor_names.index(nm) for nm in self.foot_names_ordered],
                dtype=torch.long, device=dev,
            )
            self._loco_ready = True
            self._sample_commands(torch.arange(n, device=dev), is_reset=True)

        def _sample_commands(self, ids: torch.Tensor, *, is_reset: bool = False) -> None:
            k = ids.numel()
            if k == 0:
                return
            dev = self.device
            u_mode = torch.rand(k, device=dev)
            # On reset, 30% start ramping to crouch immediately; on mid-episode resample, 50% enter crouch run-in!
            crouch_prob = 0.30 if is_reset else 0.50
            crouch_m = u_mode < crouch_prob

            # High-stance omnidirectional commands (preserves v2_polish 100% SE(2) accuracy!)
            vx_hi = torch.empty(k, device=dev).uniform_(-0.65, 0.85)
            vy_hi = torch.empty(k, device=dev).uniform_(-0.55, 0.55)
            wz_hi = torch.empty(k, device=dev).uniform_(-0.90, 0.90)
            u = torch.rand(k, device=dev)
            zero_m = u < 0.14
            pure_x = (u >= 0.14) & (u < 0.36)
            pure_y = (u >= 0.36) & (u < 0.58)
            pure_w = (u >= 0.58) & (u < 0.68)
            vx_hi = torch.where(zero_m | pure_y | pure_w, torch.zeros_like(vx_hi), vx_hi)
            vy_hi = torch.where(zero_m | pure_x | pure_w, torch.zeros_like(vy_hi), vy_hi)
            wz_hi = torch.where(zero_m | pure_x | pure_y, torch.zeros_like(wz_hi), wz_hi)

            # Crouch run-in commands (exact t=2.00s pre-takeoff glide!)
            vx_lo = torch.empty(k, device=dev).uniform_(0.20, 0.36)
            vy_lo = torch.empty(k, device=dev).uniform_(-0.12, 0.12)
            wz_lo = torch.empty(k, device=dev).uniform_(-0.30, 0.30)

            self.vel_cmd[ids, 0] = torch.where(crouch_m, vx_lo, vx_hi)
            self.vel_cmd[ids, 1] = torch.where(crouch_m, vy_lo, vy_hi)
            self.vel_cmd[ids, 2] = torch.where(crouch_m, wz_lo, wz_hi)
            self.target_mode[ids] = crouch_m.float()
            self.cmd_timer[ids] = torch.empty(k, device=dev).uniform_(1.8, 3.2)

            # Prejump arm during crouch run-in; mixed neutral/prejump during high stance
            ua = torch.rand(k, device=dev)
            alpha_hi = torch.where(ua < 0.65, torch.zeros(k, device=dev), torch.ones(k, device=dev))
            alpha = torch.where(crouch_m, torch.ones(k, device=dev), alpha_hi)
            self.arm_target_6[ids] = torch.lerp(
                neutral_arm_t[None].expand(k, -1),
                prejump_arm_t[None].expand(k, -1),
                alpha[:, None],
            )

        def _pre_physics_step(self, actions_12: torch.Tensor):
            act = actions_12.clamp(-4.0, 4.0)
            self.prev_prev_act12.copy_(self.prev_act12)
            self.prev_act12.copy_(act)

            self.cmd_timer -= self.step_dt
            resample_ids = torch.where(self.cmd_timer <= 0.0)[0]
            if resample_ids.numel():
                self._sample_commands(resample_ids, is_reset=False)

            # Smooth 0.45 s ramp between high stance (0.0) and crouch run-in (1.0)
            max_dm = self.step_dt / 0.45
            self.crouch_mode = (
                self.crouch_mode + (self.target_mode - self.crouch_mode).clamp(-max_dm, max_dm)
            ).clamp(0.0, 1.0)
            self.target_z = 0.305 - 0.100 * self.crouch_mode  # 0.305 m -> 0.205 m!

            moving = self.vel_cmd.norm(dim=-1) >= 0.03
            self.gait_phase = torch.where(
                moving,
                (self.gait_phase + 2.0 * math.pi * self.gait_freq_hz * self.step_dt) % (2.0 * math.pi),
                torch.zeros_like(self.gait_phase),
            )

            self.targets.copy_(self.robot.data.default_joint_pos)
            # Blend joint action center from default_q (mode=0) to EXACT t=2.00s pre-takeoff stance (mode=1)!
            q_center = torch.lerp(
                self.default_q18[:12][None].expand(self.num_envs, -1),
                q_entry_ref_t[None].expand(self.num_envs, -1),
                self.crouch_mode[:, None],
            )
            leg_targets = q_center + self.action_scale * act
            self.targets[:, self.joint_ids[:12]] = leg_targets.clamp(
                self.limits18[:12, 0], self.limits18[:12, 1]
            )
            cur_arm = self.robot.data.joint_pos[:, self.joint_ids[12:]]
            arm_step = (self.arm_target_6 - cur_arm).clamp(-5.0 * self.step_dt, 5.0 * self.step_dt)
            self.targets[:, self.joint_ids[12:]] = (cur_arm + arm_step).clamp(
                self.limits18[12:, 0], self.limits18[12:, 1]
            )

        def _apply_action(self):
            self.robot.set_joint_position_target(self.targets)
            force = self.feet_contact.data.net_forces_w.norm(dim=-1)
            self.observed_foot_contact.copy_(force[:, self.sensor_foot_perm] > 1.0)

        def _get_observations(self):
            d = self.robot.data
            q = d.root_link_quat_w
            omega = d.root_com_ang_vel_w
            vel_w = d.root_com_lin_vel_w - torch.linalg.cross(
                omega, inverse_rotate(torch.cat((q[:, :1], -q[:, 1:]), -1), d.body_com_pos_b[:, 0])
            )
            v_b = inverse_rotate(q, vel_w)
            w_b = inverse_rotate(q, omega)
            g_b = d.projected_gravity_b
            leg_q_off = (d.joint_pos - d.default_joint_pos)[:, self.joint_ids[:12]]
            leg_qd = d.joint_vel[:, self.joint_ids[:12]]
            phase_sc = torch.stack((torch.sin(self.gait_phase), torch.cos(self.gait_phase)), dim=-1)
            mode_feat = self.crouch_mode[:, None]  # 0.0 = normal high stance, 1.0 = crouch run-in
            obs_51 = torch.cat(
                (v_b, w_b, g_b, self.vel_cmd, leg_q_off, leg_qd, self.prev_act12, phase_sc, mode_feat), dim=-1
            )
            return {"policy": torch.nan_to_num(obs_51, nan=0.0, posinf=10.0, neginf=-10.0)}

        def _get_dones(self):
            d = self.robot.data
            roll, pitch, _ = euler_xyz_from_quat(d.root_quat_w)
            roll = wrap_to_pi(roll)
            pitch = wrap_to_pi(pitch)
            body_force = sum(s.data.force_matrix_w.norm(dim=-1).sum((1, 2)) for s in self.ground_sensors)
            self.body_contact_now = body_force > 1.0
            bad_pose = (
                (d.root_pos_w[:, 2] < 0.145)
                | (roll.abs() > math.radians(45.0))
                | (pitch.abs() > math.radians(45.0))
                | self.body_contact_now
                | (~torch.isfinite(d.root_state_w).all(dim=-1))
                | (~torch.isfinite(d.joint_pos).all(dim=-1))
            )
            timeout = self.episode_length_buf >= self.max_episode_length
            return bad_pose, timeout

        def _get_rewards(self):
            d = self.robot.data
            q = d.root_link_quat_w
            omega = d.root_com_ang_vel_w
            v_b = inverse_rotate(q, d.root_com_lin_vel_w)
            w_b = inverse_rotate(q, omega)
            g_b = d.projected_gravity_b
            leg_q = d.joint_pos[:, self.joint_ids[:12]]
            leg_q_off = leg_q - self.default_q18[:12][None]
            leg_qd = d.joint_vel[:, self.joint_ids[:12]]
            tau_leg = d.applied_torque[:, self.joint_ids[:12]]

            lin_err2 = (v_b[:, :2] - self.vel_cmd[:, :2]).square().sum(dim=-1)
            ang_err2 = (w_b[:, 2] - self.vel_cmd[:, 2]).square()
            m_crouch = self.crouch_mode
            lin_l2_w = 5.0 + 15.0 * m_crouch  # strong velocity tracking in both high stance & crouch glide!
            r_lin = 5.5 * torch.exp(-lin_err2 / 0.20) + 3.5 * torch.exp(-lin_err2 / 0.025) - lin_l2_w * lin_err2
            r_ang = 2.8 * torch.exp(-ang_err2 / 0.20) + 1.4 * torch.exp(-ang_err2 / 0.030) - 1.2 * ang_err2

            cmd_norm = self.vel_cmd.norm(dim=-1)
            is_zero = (cmd_norm < 0.03).float()
            is_moving = (cmd_norm >= 0.03).float()

            s_phi = torch.sin(self.gait_phase)
            desired_contact = torch.stack((s_phi <= 0.0, s_phi > 0.0, s_phi > 0.0, s_phi <= 0.0), dim=-1)
            contact = self.observed_foot_contact
            # High-stance uses crisp diagonal trotting; crouch run-in uses calm 4-foot-contact low glide!
            hi_weight = (1.0 - m_crouch).clamp(0.0, 1.0)
            r_gait = 1.1 * hi_weight * is_moving * (contact == desired_contact).float().mean(dim=-1)

            foot_z = d.body_pos_w[:, self.foot_ids_ordered, 2]
            swing_mask = (~desired_contact).float()
            r_clear = 2.0 * hi_weight * is_moving * (swing_mask * (foot_z - 0.020).clamp(0.0, 0.050)).sum(dim=-1)

            r_still = 1.5 * is_zero * torch.exp(
                -v_b[:, :2].square().sum(dim=-1) / 0.008 - w_b[:, 2].square() / 0.015
            )
            r_stand_pose = -0.60 * is_zero * leg_q_off.square().sum(dim=-1)
            r_stand_vel = -0.04 * is_zero * leg_qd.square().sum(dim=-1)
            r_stand_feet = 0.6 * is_zero * contact.float().mean(dim=-1)

            # Strong height + EXACT t=2.00s pre-takeoff pose/velocity/contact matching!
            root_z = d.root_pos_w[:, 2]
            z_err = root_z - self.target_z
            r_height = (
                4.5 * torch.exp(-(z_err / 0.050).square())
                + 3.0 * torch.exp(-(z_err / 0.018).square())
                - 25.0 * z_err.abs()
            )
            q_entry_err2 = (leg_q - q_entry_ref_t[None]).square().mean(dim=-1)
            # Velocity-gated pose & contact bonuses: you ONLY get the entry-pose bonus while moving at vx_cmd!
            vel_gate = torch.exp(-lin_err2 / 0.015) * torch.exp(-ang_err2 / 0.04)
            r_entry_q = m_crouch * (
                vel_gate * (9.0 * torch.exp(-q_entry_err2 / 0.08) + 4.5 * torch.exp(-q_entry_err2 / 0.020))
                - 10.0 * q_entry_err2
            )
            # Hinge qd penalty: zero penalty for normal 0..1.5 rad/s crouch stepping, penalizes violent >1.5 rad/s flailing
            r_entry_qd = -0.15 * m_crouch * (leg_qd.abs() - 1.5).clamp_min(0.0).square().mean(dim=-1)
            r_entry_fc = 2.2 * m_crouch * vel_gate * contact.float().mean(dim=-1)
            # In high stance, keep hip deviation small; in crouch mode, match Q_ENTRY_200_EXACT!
            r_hip = -0.06 * hi_weight * leg_q_off[:, :4].square().sum(dim=-1)

            g_target_xy = m_crouch[:, None] * g_entry_ref_xy[None, :]
            r_flat = -4.0 * (g_b[:, :2] - g_target_xy).square().sum(dim=-1)
            r_vz = -1.5 * v_b[:, 2].square()
            r_ang_xy = -0.08 * w_b[:, :2].square().sum(dim=-1)

            r_act_rate = -0.015 * (self.prev_act12 - self.prev_prev_act12).square().sum(dim=-1)
            r_dof_vel = -0.0002 * leg_qd.square().sum(dim=-1)
            r_torque = -0.00002 * tau_leg.square().sum(dim=-1)

            terminated_now = self.reset_terminated.float()
            r_term = -10.0 * terminated_now

            total = (
                (r_lin + r_ang + r_gait + r_clear
                 + r_still + r_stand_pose + r_stand_vel + r_stand_feet
                 + r_height + r_entry_q + r_entry_qd + r_entry_fc + r_flat + r_vz + r_ang_xy
                 + r_act_rate + r_hip + r_dof_vel + r_torque)
                * self.step_dt
                + r_term
            )
            mv_hi = (cmd_norm >= 0.03) & (self.crouch_mode < 0.1)
            cr_full = self.crouch_mode > 0.9
            self._last_metrics = {
                "lin_hi_err": float(lin_err2[mv_hi].sqrt().mean().item()) if bool(mv_hi.any()) else 0.0,
                "lin_cr_err": float(lin_err2[cr_full].sqrt().mean().item()) if bool(cr_full.any()) else 0.0,
                "vx_cr": float(v_b[cr_full, 0].mean().item()) if bool(cr_full.any()) else 0.0,
                "ang_err": float(ang_err2.sqrt().mean().item()),
                "z_hi_cm": float(root_z[self.crouch_mode < 0.1].mean().item() * 100.0) if bool((self.crouch_mode < 0.1).any()) else 0.0,
                "z_cr_cm": float(root_z[cr_full].mean().item() * 100.0) if bool(cr_full.any()) else 0.0,
                "q_cr_rmse": float(q_entry_err2[cr_full].sqrt().mean().item()) if bool(cr_full.any()) else 0.0,
                "qd_cr_rms": float(leg_qd[cr_full].square().mean(dim=-1).sqrt().mean().item()) if bool(cr_full.any()) else 0.0,
                "fc_cr": float(contact[cr_full].float().sum(dim=-1).mean().item()) if bool(cr_full.any()) else 0.0,
                "tilt_deg": float(torch.rad2deg(g_b[:, :2].norm(dim=-1).clamp(max=1.0).asin()).mean().item()),
                "term_rate": float(terminated_now.mean().item()),
            }
            return torch.nan_to_num(total, nan=-10.0, posinf=10.0, neginf=-10.0)

        @torch.inference_mode()
        def _reset_idx(self, env_ids: torch.Tensor):
            if env_ids.numel() == 0:
                return
            super()._reset_idx(env_ids)
            if not self._loco_ready:
                return
            k = env_ids.numel()
            dev = self.device
            root = self.robot.data.default_root_state[env_ids].clone()
            root[:, :3] += self.scene.env_origins[env_ids]
            yaw = torch.empty(k, device=dev).uniform_(-math.pi, math.pi)
            root[:, 3:7] = torch.stack(
                (torch.cos(yaw * 0.5), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw * 0.5)),
                dim=-1,
            )
            self.robot.write_root_state_to_sim(root, env_ids=env_ids)
            q = self.robot.data.default_joint_pos[env_ids].clone()
            qd = torch.zeros_like(q)
            q[:, self.joint_ids[:12]] += torch.empty((k, 12), device=dev).uniform_(-0.05, 0.05)
            self._sample_commands(env_ids, is_reset=True)
            self.crouch_mode[env_ids] = 0.0  # ALWAYS start from high stance and ramp smoothly!
            q[:, self.joint_ids[12:]] = self.arm_target_6[env_ids]
            limits = self.robot.data.joint_pos_limits[env_ids]
            q.clamp_(min=limits[..., 0], max=limits[..., 1])
            self.robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)
            self.gait_phase[env_ids] = torch.empty(k, device=dev).uniform_(0.0, 2.0 * math.pi)
            self.prev_act12[env_ids] = 0.0
            self.prev_prev_act12[env_ids] = 0.0
            self.body_contact_now[env_ids] = False

    env = EntryCondLocomotionTrainEnv(cfg)
    device = env.device
    LoadedGo2LocomotionActor, LocomotionCritic = build_locomotion_actor_critic_classes()
    actor = LoadedGo2LocomotionActor(obs_dim, 12, action_scale=args.action_scale).to(device)
    critic = LocomotionCritic(obs_dim).to(device)

    if args.resume_51d is not None:
        ws = torch.load(args.resume_51d, map_location=device, weights_only=False)
        actor.load_state_dict(ws["actor_state_dict"], strict=True)
        with torch.no_grad():
            actor.log_std.clamp_(min=-1.20, max=-0.95)
        print(f"[LOCO PPO v3 ENTRY] Resumed 51D from {args.resume_51d}", flush=True)
    elif args.warmstart_50d is not None:
        ws = torch.load(args.warmstart_50d, map_location=device, weights_only=False)
        sd_old = ws["actor_state_dict"]
        with torch.no_grad():
            actor.obs_norm.mean[:50].copy_(sd_old["obs_norm.mean"])
            actor.obs_norm.var[:50].copy_(sd_old["obs_norm.var"])
            actor.obs_norm.mean[50] = 0.35
            actor.obs_norm.var[50] = 0.25
            actor.obs_norm.count.copy_(sd_old["obs_norm.count"])
            actor.net[0].weight[:, :50].copy_(sd_old["net.0.weight"])
            # Small random init on dim 50 so gradient flows immediately!
            actor.net[0].weight[:, 50].normal_(0.0, 0.04)
            actor.net[0].bias.copy_(sd_old["net.0.bias"])
            for kname in ("net.2.weight", "net.2.bias", "net.4.weight", "net.4.bias", "net.6.weight", "net.6.bias"):
                actor.state_dict()[kname].copy_(sd_old[kname])
            actor.log_std.fill_(-1.05)  # std ~ 0.35 for healthy crouch-gait exploration
        print(f"[LOCO PPO v3 ENTRY] Warm-started 50->51D from {args.warmstart_50d}", flush=True)
    else:
        raise ValueError("Provide either --warmstart-50d or --resume-51d")

    optimizer = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()), lr=args.lr, eps=1e-5
    )

    N, T = env.num_envs, int(args.steps_per_iter)
    gamma, lam, clip_eps, vf_coef = 0.99, 0.95, 0.2, 0.5
    ent_coef = float(args.ent_coef)
    ppo_epochs, num_minibatches = 5, 4
    batch_size = N * T
    mb_size = batch_size // num_minibatches

    obs_buf = torch.zeros((T, N, obs_dim), device=device)
    act_buf = torch.zeros((T, N, 12), device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]
    t_start = time.perf_counter()
    best_score = -1e9
    history = []

    for it in range(1, args.iterations + 1):
        lr_now = args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * it / args.iterations)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        actor.eval(); critic.eval()
        lhis, lcrs, vxcrs, angs, zhis, zcrs, qcrs, qdcrs, fccrs, tilts, terms = [], [], [], [], [], [], [], [], [], [], []
        with torch.no_grad():
            for t in range(T):
                # Keep obs_norm fixed to warm-start scale for first 50 dims + fixed [0,1] scale on dim 50
                dist = actor.dist(obs)
                act = dist.sample()
                obs_buf[t] = obs; act_buf[t] = act
                logp_buf[t] = dist.log_prob(act).sum(dim=-1)
                val_buf[t] = critic(actor.obs_norm(obs))
                obs_dict, rew, terminated, truncated, _ = env.step(act)
                obs = obs_dict["policy"]
                rew_buf[t] = rew; done_buf[t] = terminated.float()
                m = env._last_metrics
                lhis.append(m["lin_hi_err"]); lcrs.append(m["lin_cr_err"]); vxcrs.append(m["vx_cr"]); angs.append(m["ang_err"])
                zhis.append(m["z_hi_cm"]); zcrs.append(m["z_cr_cm"]); qcrs.append(m["q_cr_rmse"])
                qdcrs.append(m["qd_cr_rms"]); fccrs.append(m["fc_cr"])
                tilts.append(m["tilt_deg"]); terms.append(m["term_rate"])

            next_val = critic(actor.obs_norm(obs))
            adv_buf = torch.zeros((T, N), device=device)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nonterm = 1.0 - done_buf[t]
                nv = next_val if t == T - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * nv * nonterm - val_buf[t]
                last_gae = delta + gamma * lam * nonterm * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        b_obs = obs_buf.reshape(batch_size, obs_dim)
        b_act = act_buf.reshape(batch_size, 12)
        b_logp = logp_buf.reshape(batch_size)
        b_adv = adv_buf.reshape(batch_size)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = ret_buf.reshape(batch_size)

        actor.train(); critic.train()
        for _ in range(ppo_epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                mb_obs = b_obs[idx]
                dist = actor.dist(mb_obs)
                new_logp = dist.log_prob(b_act[idx]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                ratio = (new_logp - b_logp[idx]).exp()
                pg_loss = -torch.min(ratio * b_adv[idx], ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * b_adv[idx]).mean()
                v_loss = 0.5 * (critic(actor.obs_norm(mb_obs)) - b_ret[idx]).square().mean()
                loss = pg_loss + vf_coef * v_loss - ent_coef * entropy
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                optimizer.step()

        mlh, mlc, mvxc, ma, mzh, mzc, mqc, mqdc, mfcc, mt, mterm = (
            float(np.mean(lhis)), float(np.mean(lcrs)), float(np.mean(vxcrs)), float(np.mean(angs)),
            float(np.mean(zhis)), float(np.mean(zcrs)), float(np.mean(qcrs)),
            float(np.mean(qdcrs)), float(np.mean(fccrs)),
            float(np.mean(tilts)), float(np.mean(terms)),
        )
        mrew = float(rew_buf.sum(dim=0).mean().item())
        score = -1.5 * mlh - 4.0 * mlc - 0.6 * ma - 0.05 * abs(mzc - 20.5) - 2.0 * mqc - 0.05 * mqdc + 0.15 * mfcc - 40.0 * mterm
        if it % 20 == 0 or it == 1 or it == args.iterations:
            dt = time.perf_counter() - t_start
            print(
                f"[v3g iter {it:3d}/{args.iterations}] ({dt:5.1f}s) rew={mrew:+6.3f} "
                f"lin_hi={mlh:.3f} lin_cr={mlc:.3f} vx_cr={mvxc:.2f} ang={ma:.3f} "
                f"z_hi={mzh:4.1f}cm z_cr={mzc:4.1f}cm q_cr={mqc:.3f} qd={mqdc:.2f} fc={mfcc:.2f} "
                f"term={mterm*100:4.2f}% std={float(actor.log_std.exp().mean()):.3f}",
                flush=True,
            )
            history.append({
                "iter": it, "rew": round(mrew, 3),
                "lin_hi": round(mlh, 4), "lin_cr": round(mlc, 4), "ang": round(ma, 4),
                "z_hi_cm": round(mzh, 2), "z_cr_cm": round(mzc, 2), "q_cr_rmse": round(mqc, 4),
                "term": round(mterm, 5),
            })
        if it >= 30 and score > best_score:
            best_score = score
            torch.save(
                {
                    "schema": "loaded-go2-basic-locomotion-v1",
                    "obs_dim": obs_dim,
                    "act_dim": 12,
                    "action_scale": float(args.action_scale),
                    "control_dt_s": float(args.control_dt),
                    "gait_freq_hz": float(args.gait_freq_hz),
                    "entry_conditioned": True,
                    "q_entry_sym": list(Q_ENTRY_200_EXACT),
                    "actor_state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()},
                    "iter": it,
                    "metrics": {
                        "lin_hi": mlh, "lin_cr": mlc, "ang": ma,
                        "z_hi_cm": mzh, "z_cr_cm": mzc, "q_cr_rmse": mqc, "term": mterm,
                    },
                },
                args.output / "basic_locomotion_best.pt",
            )

    (args.output / "training_summary.json").write_text(json.dumps({"history": history}, indent=2) + "\n")
    print(f"[LOCO PPO v3 ENTRY DONE] Saved to {args.output}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
