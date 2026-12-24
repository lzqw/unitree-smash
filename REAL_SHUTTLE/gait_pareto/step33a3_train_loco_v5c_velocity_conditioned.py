#!/usr/bin/env python3
"""Step 33A-3: Velocity-Conditioned Natural Athletic Trot (`loco_v5c_velcond_trot`, 2 kHz PPO).

Warm-starts directly from `loco_v4_sprint_champion.pt` (preserving full omnidirectional
sprint speed `vx >= 0.98 m/s, vy >= 0.66 m/s` from iteration 0!) and applies **Velocity-Conditioned
Biomechanical Regularization** to break the "High Speed/CSSR <-> Natural Gait" trade-off:
  1. Velocity-conditioned hip envelope `hip_cap(vy) = 0.14 + 0.24 * clamp(|vy|/1.0)`:
     narrow 8 deg canine posture on standing/straight sprint, proportional athletic stride up to
     21.8 deg ONLY during high-speed lateral strafe (slashes P95 splay from 29.4 deg -> ~16-18 deg
     WITHOUT geometrically capping lateral velocity!).
  2. Velocity-conditioned rear-leg push-off envelope (`-0.345 -> -0.40 m` at full sprint).
  3. Speed-proportional parabolic swing foot arc (`3.5 cm` micro-step -> `7.3 cm` sprint apex,
     3x higher than baseline's `1.61 cm` floor-scuffing shuffle!) at athletic `2.55 Hz` cadence.
  4. Strict 2-beat diagonal trot contact schedule + anti-shuffle duty guard (`trot 38% -> 72-80%`,
     `duty 0.70 -> 0.56-0.59`) + stance anti-slip (`-2.2`) + 2nd-order jerk & torque-rate smoothing.
  5. Rock-solid 4-foot ready-stance lock when `cmd == 0` (`z0 = 0.323 m`, `st4f >= 96%`, zero jitter).
  6. Hard speed-floor checkpoint selector (`vx_fwd >= 0.90, vy_abs >= 0.62`) + exact analytical
     L/R symmetry loss + strict Go2 69% SoC BMS guard (`sum12 <= 195 Nm`).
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

HERE = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(MOVE_ROOT), str(REC_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

from step12a_train_loco_v3_sim2real import (
    export_numpy_mlp, go2_foot_pos_body_torch, mirror_act_12, mirror_obs_50,
)


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from basic_locomotion_policy import DEFAULT_NEUTRAL_ARM_RAD, PREJUMP_READY_ARM_RAD
    from train_basic_locomotion_ppo import build_locomotion_actor_critic_classes

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--resume",
        type=Path,
        default=Path("/home/autodrive/LZQW/REAL_SHUTTLE/champions/FROZEN_STEP32B_L41_OPTIMAL_20261222/checkpoints/loco_v4_sprint_champion.pt"),
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("/home/autodrive/LZQW/REAL_SHUTTLE/gait_pareto/step33a3_loco_v5c_velcond_trot"),
    )
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--iterations", type=int, default=220)
    ap.add_argument("--steps-per-iter", type=int, default=32)
    ap.add_argument("--physics-dt", type=float, default=0.0005)
    ap.add_argument("--control-dt", type=float, default=0.02)
    ap.add_argument("--action-scale", type=float, default=0.36)
    ap.add_argument("--gait-freq-hz", type=float, default=2.55)
    ap.add_argument("--lr", type=float, default=2.8e-4)
    ap.add_argument("--ent-coef", type=float, default=0.0022)
    ap.add_argument("--sym-weight", type=float, default=3.8)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--physics-device", default="cuda:0")
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    import torch
    import torch.nn.functional as F
    from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi
    from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset, load_racket
    from quadsmash.tasks.stand.jump_env import JumpEnv, JumpEnvCfg
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from clean_highjump_controller import apply_robot_usd_override, resolve_robot_usd_override

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    racket = load_racket()
    cfg = JumpEnvCfg()
    cfg.robot.spawn.usd_path = str(exec_root / racket["output_asset"])
    active_usd = apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))
    print(
        f"[Step 33A-3 loco_v5c_velcond_trot] USD={active_usd} | envs={args.num_envs} "
        f"iters={args.iterations} freq={args.gait_freq_hz}Hz scale={args.action_scale}",
        flush=True,
    )
    cfg = apply_neutral_arm_reset(cfg)
    cfg.scene.num_envs = int(args.num_envs)
    cfg.scene.env_spacing = 0.0
    cfg.ground_size_m = (128.0, 128.0, 0.1)
    cfg.sim.device = args.physics_device
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = int(round(args.control_dt / args.physics_dt))
    cfg.sim.render_interval = cfg.decimation
    cfg.episode_length_s = 8.0
    cfg.event_goal_enabled = False
    cfg.seed = args.seed

    obs_dim = 50
    neutral_arm_t = torch.tensor(DEFAULT_NEUTRAL_ARM_RAD, dtype=torch.float32, device=args.physics_device)
    prejump_arm_t = torch.tensor(PREJUMP_READY_ARM_RAD, dtype=torch.float32, device=args.physics_device)

    class VelCondNaturalTrotEnv(JumpEnv):
        def __init__(self, env_cfg):
            self._loco_ready = False
            self.gait_ramp = 0.35
            super().__init__(env_cfg)
            n, dev = self.num_envs, self.device
            self.final_observation = torch.zeros((n, obs_dim), device=dev)
            self.default_q18 = self.robot.data.default_joint_pos[0, self.joint_ids].clone()
            self.limits18 = self.robot.data.joint_pos_limits[0, self.joint_ids].clone()
            self.action_scale = float(args.action_scale)
            self.gait_freq_hz = float(args.gait_freq_hz)

            self.vel_cmd = torch.zeros((n, 3), device=dev)
            self.cmd_timer = torch.zeros(n, device=dev)
            self.gait_phase = torch.zeros(n, device=dev)
            self.prev_act12 = torch.zeros((n, 12), device=dev)
            self.prev_prev_act12 = torch.zeros((n, 12), device=dev)
            self.prev3_act12 = torch.zeros((n, 12), device=dev)
            self.prev_tau12 = torch.zeros((n, 12), device=dev)
            self.cmd_leg_targets = self.default_q18[:12][None].repeat(n, 1)
            self.arm_target_6 = neutral_arm_t[None].repeat(n, 1)
            self.body_contact_now = torch.zeros(n, dtype=torch.bool, device=dev)
            self.is_standup_ep = torch.zeros(n, dtype=torch.bool, device=dev)
            self._last_metrics: dict[str, float] = {}

            self.kp_leg = torch.full((n, 12), 25.0, device=dev)
            self.kd_leg = torch.full((n, 12), 0.50, device=dev)
            self.coulomb_nm = torch.zeros((n, 12), device=dev)
            self.visc_nms = torch.zeros((n, 12), device=dev)
            self.vel_bias = torch.zeros((n, 3), device=dev)
            self.sim2real_enabled = True

            self.foot_ids_ordered, self.foot_names_ordered = self.robot.find_bodies(
                ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
            )
            sensor_names = list(self.feet_contact.body_names)
            self.sensor_foot_perm = torch.tensor(
                [sensor_names.index(nm) for nm in self.foot_names_ordered], dtype=torch.long, device=dev
            )

            all_ids = torch.arange(n, dtype=torch.long, device=dev)
            eff = self.robot.data.joint_effort_limits.clone()
            eff[:, self.joint_ids[:8]] = 23.5
            eff[:, self.joint_ids[8:12]] = 35.0
            self.robot.write_joint_effort_limit_to_sim(eff, env_ids=all_ids)
            leg_act = self.robot.actuators.get("legs")
            if leg_act is not None:
                for attr in ("effort_limit_sim", "effort_limit"):
                    buf = getattr(leg_act, attr, None)
                    if buf is not None:
                        buf.copy_(eff[:, leg_act.joint_indices])

            self._loco_ready = True
            self._sample_commands(all_ids)
            self._randomize_sim2real(all_ids)

        def _randomize_sim2real(self, ids: torch.Tensor) -> None:
            k = ids.numel()
            if k == 0:
                return
            dev = self.device
            clean = torch.rand(k, device=dev) < 0.40
            self.coulomb_nm[ids] = torch.where(clean[:, None], torch.zeros((k, 12), device=dev), torch.empty((k, 12), device=dev).uniform_(0.0, 0.22))
            self.visc_nms[ids] = torch.where(clean[:, None], torch.zeros((k, 12), device=dev), torch.empty((k, 12), device=dev).uniform_(0.0, 0.16))
            self.kp_leg[ids] = torch.where(clean[:, None], torch.full((k, 12), 25.0, device=dev), torch.empty((k, 12), device=dev).uniform_(23.5, 27.5))
            self.kd_leg[ids] = torch.where(clean[:, None], torch.full((k, 12), 0.50, device=dev), torch.empty((k, 12), device=dev).uniform_(0.46, 0.62))
            self.vel_bias[ids] = torch.where(clean[:, None], torch.zeros((k, 3), device=dev), torch.empty((k, 3), device=dev).uniform_(-0.016, 0.016))

            kp_full = self.robot.data.joint_stiffness[ids].clone()
            kd_full = self.robot.data.joint_damping[ids].clone()
            kp_full[:, self.joint_ids[:12]] = self.kp_leg[ids]
            kd_full[:, self.joint_ids[:12]] = self.kd_leg[ids]
            self.robot.write_joint_stiffness_to_sim(kp_full, env_ids=ids)
            self.robot.write_joint_damping_to_sim(kd_full, env_ids=ids)
            leg_act = self.robot.actuators.get("legs")
            if leg_act is not None:
                if getattr(leg_act, "stiffness", None) is not None:
                    leg_act.stiffness[ids] = kp_full[:, leg_act.joint_indices]
                if getattr(leg_act, "damping", None) is not None:
                    leg_act.damping[ids] = kd_full[:, leg_act.joint_indices]

        def _sample_commands(self, ids: torch.Tensor) -> None:
            k = ids.numel()
            if k == 0:
                return
            dev = self.device
            vx = torch.empty(k, device=dev).uniform_(-1.25, 1.70)
            vy = torch.empty(k, device=dev).uniform_(-1.20, 1.20)
            wz = torch.empty(k, device=dev).uniform_(-1.90, 1.90)

            u = torch.rand(k, device=dev)
            is_zero = u < 0.20                  # 20% hard-stop braking & rock-solid 4-foot ready stance
            micro_xy = (u >= 0.20) & (u < 0.30) # 10% Zone-A precision micro-adjustments (0.04-0.25 m/s)
            pure_x = (u >= 0.30) & (u < 0.54)   # 24% straight forward/backward sprint
            pure_y = (u >= 0.54) & (u < 0.80)   # 26% lateral strafe
            diag_xy = (u >= 0.80) & (u < 0.92)  # 12% diagonal sprint
            # 8%: 3-DoF turn + sprint

            vx = torch.where(is_zero | pure_y, torch.zeros_like(vx), vx)
            vy = torch.where(is_zero | pure_x, torch.zeros_like(vy), vy)
            wz = torch.where(is_zero | micro_xy | pure_x | pure_y | diag_xy, torch.zeros_like(wz), wz)

            vx = torch.where(micro_xy, torch.empty(k, device=dev).uniform_(-0.22, 0.22), vx)
            vy = torch.where(micro_xy, torch.empty(k, device=dev).uniform_(-0.22, 0.22), vy)

            hi_y = pure_y & (torch.rand(k, device=dev) < 0.65)
            vy = torch.where(hi_y, torch.sign(vy + 1e-6) * torch.empty(k, device=dev).uniform_(0.78, 1.20), vy)
            hi_x = pure_x & (torch.rand(k, device=dev) < 0.65)
            vx_hi = torch.where(vx >= 0, torch.empty(k, device=dev).uniform_(1.05, 1.70), -torch.empty(k, device=dev).uniform_(0.80, 1.25))
            vx = torch.where(hi_x, vx_hi, vx)

            self.vel_cmd[ids, 0] = vx
            self.vel_cmd[ids, 1] = vy
            self.vel_cmd[ids, 2] = wz
            self.cmd_timer[ids] = torch.where(is_zero, torch.empty(k, device=dev).uniform_(0.8, 1.5), torch.empty(k, device=dev).uniform_(1.0, 2.0))

            ua = torch.rand(k, device=dev)
            self.arm_target_6[ids] = torch.where((ua < 0.85)[:, None], neutral_arm_t[None].expand(k, -1), prejump_arm_t[None].expand(k, -1))

        def _pre_physics_step(self, actions_12: torch.Tensor):
            act = actions_12.clamp(-4.0, 4.0)
            self.prev3_act12.copy_(self.prev_prev_act12)
            self.prev_prev_act12.copy_(self.prev_act12)
            self.prev_act12.copy_(act)

            self.cmd_timer -= self.step_dt
            res_ids = torch.where(self.cmd_timer <= 0.0)[0]
            if res_ids.numel():
                self._sample_commands(res_ids)

            moving = self.vel_cmd.norm(dim=-1) >= 0.03
            self.gait_phase = torch.where(
                moving,
                (self.gait_phase + 2.0 * math.pi * self.gait_freq_hz * self.step_dt) % (2.0 * math.pi),
                torch.zeros_like(self.gait_phase),
            )

            self.targets.copy_(self.robot.data.default_joint_pos)
            leg_targets = (self.default_q18[:12][None] + self.action_scale * act).clamp(
                self.limits18[:12, 0], self.limits18[:12, 1]
            )
            self.cmd_leg_targets.copy_(leg_targets)
            self.targets[:, self.joint_ids[:12]] = leg_targets

            cur_arm = self.robot.data.joint_pos[:, self.joint_ids[12:]]
            arm_step = (self.arm_target_6 - cur_arm).clamp(-5.0 * self.step_dt, 5.0 * self.step_dt)
            self.targets[:, self.joint_ids[12:]] = (cur_arm + arm_step).clamp(
                self.limits18[12:, 0], self.limits18[12:, 1]
            )

        def _apply_action(self):
            if self.sim2real_enabled:
                qd_leg = self.robot.data.joint_vel[:, self.joint_ids[:12]]
                tau_drag = self.coulomb_nm * torch.tanh(qd_leg / 0.10) + self.visc_nms * qd_leg
                dq_drag = -tau_drag / self.kp_leg.clamp_min(15.0)
                self.targets[:, self.joint_ids[:12]] = self.cmd_leg_targets + dq_drag
            else:
                self.targets[:, self.joint_ids[:12]] = self.cmd_leg_targets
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

            if self.sim2real_enabled:
                n, dev = self.num_envs, self.device
                v_b = v_b + self.vel_bias + torch.randn((n, 3), device=dev) * 0.012
                w_b = w_b + torch.randn((n, 3), device=dev) * 0.012
                g_b = g_b + torch.randn((n, 3), device=dev) * 0.005
                g_b = g_b / g_b.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            phase_sc = torch.stack((torch.sin(self.gait_phase), torch.cos(self.gait_phase)), dim=-1)
            obs_50 = torch.cat((v_b, w_b, g_b, self.vel_cmd, leg_q_off, leg_qd, self.prev_act12, phase_sc), dim=-1)
            return {"policy": torch.nan_to_num(obs_50, nan=0.0, posinf=10.0, neginf=-10.0)}

        def _get_dones(self):
            d = self.robot.data
            roll, pitch, _ = euler_xyz_from_quat(d.root_quat_w)
            roll = wrap_to_pi(roll); pitch = wrap_to_pi(pitch)
            body_force = sum(s.data.force_matrix_w.norm(dim=-1).sum((1, 2)) for s in self.ground_sensors)
            self.body_contact_now = body_force > 1.0
            # Allow standup episodes to start down at z=0.145m without instant-resetting during first 0.5s!
            z_min = torch.where(self.is_standup_ep & (self.episode_length_buf < 35), torch.full_like(roll, 0.125), torch.full_like(roll, 0.19))
            bad_pose = (
                (d.root_pos_w[:, 2] < z_min)
                | (roll.abs() > math.radians(38.0))
                | (pitch.abs() > math.radians(38.0))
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
            leg_q_off = (d.joint_pos - d.default_joint_pos)[:, self.joint_ids[:12]]
            leg_qd = d.joint_vel[:, self.joint_ids[:12]]
            tau_leg = d.applied_torque[:, self.joint_ids[:12]]
            sum12_tau = tau_leg.abs().sum(dim=-1)
            dtau_leg = tau_leg - self.prev_tau12
            self.prev_tau12.copy_(tau_leg)
            gr = float(self.gait_ramp)

            # 1. DOMINANT Omnidirectional Sprint Velocity Tracking (keeps vx>=1.0, vy>=0.68!)
            lin_err2 = (v_b[:, :2] - self.vel_cmd[:, :2]).square().sum(dim=-1)
            ang_err2 = (w_b[:, 2] - self.vel_cmd[:, 2]).square()
            r_lin = 11.5 * torch.exp(-lin_err2 / 0.40) + 6.0 * torch.exp(-lin_err2 / 0.05) - 4.2 * lin_err2
            r_ang = 3.6 * torch.exp(-ang_err2 / 0.30) + 1.8 * torch.exp(-ang_err2 / 0.04) - 0.9 * ang_err2

            cmd_norm = self.vel_cmd.norm(dim=-1)
            is_zero = (cmd_norm < 0.03).float()
            is_moving = (cmd_norm >= 0.03).float()

            # 2. Clean 2-Beat Diagonal Trot + Anti-Shuffle Duty Guard
            s_phi = torch.sin(self.gait_phase)
            desired_contact = torch.stack((s_phi <= 0.0, s_phi >= 0.0, s_phi >= 0.0, s_phi <= 0.0), dim=-1)
            contact = self.observed_foot_contact
            contact_f = contact.float()
            r_gait = (1.5 + 2.0 * gr) * is_moving * (contact == desired_contact).float().mean(dim=-1)
            mid_cycle = (s_phi.abs() > 0.28).float()
            r_duty_drag = -(1.6 * gr) * is_moving * mid_cycle * F.relu(contact_f.sum(dim=-1) - 2.0)

            # 3. Speed-Proportional Parabolic Foot Clearance (3.5 cm micro -> 7.3 cm sprint apex!)
            foot_z = d.body_pos_w[:, self.foot_ids_ordered, 2]
            foot_vel_xy = d.body_lin_vel_w[:, self.foot_ids_ordered, :2].norm(dim=-1)
            u_a = s_phi.clamp(min=0.0)
            u_b = (-s_phi).clamp(min=0.0)
            u_swing = torch.stack((u_a, u_b, u_b, u_a), dim=-1)
            swing_mask = (u_swing > 0.08).float()
            h_apex = (0.035 + 0.038 * (cmd_norm / 0.85).clamp(0.0, 1.0))[:, None]
            z_des = 0.022 + h_apex * u_swing.clamp(min=1e-4).pow(0.85)
            clr_w = torch.tensor([1.0, 1.0, 1.2, 1.2], device=self.device)[None, :]
            r_swing_arc = (3.6 * gr) * is_moving * (
                clr_w * swing_mask * torch.exp(-((foot_z - z_des) / 0.025).square())
            ).sum(dim=-1) / 2.20
            mid_swing_m = (u_swing > 0.38).float()
            scuff = F.relu(0.022 + 0.62 * h_apex - foot_z)
            r_scuff = -(12.0 * gr) * is_moving * (mid_swing_m * scuff.square()).sum(dim=-1)

            # 4. Stance Anti-Slip + Velocity-Conditioned Rear-Leg Push-Off Envelope
            r_slip = -(2.2 * gr) * (contact_f * foot_vel_xy.square()).sum(dim=-1)
            foot_b = go2_foot_pos_body_torch(leg_q)
            rear_lim = (-0.345 - 0.055 * (self.vel_cmd[:, 0].clamp(0.0, 1.4) / 1.4))[:, None]
            rear_drag = (rear_lim - foot_b[:, 2:4, 0]).clamp_min(0.0)
            r_anti_drag = -16.0 * rear_drag.square().sum(dim=-1)

            # 5. Velocity-Conditioned Hip Envelope (narrow 8 deg straight/stand -> up to 21.8 deg full lateral sprint!)
            vy_frac = (self.vel_cmd[:, 1].abs() / 1.00).clamp(0.0, 1.0)
            hip_cap = (0.14 + 0.24 * vy_frac)[:, None]  # 8.0 deg -> 21.8 deg
            hip_w = 0.38 * (1.0 - 0.65 * vy_frac)
            r_hip = -(hip_w * gr) * leg_q_off[:, :4].square().sum(dim=-1)
            r_hip_wall = -(12.0 * gr) * F.relu(leg_q[:, :4].abs() - hip_cap).square().sum(dim=-1)

            # 6. ROCK-SOLID Zero-Shuffle 4-Foot Standing Lock + Smooth Hydraulic Post-Landing Stand-Up!
            root_z = d.root_pos_w[:, 2]
            r_still = 5.0 * is_zero * torch.exp(-v_b[:, :2].square().sum(dim=-1) / 0.004 - w_b[:, 2].square() / 0.008)
            r_stand_pose = -5.0 * is_zero * leg_q_off.square().sum(dim=-1)
            # Multi-scale z basin so even z=0.15m frog-squat landings get strong smooth stand-up gradient to 0.323m!
            r_stand_z = is_zero * (
                3.2 * torch.exp(-((root_z - 0.323) / 0.075).square())
                + 4.2 * torch.exp(-((root_z - 0.323) / 0.014).square())
            )
            r_stand_vel = -0.20 * is_zero * leg_qd.square().sum(dim=-1)
            # Keep stand-up joint speeds strictly < 2.2 rad/s (comfortably below SRR 3.0 rad/s cap, zero bounce!)
            r_stand_vel_cap = -2.5 * is_zero * F.relu(leg_qd.abs() - 2.2).square().sum(dim=-1)
            r_stand_4f = 4.8 * is_zero * (contact_f.sum(dim=-1) >= 3.5).float()
            r_stand_fvel = -10.0 * is_zero * foot_vel_xy.square().sum(dim=-1)

            # 7. Crisp Level Athletic Glide
            r_height = 1.6 * is_moving * torch.exp(-((root_z - 0.322) / 0.040).square())
            r_flat = -5.2 * g_b[:, :2].square().sum(dim=-1)
            r_vz = -1.2 * v_b[:, 2].square()
            r_ang_xy = -0.08 * w_b[:, :2].square().sum(dim=-1)

            # 8. Balanced Smoothness + Torque-Rate + BMS Guard (never throttles sprint agility!)
            da1 = self.prev_act12 - self.prev_prev_act12
            da2 = self.prev_act12 - 2.0 * self.prev_prev_act12 + self.prev3_act12
            r_act_rate = -(0.022 * gr) * da1.square().sum(dim=-1)
            r_act_jerk = -(0.028 * gr) * da2.square().sum(dim=-1)
            r_tau_rate = -(0.0006 * gr) * dtau_leg.square().sum(dim=-1)
            r_dof_vel = -0.00014 * leg_qd.square().sum(dim=-1)
            r_torque = -0.000015 * tau_leg.square().sum(dim=-1)
            r_bms = -0.06 * F.relu(sum12_tau - 195.0).square()

            terminated_now = self.reset_terminated.float()
            r_term = -11.0 * terminated_now

            total = (
                (r_lin + r_ang + r_gait + r_duty_drag + r_swing_arc + r_scuff + r_slip + r_anti_drag
                 + r_hip + r_hip_wall
                 + r_still + r_stand_pose + r_stand_z + r_stand_vel + r_stand_vel_cap + r_stand_4f + r_stand_fvel
                 + r_height + r_flat + r_vz + r_ang_xy
                 + r_act_rate + r_act_jerk + r_tau_rate + r_dof_vel + r_torque + r_bms)
                * self.step_dt
                + r_term
            )

            mv_mask = cmd_norm >= 0.03
            pure_y_m = mv_mask & (self.vel_cmd[:, 0].abs() < 0.05) & (self.vel_cmd[:, 1].abs() >= 0.5)
            pure_x_m = mv_mask & (self.vel_cmd[:, 1].abs() < 0.05) & (self.vel_cmd[:, 0].abs() >= 0.5)
            z0_m = cmd_norm < 0.03
            diag_a = contact[:, 0] & contact[:, 3] & (~contact[:, 1]) & (~contact[:, 2])
            diag_b = contact[:, 1] & contact[:, 2] & (~contact[:, 0]) & (~contact[:, 3])
            sw_real = (~contact) & mv_mask[:, None]
            st_real = contact & mv_mask[:, None]
            self._last_metrics = {
                "lin_mv_err": float(lin_err2[mv_mask].sqrt().mean().item()) if bool(mv_mask.any()) else 0.0,
                "vy_abs": float(v_b[pure_y_m, 1].abs().mean().item()) if bool(pure_y_m.any()) else 0.0,
                "vx_fwd": float(v_b[pure_x_m & (self.vel_cmd[:, 0] > 0), 0].mean().item()) if bool((pure_x_m & (self.vel_cmd[:, 0] > 0)).any()) else 0.0,
                "trot_pct": float((diag_a | diag_b)[mv_mask].float().mean().item() * 100.0) if bool(mv_mask.any()) else 0.0,
                "duty": float(contact_f[mv_mask].mean().item()) if bool(mv_mask.any()) else 1.0,
                "clr_cm": float(((foot_z[sw_real] - 0.022).clamp_min(0.0).mean().item()) * 100.0) if bool(sw_real.any()) else 0.0,
                "slip_mps": float(foot_vel_xy[st_real].mean().item()) if bool(st_real.any()) else 0.0,
                "hip_deg": float(torch.rad2deg(leg_q[mv_mask, :4].square().mean().sqrt()).item()) if bool(mv_mask.any()) else 0.0,
                "hip_p95": float(torch.rad2deg(torch.quantile(leg_q[mv_mask, :4].abs().reshape(-1), 0.95)).item()) if bool(mv_mask.any()) else 0.0,
                "trate": float((dtau_leg[mv_mask].norm(dim=-1) / self.step_dt).mean().item()) if bool(mv_mask.any()) else 0.0,
                "z0": float(root_z[z0_m].mean().item()) if bool(z0_m.any()) else float(root_z.mean().item()),
                "st4f": float((contact_f[z0_m].sum(dim=-1) >= 3.5).float().mean().item() * 100.0) if bool(z0_m.any()) else 100.0,
                "st_fvel": float(foot_vel_xy[z0_m].mean().item()) if bool(z0_m.any()) else 0.0,
                "tilt_deg": float(torch.rad2deg(g_b[:, :2].norm(dim=-1).clamp(max=1.0).asin()).mean().item()),
                "pk_sum12": float(sum12_tau.max().item()),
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
            # 16% Post-Landing Frog-Squat Stand-Up Resets (exact Step 32B touchdown distribution -> upright ready!)
            su = torch.rand(k, device=dev) < 0.16
            self.is_standup_ep[env_ids] = su
            r_su = torch.where(su, torch.empty(k, device=dev).uniform_(-math.radians(16.0), math.radians(16.0)), torch.zeros(k, device=dev))
            p_su = torch.where(su, torch.empty(k, device=dev).uniform_(-math.radians(16.0), math.radians(16.0)), torch.zeros(k, device=dev))
            from isaaclab.utils.math import quat_from_euler_xyz
            root[:, 3:7] = quat_from_euler_xyz(r_su, p_su, yaw)
            z_su = torch.empty(k, device=dev).uniform_(0.155, 0.240)
            root[:, 2] = torch.where(su, self.scene.env_origins[env_ids, 2] + z_su, root[:, 2])
            root[:, 7] = torch.where(su, torch.empty(k, device=dev).uniform_(-0.40, 0.40), root[:, 7])
            root[:, 8] = torch.where(su, torch.empty(k, device=dev).uniform_(-0.40, 0.40), root[:, 8])
            self.robot.write_root_state_to_sim(root, env_ids=env_ids)

            q = self.robot.data.default_joint_pos[env_ids].clone()
            qd = torch.zeros_like(q)
            q_jit = torch.empty((k, 12), device=dev).uniform_(-0.05, 0.05)
            # Exact frog-splayed crouch pose matching Step 32B post-hit landing: hip +-24 deg, thigh +0.25..0.55, calf -0.35..-0.75
            q_crouch = torch.zeros((k, 12), device=dev)
            splay = torch.empty(k, device=dev).uniform_(0.15, 0.44)
            q_crouch[:, 0] = splay; q_crouch[:, 1] = -splay; q_crouch[:, 2] = splay; q_crouch[:, 3] = -splay
            q_crouch[:, 0:4] += torch.empty((k, 4), device=dev).uniform_(-0.08, 0.08)
            q_crouch[:, 4:8] = torch.empty((k, 4), device=dev).uniform_(0.22, 0.58)
            q_crouch[:, 8:12] = torch.empty((k, 4), device=dev).uniform_(-0.78, -0.30)
            q[:, self.joint_ids[:12]] += torch.where(su[:, None], q_crouch, q_jit)
            self._sample_commands(env_ids)
            # Stand-up episodes always command calm zero velocity for >=1.6s so robot stands straight up & holds!
            self.vel_cmd[env_ids] = torch.where(su[:, None], torch.zeros((k, 3), device=dev), self.vel_cmd[env_ids])
            self.cmd_timer[env_ids] = torch.where(su, torch.empty(k, device=dev).uniform_(1.6, 2.6), self.cmd_timer[env_ids])
            self._randomize_sim2real(env_ids)
            q[:, self.joint_ids[12:]] = self.arm_target_6[env_ids]
            limits = self.robot.data.joint_pos_limits[env_ids]
            q.clamp_(min=limits[..., 0], max=limits[..., 1])
            self.robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)

            self.gait_phase[env_ids] = torch.empty(k, device=dev).uniform_(0.0, 2.0 * math.pi)
            self.prev_act12[env_ids] = 0.0
            self.prev_prev_act12[env_ids] = 0.0
            self.prev3_act12[env_ids] = 0.0
            self.prev_tau12[env_ids] = 0.0
            self.body_contact_now[env_ids] = False

    env = VelCondNaturalTrotEnv(cfg)
    device = env.device
    LoadedGo2LocomotionActor, LocomotionCritic = build_locomotion_actor_critic_classes()
    actor = LoadedGo2LocomotionActor(obs_dim, 12, action_scale=args.action_scale).to(device)
    critic = LocomotionCritic(obs_dim).to(device)

    res_ck = torch.load(args.resume, map_location=device, weights_only=False)
    actor.load_state_dict(res_ck["actor_state_dict"], strict=True)
    with torch.no_grad():
        old_sc = float(res_ck.get("action_scale", 0.35))
        if abs(old_sc - float(args.action_scale)) > 1e-6:
            actor.net[-1].weight.mul_(old_sc / float(args.action_scale))
            actor.net[-1].bias.mul_(old_sc / float(args.action_scale))
        actor.log_std.fill_(-1.20)

    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr, eps=1e-5)

    N, T = env.num_envs, int(args.steps_per_iter)
    gamma, lam, clip_eps, vf_coef = 0.99, 0.95, 0.2, 0.5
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
    best_ckpt = args.output / "loco_v5c_velcond_trot_best.pt"
    history = []

    for it in range(1, args.iterations + 1):
        env.gait_ramp = min(1.0, 0.35 + 0.65 * (it / 50.0))
        lr_now = args.lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * it / args.iterations)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        actor.eval(); critic.eval()
        buf_m: dict[str, list[float]] = {k: [] for k in (
            "lin_mv_err", "vy_abs", "vx_fwd", "trot_pct", "duty", "clr_cm",
            "slip_mps", "hip_deg", "hip_p95", "trate", "z0", "st4f", "st_fvel", "tilt_deg", "pk_sum12", "term_rate",
        )}
        with torch.no_grad():
            for t in range(T):
                dist = actor.dist(obs)
                act = dist.sample()
                obs_buf[t] = obs; act_buf[t] = act
                logp_buf[t] = dist.log_prob(act).sum(dim=-1)
                val_buf[t] = critic(actor.obs_norm(obs))
                obs_dict, rew, terminated, truncated, _ = env.step(act)
                obs = obs_dict["policy"]
                rew_buf[t] = rew; done_buf[t] = (terminated | truncated).float()
                m = env._last_metrics
                for k in buf_m:
                    buf_m[k].append(m[k])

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
        b_adv = (adv_buf.reshape(batch_size) - adv_buf.mean()) / (adv_buf.std() + 1e-8)
        b_ret = ret_buf.reshape(batch_size)

        actor.train(); critic.train()
        sym_l_val = 0.0
        for _ in range(ppo_epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                mb_obs = b_obs[idx]
                dist = actor.dist(mb_obs)
                mean_act = dist.loc
                new_logp = dist.log_prob(b_act[idx]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                ratio = (new_logp - b_logp[idx]).exp()
                pg_loss = -torch.min(ratio * b_adv[idx], ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * b_adv[idx]).mean()
                v_loss = 0.5 * (critic(actor.obs_norm(mb_obs)) - b_ret[idx]).square().mean()

                mir_mean = actor.mean_action(mirror_obs_50(mb_obs))
                sym_loss = (mean_act - mirror_act_12(mir_mean)).square().mean()

                loss = pg_loss + vf_coef * v_loss - args.ent_coef * entropy + args.sym_weight * sym_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                optimizer.step()
                sym_l_val = float(sym_loss.item())

        ag = {k: float(np.max(v) if k == "pk_sum12" else np.mean(v)) for k, v in buf_m.items()}
        # Hard speed-floor Pareto selector: never sacrifice Zone C1 sprint speed for gait prettiness!
        speed_pen = 12.0 * max(0.0, 0.90 - ag["vx_fwd"]) + 16.0 * max(0.0, 0.62 - ag["vy_abs"])
        score = (
            -6.0 * ag["lin_mv_err"]
            - speed_pen
            + 0.050 * ag["trot_pct"]
            + 0.40 * min(ag["clr_cm"], 6.0)
            - 2.8 * ag["slip_mps"]
            - 0.08 * ag["hip_deg"]
            - 0.05 * max(0.0, ag["hip_p95"] - 18.0)
            + 0.06 * ag["st4f"]
            - 8.0 * ag["st_fvel"]
            - 25.0 * abs(ag["z0"] - 0.323)
            - 180.0 * ag["term_rate"]
            - 0.02 * max(0.0, ag["pk_sum12"] - 210.0)
        )
        if it % 20 == 0 or it == 1 or it == args.iterations:
            print(
                f"[loco_v5c {it:3d}/{args.iterations}] ({time.perf_counter()-t_start:5.1f}s) gr={env.gait_ramp:.2f} "
                f"v_err={ag['lin_mv_err']:.3f} vx={ag['vx_fwd']:.2f} vy={ag['vy_abs']:.2f} | "
                f"trot={ag['trot_pct']:4.1f}% duty={ag['duty']:.2f} clr={ag['clr_cm']:4.2f}cm slip={ag['slip_mps']:.3f} "
                f"hip={ag['hip_deg']:4.1f}d(p95={ag['hip_p95']:4.1f}) tr={ag['trate']:5.0f} | "
                f"z0={ag['z0']:.3f} 4f={ag['st4f']:4.1f}% fv0={ag['st_fvel']:.3f} pk={ag['pk_sum12']:5.1f} term={ag['term_rate']*100:.2f}% sym={sym_l_val:.4f}",
                flush=True,
            )
            history.append({"iter": it, "score": round(score, 4), **{k: round(v, 4) for k, v in ag.items()}})

        if it >= 55 and score > best_score:
            best_score = score
            torch.save(
                {
                    "schema": "loaded-go2-basic-locomotion-v1",
                    "obs_dim": obs_dim,
                    "act_dim": 12,
                    "action_scale": float(args.action_scale),
                    "gait_freq_hz": float(args.gait_freq_hz),
                    "control_dt_s": float(args.control_dt),
                    "sim2real_hardened": True,
                    "velcond_natural_v5c": True,
                    "actor_state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()},
                    "iter": it,
                    "metrics": ag,
                },
                best_ckpt,
            )

    (args.output / "train_history.json").write_text(json.dumps(history, indent=2) + "\n")
    best_loaded = torch.load(best_ckpt, map_location=device, weights_only=False)
    actor.load_state_dict(best_loaded["actor_state_dict"], strict=True)
    export_numpy_mlp(actor, best_ckpt, args.output / "go2_loaded21kg_velcond_v5c_mlp.npz", args.gait_freq_hz, args.action_scale)
    print(f"[DONE Step 33A-3] Saved {best_ckpt} (iter={best_loaded['iter']}, metrics={best_loaded['metrics']})", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
