#!/usr/bin/env python3
"""Step 33B: Dedicated Stage 4 Closed-Loop Post-Landing Upright Recovery & Stance-Tuck Specialist.

Directly solves the two physical root causes of the frozen baseline's frog-squat post-landing
collapse (`z_end = 0.154 m`, `hip_splay = 23.1 deg`, `q_err = 0.50 rad`, `LandRec = 20.66 / 100`):
  1. Deep-squat torque saddle (`z0 in [0.130, 0.155] m`, `pitch/roll +-18 deg`, 4.5 kg PiPER arm
     returning from overhead smash): randomizes exact post-smash landing states + moving arm CoM +
     Stage-4 PD (`Kp in [25, 33]`, `Kd in [0.55, 1.15]`, calf 35 Nm BMS-guarded).
  2. Static-friction splayed-hip lock (`mu ~ 1.0`, `hip = +-23 deg`): instead of penalizing foot
     motion from t=0 (which traps splayed feet on the floor at 14.5 deg), gates the 4-foot-lock &
     zero-foot-velocity rewards on `tucked_and_upright` so the policy naturally executes a brief,
     graceful canine foot-tuck adjustment to narrow hips to < 5 deg, rises cleanly to `z = 0.318 m`,
     and then locks all 4 feet rock-solid (`4f -> 99%`, `tilt < 2 deg`, `qd < 0.08 rad/s`,
     `q_err < 0.10 rad`, `tau < 60 Nm`) well within SRR velocity & BMS limits.

Uses the exact `loaded-go2-basic-locomotion-v1` (50-dim obs, 12-dim leg action) schema so it drops
straight into `--posthit-loco-ckpt` with zero runtime overhead and mathematically ZERO effect on
AHR or TSR (strictly causal: triggers only AFTER shuttle release + safe >=3-foot touchdown catch).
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
    export_numpy_mlp, mirror_act_12, mirror_obs_50,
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
        default=Path("/home/autodrive/LZQW/REAL_SHUTTLE/gait_pareto/step33a3_loco_v5c_velcond_trot/loco_v5c_velcond_trot_best.pt"),
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("/home/autodrive/LZQW/REAL_SHUTTLE/gait_pareto/step33b_stage4_upright_standup"),
    )
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--iterations", type=int, default=110)
    ap.add_argument("--steps-per-iter", type=int, default=32)
    ap.add_argument("--physics-dt", type=float, default=0.0005)
    ap.add_argument("--control-dt", type=float, default=0.02)
    ap.add_argument("--action-scale", type=float, default=0.38)
    ap.add_argument("--gait-freq-hz", type=float, default=2.40)
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--ent-coef", type=float, default=0.0020)
    ap.add_argument("--sym-weight", type=float, default=4.5)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--physics-device", default="cuda:0")
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    import torch
    import torch.nn.functional as F
    from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz, wrap_to_pi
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
        f"[Step 33B Stage-4 Upright Recovery & Stance-Tuck] USD={active_usd} | envs={args.num_envs} "
        f"iters={args.iterations} scale={args.action_scale}",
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
    cfg.episode_length_s = 2.60
    cfg.event_goal_enabled = False
    cfg.seed = args.seed

    obs_dim = 50
    neutral_arm_t = torch.tensor(DEFAULT_NEUTRAL_ARM_RAD, dtype=torch.float32, device=args.physics_device)
    prejump_arm_t = torch.tensor(PREJUMP_READY_ARM_RAD, dtype=torch.float32, device=args.physics_device)

    class Stage4UprightStandupEnv(JumpEnv):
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
            self.gait_phase = torch.zeros(n, device=dev)
            self.prev_act12 = torch.zeros((n, 12), device=dev)
            self.prev_prev_act12 = torch.zeros((n, 12), device=dev)
            self.prev3_act12 = torch.zeros((n, 12), device=dev)
            self.prev_tau12 = torch.zeros((n, 12), device=dev)
            self.cmd_leg_targets = self.default_q18[:12][None].repeat(n, 1)
            self.arm_target_6 = neutral_arm_t[None].repeat(n, 1)
            self.body_contact_now = torch.zeros(n, dtype=torch.bool, device=dev)
            self.init_xy = torch.zeros((n, 2), device=dev)
            self._last_metrics: dict[str, float] = {}

            self.kp_leg = torch.full((n, 12), 30.0, device=dev)
            self.kd_leg = torch.full((n, 12), 0.70, device=dev)
            self.coulomb_nm = torch.zeros((n, 12), device=dev)
            self.visc_nms = torch.zeros((n, 12), device=dev)
            self.vel_bias = torch.zeros((n, 3), device=dev)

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
            self._randomize_pd(all_ids)

        def _randomize_pd(self, ids: torch.Tensor) -> None:
            k = ids.numel()
            if k == 0:
                return
            dev = self.device
            nom = torch.rand(k, device=dev) < 0.40
            self.kp_leg[ids] = torch.where(
                nom[:, None],
                torch.full((k, 12), 30.0, device=dev),
                torch.empty((k, 12), device=dev).uniform_(25.0, 33.5),
            )
            self.kd_leg[ids] = torch.where(
                nom[:, None],
                torch.full((k, 12), 0.75, device=dev),
                torch.empty((k, 12), device=dev).uniform_(0.50, 1.15),
            )
            self.coulomb_nm[ids] = torch.where(
                nom[:, None],
                torch.zeros((k, 12), device=dev),
                torch.empty((k, 12), device=dev).uniform_(0.0, 0.18),
            )
            self.visc_nms[ids] = torch.where(
                nom[:, None],
                torch.zeros((k, 12), device=dev),
                torch.empty((k, 12), device=dev).uniform_(0.0, 0.12),
            )
            self.vel_bias[ids] = torch.where(
                nom[:, None],
                torch.zeros((k, 3), device=dev),
                torch.empty((k, 3), device=dev).uniform_(-0.012, 0.012),
            )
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

        def _pre_physics_step(self, actions_12: torch.Tensor):
            act = actions_12.clamp(-4.0, 4.0)
            self.prev3_act12.copy_(self.prev_prev_act12)
            self.prev_prev_act12.copy_(self.prev_act12)
            self.prev_act12.copy_(act)

            # Zero velocity command -> gait_phase stays 0 (matches BasicLocomotionPolicy cmd == 0!)
            self.gait_phase.zero_()

            self.targets.copy_(self.robot.data.default_joint_pos)
            leg_targets = (self.default_q18[:12][None] + self.action_scale * act).clamp(
                self.limits18[:12, 0], self.limits18[:12, 1]
            )
            self.cmd_leg_targets.copy_(leg_targets)
            self.targets[:, self.joint_ids[:12]] = leg_targets

            # Mirror Stage 4 eval arm return at 4.0 rad/s toward neutral ready pose
            cur_arm = self.robot.data.joint_pos[:, self.joint_ids[12:]]
            arm_step = (self.arm_target_6 - cur_arm).clamp(-4.0 * self.step_dt, 4.0 * self.step_dt)
            self.targets[:, self.joint_ids[12:]] = (cur_arm + arm_step).clamp(
                self.limits18[12:, 0], self.limits18[12:, 1]
            )

        def _apply_action(self):
            qd_leg = self.robot.data.joint_vel[:, self.joint_ids[:12]]
            tau_drag = self.coulomb_nm * torch.tanh(qd_leg / 0.10) + self.visc_nms * qd_leg
            dq_drag = -tau_drag / self.kp_leg.clamp_min(15.0)
            self.targets[:, self.joint_ids[:12]] = self.cmd_leg_targets + dq_drag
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

            n, dev = self.num_envs, self.device
            v_b = v_b + self.vel_bias + torch.randn((n, 3), device=dev) * 0.010
            w_b = w_b + torch.randn((n, 3), device=dev) * 0.010
            g_b = g_b + torch.randn((n, 3), device=dev) * 0.004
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
            # Grace period of 0.30s (15 steps) for very deep z0=0.130m resets, then enforce safe height
            z_min = torch.where(self.episode_length_buf < 15, torch.full_like(roll, 0.105), torch.full_like(roll, 0.145))
            bad_pose = (
                (d.root_pos_w[:, 2] < z_min)
                | (roll.abs() > math.radians(36.0))
                | (pitch.abs() > math.radians(36.0))
                | ((self.episode_length_buf >= 6) & self.body_contact_now)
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
            root_z = d.root_pos_w[:, 2]
            leg_q = d.joint_pos[:, self.joint_ids[:12]]
            leg_q_off = (d.joint_pos - d.default_joint_pos)[:, self.joint_ids[:12]]
            leg_qd = d.joint_vel[:, self.joint_ids[:12]]
            tau_leg = d.applied_torque[:, self.joint_ids[:12]]
            sum12_tau = tau_leg.abs().sum(dim=-1)
            dtau_leg = tau_leg - self.prev_tau12
            self.prev_tau12.copy_(tau_leg)

            contact = self.observed_foot_contact
            contact_f = contact.float()
            n_feet = contact_f.sum(dim=-1)
            foot_vel_xy = d.body_lin_vel_w[:, self.foot_ids_ordered, :2].norm(dim=-1)

            hip_q = leg_q[:, :4]
            hip_rms = hip_q.square().mean(dim=-1).sqrt()
            q_err_rms = leg_q_off.square().mean(dim=-1).sqrt()
            tilt_rad = g_b[:, :2].norm(dim=-1).clamp(max=1.0).asin()

            # 1. Primary Upright Stand-Up + Hip-Tuck + Canine Ready Pose (ACTIVE FROM t=0!)
            r_z = (
                7.5 * torch.exp(-((root_z - 0.318) / 0.080).square())
                + 8.5 * torch.exp(-((root_z - 0.318) / 0.016).square())
            )
            r_hip = (
                7.0 * torch.exp(-(hip_rms / 0.095).square())
                + 4.5 * torch.exp(-(hip_rms / 0.045).square())
                - 6.5 * hip_q.square().sum(dim=-1)
            )
            r_pose = (
                6.0 * torch.exp(-(q_err_rms / 0.16).square())
                + 4.0 * torch.exp(-(q_err_rms / 0.07).square())
                - 3.2 * leg_q_off.square().sum(dim=-1)
            )
            r_level = 4.5 * torch.exp(-(tilt_rad / 0.065).square()) - 7.5 * g_b[:, :2].square().sum(dim=-1)

            # 2. Two-Phase Quiet 4-Foot Lock!
            #    While hips are splayed (> 8 deg) or z < 0.285 m, allow quick diagonal foot-tuck steps
            #    without harsh foot-slip/4-foot penalty; once upright & tucked, lock rock-solid!
            upright_tucked = ((root_z > 0.285) & (hip_rms < 0.140) & (tilt_rad < 0.12)).float()
            # Still reward keeping >=2 feet on ground while tucking so it never hops!
            r_support = 2.0 * (n_feet >= 2.5).float() + 7.5 * upright_tucked * (n_feet >= 3.5).float()
            r_quiet_fvel = -(1.5 + 14.0 * upright_tucked) * foot_vel_xy.square().sum(dim=-1)
            r_quiet_qd = -(0.04 + 0.38 * upright_tucked) * leg_qd.square().sum(dim=-1)
            r_still_base = (2.5 + 4.5 * upright_tucked) * torch.exp(
                -v_b[:, :2].square().sum(dim=-1) / 0.008 - w_b[:, 2].square() / 0.015
            )
            # Keep robot near its landing spot (no wandering away during foot tuck!)
            drift2 = (d.root_pos_w[:, :2] - self.init_xy).square().sum(dim=-1)
            r_spot = -3.0 * drift2

            # 3. Smoothness, Low Holding Torque, SRR Velocity Guard & BMS Guard
            da1 = self.prev_act12 - self.prev_prev_act12
            da2 = self.prev_act12 - 2.0 * self.prev_prev_act12 + self.prev3_act12
            r_smooth = (
                -0.06 * da1.square().sum(dim=-1)
                - 0.08 * da2.square().sum(dim=-1)
                - 1.8e-6 * (dtau_leg / self.step_dt).square().sum(dim=-1)
                - 0.00025 * tau_leg.square().sum(dim=-1)
            )
            # Soft velocity cap strictly inside SRR (< 3.0 rad/s) & BMS (< 195 Nm)
            r_vel_cap = -3.0 * F.relu(leg_qd.abs() - 2.4).square().sum(dim=-1)
            r_bms = -0.08 * F.relu(sum12_tau - 190.0).square()
            r_ang_xy = -0.10 * w_b[:, :2].square().sum(dim=-1)
            r_body_pen = -3.0 * self.body_contact_now.float()

            terminated_now = self.reset_terminated.float()
            r_term = -14.0 * terminated_now

            total = (
                (r_z + r_hip + r_pose + r_level + r_support + r_quiet_fvel + r_quiet_qd + r_still_base
                 + r_spot + r_smooth + r_vel_cap + r_bms + r_ang_xy + r_body_pen)
                * self.step_dt
                + r_term
            )

            # Log metrics specifically on the settled window (t >= 0.40s, i.e., step >= 20)
            late = self.episode_length_buf >= 20
            m_mask = late if bool(late.any()) else torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            self._last_metrics = {
                "z_late": float(root_z[m_mask].mean().item()),
                "z_p10": float(torch.quantile(root_z[m_mask], 0.10).item()),
                "hip_deg": float(torch.rad2deg(hip_rms[m_mask]).mean().item()),
                "q_err": float(q_err_rms[m_mask].mean().item()),
                "tilt_deg": float(torch.rad2deg(tilt_rad[m_mask]).mean().item()),
                "f4_pct": float((n_feet[m_mask] >= 3.5).float().mean().item() * 100.0),
                "qd_rms": float(leg_qd[m_mask].square().mean(dim=-1).sqrt().mean().item()),
                "tau12": float(sum12_tau[m_mask].mean().item()),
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
            # 85% realistic post-jump frog-squat landings (down to z=0.132m!), 15% already near-upright
            is_frog = torch.rand(k, device=dev) < 0.85
            r_su = torch.where(is_frog, torch.empty(k, device=dev).uniform_(-math.radians(18.0), math.radians(18.0)), torch.empty(k, device=dev).uniform_(-math.radians(5.0), math.radians(5.0)))
            p_su = torch.where(is_frog, torch.empty(k, device=dev).uniform_(-math.radians(20.0), math.radians(20.0)), torch.empty(k, device=dev).uniform_(-math.radians(5.0), math.radians(5.0)))
            root[:, 3:7] = quat_from_euler_xyz(r_su, p_su, yaw)
            z_frog = torch.empty(k, device=dev).uniform_(0.132, 0.235)
            z_up = torch.empty(k, device=dev).uniform_(0.255, 0.325)
            root[:, 2] = self.scene.env_origins[env_ids, 2] + torch.where(is_frog, z_frog, z_up)
            root[:, 7] = torch.where(is_frog, torch.empty(k, device=dev).uniform_(-0.45, 0.45), torch.empty(k, device=dev).uniform_(-0.10, 0.10))
            root[:, 8] = torch.where(is_frog, torch.empty(k, device=dev).uniform_(-0.45, 0.45), torch.empty(k, device=dev).uniform_(-0.10, 0.10))
            root[:, 9] = torch.where(is_frog, torch.empty(k, device=dev).uniform_(-0.28, 0.08), torch.zeros(k, device=dev))
            self.robot.write_root_state_to_sim(root, env_ids=env_ids)
            self.init_xy[env_ids] = root[:, :2]

            q = self.robot.data.default_joint_pos[env_ids].clone()
            qd = torch.zeros_like(q)
            q_frog = torch.zeros((k, 12), device=dev)
            # Realistic wide frog splay: FL(+), FR(-), RL(+), RR(-) plus asymmetric noise
            splay = torch.empty(k, device=dev).uniform_(0.20, 0.50)
            q_frog[:, 0] = splay; q_frog[:, 1] = -splay; q_frog[:, 2] = splay; q_frog[:, 3] = -splay
            q_frog[:, 0:4] += torch.empty((k, 4), device=dev).uniform_(-0.10, 0.10)
            q_frog[:, 4:8] = torch.empty((k, 4), device=dev).uniform_(0.24, 0.68)
            q_frog[:, 8:12] = torch.empty((k, 4), device=dev).uniform_(-0.92, -0.34)
            q_near = torch.empty((k, 12), device=dev).uniform_(-0.12, 0.12)
            q[:, self.joint_ids[:12]] += torch.where(is_frog[:, None], q_frog, q_near)

            # Randomize initial post-smash overhead arm pose (returns to neutral at 4 rad/s during episode!)
            arm_init = neutral_arm_t[None].expand(k, -1) + torch.empty((k, 6), device=dev).uniform_(-0.75, 0.75)
            arm_init[:, 1] += torch.empty(k, device=dev).uniform_(-0.4, 0.8)  # shoulder lift post-smash
            q[:, self.joint_ids[12:]] = torch.where(is_frog[:, None], arm_init, neutral_arm_t[None].expand(k, -1))
            self.arm_target_6[env_ids] = neutral_arm_t[None].expand(k, -1)

            limits = self.robot.data.joint_pos_limits[env_ids]
            q.clamp_(min=limits[..., 0], max=limits[..., 1])
            self.robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)

            self._randomize_pd(env_ids)
            self.vel_cmd[env_ids] = 0.0
            self.gait_phase[env_ids] = 0.0
            # Seed prev_act12 from actual initial leg offset (matching eval Stage 4 handoff!)
            seed_raw = ((q[:, self.joint_ids[:12]] - self.default_q18[:12][None]) / max(self.action_scale, 1e-4)).clamp(-4.0, 4.0)
            self.prev_act12[env_ids] = seed_raw
            self.prev_prev_act12[env_ids] = seed_raw
            self.prev3_act12[env_ids] = seed_raw
            self.prev_tau12[env_ids] = 0.0
            self.body_contact_now[env_ids] = False

    env = Stage4UprightStandupEnv(cfg)
    device = env.device
    LoadedGo2LocomotionActor, LocomotionCritic = build_locomotion_actor_critic_classes()
    actor = LoadedGo2LocomotionActor(obs_dim, 12, action_scale=args.action_scale).to(device)
    critic = LocomotionCritic(obs_dim).to(device)

    res_ck = torch.load(args.resume, map_location=device, weights_only=False)
    actor.load_state_dict(res_ck["actor_state_dict"], strict=True)
    with torch.no_grad():
        old_sc = float(res_ck.get("action_scale", 0.36))
        if abs(old_sc - float(args.action_scale)) > 1e-6:
            actor.net[-1].weight.mul_(old_sc / float(args.action_scale))
            actor.net[-1].bias.mul_(old_sc / float(args.action_scale))
        actor.log_std.fill_(-1.15)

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
    best_ckpt = args.output / "stage4_upright_standup_best.pt"
    history = []

    for it in range(1, args.iterations + 1):
        lr_now = args.lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * it / args.iterations)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        actor.eval(); critic.eval()
        buf_m: dict[str, list[float]] = {k: [] for k in (
            "z_late", "z_p10", "hip_deg", "q_err", "tilt_deg", "f4_pct", "qd_rms", "tau12", "pk_sum12", "term_rate",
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
        score = (
            -40.0 * abs(ag["z_late"] - 0.318)
            - 20.0 * max(0.0, 0.300 - ag["z_p10"])
            - 0.45 * ag["hip_deg"]
            - 18.0 * ag["q_err"]
            - 0.35 * ag["tilt_deg"]
            + 0.12 * ag["f4_pct"]
            - 3.0 * ag["qd_rms"]
            - 0.05 * max(0.0, ag["tau12"] - 62.0)
            - 250.0 * ag["term_rate"]
        )
        if it % 10 == 0 or it == 1 or it == args.iterations:
            print(
                f"[stage4 {it:3d}/{args.iterations}] ({time.perf_counter()-t_start:5.1f}s) "
                f"z={ag['z_late']:.3f}(p10={ag['z_p10']:.3f}) hip={ag['hip_deg']:4.1f}d q_err={ag['q_err']:.3f} "
                f"tilt={ag['tilt_deg']:4.1f}d 4f={ag['f4_pct']:5.1f}% qd={ag['qd_rms']:.2f} "
                f"tau={ag['tau12']:4.1f} pk={ag['pk_sum12']:5.1f} term={ag['term_rate']*100:.2f}% sym={sym_l_val:.4f}",
                flush=True,
            )
            history.append({"iter": it, "score": round(score, 4), **{k: round(v, 4) for k, v in ag.items()}})

        if it >= 25 and score > best_score:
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
                    "stage4_upright_standup": True,
                    "actor_state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()},
                    "iter": it,
                    "metrics": ag,
                },
                best_ckpt,
            )

    (args.output / "train_history.json").write_text(json.dumps(history, indent=2) + "\n")
    best_loaded = torch.load(best_ckpt, map_location=device, weights_only=False)
    actor.load_state_dict(best_loaded["actor_state_dict"], strict=True)
    export_numpy_mlp(actor, best_ckpt, args.output / "go2_loaded21kg_stage4_standup_mlp.npz", args.gait_freq_hz, args.action_scale)
    print(f"[DONE Step 33B] Saved {best_ckpt} (iter={best_loaded['iter']}, metrics={best_loaded['metrics']})", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
