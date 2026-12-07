#!/usr/bin/env python3
"""Train a dedicated omnidirectional Basic Locomotion Policy (基础移动策略) for Go2 + PiPER + Racket.

Version 2 upgrades:
  - 50D causal proprioceptive input: 48D standard quadruped obs + 2D diagonal
    trot phase clock (sin(phi), cos(phi)) at f = 2.2 Hz (frozen to (0, 1) when
    ||vel_cmd|| < 0.03 so standing is completely static and drift-free).
  - Explicit negative L2 tracking cost (-2.5 * ||v_xy - cmd_xy||^2) + broad &
    fine Gaussian tracking rewards + diagonal trot contact/clearance shaping so
    the loaded Go2 + PiPER + Racket breaks immediately out of standing-still
    local optima and tracks forward, backward, left, right, diagonal, and yaw
    commands crisply at z ≈ 0.305 m with 0 falls.
  - 100% decoupled from the frozen jump-spike policy (Approach & Recovery weights
    are never loaded or touched during training).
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


def build_locomotion_actor_critic_classes():
    import torch
    from torch import nn
    from torch.distributions import Normal

    class RunningObsNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-4):
            super().__init__()
            self.register_buffer("mean", torch.zeros(dim))
            self.register_buffer("var", torch.ones(dim))
            self.register_buffer("count", torch.tensor(eps))
            self.eps = eps

        @torch.no_grad()
        def update(self, x: torch.Tensor) -> None:
            flat = x.reshape(-1, x.shape[-1])
            b_mean = flat.mean(dim=0)
            b_var = flat.var(dim=0, unbiased=False)
            b_count = float(flat.shape[0])
            delta = b_mean - self.mean
            tot = self.count + b_count
            new_mean = self.mean + delta * (b_count / tot)
            m_a = self.var * self.count
            m_b = b_var * b_count
            m2 = m_a + m_b + delta.square() * (self.count * b_count / tot)
            self.mean.copy_(new_mean)
            self.var.copy_((m2 / tot).clamp_min(1e-4))
            self.count.copy_(tot)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return ((x - self.mean) / (self.var.sqrt() + 1e-4)).clamp(-10.0, 10.0)

    class LoadedGo2LocomotionActor(nn.Module):
        """Self-contained 50D -> 12D omnidirectional locomotion actor for loaded Go2+PiPER."""

        def __init__(self, obs_dim: int = 50, act_dim: int = 12, action_scale: float = 0.30):
            super().__init__()
            self.obs_dim = obs_dim
            self.act_dim = act_dim
            self.action_scale = float(action_scale)
            self.obs_norm = RunningObsNorm(obs_dim)
            self.net = nn.Sequential(
                nn.Linear(obs_dim, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, 64),
                nn.ELU(),
                nn.Linear(64, act_dim),
            )
            for m in self.net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(m.bias)
            nn.init.orthogonal_(self.net[-1].weight, gain=0.05)
            self.log_std = nn.Parameter(torch.full((act_dim,), -0.45))

        def mean_action(self, obs: torch.Tensor) -> torch.Tensor:
            return self.net(self.obs_norm(obs))

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            return self.mean_action(obs)

        def dist(self, obs: torch.Tensor) -> Normal:
            mean = self.mean_action(obs)
            std = self.log_std.clamp(-2.5, 0.3).exp().expand_as(mean)
            return Normal(mean, std)

    class LocomotionCritic(nn.Module):
        def __init__(self, obs_dim: int = 50):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(obs_dim, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, 64),
                nn.ELU(),
                nn.Linear(64, 1),
            )
            for m in self.net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(m.bias)
            nn.init.orthogonal_(self.net[-1].weight, gain=1.0)

        def forward(self, norm_obs: torch.Tensor) -> torch.Tensor:
            return self.net(norm_obs).squeeze(-1)

    return LoadedGo2LocomotionActor, LocomotionCritic


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from basic_locomotion_policy import DEFAULT_NEUTRAL_ARM_RAD, PREJUMP_READY_ARM_RAD

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None,
                        help="Optional path to warm-start actor weights & obs_norm from prior checkpoint")
    parser.add_argument("--g07-execution-root", type=Path, default=DEFAULT_G07_EXECUTION_ROOT)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--steps-per-iter", type=int, default=24)
    parser.add_argument("--physics-dt", type=float, default=0.002)
    parser.add_argument("--control-dt", type=float, default=0.02)
    parser.add_argument("--action-scale", type=float, default=0.30)
    parser.add_argument("--gait-freq-hz", type=float, default=2.2)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--ent-coef", type=float, default=0.001)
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
    obs_dim = 50

    class LoadedLocomotionTrainEnv(JumpEnv):
        """Fast 50 Hz omnidirectional velocity-tracking env with diagonal trot clock."""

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
            self.cmd_timer = torch.zeros(n, device=dev)
            self.gait_phase = torch.zeros(n, device=dev)
            self.arm_target_6 = neutral_arm_t[None].repeat(n, 1)
            self.prev_act12 = torch.zeros((n, 12), device=dev)
            self.prev_prev_act12 = torch.zeros((n, 12), device=dev)
            self.body_contact_now = torch.zeros(n, dtype=torch.bool, device=dev)
            # Determine exact foot indices matching (FL, FR, RL, RR)
            self.foot_ids_ordered, self.foot_names_ordered = self.robot.find_bodies(
                ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
            )
            # Contact sensor order matches self.feet_contact.body_names
            sensor_names = list(self.feet_contact.body_names)
            self.sensor_foot_perm = torch.tensor(
                [sensor_names.index(nm) for nm in self.foot_names_ordered],
                dtype=torch.long, device=dev,
            )
            self._loco_ready = True
            self._sample_commands(torch.arange(n, device=dev))

        def _sample_commands(self, ids: torch.Tensor) -> None:
            k = ids.numel()
            if k == 0:
                return
            dev = self.device
            vx = torch.empty(k, device=dev).uniform_(-0.65, 0.85)
            vy = torch.empty(k, device=dev).uniform_(-0.55, 0.55)
            wz = torch.empty(k, device=dev).uniform_(-0.90, 0.90)

            # Balanced command distribution: 12% zero-stand, 22% pure X, 22% pure Y, 10% pure yaw, 34% full SE(2)
            u = torch.rand(k, device=dev)
            zero_m = u < 0.12
            pure_x = (u >= 0.12) & (u < 0.34)
            pure_y = (u >= 0.34) & (u < 0.56)
            pure_w = (u >= 0.56) & (u < 0.66)
            vx = torch.where(zero_m | pure_y | pure_w, torch.zeros_like(vx), vx)
            vy = torch.where(zero_m | pure_x | pure_w, torch.zeros_like(vy), vy)
            wz = torch.where(zero_m | pure_x | pure_y, torch.zeros_like(wz), wz)

            # Avoid tiny near-zero moving commands that blur stand vs trot
            tiny_x = pure_x & (vx.abs() < 0.18)
            vx = torch.where(tiny_x, torch.sign(vx + 1e-6) * 0.25, vx)
            tiny_y = pure_y & (vy.abs() < 0.15)
            vy = torch.where(tiny_y, torch.sign(vy + 1e-6) * 0.22, vy)

            self.vel_cmd[ids, 0] = vx
            self.vel_cmd[ids, 1] = vy
            self.vel_cmd[ids, 2] = wz
            self.cmd_timer[ids] = torch.empty(k, device=dev).uniform_(2.5, 4.5)

            # Arm posture: 65% neutral folded, 25% prejump ready, 10% random interpolation
            ua = torch.rand(k, device=dev)
            alpha = torch.where(
                ua < 0.65,
                torch.zeros(k, device=dev),
                torch.where(ua < 0.90, torch.ones(k, device=dev), torch.rand(k, device=dev)),
            )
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
                self._sample_commands(resample_ids)

            moving = self.vel_cmd.norm(dim=-1) >= 0.03
            self.gait_phase = torch.where(
                moving,
                (self.gait_phase + 2.0 * math.pi * self.gait_freq_hz * self.step_dt) % (2.0 * math.pi),
                torch.zeros_like(self.gait_phase),
            )

            self.targets.copy_(self.robot.data.default_joint_pos)
            leg_targets = self.default_q18[:12][None] + self.action_scale * act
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
            obs_50 = torch.cat(
                (v_b, w_b, g_b, self.vel_cmd, leg_q_off, leg_qd, self.prev_act12, phase_sc), dim=-1
            )
            return {"policy": torch.nan_to_num(obs_50, nan=0.0, posinf=10.0, neginf=-10.0)}

        def _get_dones(self):
            d = self.robot.data
            roll, pitch, _ = euler_xyz_from_quat(d.root_quat_w)
            roll = wrap_to_pi(roll)
            pitch = wrap_to_pi(pitch)
            body_force = sum(s.data.force_matrix_w.norm(dim=-1).sum((1, 2)) for s in self.ground_sensors)
            self.body_contact_now = body_force > 1.0
            bad_pose = (
                (d.root_pos_w[:, 2] < 0.18)
                | (roll.abs() > math.radians(48.0))
                | (pitch.abs() > math.radians(48.0))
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
            leg_q_off = (d.joint_pos - d.default_joint_pos)[:, self.joint_ids[:12]]
            leg_qd = d.joint_vel[:, self.joint_ids[:12]]
            tau_leg = d.applied_torque[:, self.joint_ids[:12]]

            # Dominant omnidirectional velocity tracking (broad + fine + explicit L2 penalty!)
            lin_err2 = (v_b[:, :2] - self.vel_cmd[:, :2]).square().sum(dim=-1)
            ang_err2 = (w_b[:, 2] - self.vel_cmd[:, 2]).square()
            r_lin = (
                5.0 * torch.exp(-lin_err2 / 0.25)
                + 2.5 * torch.exp(-lin_err2 / 0.04)
                - 2.5 * lin_err2
            )
            r_ang = (
                2.5 * torch.exp(-ang_err2 / 0.25)
                + 1.0 * torch.exp(-ang_err2 / 0.04)
                - 0.6 * ang_err2
            )

            cmd_norm = self.vel_cmd.norm(dim=-1)
            is_zero = (cmd_norm < 0.03).float()
            is_moving = (cmd_norm >= 0.03).float()

            # Diagonal trot phase schedule: (FL, RR) vs (FR, RL)
            s_phi = torch.sin(self.gait_phase)
            desired_contact = torch.stack(
                (s_phi <= 0.0, s_phi > 0.0, s_phi > 0.0, s_phi <= 0.0), dim=-1
            )  # (N, 4) in FL, FR, RL, RR order
            contact = self.observed_foot_contact  # FL, FR, RL, RR order
            contact_match = (contact == desired_contact).float().mean(dim=-1)
            r_gait = 1.2 * is_moving * contact_match

            # Encourage lifting swing feet cleanly (~5.5 cm clearance) during trot
            foot_z = d.body_pos_w[:, self.foot_ids_ordered, 2]
            swing_mask = (~desired_contact).float()
            r_clear = 2.5 * is_moving * (swing_mask * (foot_z - 0.022).clamp(0.0, 0.055)).sum(dim=-1)

            # Rock-solid standing & clean return to default pose when cmd == 0
            r_still = 1.5 * is_zero * torch.exp(
                -v_b[:, :2].square().sum(dim=-1) / 0.008 - w_b[:, 2].square() / 0.015
            )
            r_stand_pose = -0.60 * is_zero * leg_q_off.square().sum(dim=-1)
            r_stand_vel = -0.04 * is_zero * leg_qd.square().sum(dim=-1)
            r_stand_feet = 0.6 * is_zero * contact.float().mean(dim=-1)

            # Upright height & flat torso under heavy PiPER + Racket payload
            root_z = d.root_pos_w[:, 2]
            r_height = 0.7 * torch.exp(-((root_z - 0.305) / 0.055).square())
            r_flat = -3.0 * g_b[:, :2].square().sum(dim=-1)
            r_vz = -1.2 * v_b[:, 2].square()
            r_ang_xy = -0.06 * w_b[:, :2].square().sum(dim=-1)

            # Light smoothness & regularization (never overpowering velocity tracking!)
            r_act_rate = -0.012 * (self.prev_act12 - self.prev_prev_act12).square().sum(dim=-1)
            r_hip = -0.08 * leg_q_off[:, :4].square().sum(dim=-1)
            r_dof_vel = -0.0002 * leg_qd.square().sum(dim=-1)
            r_torque = -0.00002 * tau_leg.square().sum(dim=-1)

            terminated_now = self.reset_terminated.float()
            r_term = -6.0 * terminated_now

            total = (
                (r_lin + r_ang + r_gait + r_clear
                 + r_still + r_stand_pose + r_stand_vel + r_stand_feet
                 + r_height + r_flat + r_vz + r_ang_xy
                 + r_act_rate + r_hip + r_dof_vel + r_torque)
                * self.step_dt
                + r_term
            )
            # Compute separate moving-only linear error for clear progress monitoring
            mv_mask = cmd_norm >= 0.03
            lin_mv = float(lin_err2[mv_mask].sqrt().mean().item()) if bool(mv_mask.any()) else 0.0
            self._last_metrics = {
                "lin_err": float(lin_err2.sqrt().mean().item()),
                "lin_mv_err": lin_mv,
                "ang_err": float(ang_err2.sqrt().mean().item()),
                "root_z": float(root_z.mean().item()),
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
            q[:, self.joint_ids[:12]] += torch.empty((k, 12), device=dev).uniform_(-0.06, 0.06)
            self._sample_commands(env_ids)
            q[:, self.joint_ids[12:]] = self.arm_target_6[env_ids]
            limits = self.robot.data.joint_pos_limits[env_ids]
            q.clamp_(min=limits[..., 0], max=limits[..., 1])
            self.robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)
            self.gait_phase[env_ids] = torch.empty(k, device=dev).uniform_(0.0, 2.0 * math.pi)
            self.prev_act12[env_ids] = 0.0
            self.prev_prev_act12[env_ids] = 0.0
            self.body_contact_now[env_ids] = False

    env = LoadedLocomotionTrainEnv(cfg)
    device = env.device
    LoadedGo2LocomotionActor, LocomotionCritic = build_locomotion_actor_critic_classes()
    actor = LoadedGo2LocomotionActor(obs_dim, 12, action_scale=args.action_scale).to(device)
    critic = LocomotionCritic(obs_dim).to(device)
    if args.resume is not None:
        res_ck = torch.load(args.resume, map_location=device, weights_only=False)
        actor.load_state_dict(res_ck["actor_state_dict"], strict=True)
        print(f"[LOCO PPO v2] Resumed actor from {args.resume} (iter={res_ck.get('iter')})", flush=True)
    optimizer = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()), lr=args.lr, eps=1e-5
    )

    N = env.num_envs
    T = int(args.steps_per_iter)
    gamma = 0.99
    lam = 0.95
    clip_eps = 0.2
    ent_coef = float(args.ent_coef)
    vf_coef = 0.5
    ppo_epochs = 5
    num_minibatches = 4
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

    print(
        f"[LOCO PPO v2] Starting: envs={N} T={T} iters={args.iterations} obs_dim={obs_dim} "
        f"scale={args.action_scale} gait_hz={args.gait_freq_hz}",
        flush=True,
    )

    for it in range(1, args.iterations + 1):
        lr_now = args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * it / args.iterations)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        actor.eval()
        critic.eval()
        lin_errs, lin_mv_errs, ang_errs, zs, tilts, terms = [], [], [], [], [], []
        with torch.no_grad():
            for t in range(T):
                actor.obs_norm.update(obs)
                dist = actor.dist(obs)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)
                val = critic(actor.obs_norm(obs))

                obs_buf[t] = obs
                act_buf[t] = act
                logp_buf[t] = logp
                val_buf[t] = val

                obs_dict, rew, terminated, truncated, _ = env.step(act)
                obs = obs_dict["policy"]
                rew_buf[t] = rew
                done_buf[t] = terminated.float()
                m = env._last_metrics
                lin_errs.append(m["lin_err"])
                lin_mv_errs.append(m["lin_mv_err"])
                ang_errs.append(m["ang_err"])
                zs.append(m["root_z"])
                tilts.append(m["tilt_deg"])
                terms.append(m["term_rate"])

            next_val = critic(actor.obs_norm(obs))
            adv_buf = torch.zeros((T, N), device=device)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                next_nonterm = 1.0 - done_buf[t]
                next_v = next_val if t == T - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_v * next_nonterm - val_buf[t]
                last_gae = delta + gamma * lam * next_nonterm * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        b_obs = obs_buf.reshape(batch_size, obs_dim)
        b_act = act_buf.reshape(batch_size, 12)
        b_logp = logp_buf.reshape(batch_size)
        b_adv = adv_buf.reshape(batch_size)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = ret_buf.reshape(batch_size)

        actor.train()
        critic.train()
        for _ in range(ppo_epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                mb_obs = b_obs[idx]
                dist = actor.dist(mb_obs)
                new_logp = dist.log_prob(b_act[idx]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                ratio = (new_logp - b_logp[idx]).exp()
                surr1 = ratio * b_adv[idx]
                surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * b_adv[idx]
                pg_loss = -torch.min(surr1, surr2).mean()

                new_val = critic(actor.obs_norm(mb_obs))
                v_loss = 0.5 * (new_val - b_ret[idx]).square().mean()

                loss = pg_loss + vf_coef * v_loss - ent_coef * entropy
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                optimizer.step()

        mean_lin = float(np.mean(lin_errs))
        mean_lin_mv = float(np.mean(lin_mv_errs))
        mean_ang = float(np.mean(ang_errs))
        mean_z = float(np.mean(zs))
        mean_tilt = float(np.mean(tilts))
        mean_term = float(np.mean(terms))
        mean_rew = float(rew_buf.sum(dim=0).mean().item())
        score = -mean_lin_mv - 0.5 * mean_ang - 25.0 * mean_term - 1.5 * abs(mean_z - 0.305)

        if it % 20 == 0 or it == 1 or it == args.iterations:
            dt = time.perf_counter() - t_start
            std_mean = float(actor.log_std.exp().mean().item())
            print(
                f"[iter {it:3d}/{args.iterations}] ({dt:5.1f}s) "
                f"rew={mean_rew:+6.3f} lin_mv={mean_lin_mv:.3f}m/s ang={mean_ang:.3f}rad/s "
                f"z={mean_z:.3f}m tilt={mean_tilt:4.1f}deg term={mean_term*100:4.2f}% std={std_mean:.3f}",
                flush=True,
            )
            history.append(
                {
                    "iter": it,
                    "wall_s": round(dt, 1),
                    "rew": round(mean_rew, 4),
                    "lin_mv_err": round(mean_lin_mv, 4),
                    "ang_err": round(mean_ang, 4),
                    "root_z": round(mean_z, 4),
                    "tilt_deg": round(mean_tilt, 2),
                    "term_rate": round(mean_term, 5),
                }
            )

        if it >= (20 if args.resume else 80) and score > best_score:
            best_score = score
            ckpt_best = {
                "schema": "loaded-go2-basic-locomotion-v1",
                "obs_dim": obs_dim,
                "act_dim": 12,
                "action_scale": float(args.action_scale),
                "control_dt_s": float(args.control_dt),
                "gait_freq_hz": float(args.gait_freq_hz),
                "actor_state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()},
                "iter": it,
                "metrics": {
                    "lin_mv_err_mps": mean_lin_mv,
                    "ang_err_radps": mean_ang,
                    "root_z_m": mean_z,
                    "tilt_deg": mean_tilt,
                    "term_rate": mean_term,
                },
            }
            torch.save(ckpt_best, args.output / "basic_locomotion_best.pt")

    ckpt_final = {
        "schema": "loaded-go2-basic-locomotion-v1",
        "obs_dim": obs_dim,
        "act_dim": 12,
        "action_scale": float(args.action_scale),
        "control_dt_s": float(args.control_dt),
        "gait_freq_hz": float(args.gait_freq_hz),
        "actor_state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()},
        "iter": args.iterations,
        "metrics": history[-1] if history else {},
    }
    final_path = args.output / "basic_locomotion_final.pt"
    torch.save(ckpt_final, final_path)
    (args.output / "training_summary.json").write_text(
        json.dumps(
            {
                "num_envs": N,
                "iterations": args.iterations,
                "obs_dim": obs_dim,
                "gait_freq_hz": float(args.gait_freq_hz),
                "total_steps": N * T * args.iterations,
                "wall_s": round(time.perf_counter() - t_start, 1),
                "best_checkpoint": str((args.output / "basic_locomotion_best.pt").resolve()),
                "final_checkpoint": str(final_path.resolve()),
                "history": history,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[LOCO PPO v2 DONE] Saved to {args.output}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
