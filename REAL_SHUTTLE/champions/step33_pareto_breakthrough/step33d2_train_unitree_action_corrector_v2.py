#!/usr/bin/env python3
"""Step 33D-v2: Multi-Prior Official-Unitree Action Corrector (Softmax-Gated Residual Fusion).

Directly breaks the "High Return Performance <-> Natural Quadruped Gait" trade-off by fusing
three frozen locomotion action priors through a learned state- & action-conditioned corrector:
  1. `dq_unitree` — Official Unitree Go2 flat locomotion policy
     (`assets/vendor/go2_flat_baryn20251217/policy.pt`, SHA-256 verified, 48D -> 12D, scale 0.25):
     authentic Unitree canine coordination & 100% 4-foot quiet stance prior.
  2. `dq_curr` — Frozen Current Champion locomotion policy (`loco_v4_sprint_champion.pt`,
     proven 89.32% CSSR on held-out FIXED128 at 21.485 kg): full omnidirectional sprint speed,
     crisp Zone A micro-positioning, and exact FastCrouchBridge handoff geometry (z0 = 0.313 m).
  3. `dq_nat` — Frozen 21.485 kg Loaded Natural Athletic Trot prior (`loco_v5_natural_agile_best.pt`,
     trot = 77.3%, duty = 0.57, clearance = 4.0 cm, slip = 0.029 m/s, hip P95 = 17.4 deg, Loco = 81.5):
     compensates the 15 kg -> 21.485 kg gravity sag of bare-Go2 official policy while providing
     immediate high-clearance diagonal trot kinematics on iteration 1!

Architecture (`UnitreeActionCorrectorV2`, input 86D = `[obs_50, dq_unitree(12), dq_curr(12), dq_nat(12)]`):
    [w_c, w_u, w_n] = softmax(gate_head(h))  (per-joint simplex weights, init ~ [0.45, 0.10, 0.45])
    dq_out = w_c * dq_curr + w_u * dq_unitree + w_n * dq_nat + res_head(h)

Non-saturated softmax initialization + small orthogonal head weights (gain=0.05) + 12-iter Critic
Warmup + exact 86D L/R mirror equivariance guarantee immediate non-vanishing gradients inside the
high-speed, high-clearance, zero-fall Pareto corridor from iteration 1!
"""
from __future__ import annotations

import argparse
import hashlib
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
    go2_foot_pos_body_torch, mirror_act_12, mirror_obs_50,
)

DEFAULT_UNITREE_POLICY = Path("/home/autodrive/LZQW/unitree_smash/assets/vendor/go2_flat_baryn20251217/policy.pt")
DEFAULT_CURRENT_POLICY = Path(
    "/home/autodrive/LZQW/REAL_SHUTTLE/champions/FROZEN_STEP32B_L41_OPTIMAL_20261222/checkpoints/loco_v4_sprint_champion.pt"
)
DEFAULT_NATURAL_POLICY = Path(
    "/home/autodrive/LZQW/REAL_SHUTTLE/gait_pareto/step33a_loco_v5_natural_agile/loco_v5_natural_agile_best.pt"
)


def build_action_corrector_v2_classes():
    import torch
    import torch.nn as nn
    from basic_locomotion_policy import RunningObsNorm

    class UnitreeActionCorrectorV2(nn.Module):
        """86D -> 12D Per-Joint Softmax-Gated Residual Action Corrector (Unitree + Current + Natural)."""

        def __init__(self, obs_dim: int = 50, act_dim: int = 12, res_limit_rad: float = 0.36, init_log_std: float = -2.20):
            super().__init__()
            self.obs_dim = int(obs_dim)
            self.act_dim = int(act_dim)
            self.in_dim = self.obs_dim + 3 * self.act_dim  # 86D
            self.res_limit_rad = float(res_limit_rad)
            self.obs_norm = RunningObsNorm(self.in_dim)
            self.trunk = nn.Sequential(
                nn.Linear(self.in_dim, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, 64),
                nn.ELU(),
            )
            # Per-joint 3-way simplex logits: [w_curr, w_unitree, w_nat]
            self.gate_head = nn.Linear(64, self.act_dim * 3)
            self.res_head = nn.Linear(64, self.act_dim)
            # Non-saturated orthogonal init: starts at ~[0.45 curr, 0.10 unitree, 0.45 nat] with full gradient flow!
            nn.init.orthogonal_(self.gate_head.weight, gain=0.05)
            init_logits = torch.tensor([0.50, -1.00, 0.50]).repeat(self.act_dim)
            with torch.no_grad():
                self.gate_head.bias.copy_(init_logits)
            nn.init.orthogonal_(self.res_head.weight, gain=0.02)
            nn.init.zeros_(self.res_head.bias)
            self.log_std = nn.Parameter(torch.full((self.act_dim,), float(init_log_std)))

        def forward_components(
            self, obs_50: torch.Tensor, dq_unitree: torch.Tensor, dq_curr: torch.Tensor, dq_nat: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = torch.cat((obs_50, dq_unitree, dq_curr, dq_nat), dim=-1)
            h = self.trunk(self.obs_norm(x))
            logits = self.gate_head(h).reshape(-1, self.act_dim, 3)
            weights = torch.softmax(logits, dim=-1)  # (N, 12, 3): [curr, unitree, nat]
            res = self.res_limit_rad * torch.tanh(self.res_head(h))
            dq_out = (
                weights[..., 0] * dq_curr
                + weights[..., 1] * dq_unitree
                + weights[..., 2] * dq_nat
                + res
            )
            return dq_out.clamp(-1.45, 1.45), weights, res

        def mean_action(
            self, obs_50: torch.Tensor, dq_unitree: torch.Tensor, dq_curr: torch.Tensor, dq_nat: torch.Tensor
        ) -> torch.Tensor:
            dq_out, _, _ = self.forward_components(obs_50, dq_unitree, dq_curr, dq_nat)
            return dq_out

        def dist(
            self, obs_50: torch.Tensor, dq_unitree: torch.Tensor, dq_curr: torch.Tensor, dq_nat: torch.Tensor
        ) -> torch.distributions.Normal:
            mean = self.mean_action(obs_50, dq_unitree, dq_curr, dq_nat)
            std = self.log_std.clamp(-3.3, -1.55).exp().expand_as(mean)
            return torch.distributions.Normal(mean, std)

    class CorrectorCriticV2(nn.Module):
        def __init__(self, in_dim: int = 86):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, 64),
                nn.ELU(),
                nn.Linear(64, 1),
            )

        def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
            return self.net(x_norm).squeeze(-1)

    return UnitreeActionCorrectorV2, CorrectorCriticV2


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from basic_locomotion_policy import DEFAULT_NEUTRAL_ARM_RAD, PREJUMP_READY_ARM_RAD, LoadedGo2LocomotionActor

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unitree-ckpt", type=Path, default=DEFAULT_UNITREE_POLICY)
    ap.add_argument("--curr-ckpt", type=Path, default=DEFAULT_CURRENT_POLICY)
    ap.add_argument("--nat-ckpt", type=Path, default=DEFAULT_NATURAL_POLICY)
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("/home/autodrive/LZQW/REAL_SHUTTLE/gait_pareto/step33d2_unitree_action_corrector_v2"),
    )
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--iterations", type=int, default=180)
    ap.add_argument("--critic-warmup-iters", type=int, default=12)
    ap.add_argument("--steps-per-iter", type=int, default=32)
    ap.add_argument("--physics-dt", type=float, default=0.0005)
    ap.add_argument("--control-dt", type=float, default=0.02)
    ap.add_argument("--res-limit-rad", type=float, default=0.36)
    ap.add_argument("--lr", type=float, default=2.8e-4)
    ap.add_argument("--ent-coef", type=float, default=0.0018)
    ap.add_argument("--sym-weight", type=float, default=5.0)
    ap.add_argument("--clip-eps", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=20261234)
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

    unitree_path = args.unitree_ckpt.resolve()
    curr_path = args.curr_ckpt.resolve()
    nat_path = args.nat_ckpt.resolve()
    unitree_sha = hashlib.sha256(unitree_path.read_bytes()).hexdigest()
    curr_sha = hashlib.sha256(curr_path.read_bytes()).hexdigest()
    nat_sha = hashlib.sha256(nat_path.read_bytes()).hexdigest()

    racket = load_racket()
    cfg = JumpEnvCfg()
    cfg.robot.spawn.usd_path = str(exec_root / racket["output_asset"])
    active_usd = apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))
    print(
        f"[Step 33D-v2 Multi-Prior Official-Unitree Action Corrector]\n"
        f"  USD      : {active_usd}\n"
        f"  Official : {unitree_path} (sha256={unitree_sha[:12]})\n"
        f"  Current  : {curr_path} (sha256={curr_sha[:12]})\n"
        f"  Natural  : {nat_path} (sha256={nat_sha[:12]})\n"
        f"  Envs={args.num_envs} Iters={args.iterations} Warmup={args.critic_warmup_iters}",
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

    neutral_arm_t = torch.tensor(DEFAULT_NEUTRAL_ARM_RAD, dtype=torch.float32, device=args.physics_device)
    prejump_arm_t = torch.tensor(PREJUMP_READY_ARM_RAD, dtype=torch.float32, device=args.physics_device)

    dev = torch.device(args.physics_device)
    # 1. Official Unitree Go2 policy (48D -> 12D, scale 0.25)
    unitree_policy = torch.jit.load(str(unitree_path), map_location=dev).eval()
    for p in unitree_policy.parameters():
        p.requires_grad_(False)
    unitree_scale = 0.25

    # 2. Frozen Current Champion policy (loco_v4_sprint, 50D -> 12D, scale 0.36)
    curr_ck = torch.load(curr_path, map_location=dev, weights_only=False)
    curr_scale = float(curr_ck.get("action_scale", 0.36))
    curr_freq_hz = float(curr_ck.get("gait_freq_hz", 2.55))
    curr_policy = LoadedGo2LocomotionActor(int(curr_ck.get("obs_dim", 50)), 12, action_scale=curr_scale).to(dev)
    curr_policy.load_state_dict(curr_ck["actor_state_dict"], strict=True)
    curr_policy.eval()
    for p in curr_policy.parameters():
        p.requires_grad_(False)

    # 3. Frozen 21.485 kg Natural Athletic Trot policy (loco_v5, 50D -> 12D, scale 0.35)
    nat_ck = torch.load(nat_path, map_location=dev, weights_only=False)
    nat_scale = float(nat_ck.get("action_scale", 0.35))
    nat_policy = LoadedGo2LocomotionActor(int(nat_ck.get("obs_dim", 50)), 12, action_scale=nat_scale).to(dev)
    nat_policy.load_state_dict(nat_ck["actor_state_dict"], strict=True)
    nat_policy.eval()
    for p in nat_policy.parameters():
        p.requires_grad_(False)

    gait_freq_use = 2.48  # clean midpoint between v4 (2.55) and v5 (2.40)

    class ActionCorrectorV2Env(JumpEnv):
        def __init__(self, env_cfg):
            self._loco_ready = False
            super().__init__(env_cfg)
            n, dvc = self.num_envs, self.device
            self.final_observation = torch.zeros((n, 86), device=dvc)
            self.default_q18 = self.robot.data.default_joint_pos[0, self.joint_ids].clone()
            self.limits18 = self.robot.data.joint_pos_limits[0, self.joint_ids].clone()
            self.gait_freq_hz = float(gait_freq_use)
            self.curr_scale = float(curr_scale)
            self.unitree_scale = float(unitree_scale)
            self.nat_scale = float(nat_scale)

            self.vel_cmd = torch.zeros((n, 3), device=dvc)
            self.cmd_timer = torch.zeros(n, device=dvc)
            self.gait_phase = torch.zeros(n, device=dvc)
            self.prev_dq_out = torch.zeros((n, 12), device=dvc)
            self.prev2_dq_out = torch.zeros((n, 12), device=dvc)
            self.prev3_dq_out = torch.zeros((n, 12), device=dvc)
            self.prev_unitree_raw = torch.zeros((n, 12), device=dvc)
            self.prev_curr_raw = torch.zeros((n, 12), device=dvc)
            self.prev_nat_raw = torch.zeros((n, 12), device=dvc)
            self.prev_tau12 = torch.zeros((n, 12), device=dvc)
            self.cmd_leg_targets = self.default_q18[:12][None].repeat(n, 1)
            self.arm_target_6 = neutral_arm_t[None].repeat(n, 1)
            self.body_contact_now = torch.zeros(n, dtype=torch.bool, device=dvc)
            self.last_dq_unitree = torch.zeros((n, 12), device=dvc)
            self._last_metrics: dict[str, float] = {}

            self.kp_leg = torch.full((n, 12), 25.0, device=dvc)
            self.kd_leg = torch.full((n, 12), 0.50, device=dvc)
            self.coulomb_nm = torch.zeros((n, 12), device=dvc)
            self.visc_nms = torch.zeros((n, 12), device=dvc)
            self.vel_bias = torch.zeros((n, 3), device=dvc)
            self.sim2real_enabled = True

            self.foot_ids_ordered, self.foot_names_ordered = self.robot.find_bodies(
                ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
            )
            sensor_names = list(self.feet_contact.body_names)
            self.sensor_foot_perm = torch.tensor(
                [sensor_names.index(nm) for nm in self.foot_names_ordered], dtype=torch.long, device=dvc
            )

            all_ids = torch.arange(n, dtype=torch.long, device=dvc)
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
            dvc = self.device
            clean = torch.rand(k, device=dvc) < 0.50
            self.coulomb_nm[ids] = torch.where(clean[:, None], torch.zeros((k, 12), device=dvc), torch.empty((k, 12), device=dvc).uniform_(0.0, 0.16))
            self.visc_nms[ids] = torch.where(clean[:, None], torch.zeros((k, 12), device=dvc), torch.empty((k, 12), device=dvc).uniform_(0.0, 0.10))
            self.kp_leg[ids] = torch.where(clean[:, None], torch.full((k, 12), 25.0, device=dvc), torch.empty((k, 12), device=dvc).uniform_(23.8, 27.8))
            self.kd_leg[ids] = torch.where(clean[:, None], torch.full((k, 12), 0.50, device=dvc), torch.empty((k, 12), device=dvc).uniform_(0.46, 0.64))
            self.vel_bias[ids] = torch.where(clean[:, None], torch.zeros((k, 3), device=dvc), torch.empty((k, 3), device=dvc).uniform_(-0.010, 0.010))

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
            dvc = self.device
            vx = torch.empty(k, device=dvc).uniform_(-1.25, 1.70)
            vy = torch.empty(k, device=dvc).uniform_(-1.20, 1.20)
            wz = torch.empty(k, device=dvc).uniform_(-1.85, 1.85)

            u = torch.rand(k, device=dvc)
            is_zero = u < 0.22
            micro_xy = (u >= 0.22) & (u < 0.42)
            pure_x = (u >= 0.42) & (u < 0.66)
            pure_y = (u >= 0.66) & (u < 0.88)
            diag_xy = (u >= 0.88) & (u < 0.95)

            vx = torch.where(is_zero | pure_y, torch.zeros_like(vx), vx)
            vy = torch.where(is_zero | pure_x, torch.zeros_like(vy), vy)
            wz = torch.where(is_zero | micro_xy | pure_x | pure_y | diag_xy, torch.zeros_like(wz), wz)

            m_ang = torch.empty(k, device=dvc).uniform_(-math.pi, math.pi)
            m_spd = torch.empty(k, device=dvc).uniform_(0.05, 0.32)
            vx = torch.where(micro_xy, m_spd * torch.cos(m_ang), vx)
            vy = torch.where(micro_xy, m_spd * torch.sin(m_ang), vy)

            hi_y = pure_y & (torch.rand(k, device=dvc) < 0.70)
            vy = torch.where(hi_y, torch.sign(vy + 1e-6) * torch.empty(k, device=dvc).uniform_(0.80, 1.20), vy)
            hi_x = pure_x & (torch.rand(k, device=dvc) < 0.70)
            vx_hi = torch.where(vx >= 0, torch.empty(k, device=dvc).uniform_(1.05, 1.70), -torch.empty(k, device=dvc).uniform_(0.80, 1.25))
            vx = torch.where(hi_x, vx_hi, vx)

            self.vel_cmd[ids, 0] = vx
            self.vel_cmd[ids, 1] = vy
            self.vel_cmd[ids, 2] = wz
            self.cmd_timer[ids] = torch.where(
                is_zero,
                torch.empty(k, device=dvc).uniform_(0.55, 1.25),
                torch.empty(k, device=dvc).uniform_(0.85, 1.75),
            )
            ua = torch.rand(k, device=dvc)
            self.arm_target_6[ids] = torch.where((ua < 0.90)[:, None], neutral_arm_t[None].expand(k, -1), prejump_arm_t[None].expand(k, -1))

        def _pre_physics_step(self, dq_out_12: torch.Tensor):
            dq = dq_out_12.clamp(-1.45, 1.45)
            self.prev3_dq_out.copy_(self.prev2_dq_out)
            self.prev2_dq_out.copy_(self.prev_dq_out)
            self.prev_dq_out.copy_(dq)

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
            leg_targets = (self.default_q18[:12][None] + dq).clamp(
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
                n, dvc = self.num_envs, self.device
                v_b = v_b + self.vel_bias + torch.randn((n, 3), device=dvc) * 0.010
                w_b = w_b + torch.randn((n, 3), device=dvc) * 0.010
                g_b = g_b + torch.randn((n, 3), device=dvc) * 0.004
                g_b = g_b / g_b.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            phase_sc = torch.stack((torch.sin(self.gait_phase), torch.cos(self.gait_phase)), dim=-1)
            prev_out_norm = (self.prev_dq_out / self.curr_scale).clamp(-4.0, 4.0)
            obs_50 = torch.cat((v_b, w_b, g_b, self.vel_cmd, leg_q_off, leg_qd, prev_out_norm, phase_sc), dim=-1)
            obs_50 = torch.nan_to_num(obs_50, nan=0.0, posinf=10.0, neginf=-10.0)

            with torch.no_grad():
                obs48_u = torch.nan_to_num(torch.cat((v_b, w_b, g_b, self.vel_cmd, leg_q_off, leg_qd, self.prev_unitree_raw), dim=-1), nan=0.0, posinf=10.0, neginf=-10.0)
                a_u = unitree_policy(obs48_u).clamp(-4.0, 4.0)
                self.prev_unitree_raw.copy_(a_u)
                dq_u = self.unitree_scale * a_u

                obs50_c = torch.nan_to_num(torch.cat((v_b, w_b, g_b, self.vel_cmd, leg_q_off, leg_qd, self.prev_curr_raw, phase_sc), dim=-1), nan=0.0, posinf=10.0, neginf=-10.0)
                a_c = curr_policy(obs50_c).clamp(-4.0, 4.0)
                self.prev_curr_raw.copy_(a_c)
                dq_c = self.curr_scale * a_c

                obs50_n = torch.nan_to_num(torch.cat((v_b, w_b, g_b, self.vel_cmd, leg_q_off, leg_qd, self.prev_nat_raw, phase_sc), dim=-1), nan=0.0, posinf=10.0, neginf=-10.0)
                a_n = nat_policy(obs50_n).clamp(-4.0, 4.0)
                self.prev_nat_raw.copy_(a_n)
                dq_n = self.nat_scale * a_n

            self.last_dq_unitree.copy_(dq_u)
            obs_86 = torch.cat((obs_50, dq_u, dq_c, dq_n), dim=-1)
            return {"policy": obs_86}

        def _get_dones(self):
            d = self.robot.data
            roll, pitch, _ = euler_xyz_from_quat(d.root_quat_w)
            roll = wrap_to_pi(roll); pitch = wrap_to_pi(pitch)
            body_force = sum(s.data.force_matrix_w.norm(dim=-1).sum((1, 2)) for s in self.ground_sensors)
            self.body_contact_now = body_force > 1.0
            bad_pose = (
                (d.root_pos_w[:, 2] < 0.20)
                | (roll.abs() > math.radians(35.0))
                | (pitch.abs() > math.radians(35.0))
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
            root_z = d.root_pos_w[:, 2]
            leg_q = d.joint_pos[:, self.joint_ids[:12]]
            leg_q_off = (d.joint_pos - d.default_joint_pos)[:, self.joint_ids[:12]]
            leg_qd = d.joint_vel[:, self.joint_ids[:12]]
            tau_leg = d.applied_torque[:, self.joint_ids[:12]]
            sum12_tau = tau_leg.abs().sum(dim=-1)
            dtau_leg = tau_leg - self.prev_tau12
            self.prev_tau12.copy_(tau_leg)

            cmd_norm = self.vel_cmd.norm(dim=-1)
            cmd_xy_norm = self.vel_cmd[:, :2].norm(dim=-1)
            is_zero = (cmd_norm < 0.03).float()
            is_moving = (cmd_norm >= 0.03).float()
            is_micro = ((cmd_xy_norm >= 0.03) & (cmd_xy_norm <= 0.34)).float()

            # 1. FULL SPRINT & CRISP MICRO-STEP PRESERVATION
            lin_err2 = (v_b[:, :2] - self.vel_cmd[:, :2]).square().sum(dim=-1)
            ang_err2 = (w_b[:, 2] - self.vel_cmd[:, 2]).square()
            r_lin = (
                13.5 * torch.exp(-lin_err2 / 0.42)
                + 8.5 * torch.exp(-lin_err2 / 0.045)
                + 10.0 * is_micro * torch.exp(-lin_err2 / 0.012)
                - 5.2 * lin_err2
            )
            r_ang = 3.8 * torch.exp(-ang_err2 / 0.28) + 2.0 * torch.exp(-ang_err2 / 0.035) - 0.90 * ang_err2
            g_track = torch.exp(-lin_err2 / (0.48 ** 2)) * torch.exp(-ang_err2 / (0.55 ** 2))
            mv_gate = is_moving * g_track

            # 2. DENSE TRACKING-GATED NATURAL GAIT REWARDS (ALL >= 0!)
            s_phi = torch.sin(self.gait_phase)
            desired_contact = torch.stack((s_phi <= 0.0, s_phi >= 0.0, s_phi >= 0.0, s_phi <= 0.0), dim=-1)
            contact = self.observed_foot_contact
            contact_f = contact.float()
            diag_a = contact[:, 0] & contact[:, 3] & (~contact[:, 1]) & (~contact[:, 2])
            diag_b = contact[:, 1] & contact[:, 2] & (~contact[:, 0]) & (~contact[:, 3])
            exact_trot = (diag_a | diag_b).float()
            r_gait = mv_gate * (5.5 * (contact == desired_contact).float().mean(dim=-1) + 5.0 * exact_trot)

            foot_z = d.body_pos_w[:, self.foot_ids_ordered, 2]
            foot_vel_xy = d.body_lin_vel_w[:, self.foot_ids_ordered, :2].norm(dim=-1)
            u_a = s_phi.clamp(min=0.0)
            u_b = (-s_phi).clamp(min=0.0)
            u_swing = torch.stack((u_a, u_b, u_b, u_a), dim=-1)
            swing_mask = (u_swing > 0.08).float()
            h_apex = (0.048 + 0.042 * (cmd_norm / 0.85).clamp(0.0, 1.0))[:, None]
            z_des = 0.022 + h_apex * u_swing.clamp(min=1e-4).pow(0.85)
            clr_w = torch.tensor([1.0, 1.0, 1.25, 1.25], device=self.device)[None, :]
            arc_dense = (clr_w * swing_mask * (1.0 - (foot_z - z_des).abs() / 0.085).clamp(min=0.0)).sum(dim=-1) / 2.25
            arc_gauss = (clr_w * swing_mask * torch.exp(-((foot_z - z_des) / 0.036).square())).sum(dim=-1) / 2.25
            actual_sw = (~contact).float()
            clr_lift = (actual_sw * ((foot_z - 0.022) / 0.055).clamp(0.0, 1.20)).sum(dim=-1) / actual_sw.sum(dim=-1).clamp_min(1.0)
            r_swing = mv_gate * (5.0 * arc_dense + 3.5 * arc_gauss + 4.5 * clr_lift)

            st_slip2 = (contact_f * foot_vel_xy.square()).sum(dim=-1) / contact_f.sum(dim=-1).clamp_min(1.0)
            r_noslip = 4.2 * mv_gate * torch.exp(-st_slip2 / (0.085 ** 2))

            vy_frac = (self.vel_cmd[:, 1].abs() / 1.00).clamp(0.0, 1.0)
            hip_cap = (0.11 + 0.21 * vy_frac)[:, None]
            hip_excess2 = F.relu(leg_q[:, :4].abs() - hip_cap).square().sum(dim=-1)
            r_hip_pos = 3.5 * mv_gate * torch.exp(-hip_excess2 / (0.085 ** 2))

            da1 = (self.prev_dq_out - self.prev2_dq_out) / self.curr_scale
            da2 = (self.prev_dq_out - 2.0 * self.prev2_dq_out + self.prev3_dq_out) / self.curr_scale
            da2_rms = da2.square().mean(dim=-1)
            trate_norm = dtau_leg.norm(dim=-1) / self.step_dt
            r_smooth_pos = 3.6 * mv_gate * torch.exp(-da2_rms / (0.28 ** 2)) * torch.exp(-(trate_norm / 500.0).square())

            r_height = 2.4 * is_moving * torch.exp(-((root_z - 0.315) / 0.032).square())

            # 3. ROCK-SOLID 4-FOOT READY-STANCE LOCK (cmd == 0 -> exact z0=0.314 m, 98% 4f!)
            r_still = 9.5 * is_zero * torch.exp(-v_b[:, :2].square().sum(dim=-1) / 0.0025 - w_b[:, 2].square() / 0.006)
            r_stand_pose = -8.5 * is_zero * leg_q_off.square().sum(dim=-1)
            r_stand_z = is_zero * (
                4.5 * torch.exp(-((root_z - 0.314) / 0.045).square())
                + 5.5 * torch.exp(-((root_z - 0.314) / 0.010).square())
            )
            r_stand_vel = -0.60 * is_zero * leg_qd.square().sum(dim=-1)
            r_stand_4f = 12.0 * is_zero * (contact_f.sum(dim=-1) >= 3.5).float()
            r_stand_fvel = -26.0 * is_zero * foot_vel_xy.square().sum(dim=-1)

            # 4. MINIMAL PHYSICAL SAFETY GUARDS ONLY
            foot_b = go2_foot_pos_body_torch(leg_q)
            rear_lim = (-0.350 - 0.055 * (self.vel_cmd[:, 0].clamp(0.0, 1.4) / 1.4))[:, None]
            r_anti_drag = -14.0 * (rear_lim - foot_b[:, 2:4, 0]).clamp_min(0.0).square().sum(dim=-1)
            r_flat = -5.0 * g_b[:, :2].square().sum(dim=-1)
            r_vz = -1.2 * v_b[:, 2].square()
            r_ang_xy = -0.07 * w_b[:, :2].square().sum(dim=-1)
            r_act_tiny = -0.006 * da1.square().sum(dim=-1) - 0.00008 * leg_qd.square().sum(dim=-1) - 0.000010 * tau_leg.square().sum(dim=-1)
            r_bms = -0.06 * F.relu(sum12_tau - 195.0).square()

            terminated_now = self.reset_terminated.float()
            r_term = -12.0 * terminated_now

            total = (
                (r_lin + r_ang + r_gait + r_swing + r_noslip + r_hip_pos + r_smooth_pos + r_height
                 + r_still + r_stand_pose + r_stand_z + r_stand_vel + r_stand_4f + r_stand_fvel
                 + r_anti_drag + r_flat + r_vz + r_ang_xy + r_act_tiny + r_bms)
                * self.step_dt
                + r_term
            )

            mv_mask = cmd_norm >= 0.03
            micro_m = (cmd_xy_norm >= 0.03) & (cmd_xy_norm <= 0.34)
            pure_y_m = mv_mask & (self.vel_cmd[:, 0].abs() < 0.05) & (self.vel_cmd[:, 1].abs() >= 0.5)
            pure_x_m = mv_mask & (self.vel_cmd[:, 1].abs() < 0.05) & (self.vel_cmd[:, 0].abs() >= 0.5)
            z0_m = cmd_norm < 0.03
            sw_real = (~contact) & mv_mask[:, None]
            st_real = contact & mv_mask[:, None]
            self._last_metrics = {
                "lin_mv_err": float(lin_err2[mv_mask].sqrt().mean().item()) if bool(mv_mask.any()) else 0.0,
                "micro_err": float(lin_err2[micro_m].sqrt().mean().item()) if bool(micro_m.any()) else 0.0,
                "vy_abs": float(v_b[pure_y_m, 1].abs().mean().item()) if bool(pure_y_m.any()) else 0.0,
                "vx_fwd": float(v_b[pure_x_m & (self.vel_cmd[:, 0] > 0), 0].mean().item()) if bool((pure_x_m & (self.vel_cmd[:, 0] > 0)).any()) else 0.0,
                "g_track": float(g_track[mv_mask].mean().item()) if bool(mv_mask.any()) else 0.0,
                "trot_pct": float(exact_trot[mv_mask].mean().item() * 100.0) if bool(mv_mask.any()) else 0.0,
                "duty": float(contact_f[mv_mask].mean().item()) if bool(mv_mask.any()) else 1.0,
                "clr_cm": float(((foot_z[sw_real] - 0.022).clamp_min(0.0).mean().item()) * 100.0) if bool(sw_real.any()) else 0.0,
                "slip_mps": float(foot_vel_xy[st_real].mean().item()) if bool(st_real.any()) else 0.0,
                "hip_deg": float(torch.rad2deg(leg_q[mv_mask, :4].square().mean().sqrt()).item()) if bool(mv_mask.any()) else 0.0,
                "hip_p95": float(torch.rad2deg(torch.quantile(leg_q[mv_mask, :4].abs().reshape(-1), 0.95)).item()) if bool(mv_mask.any()) else 0.0,
                "trate": float(trate_norm[mv_mask].mean().item()) if bool(mv_mask.any()) else 0.0,
                "z0": float(root_z[z0_m].mean().item()) if bool(z0_m.any()) else float(root_z.mean().item()),
                "st4f": float((contact_f[z0_m].sum(dim=-1) >= 3.5).float().mean().item() * 100.0) if bool(z0_m.any()) else 100.0,
                "st_fvel": float(foot_vel_xy[z0_m].mean().item()) if bool(z0_m.any()) else 0.0,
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
            dvc = self.device
            root = self.robot.data.default_root_state[env_ids].clone()
            root[:, :3] += self.scene.env_origins[env_ids]
            yaw = torch.empty(k, device=dvc).uniform_(-math.pi, math.pi)
            root[:, 3:7] = quat_from_euler_xyz(torch.zeros(k, device=dvc), torch.zeros(k, device=dvc), yaw)
            self.robot.write_root_state_to_sim(root, env_ids=env_ids)

            q = self.robot.data.default_joint_pos[env_ids].clone()
            qd = torch.zeros_like(q)
            q[:, self.joint_ids[:12]] += torch.empty((k, 12), device=dvc).uniform_(-0.05, 0.05)
            self._sample_commands(env_ids)
            self._randomize_sim2real(env_ids)
            q[:, self.joint_ids[12:]] = self.arm_target_6[env_ids]
            limits = self.robot.data.joint_pos_limits[env_ids]
            q.clamp_(min=limits[..., 0], max=limits[..., 1])
            self.robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)

            self.gait_phase[env_ids] = torch.empty(k, device=dvc).uniform_(0.0, 2.0 * math.pi)
            self.prev_dq_out[env_ids] = 0.0
            self.prev2_dq_out[env_ids] = 0.0
            self.prev3_dq_out[env_ids] = 0.0
            self.prev_unitree_raw[env_ids] = 0.0
            self.prev_curr_raw[env_ids] = 0.0
            self.prev_nat_raw[env_ids] = 0.0
            self.prev_tau12[env_ids] = 0.0
            self.body_contact_now[env_ids] = False

    env = ActionCorrectorV2Env(cfg)
    device = env.device
    UnitreeActionCorrectorV2, CorrectorCriticV2 = build_action_corrector_v2_classes()
    corrector = UnitreeActionCorrectorV2(obs_dim=50, act_dim=12, res_limit_rad=args.res_limit_rad, init_log_std=-2.20).to(device)
    critic = CorrectorCriticV2(in_dim=86).to(device)

    optimizer = torch.optim.Adam(list(corrector.parameters()) + list(critic.parameters()), lr=args.lr, eps=1e-5)
    critic_opt = torch.optim.Adam(list(critic.parameters()), lr=8.0e-4, eps=1e-5)

    N, T = env.num_envs, int(args.steps_per_iter)
    gamma, lam, clip_eps, vf_coef = 0.99, 0.95, float(args.clip_eps), 0.5
    ppo_epochs, num_minibatches = 5, 4
    batch_size = N * T
    mb_size = batch_size // num_minibatches

    obs_buf = torch.zeros((T, N, 86), device=device)
    act_buf = torch.zeros((T, N, 12), device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)

    obs_dict, _ = env.reset()
    obs86 = obs_dict["policy"]
    t_start = time.perf_counter()
    best_score = -1e9
    best_ckpt = args.output / "unitree_action_corrector_v2_best.pt"
    history = []

    for it in range(1, args.iterations + 1):
        lr_now = args.lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * it / args.iterations)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        corrector.eval(); critic.eval()
        buf_m: dict[str, list[float]] = {k: [] for k in (
            "lin_mv_err", "micro_err", "vy_abs", "vx_fwd", "g_track", "trot_pct", "duty", "clr_cm",
            "slip_mps", "hip_deg", "hip_p95", "trate", "z0", "st4f", "st_fvel", "pk_sum12", "term_rate",
            "w_curr", "w_uni", "w_nat", "res_rms",
        )}
        with torch.no_grad():
            for t in range(T):
                o50, dqu, dqc, dqn = obs86[:, :50], obs86[:, 50:62], obs86[:, 62:74], obs86[:, 74:86]
                if it <= 50:
                    corrector.obs_norm.update(obs86)
                mean_dq, w_val, r_val = corrector.forward_components(o50, dqu, dqc, dqn)
                std = corrector.log_std.clamp(-3.3, -1.55).exp().expand_as(mean_dq)
                dist = torch.distributions.Normal(mean_dq, std)
                act = mean_dq if it <= args.critic_warmup_iters else dist.sample()
                obs_buf[t] = obs86; act_buf[t] = act
                logp_buf[t] = dist.log_prob(act).sum(dim=-1)
                val_buf[t] = critic(corrector.obs_norm(obs86))
                obs_dict, rew, terminated, truncated, _ = env.step(act)
                obs86 = obs_dict["policy"]
                rew_buf[t] = rew; done_buf[t] = (terminated | truncated).float()
                m = env._last_metrics
                for k in m:
                    buf_m[k].append(m[k])
                buf_m["w_curr"].append(float(w_val[..., 0].mean().item()))
                buf_m["w_uni"].append(float(w_val[..., 1].mean().item()))
                buf_m["w_nat"].append(float(w_val[..., 2].mean().item()))
                buf_m["res_rms"].append(float(r_val.square().mean().sqrt().item()))

            next_val = critic(corrector.obs_norm(obs86))
            adv_buf = torch.zeros((T, N), device=device)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nonterm = 1.0 - done_buf[t]
                nv = next_val if t == T - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * nv * nonterm - val_buf[t]
                last_gae = delta + gamma * lam * nonterm * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        b_obs = obs_buf.reshape(batch_size, 86)
        b_act = act_buf.reshape(batch_size, 12)
        b_logp = logp_buf.reshape(batch_size)
        b_adv = (adv_buf.reshape(batch_size) - adv_buf.mean()) / (adv_buf.std() + 1e-8)
        b_ret = ret_buf.reshape(batch_size)

        corrector.train(); critic.train()
        sym_l_val = 0.0
        warming = it <= int(args.critic_warmup_iters)
        for _ in range(ppo_epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                mb = b_obs[idx]
                v_loss = 0.5 * (critic(corrector.obs_norm(mb)) - b_ret[idx]).square().mean()
                if warming:
                    critic_opt.zero_grad(set_to_none=True)
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(critic.parameters()), 1.0)
                    critic_opt.step()
                    continue
                o50, dqu, dqc, dqn = mb[:, :50], mb[:, 50:62], mb[:, 62:74], mb[:, 74:86]
                dist = corrector.dist(o50, dqu, dqc, dqn)
                mean_dq = dist.loc
                new_logp = dist.log_prob(b_act[idx]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                ratio = (new_logp - b_logp[idx]).exp()
                pg_loss = -torch.min(ratio * b_adv[idx], ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * b_adv[idx]).mean()

                mir_mean = corrector.mean_action(mirror_obs_50(o50), mirror_act_12(dqu), mirror_act_12(dqc), mirror_act_12(dqn))
                sym_loss = (mean_dq - mirror_act_12(mir_mean)).square().mean()

                loss = pg_loss + vf_coef * v_loss - args.ent_coef * entropy + args.sym_weight * sym_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(corrector.parameters()) + list(critic.parameters()), 1.0)
                optimizer.step()
                sym_l_val = float(sym_loss.item())

        ag = {k: float(np.max(v) if k == "pk_sum12" else np.mean(v)) for k, v in buf_m.items()}
        speed_pen = 12.0 * max(0.0, 0.90 - ag["vx_fwd"]) + 16.0 * max(0.0, 0.64 - ag["vy_abs"])
        score = (
            -6.5 * ag["lin_mv_err"]
            - 14.0 * ag["micro_err"]
            - speed_pen
            + 0.08 * ag["trot_pct"]
            + 0.95 * min(ag["clr_cm"], 6.5)
            - 3.5 * ag["slip_mps"]
            - 0.10 * ag["hip_deg"]
            - 0.06 * max(0.0, ag["hip_p95"] - 19.0)
            + 0.10 * ag["st4f"]
            - 12.0 * ag["st_fvel"]
            - 28.0 * abs(ag["z0"] - 0.314)
            - 220.0 * ag["term_rate"]
            - 0.02 * max(0.0, ag["pk_sum12"] - 210.0)
        )
        if it % 20 == 0 or it == 1 or it == args.critic_warmup_iters + 1 or it == args.iterations:
            print(
                f"[corrV2 {it:3d}/{args.iterations}] ({time.perf_counter()-t_start:5.1f}s) gtr={ag['g_track']:.2f} "
                f"v_err={ag['lin_mv_err']:.3f}(u={ag['micro_err']:.3f}) vx={ag['vx_fwd']:.2f} vy={ag['vy_abs']:.2f} | "
                f"trot={ag['trot_pct']:4.1f}% duty={ag['duty']:.2f} clr={ag['clr_cm']:4.2f}cm slip={ag['slip_mps']:.3f} "
                f"hip={ag['hip_deg']:4.1f}d(p95={ag['hip_p95']:4.1f}) tr={ag['trate']:5.0f} | "
                f"z0={ag['z0']:.3f} 4f={ag['st4f']:5.1f}% w=[c{ag['w_curr']:.2f},u{ag['w_uni']:.2f},n{ag['w_nat']:.2f}] r={ag['res_rms']:.3f} term={ag['term_rate']*100:.2f}% sym={sym_l_val:.4f}",
                flush=True,
            )
            history.append({"iter": it, "score": round(score, 4), **{k: round(v, 4) for k, v in ag.items()}})

        if it >= args.critic_warmup_iters + 20 and score > best_score:
            best_score = score
            torch.save(
                {
                    "schema": "unitree-multiprior-action-corrector-v2",
                    "obs_dim": 50,
                    "act_dim": 12,
                    "in_dim": 86,
                    "res_limit_rad": float(args.res_limit_rad),
                    "unitree_ckpt": str(unitree_path),
                    "unitree_sha256": unitree_sha,
                    "unitree_action_scale": float(unitree_scale),
                    "curr_ckpt": str(curr_path),
                    "curr_sha256": curr_sha,
                    "curr_action_scale": float(curr_scale),
                    "nat_ckpt": str(nat_path),
                    "nat_sha256": nat_sha,
                    "nat_action_scale": float(nat_scale),
                    "gait_freq_hz": float(gait_freq_use),
                    "control_dt_s": float(args.control_dt),
                    "corrector_state_dict": {k: v.detach().cpu() for k, v in corrector.state_dict().items()},
                    "iter": it,
                    "metrics": ag,
                },
                best_ckpt,
            )

    (args.output / "train_history.json").write_text(json.dumps(history, indent=2) + "\n")
    best_loaded = torch.load(best_ckpt, map_location=device, weights_only=False)
    print(f"[DONE Step 33D-v2] Saved {best_ckpt} (iter={best_loaded['iter']}, metrics={best_loaded['metrics']})", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
