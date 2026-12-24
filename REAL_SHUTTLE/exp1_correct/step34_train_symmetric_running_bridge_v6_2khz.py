#!/usr/bin/env python3
"""Step 34: Symmetric Lateral-Hardened Running-Jump Tempo Crouch Bridge (`RunningJumpBridge v6`, 2 kHz PPO).

Warm-started directly from `step31_running_jump_bridge_v5_champion.pt` (with 15-iter critic warmup)
to eliminate the severe L/R lateral braking asymmetry discovered in `bridge_v5`:
  - `bridge_v5` exhibited 0.35 rad mean / 0.69 rad max L/R hip mirror error at |vy| = 0.70 m/s,
    causing 12-18x more body falls on `-Y` (left_court / 135° / 180°) run-ins where PiPER arm
    cocking (joint1 -> -0.99 rad toward -Y) adds lateral roll momentum on top of `-vy`.
  - `bridge_v6` keeps 100% of `bridge_v5`'s settled d=0 precision while hard-mining balanced
    `+Y` and `-Y` high-momentum lateral & diagonal plants (r up to 0.38 m, v_in up to 1.25 m/s)
    with explicit roll-leveling reward and separate +Y vs -Y symmetry telemetry.

Drop-in `"step29-tempo-crouch-bridge-v1"` checkpoint compatible with `FastCrouchBridgeRunner`.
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

EXP_DIR = Path("/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5")
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(MOVE_ROOT), str(REC_ROOT), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

from step29_train_tempo_bridge_2khz import build_tempo_target_table

T_REF_TARGET = 30
T_MIN = 20
T_MAX = 36


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from train_run_in_bridge_ppo import build_bridge_actor_critic_classes

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref-npz", type=Path, default=EXP_DIR / "step29_ref_16khz_t200_240.npz")
    ap.add_argument(
        "--init-ckpt", type=Path,
        default=EXP_DIR / "final_2147kg_calibrated_champion/step31_running_jump_bridge_v5_champion.pt",
    )
    ap.add_argument("--output", type=Path, default=Path("/home/autodrive/LZQW/REAL_SHUTTLE/exp1_correct/step34_sym_bridge_v6"))
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--iterations", type=int, default=220)
    ap.add_argument("--critic-warmup-iters", type=int, default=15)
    ap.add_argument("--calf-nm", type=float, default=32.0)
    ap.add_argument("--physics-dt", type=float, default=0.0005)
    ap.add_argument("--control-dt", type=float, default=0.01)
    ap.add_argument("--action-scale", type=float, default=0.65)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--ent-coef", type=float, default=0.0004)
    ap.add_argument("--seed", type=int, default=20261222)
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

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    raw_ref = dict(np.load(args.ref_npz))
    tbl = build_tempo_target_table(raw_ref, t_min=T_MIN, t_max=T_MAX, t_ref=T_REF_TARGET)

    racket = load_racket()
    cfg = JumpEnvCfg()
    cfg.robot.spawn.usd_path = str(exec_root / racket["output_asset"])
    active_usd = apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))
    print(
        f"[Step 34 SymBridge v6 T={T_MIN/100:.2f}..{T_MAX/100:.2f}s] USD={active_usd} "
        f"| init={args.init_ckpt.name} envs={args.num_envs} iters={args.iterations} warmup={args.critic_warmup_iters}",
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
    cfg.episode_length_s = float(T_MAX) * float(args.control_dt) + 0.02
    cfg.event_goal_enabled = False
    cfg.seed = args.seed

    obs_dim = 58
    dev_t = torch.device(args.physics_device)
    t_pos = torch.tensor(tbl["pos"], dtype=torch.float32, device=dev_t)
    t_rpy = torch.tensor(tbl["rpy"], dtype=torch.float32, device=dev_t)
    t_vb = torch.tensor(tbl["v_b"], dtype=torch.float32, device=dev_t)
    t_wb = torch.tensor(tbl["w_b"], dtype=torch.float32, device=dev_t)
    t_gb = torch.tensor(tbl["g_b"], dtype=torch.float32, device=dev_t)
    t_lq = torch.tensor(tbl["leg_q"], dtype=torch.float32, device=dev_t)
    t_lqd = torch.tensor(tbl["leg_qd"], dtype=torch.float32, device=dev_t)
    t_aq = torch.tensor(tbl["arm_q"], dtype=torch.float32, device=dev_t)
    t_fc = torch.tensor(tbl["fc"], dtype=torch.float32, device=dev_t)
    t_qcmd = torch.tensor(tbl["q_cmd12"], dtype=torch.float32, device=dev_t)

    class SymRunningBridgeEnv(JumpEnv):
        def __init__(self, env_cfg):
            self._bridge_ready = False
            super().__init__(env_cfg)
            n, dev = self.num_envs, self.device
            self.final_observation = torch.zeros((n, obs_dim), device=dev)
            self.default_q18 = self.robot.data.default_joint_pos[0, self.joint_ids].clone()
            self.limits18 = self.robot.data.joint_pos_limits[0, self.joint_ids].clone()
            self.action_scale = float(args.action_scale)
            self.step_idx = torch.zeros(n, dtype=torch.long, device=dev)
            self.t_ep = torch.full((n,), T_REF_TARGET, dtype=torch.long, device=dev)
            self.ep_regime = torch.zeros(n, dtype=torch.long, device=dev)  # 0=settled, 1=med, 2=himov_posY, 3=himov_negY, 4=himov_X
            self.prev_act12 = torch.zeros((n, 12), device=dev)
            self.prev_prev_act12 = torch.zeros((n, 12), device=dev)
            self.cmd_leg_targets = self.default_q18[:12][None].repeat(n, 1)
            self.cmd_arm_targets = self.default_q18[12:][None].repeat(n, 1)
            self.body_contact_now = torch.zeros(n, dtype=torch.bool, device=dev)
            self.foot_ids_ordered, self.foot_names_ordered = self.robot.find_bodies(
                ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
            )
            sensor_names = list(self.feet_contact.body_names)
            self.sensor_foot_perm = torch.tensor(
                [sensor_names.index(nm) for nm in self.foot_names_ordered],
                dtype=torch.long, device=dev,
            )
            self._bridge_ready = True

        def _eff_ti(self, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            eff_t = torch.where(k < 2, torch.full_like(self.t_ep, T_REF_TARGET), self.t_ep)
            return (eff_t - T_MIN).clamp(0, T_MAX - T_MIN), eff_t

        def _pre_physics_step(self, actions_12: torch.Tensor):
            act = actions_12.clamp(-4.0, 4.0)
            self.prev_prev_act12.copy_(self.prev_act12)
            self.prev_act12.copy_(act)

            ti, eff_t = self._eff_ti(self.step_idx)
            k_next = torch.minimum((self.step_idx + 1).clamp(max=T_MAX), eff_t)
            self.targets.copy_(self.robot.data.default_joint_pos)
            leg_targets = (t_lq[ti, k_next] + self.action_scale * act).clamp(
                self.limits18[:12, 0], self.limits18[:12, 1]
            )
            self.cmd_leg_targets.copy_(leg_targets)
            self.targets[:, self.joint_ids[:12]] = leg_targets

            arm_step = (t_aq[ti, k_next] - self.cmd_arm_targets).clamp(-5.0 * self.step_dt, 5.0 * self.step_dt)
            next_arm = (self.cmd_arm_targets + arm_step).clamp(self.limits18[12:, 0], self.limits18[12:, 1])
            self.cmd_arm_targets.copy_(next_arm)
            self.targets[:, self.joint_ids[12:]] = next_arm
            self.step_idx.copy_(self.step_idx + 1)

        def _apply_action(self):
            self.targets[:, self.joint_ids[:12]] = self.cmd_leg_targets
            self.robot.set_joint_position_target(self.targets)
            force = self.feet_contact.data.net_forces_w.norm(dim=-1)
            self.observed_foot_contact.copy_(force[:, self.sensor_foot_perm] > 1.0)

        def _get_observations(self):
            d = self.robot.data
            k = self.step_idx.clamp(0, T_MAX)
            ti, eff_t = self._eff_ti(k)
            k_c = torch.minimum(k, eff_t)
            q = d.root_link_quat_w
            omega = d.root_com_ang_vel_w
            vel_w = d.root_com_lin_vel_w - torch.linalg.cross(
                omega, inverse_rotate(torch.cat((q[:, :1], -q[:, 1:]), -1), d.body_com_pos_b[:, 0])
            )
            v_b = inverse_rotate(q, vel_w)
            w_b = inverse_rotate(q, omega)
            g_b = d.projected_gravity_b
            root_local = d.root_link_pos_w - self.scene.env_origins
            _, _, yaw = euler_xyz_from_quat(q)
            yaw = wrap_to_pi(yaw)

            d_xy = t_pos[ti, k_c, :2] - root_local[:, :2]
            cy, sy = torch.cos(yaw), torch.sin(yaw)
            pos_err_b = torch.stack((cy * d_xy[:, 0] + sy * d_xy[:, 1], -sy * d_xy[:, 0] + cy * d_xy[:, 1]), dim=-1)
            pos_err_b = pos_err_b.clamp(-0.40, 0.40)
            z_err = (t_pos[ti, k_c, 2] - root_local[:, 2])[:, None]
            yaw_err = wrap_to_pi(t_rpy[ti, k_c, 2] - yaw)[:, None]
            g_err_xy = t_gb[ti, k_c, :2] - g_b[:, :2]
            vb_err = t_vb[ti, k_c] - v_b

            leg_q_err = d.joint_pos[:, self.joint_ids[:12]] - t_lq[ti, k_c]
            leg_qd = d.joint_vel[:, self.joint_ids[:12]]
            t_norm = (k_c.float() / eff_t.float()).clamp(0.0, 1.0)
            rem_norm = ((eff_t - k_c).float() / float(T_MAX)).clamp(0.0, 1.0)
            phase = torch.stack((t_norm, torch.sin(math.pi * t_norm), torch.cos(math.pi * t_norm), rem_norm), dim=-1)

            obs_58 = torch.cat(
                (v_b, w_b, g_b, pos_err_b, z_err, yaw_err, g_err_xy, vb_err, leg_q_err, leg_qd, self.prev_act12, phase),
                dim=-1,
            )
            return {"policy": torch.nan_to_num(obs_58, nan=0.0, posinf=10.0, neginf=-10.0)}

        def _get_dones(self):
            d = self.robot.data
            roll, pitch, _ = euler_xyz_from_quat(d.root_quat_w)
            roll = wrap_to_pi(roll); pitch = wrap_to_pi(pitch)
            body_force = sum(s.data.force_matrix_w.norm(dim=-1).sum((1, 2)) for s in self.ground_sensors)
            self.body_contact_now = body_force > 1.0
            bad_pose = (
                (d.root_pos_w[:, 2] < 0.120)
                | (roll.abs() > math.radians(38.0))
                | (pitch.abs() > math.radians(40.0))
                | self.body_contact_now
                | (~torch.isfinite(d.root_state_w).all(dim=-1))
                | (~torch.isfinite(d.joint_pos).all(dim=-1))
            )
            timeout = (self.step_idx >= self.t_ep) | (self.episode_length_buf >= self.max_episode_length)
            return bad_pose, timeout

        def _get_rewards(self):
            d = self.robot.data
            k = torch.minimum(self.step_idx, self.t_ep).clamp(0, T_MAX)
            ti = (self.t_ep - T_MIN).clamp(0, T_MAX - T_MIN)
            q = d.root_link_quat_w
            omega = d.root_com_ang_vel_w
            vel_w = d.root_com_lin_vel_w - torch.linalg.cross(
                omega, inverse_rotate(torch.cat((q[:, :1], -q[:, 1:]), -1), d.body_com_pos_b[:, 0])
            )
            v_b = inverse_rotate(q, vel_w)
            w_b = inverse_rotate(q, omega)
            g_b = d.projected_gravity_b
            root_local = d.root_link_pos_w - self.scene.env_origins
            roll, _, yaw = euler_xyz_from_quat(q)
            roll = wrap_to_pi(roll); yaw = wrap_to_pi(yaw)

            pos_err2 = (root_local[:, :2] - t_pos[ti, k, :2]).square().sum(dim=-1)
            z_err2 = (root_local[:, 2] - t_pos[ti, k, 2]).square()
            g_err2 = (g_b[:, :2] - t_gb[ti, k, :2]).square().sum(dim=-1)
            yaw_err2 = wrap_to_pi(yaw - t_rpy[ti, k, 2]).square()
            roll_err2 = wrap_to_pi(roll - t_rpy[ti, k, 0]).square()
            vb_err2 = (v_b - t_vb[ti, k]).square().sum(dim=-1)
            wb_err2 = (w_b - t_wb[ti, k]).square().sum(dim=-1)
            q_err_mse = (d.joint_pos[:, self.joint_ids[:12]] - t_lq[ti, k]).square().mean(dim=-1)
            qd_err_mse = (d.joint_vel[:, self.joint_ids[:12]] - t_lqd[ti, k]).square().mean(dim=-1)
            cmd_err_mse = (self.cmd_leg_targets - t_qcmd[ti, k]).square().mean(dim=-1)
            tau12 = d.applied_torque[:, self.joint_ids[:12]]
            sum12_tau = tau12.abs().sum(dim=-1)

            t_frac = (k.float() / self.t_ep.float()).clamp(0.0, 1.0)
            w_end = 0.55 + 1.45 * (t_frac ** 2)
            in_tail = (t_frac >= 0.72).float()

            r_pos = (
                2.2 * torch.exp(-pos_err2 / (0.24 ** 2))
                + 3.0 * torch.exp(-pos_err2 / (0.055 ** 2))
                + 1.6 * torch.exp(-pos_err2 / (0.015 ** 2))
            )
            r_z = 3.4 * torch.exp(-z_err2 / (0.024 ** 2)) + 2.0 * torch.exp(-z_err2 / (0.007 ** 2))
            r_ori = (
                3.4 * torch.exp(-g_err2 / (0.048 ** 2))
                + 2.4 * torch.exp(-roll_err2 / (0.085 ** 2))  # explicit lateral roll anti-tip bonus!
                + 1.4 * torch.exp(-yaw_err2 / (0.22 ** 2))
                + 1.4 * torch.exp(-yaw_err2 / (0.06 ** 2))
            )
            r_vb = (
                2.2 * torch.exp(-vb_err2 / (0.85 ** 2))
                + 3.0 * torch.exp(-vb_err2 / (0.28 ** 2))
                + 1.6 * torch.exp(-vb_err2 / (0.10 ** 2))
            )
            r_wb = 2.8 * torch.exp(-wb_err2 / (0.50 ** 2)) + 1.5 * torch.exp(-wb_err2 / (0.18 ** 2))
            r_q = 6.2 * torch.exp(-q_err_mse / (0.065 ** 2)) + 4.2 * torch.exp(-q_err_mse / (0.024 ** 2))
            r_qd = 2.2 * torch.exp(-qd_err_mse / (1.50 ** 2))
            r_cmd = 1.8 * in_tail * torch.exp(-cmd_err_mse / (0.08 ** 2))
            feet_f = self.observed_foot_contact.float()
            r_fc = 3.8 * in_tail * (1.0 - (feet_f - t_fc[ti, k]).abs().mean(dim=-1))

            at_end = (self.step_idx >= self.t_ep).float()
            r_term = at_end * (
                8.0 * torch.exp(-pos_err2 / (0.120 ** 2))
                + 10.0 * torch.exp(-pos_err2 / (0.025 ** 2))
                + 10.0 * torch.exp(-z_err2 / (0.009 ** 2))
                + 16.0 * torch.exp(-q_err_mse / (0.030 ** 2))
                + 9.5 * torch.exp(-vb_err2 / (0.18 ** 2))
                + 9.5 * torch.exp(-wb_err2 / (0.25 ** 2))
                + 9.5 * torch.exp(-g_err2 / (0.032 ** 2))
                + 5.0 * torch.exp(-roll_err2 / (0.060 ** 2))
                + 5.0 * torch.exp(-yaw_err2 / (0.07 ** 2))
                + 7.5 * feet_f.mean(dim=-1)
            )

            dact = (self.prev_act12 - self.prev_prev_act12).square().mean(dim=-1)
            pen_smooth = -0.09 * dact - 0.012 * self.prev_act12.square().mean(dim=-1)
            pen_bms = -0.04 * F.relu(sum12_tau - 210.0).square() * 0.01
            pen_fall = -24.0 * self.body_contact_now.float() - 10.0 * (roll.abs() > math.radians(32.0)).float()

            self.metrics = {
                "pos_cm": pos_err2.sqrt() * 100.0,
                "z_cm": z_err2.sqrt() * 100.0,
                "q_rmse": q_err_mse.sqrt(),
                "vb_err": vb_err2.sqrt(),
                "roll_deg": torch.rad2deg(roll.abs()),
                "fc_n": feet_f.sum(dim=-1),
                "sum12": sum12_tau,
                "is_end": (self.step_idx >= self.t_ep),
                "reg": self.ep_regime.clone(),
            }
            return (
                0.10 * w_end * (r_pos + r_z + r_ori + r_vb + r_wb + r_q + r_qd + r_cmd + r_fc)
                + r_term + pen_smooth + pen_bms + pen_fall
            )

        def _reset_idx(self, env_ids):
            super()._reset_idx(env_ids)
            if not getattr(self, "_bridge_ready", False) or env_ids.numel() == 0:
                return
            m = env_ids.numel()
            dev = self.device

            is_fast = torch.rand(m, device=dev) < 0.42
            t_fast = torch.randint(T_MIN, 26, (m,), device=dev)
            t_slow = torch.randint(26, T_MAX + 1, (m,), device=dev)
            self.t_ep[env_ids] = torch.where(is_fast, t_fast, t_slow)

            self.step_idx[env_ids] = 0
            self.prev_act12[env_ids] = 0.0
            self.prev_prev_act12[env_ids] = 0.0

            # 5 balanced regimes:
            #   0 = settled (28%): d=0 / Zone A exact precision
            #   1 = medium omnidirectional (26%): Zone B (r 0.04..0.24 m)
            #   2 = high-momentum RIGHT-court / +Y run-in (15%): phi in [-55..+55 deg] around 0° (dy < 0, vy > 0)
            #   3 = high-momentum LEFT-court / -Y run-in (19%): phi in [125..235 deg] around 180° (dy > 0, vy < 0, hard-mined!)
            #   4 = high-momentum Front/Rear ±X run-in (12%): near-net & rear-court (dx != 0)
            u = torch.rand(m, device=dev)
            reg = torch.zeros(m, dtype=torch.long, device=dev)
            reg = torch.where(u >= 0.28, torch.ones_like(reg), reg)
            reg = torch.where(u >= 0.54, torch.full_like(reg, 2), reg)
            reg = torch.where(u >= 0.69, torch.full_like(reg, 3), reg)
            reg = torch.where(u >= 0.88, torch.full_like(reg, 4), reg)
            self.ep_regime[env_ids] = reg

            # Angles in world (dx, dy) around anchor:
            #   spawn dy < 0 (right_court -> moving +Y): th_xy around -pi/2
            #   spawn dy > 0 (left_court  -> moving -Y): th_xy around +pi/2
            th_uni = torch.rand(m, device=dev) * (2.0 * math.pi)
            th_posY = -0.5 * math.pi + (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(58.0)  # dy<0 -> vy>0
            th_negY = +0.5 * math.pi + (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(58.0)  # dy>0 -> vy<0
            th_X = torch.where(torch.rand(m, device=dev) < 0.5, torch.zeros(m, device=dev), torch.full((m,), math.pi, device=dev)) + (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(35.0)
            th = torch.where(reg == 2, th_posY, torch.where(reg == 3, th_negY, torch.where(reg == 4, th_X, th_uni)))

            r0 = torch.where(torch.rand(m, device=dev) < 0.45, torch.zeros(m, device=dev), torch.rand(m, device=dev) * 0.04)
            r1 = 0.04 + torch.rand(m, device=dev) * 0.20
            r_hi = 0.14 + torch.rand(m, device=dev) * 0.24  # up to 0.38 m!
            r = torch.where(reg == 0, r0, torch.where(reg == 1, r1, r_hi))
            dx = r * torch.cos(th)
            dy = r * torch.sin(th)

            spd_1 = 0.15 + torch.rand(m, device=dev) * 0.72
            spd_hi = 0.40 + torch.rand(m, device=dev) * 0.85  # up to 1.25 m/s!
            cross_1 = (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.22
            cross_hi = (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.28

            vx0 = torch.where(r0 < 1e-4, torch.zeros(m, device=dev), (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.08)
            vy0 = torch.where(r0 < 1e-4, torch.zeros(m, device=dev), (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.08)
            vx1 = -spd_1 * torch.cos(th) - cross_1 * torch.sin(th)
            vy1 = -spd_1 * torch.sin(th) + cross_1 * torch.cos(th)
            vx_hi = -spd_hi * torch.cos(th) - cross_hi * torch.sin(th)
            vy_hi = -spd_hi * torch.sin(th) + cross_hi * torch.cos(th)

            vx = torch.where(reg == 0, vx0, torch.where(reg == 1, vx1, vx_hi))
            vy = torch.where(reg == 0, vy0, torch.where(reg == 1, vy1, vy_hi))

            is_hi = reg >= 2
            dyaw = torch.where(reg == 0, (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(3.0),
                   torch.where(is_hi, (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(12.0),
                                      (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(9.0)))
            droll = torch.where(reg == 0, (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(1.5),
                    torch.where(is_hi, (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(7.0),
                                       (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(4.5)))
            dpitch = torch.where(reg == 0, (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(1.5),
                     torch.where(is_hi, (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(6.0),
                                        (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(4.5)))
            z0 = torch.where(reg == 0, 0.318 + (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.010,
                 torch.where(is_hi, 0.305 + (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.022,
                                    0.312 + (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.016))

            root_state = self.robot.data.default_root_state[env_ids].clone()
            root_state[:, 0] = self.scene.env_origins[env_ids, 0] + float(tbl["anchor_xy"][0]) + dx
            root_state[:, 1] = self.scene.env_origins[env_ids, 1] + float(tbl["anchor_xy"][1]) + dy
            root_state[:, 2] = self.scene.env_origins[env_ids, 2] + z0
            root_state[:, 3:7] = quat_from_euler_xyz(droll, dpitch, dyaw)
            root_state[:, 7] = vx
            root_state[:, 8] = vy
            root_state[:, 9] = torch.where(reg == 0, torch.zeros(m, device=dev), (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.14)
            root_state[:, 10:13] = torch.where((reg == 0)[:, None], torch.zeros((m, 3), device=dev), (torch.rand((m, 3), device=dev) * 2.0 - 1.0) * 0.45)

            joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
            joint_vel = torch.zeros_like(joint_pos)
            q_amp = torch.where(reg == 0, torch.full((m,), 0.03, device=dev),
                    torch.where(is_hi, torch.full((m,), 0.22, device=dev), torch.full((m,), 0.15, device=dev)))
            qd_amp = torch.where(reg == 0, torch.zeros(m, device=dev),
                     torch.where(is_hi, torch.full((m,), 2.8, device=dev), torch.full((m,), 1.8, device=dev)))
            joint_pos[:, self.joint_ids[:12]] += (torch.rand((m, 12), device=dev) * 2.0 - 1.0) * q_amp[:, None]
            joint_vel[:, self.joint_ids[:12]] = (torch.rand((m, 12), device=dev) * 2.0 - 1.0) * qd_amp[:, None]
            lim_e = self.robot.data.joint_pos_limits[env_ids]
            joint_pos.clamp_(min=lim_e[..., 0], max=lim_e[..., 1])

            self.robot.write_root_state_to_sim(root_state, env_ids)
            self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
            self.cmd_leg_targets[env_ids] = joint_pos[:, self.joint_ids[:12]]
            self.cmd_arm_targets[env_ids] = self.default_q18[12:]
            self.targets[env_ids] = joint_pos
            self.robot.set_joint_position_target(self.targets[env_ids], env_ids=env_ids)

    env = SymRunningBridgeEnv(cfg)
    leg_ids = env.joint_ids[:12]
    kp = env.robot.data.default_joint_stiffness.clone()
    kd = env.robot.data.default_joint_damping.clone()
    eff = env.robot.data.joint_effort_limits.clone()
    kp[:, leg_ids] = 25.0; kd[:, leg_ids] = 0.50
    eff[:, leg_ids[:8]] = 23.5; eff[:, leg_ids[8:12]] = float(args.calf_nm)
    env.robot.write_joint_stiffness_to_sim(kp)
    env.robot.write_joint_damping_to_sim(kd)
    env.robot.write_joint_effort_limit_to_sim(eff)
    leg_act = env.robot.actuators.get("legs")
    if leg_act is not None:
        for attr in ("effort_limit_sim", "effort_limit"):
            buf = getattr(leg_act, attr, None)
            if buf is not None:
                buf.copy_(eff[:, leg_act.joint_indices])

    RunInBridgeActor, BridgeCritic = build_bridge_actor_critic_classes()
    actor = RunInBridgeActor(obs_dim, 12, action_scale=float(args.action_scale)).to(dev_t)
    critic = BridgeCritic(obs_dim).to(dev_t)

    # Warm-start cleanly from bridge_v5!
    init_ck = torch.load(args.init_ckpt.resolve(), map_location=dev_t, weights_only=False)
    actor.load_state_dict(init_ck["actor_state_dict"], strict=True)
    if "critic_state_dict" in init_ck:
        critic.load_state_dict(init_ck["critic_state_dict"], strict=True)
    with torch.no_grad():
        actor.log_std.fill_(-1.65)

    opt_critic = torch.optim.Adam(critic.parameters(), lr=4.0e-4, eps=1e-5)
    opt_all = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=float(args.lr), eps=1e-5)

    with torch.inference_mode():
        obs_dict, _ = env.reset()
    obs = obs_dict["policy"].clone()
    n_envs = int(args.num_envs)
    steps_per_iter = 38
    b_obs = torch.zeros((steps_per_iter, n_envs, obs_dim), device=dev_t)
    b_act = torch.zeros((steps_per_iter, n_envs, 12), device=dev_t)
    b_logp = torch.zeros((steps_per_iter, n_envs), device=dev_t)
    b_rew = torch.zeros((steps_per_iter, n_envs), device=dev_t)
    b_done = torch.zeros((steps_per_iter, n_envs), device=dev_t)
    b_val = torch.zeros((steps_per_iter, n_envs), device=dev_t)

    best_score = -1e9
    t0 = time.perf_counter()

    def save_ckpt(path: Path, it_num: int, diag: dict):
        torch.save({
            "schema": "step29-tempo-crouch-bridge-v1",
            "running_jump_v6_sym": True,
            "calf_nm": float(args.calf_nm),
            "obs_dim": obs_dim, "action_dim": 12, "action_scale": float(args.action_scale),
            "t_min": T_MIN, "t_max": T_MAX, "t_ref": T_REF_TARGET,
            "control_dt_s": float(args.control_dt),
            "anchor_xy_m": [float(tbl["anchor_xy"][0]), float(tbl["anchor_xy"][1])],
            "iteration": it_num, "diag": diag,
            "actor_state_dict": actor.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "ref_table": {k: tbl[k] for k in ("pos", "rpy", "v_b", "w_b", "g_b", "leg_q", "arm_q")},
        }, path)

    for it in range(1, int(args.iterations) + 1):
        in_warmup = it <= int(args.critic_warmup_iters)
        if not in_warmup:
            frac = (it - int(args.critic_warmup_iters) - 1) / max(1, int(args.iterations) - int(args.critic_warmup_iters) - 1)
            lr_now = float(args.lr) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt_all.param_groups:
                pg["lr"] = lr_now

        stats = {k: [] for k in ("set_q", "set_xy", "py_q", "py_xy", "ny_q", "ny_xy", "ny_roll", "py_roll")}
        term_by_reg = [0, 0, 0, 0, 0]
        cnt_by_reg = [0, 0, 0, 0, 0]
        pks = []
        actor.eval(); critic.eval()

        with torch.inference_mode():
            for step in range(steps_per_iter):
                dist = actor.dist(obs)
                act = dist.mean if in_warmup else dist.sample()
                b_obs[step] = obs; b_act[step] = act
                b_logp[step] = dist.log_prob(act).sum(dim=-1)
                b_val[step] = critic(actor.obs_norm(obs))
                obs_dict, rew, terminated, truncated, _ = env.step(act)
                done = terminated | truncated
                b_rew[step] = rew; b_done[step] = done.float()
                obs = obs_dict["policy"].clone()
                m = env.metrics
                pks.append(float(m["sum12"].max().item()))
                reg_m = m["reg"]
                for r_id in range(5):
                    rm = (reg_m == r_id)
                    if bool(rm.any()):
                        cnt_by_reg[r_id] += int((rm & done).sum().item())
                        term_by_reg[r_id] += int((rm & terminated).sum().item())
                end_m = m["is_end"] & (~terminated)
                if bool(end_m.any()):
                    sm = end_m & (reg_m == 0)
                    if bool(sm.any()):
                        stats["set_q"].append(float(m["q_rmse"][sm].mean()))
                        stats["set_xy"].append(float(m["pos_cm"][sm].mean()))
                    pm = end_m & (reg_m == 2)
                    if bool(pm.any()):
                        stats["py_q"].append(float(m["q_rmse"][pm].mean()))
                        stats["py_xy"].append(float(m["pos_cm"][pm].mean()))
                        stats["py_roll"].append(float(m["roll_deg"][pm].mean()))
                    nm = end_m & (reg_m == 3)
                    if bool(nm.any()):
                        stats["ny_q"].append(float(m["q_rmse"][nm].mean()))
                        stats["ny_xy"].append(float(m["pos_cm"][nm].mean()))
                        stats["ny_roll"].append(float(m["roll_deg"][nm].mean()))

            next_val = critic(actor.obs_norm(obs))
            adv = torch.zeros_like(b_rew); last_gae = torch.zeros(n_envs, device=dev_t)
            for t in reversed(range(steps_per_iter)):
                nv = next_val if t == steps_per_iter - 1 else b_val[t + 1]
                nd = 1.0 - b_done[t]
                delta = b_rew[t] + 0.99 * nv * nd - b_val[t]
                last_gae = delta + 0.99 * 0.95 * nd * last_gae
                adv[t] = last_gae
            ret = adv + b_val

        fo = b_obs.reshape(-1, obs_dim); fa = b_act.reshape(-1, 12)
        flp = b_logp.reshape(-1); fadv = adv.reshape(-1); fret = ret.reshape(-1)
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8)

        critic.train()
        if not in_warmup:
            actor.train()
        n_s = fo.shape[0]; mb = 4096
        for _ in range(5):
            perm = torch.randperm(n_s, device=dev_t)
            for s in range(0, n_s, mb):
                idx = perm[s:s + mb]
                mb_o = fo[idx]
                v_loss = 0.5 * (critic(actor.obs_norm(mb_o)) - fret[idx]).square().mean()
                if in_warmup:
                    opt_critic.zero_grad(set_to_none=True); v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    opt_critic.step()
                else:
                    dist = actor.dist(mb_o)
                    nlp = dist.log_prob(fa[idx]).sum(dim=-1)
                    ent = dist.entropy().sum(dim=-1).mean()
                    ratio = (nlp - flp[idx]).clamp(-4.0, 4.0).exp()
                    p_loss = -torch.min(ratio * fadv[idx], ratio.clamp(0.82, 1.18) * fadv[idx]).mean()
                    loss = p_loss + 0.5 * v_loss - float(args.ent_coef) * ent
                    opt_all.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                    opt_all.step()
            with torch.no_grad():
                actor.log_std.clamp_(-2.3, -1.1)

        ep_rew = float(b_rew.sum(dim=0).mean().item())
        t_py = 100.0 * term_by_reg[2] / max(1, cnt_by_reg[2])
        t_ny = 100.0 * term_by_reg[3] / max(1, cnt_by_reg[3])
        t_all = 100.0 * sum(term_by_reg) / max(1, sum(cnt_by_reg))
        sq = float(np.mean(stats["set_q"])) if stats["set_q"] else 9.0
        sxy = float(np.mean(stats["set_xy"])) if stats["set_xy"] else 99.0
        pq = float(np.mean(stats["py_q"])) if stats["py_q"] else 9.0
        nq = float(np.mean(stats["ny_q"])) if stats["ny_q"] else 9.0
        pxy = float(np.mean(stats["py_xy"])) if stats["py_xy"] else 99.0
        nxy = float(np.mean(stats["ny_xy"])) if stats["ny_xy"] else 99.0
        proll = float(np.mean(stats["py_roll"])) if stats["py_roll"] else 99.0
        nroll = float(np.mean(stats["ny_roll"])) if stats["ny_roll"] else 99.0
        mpk = float(np.max(pks)) if pks else 0.0

        diag = dict(
            rew=round(ep_rew, 2), term_all=round(t_all, 2), term_posY=round(t_py, 2), term_negY=round(t_ny, 2),
            pk12=round(mpk, 1), set_xy=round(sxy, 2), set_q=round(sq, 4),
            posY_xy=round(pxy, 2), posY_q=round(pq, 4), posY_roll=round(proll, 2),
            negY_xy=round(nxy, 2), negY_q=round(nq, 4), negY_roll=round(nroll, 2),
        )
        sc = ep_rew - 1.5 * t_all - 1.5 * abs(t_ny - t_py) - 25.0 * sq - 20.0 * abs(nq - pq) - 10.0 * (nq + pq)
        if sc > best_score and it >= int(args.critic_warmup_iters) + 25:
            best_score = sc
            save_ckpt(args.output / "running_jump_bridge_v6_best.pt", it, diag)
        if it == 1 or it == int(args.critic_warmup_iters) or it % 20 == 0 or it == int(args.iterations):
            tag_w = "WARM" if in_warmup else "PPO "
            print(
                f"[rjb_v6 {tag_w} {it:3d}/{args.iterations}] ({time.perf_counter()-t0:5.1f}s) rew={ep_rew:+6.2f} "
                f"term={t_all:4.1f}% (+Y:{t_py:4.1f}% vs -Y:{t_ny:4.1f}%) pk12={mpk:5.1f}Nm | "
                f"SET: xy={sxy:4.1f}cm q={sq:.3f} | +Y: xy={pxy:4.1f}cm q={pq:.3f} r={proll:3.1f}d | -Y: xy={nxy:4.1f}cm q={nq:.3f} r={nroll:3.1f}d",
                flush=True,
            )

    save_ckpt(args.output / "running_jump_bridge_v6_last.pt", int(args.iterations), diag)
    (args.output / "train_summary.json").write_text(json.dumps({"best_score": round(best_score, 2), "last": diag}, indent=2) + "\n")
    print(f"[SYMMETRIC RUNNING JUMP BRIDGE v6 DONE] Saved to {args.output}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
