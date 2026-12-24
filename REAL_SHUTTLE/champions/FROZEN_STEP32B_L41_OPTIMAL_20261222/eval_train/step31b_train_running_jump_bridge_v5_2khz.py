#!/usr/bin/env python3
"""Step 31B: Momentum-Aware Running-Jump Tempo Crouch Bridge (`RunningJumpBridge v5`, 2 kHz PPO).

Drop-in `"step29-tempo-crouch-bridge-v1"` upgrade over `FastCrouchBridge v4` specifically engineered
to eliminate the 88% moving-handoff fall rate observed in forced-deadline Zone B / C1 jumps:
  1. Expanded dynamic handoff curriculum (1,024 envs x 360 iters @ 2 kHz):
       - 35% Settled (`r <= 0.04 m`, `v <= 0.08 m/s`, `z ~ 0.323 m`) -> preserves exact <1 cm d=0 precision!
       - 40% Medium Moving Handoff (`r in [0.04, 0.24] m`, `v_towards in [0.15, 0.85] m/s`,
         `yaw in +/-10 deg`, `roll/pitch in +/-4.5 deg`, trot leg-pose/vel perturbations).
       - 25% High-Momentum Running Plant (`r in [0.16, 0.36] m`, `v_towards in [0.45, 1.30] m/s`,
         `yaw in +/-14 deg`, `roll/pitch in +/-6.0 deg`, realistic sprint leg-pose/vel states).
  2. Multi-scale wide + tight tracking basins (`pos_err` sigma 0.22 m + 0.045 m + 0.015 m;
     `v_b` sigma 0.85 m/s + 0.28 m/s + 0.10 m/s) with time-ramped position weight so early ticks
     safely absorb momentum and brake while terminal ticks lock cleanly onto Step 28/30's exact
     `z = 0.176 m, pitch = +8.2 deg, leg_q[30]` crouch manifold!
  3. Hardware-legal calf braking authority (`calf_nm = 32.0 Nm <= 45.4 Nm` real Go2 limit) with
     explicit Go2 BMS torque guard penalty (`sum12_tau <= 210 Nm`).
  4. Strictly balanced Left/Right initial distributions (`+dy / -dy`, `+vy / -vy`) for zero lateral bias.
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
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(MOVE_ROOT), str(REC_ROOT), str(HERE)):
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
    ap.add_argument("--ref-npz", type=Path, default=HERE / "step29_ref_16khz_t200_240.npz")
    ap.add_argument("--output", type=Path, default=HERE / "step31b_running_jump_bridge_v5")
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--iterations", type=int, default=360)
    ap.add_argument("--calf-nm", type=float, default=32.0)
    ap.add_argument("--physics-dt", type=float, default=0.0005)
    ap.add_argument("--control-dt", type=float, default=0.01)
    ap.add_argument("--action-scale", type=float, default=0.65)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--ent-coef", type=float, default=0.0006)
    ap.add_argument("--seed", type=int, default=20261210)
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
    np.savez(args.output / "running_jump_bridge_table.npz", **tbl)

    racket = load_racket()
    cfg = JumpEnvCfg()
    cfg.robot.spawn.usd_path = str(exec_root / racket["output_asset"])
    active_usd = apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))
    print(
        f"[Step 31B RunningJumpBridge v5 T={T_MIN/100:.2f}..{T_MAX/100:.2f}s] USD={active_usd} "
        f"| envs={args.num_envs} iters={args.iterations} calf={args.calf_nm}Nm anchor_xy={np.round(tbl['anchor_xy'], 4)}",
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

    class RunningJumpBridgeEnv(JumpEnv):
        def __init__(self, env_cfg):
            self._bridge_ready = False
            self.mov_scale = 1.0  # kept 1.0 during obs_norm warmup, then curriculum-tuned
            super().__init__(env_cfg)
            n, dev = self.num_envs, self.device
            self.final_observation = torch.zeros((n, obs_dim), device=dev)
            self.default_q18 = self.robot.data.default_joint_pos[0, self.joint_ids].clone()
            self.limits18 = self.robot.data.joint_pos_limits[0, self.joint_ids].clone()
            self.action_scale = float(args.action_scale)
            self.step_idx = torch.zeros(n, dtype=torch.long, device=dev)
            self.t_ep = torch.full((n,), T_REF_TARGET, dtype=torch.long, device=dev)
            self.ep_regime = torch.zeros(n, dtype=torch.long, device=dev)  # 0=settled, 1=med_mov, 2=hi_mov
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
                | (roll.abs() > math.radians(42.0))
                | (pitch.abs() > math.radians(42.0))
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
            _, _, yaw = euler_xyz_from_quat(q)
            yaw = wrap_to_pi(yaw)

            pos_err2 = (root_local[:, :2] - t_pos[ti, k, :2]).square().sum(dim=-1)
            z_err2 = (root_local[:, 2] - t_pos[ti, k, 2]).square()
            yaw_err2 = wrap_to_pi(yaw - t_rpy[ti, k, 2]).square()
            g_err2 = (g_b[:, :2] - t_gb[ti, k, :2]).square().sum(dim=-1)
            vb_err2 = (v_b - t_vb[ti, k]).square().sum(dim=-1)
            wb_err2 = (w_b - t_wb[ti, k]).square().sum(dim=-1)

            leg_q = d.joint_pos[:, self.joint_ids[:12]]
            leg_qd = d.joint_vel[:, self.joint_ids[:12]]
            tau_leg = d.applied_torque[:, self.joint_ids[:12]]
            sum12_tau = tau_leg.abs().sum(dim=-1)
            q_err_mse = (leg_q - t_lq[ti, k]).square().mean(dim=-1)
            qd_err_mse = (leg_qd - t_lqd[ti, k]).square().mean(dim=-1)
            cmd_err_mse = (self.cmd_leg_targets - t_qcmd[ti, k]).square().mean(dim=-1)

            t_norm = (k.float() / self.t_ep.float()).clamp(0.0, 1.0)
            rem = (self.t_ep - k).float()
            w_end = 1.0 + 7.5 * ((10.0 - rem) / 10.0).clamp(0.0, 1.0)
            in_tail = (rem <= 8.0).float()
            w_pos_ramp = 0.20 + 0.80 * t_norm.square()

            # Wide + sharp basins so high-momentum 0.35 m / 1.2 m/s entries get strong steering & braking gradient!
            r_pos = w_pos_ramp * (
                2.5 * torch.exp(-pos_err2 / (0.220 ** 2))
                + 3.0 * torch.exp(-pos_err2 / (0.055 ** 2))
                + 1.6 * torch.exp(-pos_err2 / (0.015 ** 2))
            )
            r_z = 3.4 * torch.exp(-z_err2 / (0.024 ** 2)) + 2.0 * torch.exp(-z_err2 / (0.007 ** 2))
            r_ori = (
                3.2 * torch.exp(-g_err2 / (0.050 ** 2))
                + 1.4 * torch.exp(-yaw_err2 / (0.22 ** 2))
                + 1.4 * torch.exp(-yaw_err2 / (0.06 ** 2))
            )
            r_vb = (
                2.0 * torch.exp(-vb_err2 / (0.85 ** 2))
                + 2.8 * torch.exp(-vb_err2 / (0.28 ** 2))
                + 1.6 * torch.exp(-vb_err2 / (0.10 ** 2))
            )
            r_wb = 2.6 * torch.exp(-wb_err2 / (0.50 ** 2)) + 1.5 * torch.exp(-wb_err2 / (0.18 ** 2))
            r_q = 6.2 * torch.exp(-q_err_mse / (0.065 ** 2)) + 4.2 * torch.exp(-q_err_mse / (0.024 ** 2))
            r_qd = 2.2 * torch.exp(-qd_err_mse / (1.50 ** 2))
            r_cmd = 1.8 * in_tail * torch.exp(-cmd_err_mse / (0.08 ** 2))
            feet_f = self.observed_foot_contact.float()
            r_fc = 3.5 * in_tail * (1.0 - (feet_f - t_fc[ti, k]).abs().mean(dim=-1))

            at_end = (self.step_idx >= self.t_ep).float()
            r_term = at_end * (
                8.0 * torch.exp(-pos_err2 / (0.120 ** 2))
                + 10.0 * torch.exp(-pos_err2 / (0.025 ** 2))
                + 10.0 * torch.exp(-z_err2 / (0.009 ** 2))
                + 16.0 * torch.exp(-q_err_mse / (0.030 ** 2))
                + 9.0 * torch.exp(-vb_err2 / (0.18 ** 2))
                + 9.0 * torch.exp(-wb_err2 / (0.25 ** 2))
                + 8.0 * torch.exp(-g_err2 / (0.035 ** 2))
                + 5.0 * torch.exp(-yaw_err2 / (0.07 ** 2))
                + 7.0 * feet_f.mean(dim=-1)
            )

            dact = (self.prev_act12 - self.prev_prev_act12).square().mean(dim=-1)
            pen_smooth = -0.09 * dact - 0.012 * self.prev_act12.square().mean(dim=-1)
            pen_bms = -0.04 * F.relu(sum12_tau - 210.0).square() * 0.01
            pen_fall = -18.0 * self.body_contact_now.float()

            self.metrics = {
                "pos_cm": pos_err2.sqrt() * 100.0,
                "z_cm": z_err2.sqrt() * 100.0,
                "q_rmse": q_err_mse.sqrt(),
                "vb_err": vb_err2.sqrt(),
                "wb_err": wb_err2.sqrt(),
                "fc_n": feet_f.sum(dim=-1),
                "sum12": sum12_tau,
                "is_end": (self.step_idx >= self.t_ep),
                "is_settled": (self.ep_regime == 0),
                "is_moving": (self.ep_regime > 0),
                "is_himov": (self.ep_regime == 2),
                "is_fast": (self.t_ep <= 24),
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
            sc = float(self.mov_scale)

            # Sample tempo across [20..36]: 40% fast [20..25], 60% nominal/slow [26..36]
            is_fast = torch.rand(m, device=dev) < 0.40
            t_fast = torch.randint(T_MIN, 26, (m,), device=dev)
            t_slow = torch.randint(26, T_MAX + 1, (m,), device=dev)
            self.t_ep[env_ids] = torch.where(is_fast, t_fast, t_slow)

            self.step_idx[env_ids] = 0
            self.prev_act12[env_ids] = 0.0
            self.prev_prev_act12[env_ids] = 0.0

            # 3-regime dynamic handoff sampling (strictly L/R symmetric angles!):
            #   0 = settled (35%): exact d=0 / Zone A early-arrival
            #   1 = medium moving (40%): Zone B / late Zone A
            #   2 = high-momentum running plant (25%): Zone C1 forced-deadline sprint plant
            u_reg = torch.rand(m, device=dev)
            reg = torch.where(u_reg < 0.35, torch.zeros(m, dtype=torch.long, device=dev),
                  torch.where(u_reg < 0.75, torch.ones(m, dtype=torch.long, device=dev),
                              torch.full((m,), 2, dtype=torch.long, device=dev)))
            self.ep_regime[env_ids] = reg

            th = torch.rand(m, device=dev) * (2.0 * math.pi)
            r0 = torch.where(torch.rand(m, device=dev) < 0.45, torch.zeros(m, device=dev), torch.rand(m, device=dev) * 0.04)
            r1 = (0.04 + torch.rand(m, device=dev) * 0.20) * sc
            r2 = (0.16 + torch.rand(m, device=dev) * 0.20) * sc
            r = torch.where(reg == 0, r0, torch.where(reg == 1, r1, r2))
            dx = r * torch.cos(th)
            dy = r * torch.sin(th)

            # Velocity: primarily directed TOWARD anchor (-cos(th), -sin(th)) matching loco sprint arrival!
            u_dir = torch.rand(m, device=dev)
            inward_1 = (u_dir < 0.75)
            inward_2 = (u_dir < 0.82)
            spd_in_1 = (0.15 + torch.rand(m, device=dev) * 0.70) * sc
            spd_in_2 = (0.45 + torch.rand(m, device=dev) * 0.85) * sc
            cross_1 = (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.25 * sc
            cross_2 = (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.35 * sc

            vx_in1 = -spd_in_1 * torch.cos(th) - cross_1 * torch.sin(th)
            vy_in1 = -spd_in_1 * torch.sin(th) + cross_1 * torch.cos(th)
            vx_rand1 = (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.65 * sc
            vy_rand1 = (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.65 * sc
            vx1 = torch.where(inward_1, vx_in1, vx_rand1)
            vy1 = torch.where(inward_1, vy_in1, vy_rand1)

            vx_in2 = -spd_in_2 * torch.cos(th) - cross_2 * torch.sin(th)
            vy_in2 = -spd_in_2 * torch.sin(th) + cross_2 * torch.cos(th)
            vx_rand2 = (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.90 * sc
            vy_rand2 = (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.90 * sc
            vx2 = torch.where(inward_2, vx_in2, vx_rand2)
            vy2 = torch.where(inward_2, vy_in2, vy_rand2)

            vx0 = torch.where(r0 < 1e-4, torch.zeros(m, device=dev), (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.08)
            vy0 = torch.where(r0 < 1e-4, torch.zeros(m, device=dev), (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.08)

            vx = torch.where(reg == 0, vx0, torch.where(reg == 1, vx1, vx2))
            vy = torch.where(reg == 0, vy0, torch.where(reg == 1, vy1, vy2))

            # Realistic chassis orientation & height perturbations matching loco_v4 sprint!
            dyaw = torch.where(
                reg == 0, (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(3.0),
                torch.where(reg == 1, (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(10.0) * sc,
                                      (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(14.0) * sc)
            )
            droll = torch.where(
                reg == 0, (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(1.5),
                torch.where(reg == 1, (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(4.5) * sc,
                                      (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(6.0) * sc)
            )
            dpitch = torch.where(
                reg == 0, (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(1.5),
                torch.where(reg == 1, (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(4.5) * sc,
                                      (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(6.0) * sc)
            )
            z0 = torch.where(
                reg == 0, 0.318 + (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.012,
                torch.where(reg == 1, 0.312 + (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.018,
                                      0.308 + (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.020)
            )

            root_state = self.robot.data.default_root_state[env_ids].clone()
            root_state[:, 0] = self.scene.env_origins[env_ids, 0] + float(tbl["anchor_xy"][0]) + dx
            root_state[:, 1] = self.scene.env_origins[env_ids, 1] + float(tbl["anchor_xy"][1]) + dy
            root_state[:, 2] = self.scene.env_origins[env_ids, 2] + z0
            root_state[:, 3:7] = quat_from_euler_xyz(droll, dpitch, dyaw)
            root_state[:, 7] = vx
            root_state[:, 8] = vy
            root_state[:, 9] = torch.where(reg == 0, torch.zeros(m, device=dev), (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.15 * sc)
            root_state[:, 10:13] = torch.where(
                (reg == 0)[:, None], torch.zeros((m, 3), device=dev),
                (torch.rand((m, 3), device=dev) * 2.0 - 1.0) * 0.45 * sc,
            )

            # Realistic trot leg-pose & joint-velocity perturbations on moving handoffs!
            joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
            joint_vel = torch.zeros_like(joint_pos)
            q_amp = torch.where(reg == 0, torch.full((m,), 0.03, device=dev),
                    torch.where(reg == 1, torch.full((m,), 0.16 * sc, device=dev), torch.full((m,), 0.22 * sc, device=dev)))
            qd_amp = torch.where(reg == 0, torch.zeros(m, device=dev),
                     torch.where(reg == 1, torch.full((m,), 2.0 * sc, device=dev), torch.full((m,), 3.0 * sc, device=dev)))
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

    env = RunningJumpBridgeEnv(cfg)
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
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=float(args.lr), eps=1e-5)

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
            "running_jump_v5": True,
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
        # Full-range obs_norm collection on iters 1..25, smooth LR decay over all iters
        frac = (it - 1) / max(1, int(args.iterations) - 1)
        lr_now = float(args.lr) * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        ms_pos, ms_z, ms_q, ms_vb = [], [], [], []
        mm_pos, mm_z, mm_q, mm_vb, mm_fc = [], [], [], [], []
        mh_pos, mh_q, mh_vb = [], [], []
        pks = []
        term_cnt = 0
        actor.eval(); critic.eval()

        with torch.inference_mode():
            for step in range(steps_per_iter):
                if it <= 30:
                    actor.obs_norm.update(obs)
                dist = actor.dist(obs)
                act = dist.sample()
                b_obs[step] = obs; b_act[step] = act
                b_logp[step] = dist.log_prob(act).sum(dim=-1)
                b_val[step] = critic(actor.obs_norm(obs))
                obs_dict, rew, terminated, truncated, _ = env.step(act)
                done = terminated | truncated
                b_rew[step] = rew; b_done[step] = done.float()
                obs = obs_dict["policy"].clone()
                term_cnt += int(terminated.sum().item())
                m = env.metrics
                pks.append(float(m["sum12"].max().item()))
                end_m = m["is_end"] & (~terminated)
                if bool(end_m.any()):
                    sm = end_m & m["is_settled"]
                    if bool(sm.any()):
                        ms_pos.append(float(m["pos_cm"][sm].mean()))
                        ms_z.append(float(m["z_cm"][sm].mean()))
                        ms_q.append(float(m["q_rmse"][sm].mean()))
                        ms_vb.append(float(m["vb_err"][sm].mean()))
                    mv = end_m & m["is_moving"]
                    if bool(mv.any()):
                        mm_pos.append(float(m["pos_cm"][mv].mean()))
                        mm_z.append(float(m["z_cm"][mv].mean()))
                        mm_q.append(float(m["q_rmse"][mv].mean()))
                        mm_vb.append(float(m["vb_err"][mv].mean()))
                        mm_fc.append(float(m["fc_n"][mv].mean()))
                    hm = end_m & m["is_himov"]
                    if bool(hm.any()):
                        mh_pos.append(float(m["pos_cm"][hm].mean()))
                        mh_q.append(float(m["q_rmse"][hm].mean()))
                        mh_vb.append(float(m["vb_err"][hm].mean()))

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

        actor.train(); critic.train()
        n_s = fo.shape[0]; mb = 4096
        for _ in range(5):
            perm = torch.randperm(n_s, device=dev_t)
            for s in range(0, n_s, mb):
                idx = perm[s:s + mb]
                mb_o = fo[idx]
                dist = actor.dist(mb_o)
                nlp = dist.log_prob(fa[idx]).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1).mean()
                ratio = (nlp - flp[idx]).clamp(-4.0, 4.0).exp()
                p_loss = -torch.min(ratio * fadv[idx], ratio.clamp(0.80, 1.20) * fadv[idx]).mean()
                v_loss = 0.5 * (critic(actor.obs_norm(mb_o)) - fret[idx]).square().mean()
                loss = p_loss + 0.5 * v_loss - float(args.ent_coef) * ent
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                optimizer.step()
            with torch.no_grad():
                actor.log_std.clamp_(-2.3, -0.7)

        ep_rew = float(b_rew.sum(dim=0).mean().item())
        term_pct = 100.0 * term_cnt / float(steps_per_iter * n_envs)
        sp = float(np.mean(ms_pos)) if ms_pos else 99.0
        sz = float(np.mean(ms_z)) if ms_z else 99.0
        sq = float(np.mean(ms_q)) if ms_q else 9.0
        sv = float(np.mean(ms_vb)) if ms_vb else 9.0
        mp = float(np.mean(mm_pos)) if mm_pos else 99.0
        mz = float(np.mean(mm_z)) if mm_z else 99.0
        mq = float(np.mean(mm_q)) if mm_q else 9.0
        mv = float(np.mean(mm_vb)) if mm_vb else 9.0
        mfc = float(np.mean(mm_fc)) if mm_fc else 0.0
        hp = float(np.mean(mh_pos)) if mh_pos else 99.0
        hq = float(np.mean(mh_q)) if mh_q else 9.0
        hv = float(np.mean(mh_vb)) if mh_vb else 9.0
        mpk = float(np.max(pks)) if pks else 0.0

        diag = dict(
            rew=round(ep_rew, 2), term_pct=round(term_pct, 3), pk12=round(mpk, 1),
            set_xy=round(sp, 2), set_dz=round(sz, 2), set_q=round(sq, 4), set_vb=round(sv, 3),
            mov_xy=round(mp, 2), mov_dz=round(mz, 2), mov_q=round(mq, 4), mov_vb=round(mv, 3), mov_fc=round(mfc, 2),
            him_xy=round(hp, 2), him_q=round(hq, 4), him_vb=round(hv, 3),
        )
        sc = ep_rew - 5.0 * term_pct - 25.0 * sq - 20.0 * mq - 4.0 * mv - 0.15 * mp
        if sc > best_score and it >= 60:
            best_score = sc
            save_ckpt(args.output / "running_jump_bridge_v5_best.pt", it, diag)
        if it == 1 or it % 20 == 0 or it == int(args.iterations):
            print(
                f"[rjb_v5 {it:3d}/{args.iterations}] ({time.perf_counter()-t0:5.1f}s) rew={ep_rew:+6.2f} term={term_pct:4.2f}% pk12={mpk:5.1f}Nm | "
                f"SET: xy={sp:4.1f}cm dz={sz:4.2f} q={sq:.3f} vb={sv:.2f} | "
                f"MOV: xy={mp:4.1f}cm dz={mz:4.2f} q={mq:.3f} vb={mv:.2f} fc={mfc:.2f} | "
                f"HIM: xy={hp:4.1f}cm q={hq:.3f} vb={hv:.2f}",
                flush=True,
            )

    save_ckpt(args.output / "running_jump_bridge_v5_last.pt", int(args.iterations), diag)
    (args.output / "train_summary.json").write_text(json.dumps({"best_score": round(best_score, 2), "last": diag}, indent=2) + "\n")
    print(f"[RUNNING JUMP BRIDGE v5 DONE] Saved to {args.output}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
