#!/usr/bin/env python3
"""Step 11 (Stage 3): Fine 2 kHz (dt=0.0005s) Polish of RunInBridgeActor (v3)
resuming from run_in_bridge_v2_polish/run_in_bridge_best.pt!

Eliminates the -1.44 cm X lag and 0.05-0.08 rad calf joint offset that appeared at 16 kHz
when run_in_bridge_v2_polish was trained at coarse 500 Hz (dt=0.002s):
  - Runs PhysX at 4x finer dt = 0.0005 s (2 kHz, decimation=40) matching 16 kHz contact physics.
  - Amplifies final 0.35 s (t=1.65..2.00s) handoff precision on XY, Z, yaw, v_b, leg_q, and leg_qd
    so handoff error into Phase 1 drops from ~1.98 cm / 0.06 rad to < 0.5 cm / < 0.025 rad!
  - Preserves 100% compatibility with BasicLocomotionPolicy (same 55D obs, 12D act, schema).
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


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from train_run_in_bridge_ppo import build_bridge_actor_critic_classes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ref-npz",
        type=Path,
        default=MOVE_ROOT / "runs/g0_nom_ref_16khz_0_200.npz",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=MOVE_ROOT / "runs/run_in_bridge_v2_polish/run_in_bridge_best.pt",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--g07-execution-root", type=Path, default=DEFAULT_G07_EXECUTION_ROOT)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=140)
    parser.add_argument("--steps-per-iter", type=int, default=25)
    parser.add_argument("--physics-dt", type=float, default=0.0005)
    parser.add_argument("--control-dt", type=float, default=0.02)
    parser.add_argument("--action-scale", type=float, default=0.40)
    parser.add_argument("--lr", type=float, default=2.2e-4)
    parser.add_argument("--ent-coef", type=float, default=0.00015)
    parser.add_argument("--seed", type=int, default=882099)
    parser.add_argument("--robot-usd", type=str, default="auto", help="'auto', 'measured_calibrated', 'legacy_v4_r3', or explicit path")
    parser.add_argument("--physics-device", default="cuda:0")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    import torch
    from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi
    from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset, load_racket
    from quadsmash.tasks.stand.jump_env import JumpEnv, JumpEnvCfg
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from clean_highjump_controller import apply_robot_usd_override, resolve_robot_usd_override

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ref_np = np.load(args.ref_npz)
    assert ref_np["pos"].shape[0] == 201

    exec_root = args.g07_execution_root.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)
    racket = load_racket()

    cfg = JumpEnvCfg()
    cfg.robot.spawn.usd_path = str(exec_root / racket["output_asset"])
    usd_ov = resolve_robot_usd_override(args.robot_usd)
    active_usd = apply_robot_usd_override(cfg, usd_ov)
    print(f"[RunInBridge Robot USD] {active_usd}", flush=True)
    cfg = apply_neutral_arm_reset(cfg)
    cfg.scene.num_envs = int(args.num_envs)
    cfg.scene.env_spacing = 0.0
    cfg.ground_size_m = (128.0, 128.0, 0.1)
    cfg.sim.device = args.physics_device
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = int(round(args.control_dt / args.physics_dt))
    cfg.sim.render_interval = cfg.decimation
    cfg.episode_length_s = 2.02
    cfg.event_goal_enabled = False
    cfg.seed = args.seed

    obs_dim = 55
    dev_t = torch.device(args.physics_device)
    ref_pos = torch.tensor(ref_np["pos"], dtype=torch.float32, device=dev_t)
    ref_rpy = torch.tensor(ref_np["rpy"], dtype=torch.float32, device=dev_t)
    ref_vb = torch.tensor(ref_np["v_b"], dtype=torch.float32, device=dev_t)
    ref_gb = torch.tensor(ref_np["g_b"], dtype=torch.float32, device=dev_t)
    ref_leg_q = torch.tensor(ref_np["leg_q"], dtype=torch.float32, device=dev_t)
    ref_leg_qd = torch.tensor(ref_np["leg_qd"], dtype=torch.float32, device=dev_t)
    ref_arm_q = torch.tensor(ref_np["arm_q"], dtype=torch.float32, device=dev_t)
    ref_fc = torch.tensor(ref_np["fc"], dtype=torch.float32, device=dev_t)

    class RunInBridgeV3Env(JumpEnv):
        def __init__(self, env_cfg):
            self._bridge_ready = False
            super().__init__(env_cfg)
            n, dev = self.num_envs, self.device
            self.final_observation = torch.zeros((n, obs_dim), device=dev)
            self.default_q18 = self.robot.data.default_joint_pos[0, self.joint_ids].clone()
            self.limits18 = self.robot.data.joint_pos_limits[0, self.joint_ids].clone()
            self.action_scale = float(args.action_scale)
            self.ref_idx = torch.zeros(n, dtype=torch.long, device=dev)
            self.prev_act12 = torch.zeros((n, 12), device=dev)
            self.prev_prev_act12 = torch.zeros((n, 12), device=dev)
            self.delayed_act12 = torch.zeros((n, 12), device=dev)
            self.use_delay = torch.zeros(n, dtype=torch.bool, device=dev)
            self.coulomb_nm = torch.full((n, 12), 0.25, device=dev)
            self.visc_nms = torch.full((n, 12), 0.15, device=dev)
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

        def _pre_physics_step(self, actions_12: torch.Tensor):
            act = actions_12.clamp(-4.0, 4.0)
            exec_act = torch.where(self.use_delay[:, None], self.delayed_act12, act)
            self.delayed_act12.copy_(act)
            self.prev_prev_act12.copy_(self.prev_act12)
            self.prev_act12.copy_(act)

            idx_next = (self.ref_idx + 2).clamp(max=200)
            self.targets.copy_(self.robot.data.default_joint_pos)
            leg_targets = (ref_leg_q[idx_next] + self.action_scale * exec_act).clamp(
                self.limits18[:12, 0], self.limits18[:12, 1]
            )
            self.cmd_leg_targets.copy_(leg_targets)
            self.targets[:, self.joint_ids[:12]] = leg_targets
            # Command-based 5.0 rad/s arm slew limiter (matches step18b & prevents gravity-sag ratchet!)
            arm_step = (ref_arm_q[idx_next] - self.cmd_arm_targets).clamp(-5.0 * self.step_dt, 5.0 * self.step_dt)
            next_arm = (self.cmd_arm_targets + arm_step).clamp(
                self.limits18[12:, 0], self.limits18[12:, 1]
            )
            self.cmd_arm_targets.copy_(next_arm)
            self.targets[:, self.joint_ids[12:]] = next_arm
            self.ref_idx.copy_(idx_next)

        def _apply_action(self):
            qd_leg = self.robot.data.joint_vel[:, self.joint_ids[:12]]
            tau_drag = self.coulomb_nm * torch.tanh(qd_leg / 0.10) + self.visc_nms * qd_leg
            self.targets[:, self.joint_ids[:12]] = self.cmd_leg_targets - tau_drag / 25.0
            self.robot.set_joint_position_target(self.targets)
            force = self.feet_contact.data.net_forces_w.norm(dim=-1)
            self.observed_foot_contact.copy_(force[:, self.sensor_foot_perm] > 1.0)

        def _get_observations(self):
            d = self.robot.data
            idx = self.ref_idx.clamp(0, 200)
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

            d_xy = ref_pos[idx, :2] - root_local[:, :2]
            cy, sy = torch.cos(yaw), torch.sin(yaw)
            pos_err_b = torch.stack((cy * d_xy[:, 0] + sy * d_xy[:, 1], -sy * d_xy[:, 0] + cy * d_xy[:, 1]), dim=-1)
            yaw_err = wrap_to_pi(ref_rpy[idx, 2] - yaw)[:, None]
            g_err_xy = ref_gb[idx, :2] - g_b[:, :2]
            vb_err = ref_vb[idx, :2] - v_b[:, :2]

            leg_q_err = d.joint_pos[:, self.joint_ids[:12]] - ref_leg_q[idx]
            leg_qd = d.joint_vel[:, self.joint_ids[:12]]
            t_norm = idx.float() / 200.0
            phase = torch.stack((t_norm, torch.sin(math.pi * t_norm), torch.cos(math.pi * t_norm)), dim=-1)

            obs_55 = torch.cat(
                (v_b, w_b, g_b, pos_err_b, yaw_err, g_err_xy, vb_err, leg_q_err, leg_qd, self.prev_act12, phase),
                dim=-1,
            )
            return {"policy": torch.nan_to_num(obs_55, nan=0.0, posinf=10.0, neginf=-10.0)}

        def _get_dones(self):
            d = self.robot.data
            roll, pitch, _ = euler_xyz_from_quat(d.root_quat_w)
            roll = wrap_to_pi(roll)
            pitch = wrap_to_pi(pitch)
            body_force = sum(s.data.force_matrix_w.norm(dim=-1).sum((1, 2)) for s in self.ground_sensors)
            self.body_contact_now = body_force > 1.0
            bad_pose = (
                (d.root_pos_w[:, 2] < 0.135)
                | (roll.abs() > math.radians(40.0))
                | (pitch.abs() > math.radians(40.0))
                | self.body_contact_now
                | (~torch.isfinite(d.root_state_w).all(dim=-1))
                | (~torch.isfinite(d.joint_pos).all(dim=-1))
            )
            timeout = (self.ref_idx >= 200) | (self.episode_length_buf >= self.max_episode_length)
            return bad_pose, timeout

        def _get_rewards(self):
            d = self.robot.data
            idx = self.ref_idx.clamp(0, 200)
            q = d.root_link_quat_w
            omega = d.root_com_ang_vel_w
            vel_w = d.root_com_lin_vel_w - torch.linalg.cross(
                omega, inverse_rotate(torch.cat((q[:, :1], -q[:, 1:]), -1), d.body_com_pos_b[:, 0])
            )
            v_b = inverse_rotate(q, vel_w)
            g_b = d.projected_gravity_b
            root_local = d.root_link_pos_w - self.scene.env_origins
            _, _, yaw = euler_xyz_from_quat(q)
            yaw = wrap_to_pi(yaw)

            pos_err2 = (root_local[:, :2] - ref_pos[idx, :2]).square().sum(dim=-1)
            z_err2 = (root_local[:, 2] - ref_pos[idx, 2]).square()
            yaw_err2 = wrap_to_pi(yaw - ref_rpy[idx, 2]).square()
            g_err2 = (g_b[:, :2] - ref_gb[idx, :2]).square().sum(dim=-1)
            vb_err2 = (v_b[:, :2] - ref_vb[idx, :2]).square().sum(dim=-1)

            leg_q = d.joint_pos[:, self.joint_ids[:12]]
            leg_qd = d.joint_vel[:, self.joint_ids[:12]]
            q_err_mse = (leg_q - ref_leg_q[idx]).square().mean(dim=-1)
            qd_err_mse = (leg_qd - ref_leg_qd[idx]).square().mean(dim=-1)

            # 8.0x precision ramp during final 0.35 s (t=1.65..2.00s) right into Phase 1 handoff!
            t_s = idx.float() * 0.01
            w_end = 1.0 + 7.0 * ((t_s - 1.65) / 0.35).clamp(0.0, 1.0)

            r_pos = 7.0 * torch.exp(-pos_err2 / 0.0020) + 8.0 * torch.exp(-pos_err2 / 0.00008) - 70.0 * pos_err2
            r_z = 4.5 * torch.exp(-z_err2 / 0.00018) - 60.0 * z_err2
            r_yaw = 3.5 * torch.exp(-yaw_err2 / 0.008) + 3.0 * torch.exp(-yaw_err2 / 0.0005) - 12.0 * yaw_err2
            r_rp = 4.5 * torch.exp(-g_err2 / 0.0025) + 3.5 * torch.exp(-g_err2 / 0.0003) - 20.0 * g_err2
            r_vel = 5.5 * torch.exp(-vb_err2 / 0.012) + 4.5 * torch.exp(-vb_err2 / 0.0010) - 18.0 * vb_err2
            r_q = 9.0 * torch.exp(-q_err_mse / 0.015) + 12.0 * torch.exp(-q_err_mse / 0.0006) - 65.0 * q_err_mse
            r_qd = 4.5 * torch.exp(-qd_err_mse / 0.80) - 0.18 * qd_err_mse
            r_fc = 2.0 * (self.observed_foot_contact == (ref_fc[idx] > 0.5)).float().mean(dim=-1)
            r_act = -0.015 * (self.prev_act12 - self.prev_prev_act12).square().sum(dim=-1)

            at_end = (idx >= 200).float() * (1.0 - self.reset_terminated.float())
            r_terminal_bonus = at_end * 14.0 * (
                torch.exp(-pos_err2 / 0.00012)
                * torch.exp(-q_err_mse / 0.0012)
                * torch.exp(-vb_err2 / 0.0015)
                * torch.exp(-yaw_err2 / 0.0008)
                * torch.exp(-g_err2 / 0.0010)
            )
            terminated_now = self.reset_terminated.float()
            r_term = -18.0 * terminated_now

            total = (
                w_end * (r_pos + r_z + r_yaw + r_rp + r_vel + r_q + r_qd + r_fc) * self.step_dt
                + r_act * self.step_dt
                + r_terminal_bonus
                + r_term
            )

            end_m = (idx >= 196) & (~self.reset_terminated)
            self._last_metrics = {
                "pos_cm": float(pos_err2.sqrt().mean().item() * 100.0),
                "q_rmse": float(q_err_mse.sqrt().mean().item()),
                "end_pos_cm": float(pos_err2[end_m].sqrt().mean().item() * 100.0) if bool(end_m.any()) else float("nan"),
                "end_dx_cm": float((root_local[end_m, 0] - ref_pos[idx[end_m], 0]).mean().item() * 100.0) if bool(end_m.any()) else float("nan"),
                "end_yaw_deg": float(torch.rad2deg(yaw_err2[end_m].sqrt()).mean().item()) if bool(end_m.any()) else float("nan"),
                "end_q_rmse": float(q_err_mse[end_m].sqrt().mean().item()) if bool(end_m.any()) else float("nan"),
                "end_vb_err": float(vb_err2[end_m].sqrt().mean().item()) if bool(end_m.any()) else float("nan"),
                "end_z_cm": float(root_local[end_m, 2].mean().item() * 100.0) if bool(end_m.any()) else float("nan"),
                "end_fc": float(self.observed_foot_contact[end_m].float().sum(dim=-1).mean().item()) if bool(end_m.any()) else float("nan"),
                "term_rate": float(terminated_now.mean().item()),
            }
            return torch.nan_to_num(total, nan=-10.0, posinf=10.0, neginf=-10.0)

        @torch.inference_mode()
        def _reset_idx(self, env_ids: torch.Tensor):
            if env_ids.numel() == 0:
                return
            super()._reset_idx(env_ids)
            if not self._bridge_ready:
                return
            k = env_ids.numel()
            dev = self.device
            use_rsi = torch.rand(k, device=dev) < 0.25
            rsi_idx = torch.randint(15, 80, (k,), device=dev) * 2
            start_idx = torch.where(use_rsi, rsi_idx, torch.zeros_like(rsi_idx))
            self.ref_idx[env_ids] = start_idx

            root = self.robot.data.default_root_state[env_ids].clone()
            root[:, :3] = self.scene.env_origins[env_ids] + ref_pos[start_idx]
            xy_scale = torch.where(use_rsi, torch.full((k,), 0.030, device=dev), torch.full((k,), 0.055, device=dev))
            yaw_scale = torch.where(use_rsi, torch.full((k,), math.radians(3.5), device=dev), torch.full((k,), math.radians(6.0), device=dev))
            dq_scale = torch.where(use_rsi, torch.full((k,), 0.09, device=dev), torch.full((k,), 0.20, device=dev))

            root[:, 0] += torch.empty(k, device=dev).uniform_(-1.0, 1.0) * xy_scale
            root[:, 1] += torch.empty(k, device=dev).uniform_(-1.0, 1.0) * xy_scale
            root[:, 2] += torch.where(use_rsi, torch.zeros(k, device=dev), torch.empty(k, device=dev).uniform_(-0.016, 0.004))

            r0 = ref_rpy[start_idx, 0]
            p0 = ref_rpy[start_idx, 1]
            y0 = ref_rpy[start_idx, 2] + torch.empty(k, device=dev).uniform_(-1.0, 1.0) * yaw_scale
            cr, sr = torch.cos(r0 * 0.5), torch.sin(r0 * 0.5)
            cp, sp = torch.cos(p0 * 0.5), torch.sin(p0 * 0.5)
            cy, sy = torch.cos(y0 * 0.5), torch.sin(y0 * 0.5)
            root[:, 3] = cr * cp * cy + sr * sp * sy
            root[:, 4] = sr * cp * cy - cr * sp * sy
            root[:, 5] = cr * sp * cy + sr * cp * sy
            root[:, 6] = cr * cp * sy - sr * sp * cy

            vx0 = ref_vb[start_idx, 0] + torch.empty(k, device=dev).uniform_(-0.11, 0.11)
            vy0 = ref_vb[start_idx, 1] + torch.empty(k, device=dev).uniform_(-0.11, 0.11)
            cy_f, sy_f = torch.cos(y0), torch.sin(y0)
            root[:, 7] = cy_f * vx0 - sy_f * vy0
            root[:, 8] = sy_f * vx0 + cy_f * vy0
            root[:, 9] = 0.0
            root[:, 10:12] = 0.0
            root[:, 12] = torch.empty(k, device=dev).uniform_(-0.22, 0.22)
            self.robot.write_root_state_to_sim(root, env_ids=env_ids)

            q = self.robot.data.default_joint_pos[env_ids].clone()
            qd = torch.zeros_like(q)
            q[:, self.joint_ids[:12]] = ref_leg_q[start_idx] + torch.empty((k, 12), device=dev).uniform_(-1.0, 1.0) * dq_scale[:, None]
            q[:, self.joint_ids[12:]] = ref_arm_q[start_idx]
            qd[:, self.joint_ids[:12]] = ref_leg_qd[start_idx] * torch.where(use_rsi, torch.ones(k, device=dev), torch.zeros(k, device=dev))[:, None]
            limits = self.robot.data.joint_pos_limits[env_ids]
            q.clamp_(min=limits[..., 0], max=limits[..., 1])
            self.robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)

            self.prev_act12[env_ids] = 0.0
            self.prev_prev_act12[env_ids] = 0.0
            self.delayed_act12[env_ids] = 0.0
            self.cmd_arm_targets[env_ids] = ref_arm_q[start_idx]
            # Mix clean (50%) and Sim-to-Real gearbox friction + latency (50%) so it excels on BOTH!
            use_s2r = torch.rand(k, device=dev) < 0.50
            self.use_delay[env_ids] = use_s2r & (torch.rand(k, device=dev) < 0.70)
            self.coulomb_nm[env_ids] = torch.where(use_s2r[:, None], torch.empty((k, 12), device=dev).uniform_(0.15, 0.45), torch.zeros((k, 12), device=dev))
            self.visc_nms[env_ids] = torch.where(use_s2r[:, None], torch.empty((k, 12), device=dev).uniform_(0.08, 0.28), torch.zeros((k, 12), device=dev))
            self.body_contact_now[env_ids] = False

    env = RunInBridgeV3Env(cfg)
    device = env.device
    RunInBridgeActor, BridgeCritic = build_bridge_actor_critic_classes()
    actor = RunInBridgeActor(obs_dim, 12, action_scale=args.action_scale).to(device)
    critic = BridgeCritic(obs_dim).to(device)

    ck_prev = torch.load(args.resume, map_location=device, weights_only=False)
    actor.load_state_dict(ck_prev["actor_state_dict"], strict=True)
    with torch.no_grad():
        actor.log_std.clamp_(min=-2.4, max=-1.8)
    print(f"[RUN-IN BRIDGE V3 2kHz POLISH] Resumed from {args.resume} (dt={args.physics_dt})", flush=True)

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
        lr_now = args.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * it / args.iterations)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        actor.eval(); critic.eval()
        poss, qs, eposs, edxs, eyaws, eqs, evbs, ezs, efcs, terms = [], [], [], [], [], [], [], [], [], []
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
                poss.append(m["pos_cm"]); qs.append(m["q_rmse"]); terms.append(m["term_rate"])
                if math.isfinite(m["end_pos_cm"]):
                    eposs.append(m["end_pos_cm"]); edxs.append(m["end_dx_cm"])
                    eyaws.append(m["end_yaw_deg"]); eqs.append(m["end_q_rmse"])
                    evbs.append(m["end_vb_err"]); ezs.append(m["end_z_cm"]); efcs.append(m["end_fc"])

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

        mp, mq, mterm = float(np.mean(poss)), float(np.mean(qs)), float(np.mean(terms))
        mep = float(np.mean(eposs)) if eposs else 99.0
        medx = float(np.mean(edxs)) if edxs else 0.0
        mey = float(np.mean(eyaws)) if eyaws else 99.0
        meq = float(np.mean(eqs)) if eqs else 9.0
        mev = float(np.mean(evbs)) if evbs else 9.0
        mez = float(np.mean(ezs)) if ezs else 0.0
        mefc = float(np.mean(efcs)) if efcs else 0.0
        mrew = float(rew_buf.sum(dim=0).mean().item())
        score = -0.6 * mep - 0.5 * mey - 25.0 * meq - 15.0 * mev - 90.0 * mterm + 0.3 * mefc
        if it % 20 == 0 or it == 1 or it == args.iterations:
            dt = time.perf_counter() - t_start
            print(
                f"[bridge_v3 {it:3d}/{args.iterations}] ({dt:5.1f}s) rew={mrew:+6.2f} "
                f"pos={mp:4.1f}cm q={mq:.3f} | END200: pos={mep:4.2f}cm (dx={medx:+.2f}cm) yaw={mey:4.2f}deg "
                f"q={meq:.3f}rad vb={mev:.3f} z={mez:4.1f}cm fc={mefc:.2f} "
                f"| term={mterm*100:4.2f}% std={float(actor.log_std.exp().mean()):.3f}",
                flush=True,
            )
            history.append({
                "iter": it, "rew": round(mrew, 3), "pos_cm": round(mp, 2), "q_rmse": round(mq, 4),
                "end_pos_cm": round(mep, 2), "end_dx_cm": round(medx, 2), "end_yaw_deg": round(mey, 2),
                "end_q_rmse": round(meq, 4), "end_vb_err": round(mev, 4),
                "end_z_cm": round(mez, 2), "end_fc": round(mefc, 2), "term": round(mterm, 5),
            })
        if it >= 15 and eposs and score > best_score:
            best_score = score
            torch.save(
                {
                    "schema": "loaded-go2-run-in-bridge-v1",
                    "obs_dim": obs_dim,
                    "act_dim": 12,
                    "action_scale": float(args.action_scale),
                    "control_dt_s": float(args.control_dt),
                    "physics_dt_train_s": float(args.physics_dt),
                    "ref_npz": str(args.ref_npz.resolve()),
                    "ref_arrays": {k: ref_np[k].tolist() for k in ("pos", "rpy", "v_b", "g_b", "leg_q", "arm_q")},
                    "actor_state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()},
                    "iter": it,
                    "metrics": {
                        "end_pos_cm": mep, "end_dx_cm": medx, "end_yaw_deg": mey, "end_q_rmse": meq,
                        "end_vb_err": mev, "end_z_cm": mez, "end_fc": mefc, "term": mterm,
                    },
                },
                args.output / "run_in_bridge_best.pt",
            )

    (args.output / "training_summary.json").write_text(json.dumps({"history": history}, indent=2) + "\n")
    print(f"[RUN-IN BRIDGE V3 DONE] Saved to {args.output}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
