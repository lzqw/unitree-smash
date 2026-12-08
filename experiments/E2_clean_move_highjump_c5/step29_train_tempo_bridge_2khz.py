#!/usr/bin/env python3
"""Step 29: Causal Serve-Tempo-Conditioned FastCrouchBridge v4 (T_ep in [0.20, 0.34] s, 2 kHz PPO).

Solves fast-serve (ft = 0.64-0.73 s) handoff discontinuity completely:
  - Step 28's leg push-off curve shifts earlier by `leg_event_time_gain * (ev_t - 2.75) = 1.0 * (ev_t - 2.75)`.
  - At `t_sim = 0.02 s` (tick 2 after simultaneous ball launch), the strictly-causal RK4 shuttle tracker
    converges (`rc.planned = True`), revealing `ev_t` and hence the exact handoff tick:
      `T_ep = round(clamp(30 + 100 * (ev_t - 2.75), 20, 34))`  (0.20..0.34 s).
  - For EVERY `T_ep in [20..34]`, the target curve blends smoothly from upright standing (`z = 0.323 m`)
    over `[0..k_blend)` onto Step 28's EXACT 1.0x-speed 16 kHz manifold `ref[30 - (T_ep - k)]` over the
    final `5..13` ticks (`k_blend = max(15, T_ep - 13)`), guaranteeing gravity-feasible drop timing AND
    exact `z = 0.176 m, vz = -0.353 m/s, pitch = +8.2 deg, leg_q, w_b` at handoff `k = T_ep`!
  - Simulates the exact causal 2-tick observation delay (`T_obs = 30` for `k < 2`, `T_ep` for `k >= 2`)!
  - Trains in ~10.5 minutes on 512 parallel envs @ 2 kHz.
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

T_REF_TARGET = 30
T_MIN = 20
T_MAX = 34


def smoothstep_np(u: np.ndarray) -> np.ndarray:
    c = np.clip(u, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def build_tempo_target_table(ref_np: dict[str, np.ndarray], t_min: int = T_MIN, t_max: int = T_MAX, t_ref: int = T_REF_TARGET) -> dict[str, np.ndarray]:
    """Precompute exact 1.0x-speed-tail crouch curves for every integer duration T_ep in [t_min..t_max]."""
    n_t = t_max - t_min + 1
    L_pad = t_max + 1
    dt = 0.01
    def_q = ref_np["default_q18"].astype(np.float32)
    p0 = np.array([ref_np["pos"][t_ref, 0], ref_np["pos"][t_ref, 1], 0.323], dtype=np.float32)
    r0 = np.zeros(3, dtype=np.float32)
    g0 = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    lq0 = def_q[:12].copy()

    pos = np.zeros((n_t, L_pad, 3), dtype=np.float32)
    rpy = np.zeros((n_t, L_pad, 3), dtype=np.float32)
    v_b = np.zeros((n_t, L_pad, 3), dtype=np.float32)
    w_b = np.zeros((n_t, L_pad, 3), dtype=np.float32)
    g_b = np.zeros((n_t, L_pad, 3), dtype=np.float32)
    leg_q = np.zeros((n_t, L_pad, 12), dtype=np.float32)
    leg_qd = np.zeros((n_t, L_pad, 12), dtype=np.float32)
    arm_q = np.zeros((n_t, L_pad, 6), dtype=np.float32)
    fc = np.ones((n_t, L_pad, 4), dtype=np.float32)
    q_cmd12 = np.zeros((n_t, L_pad, 12), dtype=np.float32)

    for ti, T_ep in enumerate(range(t_min, t_max + 1)):
        # Gravity-feasible upright->crouch blend (>= 15 ticks = 0.15 s) + exact 1.0x-speed Step 28 tail!
        k_blend = max(15, T_ep - 13)
        L = T_ep + 1
        src_start = t_ref - (T_ep - k_blend)
        assert src_start >= 14 and src_start <= t_ref

        # Fill exact Step 28 16 kHz manifold on [k_blend .. T_ep]
        for k in range(k_blend, L):
            s = t_ref - (T_ep - k)
            pos[ti, k] = ref_np["pos"][s]
            rpy[ti, k] = ref_np["rpy"][s]
            v_b[ti, k] = ref_np["v_b"][s]
            w_b[ti, k] = ref_np["w_b"][s]
            g_b[ti, k] = ref_np["g_b"][s]
            leg_q[ti, k] = ref_np["leg_q"][s]
            leg_qd[ti, k] = ref_np["leg_qd"][s]
            fc[ti, k] = ref_np["fc"][s]
            q_cmd12[ti, k] = ref_np["q_cmd18"][s, :12]

        # Smooth blend on [0 .. k_blend) from upright standing to ref[src_start]
        u = smoothstep_np(np.arange(k_blend, dtype=np.float32) / float(k_blend))[:, None]
        pos[ti, :k_blend] = (1.0 - u) * p0[None, :] + u * ref_np["pos"][src_start][None, :]
        rpy[ti, :k_blend] = (1.0 - u) * r0[None, :] + u * ref_np["rpy"][src_start][None, :]
        g_b[ti, :k_blend] = (1.0 - u) * g0[None, :] + u * ref_np["g_b"][src_start][None, :]
        g_b[ti, :k_blend] /= np.linalg.norm(g_b[ti, :k_blend], axis=-1, keepdims=True).clip(1e-5)
        leg_q[ti, :k_blend] = (1.0 - u) * lq0[None, :] + u * ref_np["leg_q"][src_start][None, :]
        q_cmd12[ti, :k_blend] = leg_q[ti, :k_blend]

        for k in range(k_blend):
            k_p = min(k + 1, L - 1); k_m = max(k - 1, 0)
            denom = 2.0 * dt if k > 0 else dt
            v_b[ti, k] = (pos[ti, k_p] - pos[ti, k_m]) / denom
            w_b[ti, k] = (rpy[ti, k_p] - rpy[ti, k_m]) / denom
            leg_qd[ti, k] = (leg_q[ti, k_p] - leg_q[ti, k_m]) / denom

        # Hardware-legal <= 5.0 rad/s slew-limited arm curve heading straight to ref_arm_q[t_ref]
        cur_arm = def_q[12:].copy()
        arm_q[ti, 0] = cur_arm
        max_step = 5.0 * dt
        for k in range(1, L):
            s = max(0, t_ref - (T_ep - k))
            des = ref_np["arm_q"][t_ref] if k < T_ep - 2 else ref_np["arm_q"][s]
            cur_arm = cur_arm + np.clip(des - cur_arm, -max_step, max_step)
            arm_q[ti, k] = cur_arm

        # Pad [L .. L_pad) with final handoff frame
        for arr in (pos, rpy, v_b, w_b, g_b, leg_q, leg_qd, arm_q, fc, q_cmd12):
            if L < L_pad:
                arr[ti, L:] = arr[ti, T_ep]

    return {
        "pos": pos, "rpy": rpy, "v_b": v_b, "w_b": w_b, "g_b": g_b,
        "leg_q": leg_q, "leg_qd": leg_qd, "arm_q": arm_q, "fc": fc, "q_cmd12": q_cmd12,
        "anchor_xy": np.array([p0[0], p0[1]], dtype=np.float32),
        "t_min": np.array([t_min], dtype=np.int64),
        "t_max": np.array([t_max], dtype=np.int64),
        "t_ref": np.array([t_ref], dtype=np.int64),
    }


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from train_run_in_bridge_ppo import build_bridge_actor_critic_classes

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref-npz", type=Path, default=HERE / "step29_ref_16khz_t200_240.npz")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=HERE / "step29_tempo_bridge_v4")
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--xy-rand", type=float, default=0.06)
    ap.add_argument("--zero-frac", type=float, default=0.50)
    ap.add_argument("--vel-rand", type=float, default=0.10)
    ap.add_argument("--physics-dt", type=float, default=0.0005)
    ap.add_argument("--control-dt", type=float, default=0.01)
    ap.add_argument("--action-scale", type=float, default=0.60)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--ent-coef", type=float, default=0.0004)
    ap.add_argument("--seed", type=int, default=882944)
    ap.add_argument("--physics-device", default="cuda:0")
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    import torch
    from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi
    from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset, load_racket
    from quadsmash.tasks.stand.jump_env import JumpEnv, JumpEnvCfg
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from clean_highjump_controller import apply_robot_usd_override, resolve_robot_usd_override

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    raw_ref = dict(np.load(args.ref_npz))
    tbl = build_tempo_target_table(raw_ref, t_min=T_MIN, t_max=T_MAX, t_ref=T_REF_TARGET)
    np.savez(args.output / "tempo_bridge_table.npz", **tbl)

    racket = load_racket()
    cfg = JumpEnvCfg()
    cfg.robot.spawn.usd_path = str(exec_root / racket["output_asset"])
    active_usd = apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))
    print(f"[TempoFastCrouchBridge v4 T={T_MIN/100:.2f}..{T_MAX/100:.2f}s] USD={active_usd} | anchor_xy={np.round(tbl['anchor_xy'], 4)}", flush=True)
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
    nom_ti = T_REF_TARGET - T_MIN

    class TempoBridgeEnv(JumpEnv):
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
            # Exact causal 2-tick reveal delay matching rc.planned!
            eff_t = torch.where(k < 2, torch.full_like(self.t_ep, T_REF_TARGET), self.t_ep)
            return (eff_t - T_MIN).clamp(0, T_MAX - T_MIN), eff_t

        def _pre_physics_step(self, actions_12: torch.Tensor):
            act = actions_12.clamp(-4.0, 4.0)
            self.prev_prev_act12.copy_(self.prev_act12)
            self.prev_act12.copy_(act)

            ti, eff_t = self._eff_ti(self.step_idx)
            k_next = (self.step_idx + 1).clamp(max=T_MAX)
            k_next = torch.minimum(k_next, eff_t)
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
                (d.root_pos_w[:, 2] < 0.125)
                | (roll.abs() > math.radians(40.0))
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
            q_err_mse = (leg_q - t_lq[ti, k]).square().mean(dim=-1)
            qd_err_mse = (leg_qd - t_lqd[ti, k]).square().mean(dim=-1)
            cmd_err_mse = (self.cmd_leg_targets - t_qcmd[ti, k]).square().mean(dim=-1)

            rem = (self.t_ep - k).float()
            w_end = 1.0 + 8.0 * ((10.0 - rem) / 10.0).clamp(0.0, 1.0)
            in_tail = (rem <= 8.0).float()

            r_pos = 3.2 * torch.exp(-pos_err2 / (0.040 ** 2)) + 1.5 * torch.exp(-pos_err2 / (0.012 ** 2))
            r_z = 3.5 * torch.exp(-z_err2 / (0.020 ** 2)) + 2.0 * torch.exp(-z_err2 / (0.006 ** 2))
            r_ori = 3.2 * torch.exp(-g_err2 / (0.045 ** 2)) + 1.5 * torch.exp(-yaw_err2 / (0.06 ** 2))
            r_vb = 2.8 * torch.exp(-vb_err2 / (0.28 ** 2)) + 1.6 * torch.exp(-vb_err2 / (0.10 ** 2))
            r_wb = 2.8 * torch.exp(-wb_err2 / (0.45 ** 2)) + 1.6 * torch.exp(-wb_err2 / (0.18 ** 2))
            r_q = 6.5 * torch.exp(-q_err_mse / (0.060 ** 2)) + 4.5 * torch.exp(-q_err_mse / (0.022 ** 2))
            r_qd = 2.4 * torch.exp(-qd_err_mse / (1.40 ** 2))
            r_cmd = 2.0 * in_tail * torch.exp(-cmd_err_mse / (0.08 ** 2))
            feet_f = self.observed_foot_contact.float()
            r_fc = 3.5 * in_tail * (1.0 - (feet_f - t_fc[ti, k]).abs().mean(dim=-1))

            # Extra sharp terminal precision bonus right at handoff tick `k == T_ep`!
            at_end = (self.step_idx >= self.t_ep).float()
            r_term = at_end * (
                10.0 * torch.exp(-pos_err2 / (0.015 ** 2))
                + 10.0 * torch.exp(-z_err2 / (0.008 ** 2))
                + 16.0 * torch.exp(-q_err_mse / (0.028 ** 2))
                + 8.0 * torch.exp(-vb_err2 / (0.14 ** 2))
                + 10.0 * torch.exp(-wb_err2 / (0.22 ** 2))
                + 8.0 * torch.exp(-g_err2 / (0.030 ** 2))
                + 6.0 * (feet_f.mean(dim=-1))
            )

            dact = (self.prev_act12 - self.prev_prev_act12).square().mean(dim=-1)
            pen_smooth = -0.10 * dact - 0.015 * self.prev_act12.square().mean(dim=-1)
            pen_fall = -14.0 * self.body_contact_now.float()

            self.metrics = {
                "pos_cm": pos_err2.sqrt() * 100.0,
                "z_cm": z_err2.sqrt() * 100.0,
                "q_rmse": q_err_mse.sqrt(),
                "vb_err": vb_err2.sqrt(),
                "wb_err": wb_err2.sqrt(),
                "rp_deg": g_err2.sqrt() * 57.2958,
                "fc_n": feet_f.sum(dim=-1),
                "is_end": (self.step_idx >= self.t_ep),
                "is_fast": (self.t_ep <= 24),
            }
            return (0.10 * w_end * (r_pos + r_z + r_ori + r_vb + r_wb + r_q + r_qd + r_cmd + r_fc)
                    + r_term + pen_smooth + pen_fall)

        def _reset_idx(self, env_ids):
            super()._reset_idx(env_ids)
            if not getattr(self, "_bridge_ready", False) or env_ids.numel() == 0:
                return
            m = env_ids.numel()
            dev = self.device
            # Sample tempo across [T_MIN..T_MAX] with 45% fast [20..25] + 55% nominal/slow [26..34]
            is_fast = torch.rand(m, device=dev) < 0.45
            t_fast = torch.randint(T_MIN, 26, (m,), device=dev)
            t_slow = torch.randint(26, T_MAX + 1, (m,), device=dev)
            self.t_ep[env_ids] = torch.where(is_fast, t_fast, t_slow)

            self.step_idx[env_ids] = 0
            self.prev_act12[env_ids] = 0.0
            self.prev_prev_act12[env_ids] = 0.0

            is_zero = torch.rand(m, device=dev) < float(args.zero_frac)
            r = torch.where(is_zero, torch.zeros(m, device=dev), torch.rand(m, device=dev) * float(args.xy_rand))
            th = torch.rand(m, device=dev) * (2.0 * math.pi)
            dx = r * torch.cos(th); dy = r * torch.sin(th)
            dyaw = torch.where(is_zero, torch.zeros(m, device=dev), (torch.rand(m, device=dev) * 2.0 - 1.0) * math.radians(3.5))

            root_state = self.robot.data.default_root_state[env_ids].clone()
            root_state[:, 0] = self.scene.env_origins[env_ids, 0] + float(tbl["anchor_xy"][0]) + dx
            root_state[:, 1] = self.scene.env_origins[env_ids, 1] + float(tbl["anchor_xy"][1]) + dy
            root_state[:, 2] = self.scene.env_origins[env_ids, 2] + 0.323
            root_state[:, 3] = torch.cos(0.5 * dyaw); root_state[:, 4] = 0.0; root_state[:, 5] = 0.0; root_state[:, 6] = torch.sin(0.5 * dyaw)
            root_state[:, 7:] = 0.0
            if float(args.vel_rand) > 1e-4:
                vx = torch.where(is_zero, torch.zeros(m, device=dev), (torch.rand(m, device=dev) * 2.0 - 1.0) * float(args.vel_rand))
                vy = torch.where(is_zero, torch.zeros(m, device=dev), (torch.rand(m, device=dev) * 2.0 - 1.0) * float(args.vel_rand))
                root_state[:, 7] = vx; root_state[:, 8] = vy

            joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
            joint_vel = torch.zeros_like(joint_pos)
            self.robot.write_root_state_to_sim(root_state, env_ids)
            self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
            self.cmd_leg_targets[env_ids] = self.default_q18[:12]
            self.cmd_arm_targets[env_ids] = self.default_q18[12:]
            self.targets[env_ids] = joint_pos
            self.robot.set_joint_position_target(self.targets[env_ids], env_ids=env_ids)

    env = TempoBridgeEnv(cfg)
    leg_ids = env.joint_ids[:12]
    kp = env.robot.data.default_joint_stiffness.clone(); kd = env.robot.data.default_joint_damping.clone()
    eff = env.robot.data.joint_effort_limits.clone()
    kp[:, leg_ids] = 25.0; kd[:, leg_ids] = 0.50; eff[:, leg_ids] = 23.5
    env.robot.write_joint_stiffness_to_sim(kp); env.robot.write_joint_damping_to_sim(kd); env.robot.write_joint_effort_limit_to_sim(eff)

    RunInBridgeActor, BridgeCritic = build_bridge_actor_critic_classes()
    actor = RunInBridgeActor(obs_dim, 12, action_scale=float(args.action_scale)).to(dev_t)
    critic = BridgeCritic(obs_dim).to(dev_t)
    if args.resume is not None:
        ck_p = torch.load(args.resume, map_location=dev_t, weights_only=False)
        actor.load_state_dict(ck_p["actor_state_dict"], strict=True)
        if "critic_state_dict" in ck_p:
            critic.load_state_dict(ck_p["critic_state_dict"], strict=True)
        with torch.no_grad():
            actor.log_std.clamp_(min=-2.1, max=-1.3)
        print(f"[TempoBridge] Resumed from {args.resume}", flush=True)
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=float(args.lr), eps=1e-5)

    with torch.inference_mode():
        obs_dict, _ = env.reset()
    obs = obs_dict["policy"].clone()
    n_envs = int(args.num_envs)
    steps_per_iter = 36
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
        frac = (it - 1) / max(1, int(args.iterations) - 1)
        lr_now = float(args.lr) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        m_end_pos, m_end_z, m_end_q, m_end_vb, m_end_wb, m_end_fc = [], [], [], [], [], []
        m_fast_q, m_fast_vb, m_fast_wb, m_fast_z = [], [], [], []
        term_cnt = 0
        actor.eval(); critic.eval()

        with torch.inference_mode():
            for step in range(steps_per_iter):
                if args.resume is None and it <= 25:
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
                end_m = m["is_end"] & (~terminated)
                if bool(end_m.any()):
                    m_end_pos.append(float(m["pos_cm"][end_m].mean()))
                    m_end_z.append(float(m["z_cm"][end_m].mean()))
                    m_end_q.append(float(m["q_rmse"][end_m].mean()))
                    m_end_vb.append(float(m["vb_err"][end_m].mean()))
                    m_end_wb.append(float(m["wb_err"][end_m].mean()))
                    m_end_fc.append(float(m["fc_n"][end_m].mean()))
                    fm = end_m & m["is_fast"]
                    if bool(fm.any()):
                        m_fast_q.append(float(m["q_rmse"][fm].mean()))
                        m_fast_vb.append(float(m["vb_err"][fm].mean()))
                        m_fast_wb.append(float(m["wb_err"][fm].mean()))
                        m_fast_z.append(float(m["z_cm"][fm].mean()))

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
        n_s = fo.shape[0]; mb = 2048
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
                actor.log_std.clamp_(-2.3, -0.8)

        ep_rew = float(b_rew.sum(dim=0).mean().item())
        term_pct = 100.0 * term_cnt / float(steps_per_iter * n_envs)
        ez = float(np.mean(m_end_z)) if m_end_z else 99.0
        eq = float(np.mean(m_end_q)) if m_end_q else 9.0
        evb = float(np.mean(m_end_vb)) if m_end_vb else 9.0
        ewb = float(np.mean(m_end_wb)) if m_end_wb else 9.0
        efc = float(np.mean(m_end_fc)) if m_end_fc else 0.0
        epos = float(np.mean(m_end_pos)) if m_end_pos else 99.0
        fq = float(np.mean(m_fast_q)) if m_fast_q else 9.0
        fvb = float(np.mean(m_fast_vb)) if m_fast_vb else 9.0
        fwb = float(np.mean(m_fast_wb)) if m_fast_wb else 9.0
        fz = float(np.mean(m_fast_z)) if m_fast_z else 99.0
        diag = dict(rew=round(ep_rew, 2), end_pos_cm=round(epos, 2), end_z_cm=round(ez, 2),
                    end_q=round(eq, 4), end_vb=round(evb, 3), end_wb=round(ewb, 3), end_fc=round(efc, 2),
                    fast_z_cm=round(fz, 2), fast_q=round(fq, 4), fast_vb=round(fvb, 3), fast_wb=round(fwb, 3),
                    term_pct=round(term_pct, 2))
        sc = ep_rew - 3.0 * term_pct - 20.0 * fq - 5.0 * fvb - 3.0 * fwb
        if sc > best_score and it >= 30:
            best_score = sc
            save_ckpt(args.output / "tempo_bridge_best.pt", it, diag)
        if it == 1 or it % 20 == 0 or it == int(args.iterations):
            print(
                f"[tempo_v4 {it:3d}/{args.iterations}] ({time.perf_counter()-t0:5.1f}s) rew={ep_rew:+6.2f} | "
                f"ALL: xy={epos:4.2f}cm dz={ez:4.2f}cm q={eq:.3f} vb={evb:.3f} wb={ewb:.3f} fc={efc:.2f} | "
                f"FAST(20-24): dz={fz:4.2f}cm q={fq:.3f} vb={fvb:.3f} wb={fwb:.3f} | term={term_pct:.2f}%",
                flush=True,
            )

    save_ckpt(args.output / "tempo_bridge_last.pt", int(args.iterations), diag)
    (args.output / "train_summary.json").write_text(json.dumps({"best_score": round(best_score, 2), "last": diag}, indent=2) + "\n")
    print(f"[TEMPO BRIDGE v4 DONE] Saved to {args.output}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
