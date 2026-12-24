#!/usr/bin/env python3
"""Reusable strictly-causal FastCrouchBridge runner (supports both fixed v2 57D and tempo-conditioned v4 58D).

Executes during the first `T_ep` ticks (e.g. 0.20..0.34 s) AFTER simultaneous ball launch (`t_launch = 0.00 s`),
driving the robot from upright standing (`default_q`, z=0.323 m) directly onto Step 28's exact 16 kHz
crouch manifold (`t_ref = 0.30 s`, <0.5 cm pos / <0.025 rad leg / <=5.0 rad/s arm), aligned in phase with
the causal RK4 serve flight-time estimate `rc.event_time` so fast, nominal, and slow serves all enter
Step 28 at the exact same `local_t` with zero step discontinuity!
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi

from basic_locomotion_policy import RunInBridgeActor
from clean_highjump_controller import encode_q_to_norm
from quadsmash.tasks.stand.observation_contract import inverse_rotate


class FastCrouchBridgeRunner:
    """Vectorized strictly-causal FastCrouchBridge executor (fixed v1/v2 or tempo-conditioned v4)."""

    def __init__(self, ckpt_path: Path | str, num_envs: int, device: torch.device):
        self.ckpt_path = Path(ckpt_path).resolve()
        self.num_envs = int(num_envs)
        self.device = device
        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        schema = ck.get("schema")
        assert schema in ("step29-fast-crouch-bridge-v1", "step29-tempo-crouch-bridge-v1"), f"Bad schema: {schema}"
        self.is_tempo = (schema == "step29-tempo-crouch-bridge-v1")

        self.obs_dim = int(ck["obs_dim"])
        self.action_scale = float(ck["action_scale"])
        self.anchor_xy = [float(ck["anchor_xy_m"][0]), float(ck["anchor_xy_m"][1])]
        self.dt_s = float(ck.get("control_dt_s", 0.01))

        self.actor = RunInBridgeActor(self.obs_dim, 12, action_scale=self.action_scale).to(device)
        self.actor.load_state_dict(ck["actor_state_dict"], strict=True)
        self.actor.eval()
        for p in self.actor.parameters():
            p.requires_grad_(False)

        if self.is_tempo:
            self.t_min = int(ck["t_min"])
            self.t_min_exec = int(ck.get("t_min_exec", self.t_min))
            self.t_max = int(ck["t_max"])
            self.t_ref = int(ck["t_ref"])
            self.t_handoff_idx = self.t_ref
            self.t_handoff_s = float(self.t_ref) * self.dt_s
            rt = ck["ref_table"]
            self.tbl_pos = torch.tensor(rt["pos"], dtype=torch.float32, device=device)
            self.tbl_rpy = torch.tensor(rt["rpy"], dtype=torch.float32, device=device)
            self.tbl_vb = torch.tensor(rt["v_b"], dtype=torch.float32, device=device)
            self.tbl_gb = torch.tensor(rt["g_b"], dtype=torch.float32, device=device)
            self.tbl_lq = torch.tensor(rt["leg_q"], dtype=torch.float32, device=device)
            self.tbl_aq = torch.tensor(rt["arm_q"], dtype=torch.float32, device=device)
            nom_ti = self.t_ref - self.t_min
            self.ref_pos = self.tbl_pos[nom_ti]
            self.ref_rpy = self.tbl_rpy[nom_ti]
            self.ref_vb = self.tbl_vb[nom_ti]
            self.ref_gb = self.tbl_gb[nom_ti]
            self.ref_leg_q = self.tbl_lq[nom_ti]
            self.ref_arm_q = self.tbl_aq[nom_ti]
        else:
            self.t_handoff_idx = int(ck["t_handoff_idx"])
            self.t_handoff_s = float(ck["t_handoff_s"])
            self.t_min = self.t_max = self.t_ref = self.t_handoff_idx
            ra = ck["ref_arrays"]
            self.ref_pos = torch.tensor(ra["pos"], dtype=torch.float32, device=device)
            self.ref_rpy = torch.tensor(ra["rpy"], dtype=torch.float32, device=device)
            self.ref_vb = torch.tensor(ra["v_b"], dtype=torch.float32, device=device)
            self.ref_gb = torch.tensor(ra["g_b"], dtype=torch.float32, device=device)
            self.ref_leg_q = torch.tensor(ra["leg_q"], dtype=torch.float32, device=device)
            self.ref_arm_q = torch.tensor(ra["arm_q"], dtype=torch.float32, device=device)

        self.ref_idx = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.t_ep = torch.full((self.num_envs,), self.t_ref, dtype=torch.long, device=device)
        self.tempo_locked = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.prev_act12 = torch.zeros((self.num_envs, 12), device=device)
        self.cmd_arm_targets = torch.zeros((self.num_envs, 6), device=device)
        self.arm_init = torch.zeros(self.num_envs, dtype=torch.bool, device=device)

    @torch.no_grad()
    def reset(self, ids: torch.Tensor | None = None) -> None:
        if ids is None:
            self.ref_idx.zero_()
            self.t_ep.fill_(self.t_ref)
            self.tempo_locked.zero_()
            self.prev_act12.zero_()
            self.cmd_arm_targets.zero_()
            self.arm_init.zero_()
        else:
            self.ref_idx[ids] = 0
            self.t_ep[ids] = self.t_ref
            self.tempo_locked[ids] = False
            self.prev_act12[ids] = 0.0
            self.cmd_arm_targets[ids] = 0.0
            self.arm_init[ids] = False

    @torch.no_grad()
    def update_tempo_from_rc(self, rc: Any, active_mask: torch.Tensor) -> torch.Tensor:
        """Strictly causal per-lane tempo update from `rc.event_time`; returns `done_bridge` bool mask."""
        if self.is_tempo:
            can_update = active_mask & (self.ref_idx >= 2) & (self.ref_idx < self.t_ep) & rc.planned
            if bool(can_update.any()):
                k_ev = float(rc.teacher.leg_event_time_gain)
                t_new = torch.round(float(self.t_ref) + 100.0 * k_ev * (rc.event_time - 2.75)).long().clamp(self.t_min_exec, self.t_max)
                # Ensure we never jump backwards below already-elapsed step count
                t_new = torch.maximum(t_new, self.ref_idx)
                self.t_ep.copy_(torch.where(can_update, t_new, self.t_ep))
                self.tempo_locked.logical_or_(can_update)
            return self.ref_idx >= self.t_ep
        return self.ref_idx >= self.t_handoff_idx

    @torch.inference_mode()
    def step_action(
        self,
        env: Any,
        default_q: torch.Tensor,
        limits: torch.Tensor,
        active_mask: torch.Tensor,
        anchor_offset_xy: torch.Tensor | None = None,
        clamp_pos_err_m: float | None = None,
    ) -> torch.Tensor:
        """Compute normalized 18D joint targets for active FastCrouchBridge lanes and advance internal index."""
        d = env.robot.data
        q = d.root_link_quat_w
        omega = d.root_com_ang_vel_w
        vel_w = d.root_com_lin_vel_w - torch.linalg.cross(
            omega, inverse_rotate(torch.cat((q[:, :1], -q[:, 1:]), -1), d.body_com_pos_b[:, 0])
        )
        v_b = inverse_rotate(q, vel_w)
        w_b = inverse_rotate(q, omega)
        g_b = d.projected_gravity_b
        root_local = d.root_link_pos_w - env.scene.env_origins
        _, _, yaw = euler_xyz_from_quat(q)
        yaw = wrap_to_pi(yaw)

        if self.is_tempo:
            k = self.ref_idx.clamp(0, self.t_max)
            eff_t = torch.where(k < 2, torch.full_like(self.t_ep, self.t_ref), self.t_ep)
            ti = (eff_t - self.t_min).clamp(0, self.t_max - self.t_min)
            k_c = torch.minimum(k, eff_t)
            r_pos = self.tbl_pos[ti, k_c]
            r_rpy = self.tbl_rpy[ti, k_c]
            r_vb = self.tbl_vb[ti, k_c]
            r_gb = self.tbl_gb[ti, k_c]
            r_lq = self.tbl_lq[ti, k_c]
            k_next = torch.minimum((self.ref_idx + 1).clamp(max=self.t_max), eff_t)
            r_lq_next = self.tbl_lq[ti, k_next]
            r_aq_next = self.tbl_aq[ti, k_next]
            t_norm = (k_c.float() / eff_t.float()).clamp(0.0, 1.0)
            rem_norm = ((eff_t - k_c).float() / float(self.t_max)).clamp(0.0, 1.0)
            phase = torch.stack((t_norm, torch.sin(math.pi * t_norm), torch.cos(math.pi * t_norm), rem_norm), dim=-1)
            idx_advance = (self.ref_idx + 1).clamp(max=self.t_max)
        else:
            idx = self.ref_idx.clamp(0, self.t_handoff_idx)
            r_pos = self.ref_pos[idx]
            r_rpy = self.ref_rpy[idx]
            r_vb = self.ref_vb[idx]
            r_gb = self.ref_gb[idx]
            r_lq = self.ref_leg_q[idx]
            idx_next = (self.ref_idx + 1).clamp(max=self.t_handoff_idx)
            r_lq_next = self.ref_leg_q[idx_next]
            r_aq_next = self.ref_arm_q[idx_next]
            t_norm = idx.float() / float(self.t_handoff_idx)
            phase = torch.stack((t_norm, torch.sin(math.pi * t_norm), torch.cos(math.pi * t_norm)), dim=-1)
            idx_advance = idx_next

        tgt_xy = r_pos[:, :2]
        if anchor_offset_xy is not None:
            tgt_xy = tgt_xy + anchor_offset_xy
        d_xy = tgt_xy - root_local[:, :2]
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        pos_err_b = torch.stack((cy * d_xy[:, 0] + sy * d_xy[:, 1], -sy * d_xy[:, 0] + cy * d_xy[:, 1]), dim=-1)
        if clamp_pos_err_m is not None:
            pos_err_b = pos_err_b.clamp(-clamp_pos_err_m, clamp_pos_err_m)
        z_err = (r_pos[:, 2] - root_local[:, 2])[:, None]
        yaw_err = wrap_to_pi(r_rpy[:, 2] - yaw)[:, None]
        g_err_xy = r_gb[:, :2] - g_b[:, :2]
        vb_err = r_vb - v_b
        leg_q_err = d.joint_pos[:, env.joint_ids[:12]] - r_lq
        leg_qd = d.joint_vel[:, env.joint_ids[:12]]

        obs_in = torch.cat(
            (v_b, w_b, g_b, pos_err_b, z_err, yaw_err, g_err_xy, vb_err, leg_q_err, leg_qd, self.prev_act12, phase),
            dim=-1,
        )
        obs_in = torch.nan_to_num(obs_in, nan=0.0, posinf=10.0, neginf=-10.0)
        act12 = self.actor(obs_in).clamp(-4.0, 4.0)

        q_leg = (r_lq_next + self.action_scale * act12).clamp(limits[:12, 0], limits[:12, 1])

        actual_arm = d.joint_pos[:, env.joint_ids[12:]].clamp(limits[12:, 0], limits[12:, 1])
        prev_arm = torch.where(self.arm_init[:, None], self.cmd_arm_targets, actual_arm)
        arm_step = (r_aq_next - prev_arm).clamp(-5.0 * self.dt_s, 5.0 * self.dt_s)
        q_arm = (prev_arm + arm_step).clamp(limits[12:, 0], limits[12:, 1])

        self.prev_act12.copy_(torch.where(active_mask[:, None], act12, self.prev_act12))
        self.cmd_arm_targets.copy_(torch.where(active_mask[:, None], q_arm, self.cmd_arm_targets))
        self.arm_init.logical_or_(active_mask)
        self.ref_idx.copy_(torch.where(active_mask, idx_advance, self.ref_idx))

        return encode_q_to_norm(torch.cat((q_leg, q_arm), dim=-1), limits)
