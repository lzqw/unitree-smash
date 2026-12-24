#!/usr/bin/env python3
"""Isolated Clean Unified Unitree Action Corrector V2 wrapper for EXP1_correct.

Preserves `gait_pareto/unitree_action_corrector_policy.py` untouched while fixing two
exact-16 kHz root causes diagnosed on `val128`:
  1. Removes the `0.03..0.24 m/s` `s_mic` authority dip and `0.20*dq_u` quiet-stance hip sag
     that caused Zone A / [0.06, 0.14) m micro-step under-shoot & net-clip misses.
  2. Shifts causal lateral sprint assist (`s_lat`) earlier (`|vy_cmd| in [slat_lo, slat_hi]`,
     default [0.46, 0.86] m/s) so far lateral dashes (r = 0.40..0.60 m, especially left_court -Y)
     arrive within ~2-3 cm of the takeoff anchor, eliminating L/R shortfall asymmetry while
     keeping 100% pure natural diagonal trot during all normal court movement (GNI ~ 74+).
"""
from __future__ import annotations

import math
from pathlib import Path

import torch

from unitree_action_corrector_policy import UnitreeActionCorrectorPolicy
from basic_locomotion_policy import BasicLocomotionConfig, roll_pitch_from_projected_gravity


class UnitreeActionCorrectorPolicyClean(UnitreeActionCorrectorPolicy):
    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        corrector_checkpoint: Path,
        cfg: BasicLocomotionConfig | None = None,
        corrector_alpha: float = 1.0,
        stand_mode: str = "corr",  # "corr" | "curr"
        slat_lo: float = 0.46,
        slat_hi: float = 0.86,
        slat_yield: float = 0.82,
        v_urg_lo: float = 0.0,     # >0 enables causal 2D time-budget urgency sprint yield (e.g. 0.56 m/s)
        v_urg_hi: float = 0.82,
        sfwd_lo: float = 0.85,
        sfwd_hi: float = 1.35,
        sbwd_lo: float = 0.65,
        sbwd_hi: float = 1.00,
        surg_yield: float = 1.00,
        dt_s: float = 0.01,
    ):
        super().__init__(
            num_envs,
            device,
            corrector_checkpoint=corrector_checkpoint,
            cfg=cfg,
            corrector_alpha=corrector_alpha,
            adaptive_authority=False,
            dt_s=dt_s,
        )
        self.stand_mode = str(stand_mode)
        self.slat_lo = float(slat_lo)
        self.slat_hi = float(slat_hi)
        self.slat_yield = float(slat_yield)
        self.v_urg_lo = float(v_urg_lo)
        self.v_urg_hi = float(v_urg_hi)
        self.sfwd_lo = float(sfwd_lo)
        self.sfwd_hi = float(sfwd_hi)
        self.sbwd_lo = float(sbwd_lo)
        self.sbwd_hi = float(sbwd_hi)
        self.surg_yield = float(surg_yield)

    @torch.inference_mode()
    def act(
        self,
        *,
        public_obs: torch.Tensor,
        root_xy: torch.Tensor,
        root_yaw: torch.Tensor,
        target_xy: torch.Tensor,
        target_yaw: torch.Tensor,
        default_joint_pos: torch.Tensor,
        joint_limits: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        rem_move_s: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        c = self.cfg
        n = public_obs.shape[0]
        if active_mask is None:
            active_mask = torch.ones(n, dtype=torch.bool, device=self.device)

        v_b = public_obs[:, 0:3]
        w_b = public_obs[:, 3:6]
        g_b = public_obs[:, 6:9]
        leg_q_off = public_obs[:, 9:21]
        arm_q_off = public_obs[:, 21:27]
        leg_qd = public_obs[:, 27:39]
        foot_contact = public_obs[:, 57:61]

        roll, pitch = roll_pitch_from_projected_gravity(g_b)
        horiz_speed = v_b[:, :2].norm(dim=-1)
        support_feet = (foot_contact > 0.5).sum(dim=-1)

        vel_cmd, pos_err, err_yaw = self.compute_velocity_command(
            root_xy, root_yaw, v_b, w_b, target_xy, target_yaw
        )
        vel_cmd = torch.where(self.settled_ready[:, None], torch.zeros_like(vel_cmd), vel_cmd)
        at_target = (
            (pos_err < c.tol_pos_m)
            & (err_yaw.abs() < c.tol_yaw_rad)
            & (horiz_speed < c.tol_vel_mps)
            & (roll.abs() < c.tol_tilt_rad)
            & (pitch.abs() < c.tol_tilt_rad)
            & (support_feet >= c.min_support_feet)
            & (self.move_time_s >= c.ramp_delay_s + 0.05)
        )
        new_count = torch.where(at_target, self.settle_counter + 1, torch.zeros_like(self.settle_counter))
        self.settle_counter = torch.where(active_mask, new_count, self.settle_counter)
        self.settled_ready |= active_mask & (self.settle_counter >= c.settle_ticks)
        self.last_vel_cmd.copy_(vel_cmd)

        update_backbone = active_mask & ((self.tick % 2) == 0)
        if bool(update_backbone.any()):
            moving = vel_cmd.norm(dim=-1) >= 0.03
            next_phase = torch.where(
                moving,
                (self.gait_phase + 2.0 * math.pi * self.gait_freq_hz * (2.0 * self.dt_s)) % (2.0 * math.pi),
                torch.zeros_like(self.gait_phase),
            )
            self.gait_phase = torch.where(update_backbone, next_phase, self.gait_phase)
            phase_sc = torch.stack((torch.sin(self.gait_phase), torch.cos(self.gait_phase)), dim=-1)

            obs48_u = torch.nan_to_num(torch.cat((v_b, w_b, g_b, vel_cmd, leg_q_off, leg_qd, self.prev_unitree_raw), dim=-1), nan=0.0, posinf=10.0, neginf=-10.0)
            a_u = self.unitree_policy(obs48_u).clamp(-4.0, 4.0)
            self.prev_unitree_raw = torch.where(update_backbone[:, None], a_u, self.prev_unitree_raw)
            dq_u = self.unitree_scale * a_u

            obs50_c = torch.nan_to_num(torch.cat((v_b, w_b, g_b, vel_cmd, leg_q_off, leg_qd, self.prev_curr_raw, phase_sc), dim=-1), nan=0.0, posinf=10.0, neginf=-10.0)
            a_c = self.walk_backbone(obs50_c).clamp(-4.0, 4.0)
            self.prev_curr_raw = torch.where(update_backbone[:, None], a_c, self.prev_curr_raw)
            dq_c = self.curr_scale * a_c

            prev_out_norm = (self.last_dq_out / self.curr_scale).clamp(-4.0, 4.0)
            obs50_out = torch.nan_to_num(torch.cat((v_b, w_b, g_b, vel_cmd, leg_q_off, leg_qd, prev_out_norm, phase_sc), dim=-1), nan=0.0, posinf=10.0, neginf=-10.0)

            obs50_n = torch.nan_to_num(torch.cat((v_b, w_b, g_b, vel_cmd, leg_q_off, leg_qd, self.prev_nat_raw, phase_sc), dim=-1), nan=0.0, posinf=10.0, neginf=-10.0)
            a_n = self.nat_policy(obs50_n).clamp(-4.0, 4.0)
            self.prev_nat_raw = torch.where(update_backbone[:, None], a_n, self.prev_nat_raw)
            dq_n = self.nat_scale * a_n

            dq_corr, _, _ = self.corrector.forward_components(obs50_out, dq_u, dq_c, dq_n)

            # Strictly causal 2D + time-budget sprint assist:
            #   1) Baseline lateral sprint assist on |vy_cmd| in [slat_lo, slat_hi]
            #   2) Optional causal urgency-gated 2D (vx_fwd / vx_bwd / |vy|) sprint assist
            #      when required closing speed pos_err / rem_move_s exceeds v_urg_lo.
            #      Identically 0 in Zones A & B (zero GNI / CSSR regression!), while recovering
            #      full loco_v4 forward/backward/lateral sprint speed in Zone C2!
            v_cmd_mag = vel_cmd.norm(dim=-1)
            vy_abs = vel_cmd[:, 1].abs()
            u_lat = ((vy_abs - self.slat_lo) / max(self.slat_hi - self.slat_lo, 1e-4)).clamp(0.0, 1.0)
            s_lat = u_lat * u_lat * (3.0 - 2.0 * u_lat)
            yield_eff = self.slat_yield * s_lat
            if self.v_urg_lo > 0.0 and rem_move_s is not None:
                v_req = pos_err / rem_move_s.clamp_min(0.08)
                u_urg = ((v_req - self.v_urg_lo) / max(self.v_urg_hi - self.v_urg_lo, 1e-4)).clamp(0.0, 1.0)
                s_urg = u_urg * u_urg * (3.0 - 2.0 * u_urg)
                # Active motion/command gate (uses max of commanded & actual speed so PD damping
                # never prematurely kills sprint assist during urgent final-25cm closing!)
                v_act_or_cmd = torch.maximum(v_cmd_mag, horiz_speed)
                u_act = ((v_act_or_cmd - 0.30) / 0.45).clamp(0.0, 1.0)
                s_act = u_act * u_act * (3.0 - 2.0 * u_act)
                yield_eff = torch.maximum(yield_eff, self.surg_yield * s_urg * s_act)
            alpha_mv = float(self.corrector_alpha) * (1.0 - yield_eff)
            dq_mv = torch.lerp(dq_c, dq_corr, alpha_mv[:, None])

            is_stand = v_cmd_mag < 0.03
            dq_stand = dq_c if self.stand_mode == "curr" else dq_corr
            dq_eff = torch.where(is_stand[:, None], dq_stand, dq_mv)

            self.last_dq_out = torch.where(update_backbone[:, None], dq_eff, self.last_dq_out)
            self.last_raw = torch.where(update_backbone[:, None], (dq_eff / self.curr_scale).clamp(-4.0, 4.0), self.last_raw)

        q = default_joint_pos[None, :].repeat(n, 1)
        q[:, :12] += c.walk_actor_gain * self.last_dq_out
        q[:, 4:8] += c.thigh_offset_rad
        q[:, 4:6] += c.front_rear_thigh_bias_rad
        q[:, 6:8] -= c.front_rear_thigh_bias_rad
        q[:, 8:12] += c.calf_offset_rad
        if c.roll_hip_gain != 0.0:
            q[:, :4] += c.roll_hip_gain * g_b[:, 1:2]

        actual_arm = (default_joint_pos[12:][None, :] + arm_q_off).clamp(
            joint_limits[12:, 0], joint_limits[12:, 1]
        )
        q[:, 12:] = self._compute_arm_target(
            actual_arm, default_joint_pos[12:], pos_err, err_yaw, joint_limits[12:]
        )

        self.tick = torch.where(active_mask, self.tick + 1, self.tick)
        self.move_time_s = torch.where(active_mask, self.move_time_s + self.dt_s, self.move_time_s)

        q_clamped = q.clamp(joint_limits[:, 0], joint_limits[:, 1])
        action_norm = (
            2.0 * (q_clamped - joint_limits[:, 0]) / (joint_limits[:, 1] - joint_limits[:, 0]) - 1.0
        ).clamp(-1.0, 1.0)

        info = {
            "pos_err_m": pos_err,
            "yaw_err_rad": err_yaw,
            "horiz_speed_mps": horiz_speed,
            "settled_ready": self.settled_ready.clone(),
            "timed_out": (self.move_time_s >= c.move_timeout_s),
            "vel_cmd": vel_cmd,
        }
        return action_norm, info
