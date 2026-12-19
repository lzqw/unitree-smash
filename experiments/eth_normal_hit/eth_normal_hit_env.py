"""Isaac Lab Multi-Target Whole-Body Normal Badminton Env (Mocap Real-Time Ball, NO Active Perception).

Pure-PyTorch helper components (`CurriculumManager`, `MultiTargetSchedule`,
`build_asymmetric_observations`) live at module level with ZERO Isaac Sim imports so they can
be exhaustively unit-tested on CPU and shared cleanly across evaluation and deployment.

Key changes for Motion-Capture (动捕) + Jump-Smash Framework Alignment:
  - NO stereo camera FoV dropout, NO angular-velocity motion blur, NO active-perception pitching.
  - Real-time mocap shuttlecock `(pos, vel, present)` + live racket state + ball-minus-racket
    relative vectors (directly matching `E2_clean_move_highjump_c5/clean_residual_policy.py`)!
  - 104D causal Actor obs + 132D privileged/preemptive Critic obs.
  - Real-robot calibrated `Go2BMSMonitor` tracking 12-motor `sum(|tau|) > 225 Nm` duration.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from typing import Any

import torch

from .config import (
    CurriculumConfig,
    EthNormalHitConfig,
    MocapPerceptionConfig,
    ObservationNoiseConfig,
    TargetSamplingConfig,
)
from .models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, NUM_COSTS
from .rewards import EthNormalHitRewardEngine, Go2BMSMonitor, RewardInputs
from .shuttle_perception import (
    MocapShuttleTracker,
    ShuttleTrajectoryPool,
    quat_inverse_rotate,
    quat_rotate,
    resolve_shuttle_drag_k,
    sample_tactical_landing_xy,
    solve_ballistic_return_command,
)


class CurriculumManager:
    """Automatic difficulty curriculum scaling court reach, speed, and dense shaping."""

    def __init__(self, cfg: CurriculumConfig):
        self.cfg = cfg
        self.difficulty = float(cfg.initial_difficulty if cfg.enabled else cfg.max_difficulty)
        self._hits_15cm = 0
        self._hits_total = 0

    def record_hits(self, ee_pos_err_m: torch.Tensor, hit_mask: torch.Tensor) -> bool:
        if not self.cfg.enabled or not bool(hit_mask.any()):
            return False
        errs = ee_pos_err_m[hit_mask]
        self._hits_total += int(errs.numel())
        self._hits_15cm += int((errs <= 0.15).sum().item())
        if self._hits_total < self.cfg.min_hits_before_update:
            return False

        rate = self._hits_15cm / max(1, self._hits_total)
        self._hits_15cm = 0
        self._hits_total = 0
        old = self.difficulty
        if rate >= self.cfg.promote_hit_rate_15cm:
            self.difficulty = min(self.cfg.max_difficulty, self.difficulty + self.cfg.step_up)
        elif rate <= self.cfg.demote_hit_rate_15cm:
            self.difficulty = max(0.0, self.difficulty - self.cfg.step_down)
        return abs(self.difficulty - old) > 1e-6

    def state_dict(self) -> dict[str, Any]:
        return {
            "difficulty": float(self.difficulty),
            "hits_15cm": int(self._hits_15cm),
            "hits_total": int(self._hits_total),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state:
            return
        self.difficulty = float(state.get("difficulty", self.difficulty))
        self._hits_15cm = int(state.get("hits_15cm", 0))
        self._hits_total = int(state.get("hits_total", 0))


class MultiTargetSchedule:
    """Vectorized multi-target rally generator & scheduler (6 targets per episode, ~2 s apart)."""

    def __init__(
        self,
        num_envs: int,
        tcfg: TargetSamplingConfig,
        ccfg: CurriculumConfig,
        traj_pool: ShuttleTrajectoryPool,
        device: str | torch.device = "cpu",
        followthrough_s: float = 0.45,
    ):
        self.N = int(num_envs)
        self.M = int(tcfg.num_targets_per_episode)
        self.tcfg = tcfg
        self.ccfg = ccfg
        self.traj_pool = traj_pool
        self.device = torch.device(device)
        self.followthrough_s = float(followthrough_s)

        self.home_xy = torch.tensor(tcfg.court_home_xy_m, dtype=torch.float32, device=self.device)
        self.target_times = torch.zeros((self.N, self.M), device=self.device)
        self.target_pos = torch.zeros((self.N, self.M, 3), device=self.device)
        self.target_normal = torch.zeros((self.N, self.M, 3), device=self.device)
        self.target_vel = torch.zeros((self.N, self.M, 3), device=self.device)
        self.target_zone_id = torch.ones((self.N, self.M), dtype=torch.long, device=self.device)
        self.target_aim_xy = torch.zeros((self.N, self.M, 2), device=self.device)
        self.incoming_vel = torch.zeros((self.N, self.M, 3), device=self.device)
        self.target_active = torch.zeros((self.N, self.M), dtype=torch.bool, device=self.device)
        self.traj_ids = torch.zeros((self.N, self.M), dtype=torch.long, device=self.device)
        self.forecast_lock_delay = torch.zeros((self.N, self.M), device=self.device)
        self.target_pred_noise = torch.zeros((self.N, self.M, 3), device=self.device)
        self.slot_idx = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.hit_fired = torch.zeros((self.N, self.M), dtype=torch.bool, device=self.device)
        self.is_standing_env = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self._row_arange = torch.arange(self.N, device=self.device)

    def resample(
        self,
        env_ids: torch.Tensor,
        *,
        difficulty: float = 1.0,
        forecast_lock_delay_range_s: tuple[float, float] = (0.05, 0.14),
        target_pred_noise_std_m: float = 0.012,
    ) -> None:
        k = int(env_ids.numel())
        if k == 0:
            return
        dev = self.device
        diff = float(max(0.0, min(1.0, difficulty)))
        tcfg = self.tcfg
        ccfg = self.ccfg

        standing = torch.rand(k, device=dev) < float(tcfg.standing_env_ratio)
        self.is_standing_env[env_ids] = standing

        t0 = torch.empty(k, device=dev).uniform_(tcfg.first_target_time_min_s, tcfg.first_target_time_max_s)
        offsets = torch.arange(self.M, device=dev, dtype=torch.float32) * float(tcfg.target_interval_s)
        times = t0.unsqueeze(1) + offsets.unsqueeze(0)
        if self.M > 1:
            times[:, 1:] += torch.empty((k, self.M - 1), device=dev).uniform_(-0.12, 0.12)
        self.target_times[env_ids] = times

        hx, hy = float(tcfg.court_home_xy_m[0]), float(tcfg.court_home_xy_m[1])
        x_lo = (1.0 - diff) * max(tcfg.target_x_range_m[0], hx - ccfg.easy_radius_xy_m) + diff * tcfg.target_x_range_m[0]
        x_hi = (1.0 - diff) * min(tcfg.target_x_range_m[1], hx + ccfg.easy_radius_xy_m) + diff * tcfg.target_x_range_m[1]
        y_lo = (1.0 - diff) * max(tcfg.target_y_range_m[0], hy - ccfg.easy_radius_xy_m) + diff * tcfg.target_y_range_m[0]
        y_hi = (1.0 - diff) * min(tcfg.target_y_range_m[1], hy + ccfg.easy_radius_xy_m) + diff * tcfg.target_y_range_m[1]
        z_core_lo = (1.0 - diff) * ccfg.easy_z_range_m[0] + diff * tcfg.core_z_range_m[0]
        z_core_hi = (1.0 - diff) * ccfg.easy_z_range_m[1] + diff * tcfg.core_z_range_m[1]
        z_hi_lo, z_hi_hi = float(tcfg.high_overlap_z_range_m[0]), float(tcfg.high_overlap_z_range_m[1])
        hi_prob = float(tcfg.high_overlap_z_prob) * diff
        spd_lo = (1.0 - diff) * ccfg.easy_speed_range_mps[0] + diff * tcfg.swing_speed_range_mps[0]
        spd_hi = (1.0 - diff) * ccfg.easy_speed_range_mps[1] + diff * tcfg.swing_speed_range_mps[1]

        pos = torch.zeros((k, self.M, 3), device=dev)
        max_step = max(0.45, (1.0 - diff) * ccfg.easy_radius_xy_m + diff * tcfg.max_step_distance_m)
        prev_xy = self.home_xy.unsqueeze(0).expand(k, -1)
        for m in range(self.M):
            tx = torch.empty(k, device=dev).uniform_(x_lo, x_hi)
            ty = torch.empty(k, device=dev).uniform_(y_lo, y_hi)
            cand_xy = torch.stack((tx, ty), dim=-1)
            delta = cand_xy - prev_xy
            dist = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            cand_xy = prev_xy + delta * (max_step / dist).clamp_max(1.0)
            cand_xy[:, 0] = cand_xy[:, 0].clamp(x_lo, x_hi)
            cand_xy[:, 1] = cand_xy[:, 1].clamp(y_lo, y_hi)
            tz_core = torch.empty(k, device=dev).uniform_(z_core_lo, z_core_hi)
            if hi_prob > 1e-4:
                tz_high = torch.empty(k, device=dev).uniform_(z_hi_lo, z_hi_hi)
                use_high = torch.rand(k, device=dev) < hi_prob
                tz = torch.where(use_high, tz_high, tz_core)
            else:
                tz = tz_core
            pos[:, m, :2] = cand_xy
            pos[:, m, 2] = tz
            prev_xy = cand_xy
        self.target_pos[env_ids] = pos

        tids = self.traj_pool.sample_indices(k * self.M).view(k, self.M)
        # Physically consistent clear flight times: far cross-court balls (>1.25 m step) pair with >=1.10 s arcs!
        long_pool = torch.where(self.traj_pool.durations_s >= 1.10)[0]
        if long_pool.numel() > 0:
            prev_all = torch.cat((self.home_xy.view(1, 1, 2).expand(k, 1, 2), pos[:, :-1, :2]), dim=1)
            step_dists = (pos[:, :, :2] - prev_all).norm(dim=-1)
            far_mask = step_dists > 1.25
            if bool(far_mask.any()):
                long_tids = long_pool[torch.randint(0, long_pool.numel(), (k, self.M), device=dev)]
                tids = torch.where(far_mask, long_tids, tids)
        self.traj_ids[env_ids] = tids
        v_in = self.traj_pool.v_at_hit[tids]
        self.incoming_vel[env_ids] = v_in

        if tcfg.use_ballistic_return_targets:
            if tcfg.use_tactical_landing_zones:
                drop_p = float(tcfg.front_drop_zone_prob) if diff >= 0.35 else 0.0
                zone_ids, opp_xy = sample_tactical_landing_xy(
                    (k, self.M),
                    device=dev,
                    front_drop_prob=drop_p,
                    shuttle_physics_mode=tcfg.shuttle_physics_mode,
                    hit_pos_x=pos[:, :, 0],
                )
            else:
                opp_x = torch.empty((k, self.M), device=dev).uniform_(*tcfg.opponent_aim_x_range_m)
                opp_y = torch.empty((k, self.M), device=dev).uniform_(*tcfg.opponent_aim_y_range_m)
                opp_xy = torch.stack((opp_x, opp_y), dim=-1)
                zone_ids = torch.ones((k, self.M), dtype=torch.long, device=dev)
            self.target_zone_id[env_ids] = zone_ids
            self.target_aim_xy[env_ids] = opp_xy
            drag_k = resolve_shuttle_drag_k(tcfg)
            n_cmd, v_cmd = solve_ballistic_return_command(
                pos,
                v_in,
                opp_xy,
                net_x_m=tcfg.net_plane_x_m,
                net_clearance_z_m=tcfg.net_center_top_m + 0.30,
                drag_k=drag_k,
                restitution=tcfg.shuttle_restitution,
                tangential_retention=tcfg.shuttle_tangential_retention,
                speed_bounds=(spd_lo, spd_hi),
                elev_deg_bounds=tcfg.normal_elev_deg_range,
                yaw_deg_bounds=tcfg.normal_yaw_deg_range,
                pd_lag_comp_mps=float(getattr(tcfg, "high_drag_pd_lag_comp_mps", 0.0)),
            )
        else:
            elev = torch.empty((k, self.M), device=dev).uniform_(
                math.radians(tcfg.normal_elev_deg_range[0]), math.radians(tcfg.normal_elev_deg_range[1])
            )
            yaw = torch.empty((k, self.M), device=dev).uniform_(
                math.radians(tcfg.normal_yaw_deg_range[0]), math.radians(tcfg.normal_yaw_deg_range[1])
            )
            n_cmd = torch.stack(
                (torch.cos(elev) * torch.cos(yaw), torch.cos(elev) * torch.sin(yaw), torch.sin(elev)),
                dim=-1,
            )
            spd = torch.empty((k, self.M), device=dev).uniform_(spd_lo, spd_hi)
            v_cmd = spd.unsqueeze(-1) * n_cmd

        self.target_normal[env_ids] = n_cmd
        self.target_vel[env_ids] = v_cmd

        active = torch.rand((k, self.M), device=dev) >= float(tcfg.no_target_slot_prob)
        active[:, 0] = True
        active[standing] = False
        self.target_active[env_ids] = active

        self.forecast_lock_delay[env_ids] = torch.empty((k, self.M), device=dev).uniform_(
            forecast_lock_delay_range_s[0], forecast_lock_delay_range_s[1]
        )
        self.target_pred_noise[env_ids] = torch.randn((k, self.M, 3), device=dev) * float(target_pred_noise_std_m)
        self.slot_idx[env_ids] = 0
        self.hit_fired[env_ids] = False

    def current_state(self, elapsed_s: torch.Tensor) -> dict[str, torch.Tensor]:
        rows = self._row_arange
        idx = self.slot_idx
        nxt = (idx + 1).clamp_max(self.M - 1)
        has_next = idx < (self.M - 1)

        t_cur = self.target_times[rows, idx]
        p_cur = self.target_pos[rows, idx]
        n_cur = self.target_normal[rows, idx]
        v_cur = self.target_vel[rows, idx]
        aim_cur = self.target_aim_xy[rows, idx]
        vin_cur = self.incoming_vel[rows, idx]
        act_cur = self.target_active[rows, idx]
        tid_cur = self.traj_ids[rows, idx]
        dur_cur = self.traj_pool.durations_s[tid_cur]
        lock_cur = self.forecast_lock_delay[rows, idx]
        p_noise_cur = self.target_pred_noise[rows, idx]

        time_to_hit = t_cur - elapsed_s
        launch_time = t_cur - dur_cur
        t_hidden = (launch_time - elapsed_s).clamp_min(0.0)
        # Forecast command locks cleanly ~0.05-0.14 s after mocap observes shuttle launch
        registered = act_cur & (elapsed_s >= (launch_time + lock_cur))

        # Slight aerodynamic prediction offset shrinks linearly as shuttle approaches impact!
        shrink = (time_to_hit / dur_cur.clamp_min(0.2)).clamp(0.0, 1.0).unsqueeze(-1)
        p_est_cur = p_cur + p_noise_cur * shrink

        already = self.hit_fired[rows, idx]
        hit_now = act_cur & (~already) & (time_to_hit <= 0.0)

        t_nxt = self.target_times[rows, nxt]
        p_nxt = self.target_pos[rows, nxt]
        n_nxt = self.target_normal[rows, nxt]
        v_nxt = self.target_vel[rows, nxt]
        act_nxt = self.target_active[rows, nxt] & has_next
        dur_nxt = self.traj_pool.durations_s[self.traj_ids[rows, nxt]]
        t_hidden_nxt = torch.where(has_next, (t_nxt - dur_nxt - elapsed_s).clamp_min(0.0), torch.zeros_like(t_nxt))

        slot_grid = torch.arange(self.M, device=self.device).unsqueeze(0)
        rem_mask = self.target_active & (
            (slot_grid > idx.unsqueeze(1)) | ((slot_grid == idx.unsqueeze(1)) & (~self.hit_fired))
        )
        targets_rem = rem_mask.float().sum(dim=-1) / max(1.0, float(self.M))

        return {
            "target_time": t_cur,
            "time_to_hit": time_to_hit,
            "target_pos": p_cur,
            "target_pos_est": p_est_cur,
            "target_normal": n_cur,
            "target_vel": v_cur,
            "target_aim_xy": aim_cur,
            "incoming_vel": vin_cur,
            "target_active": act_cur,
            "target_registered": registered,
            "traj_id": tid_cur,
            "hit_now": hit_now,
            "t_hidden": t_hidden,
            "t_hidden_next": t_hidden_nxt,
            "next_pos": torch.where(act_nxt.unsqueeze(-1), p_nxt, torch.zeros_like(p_nxt)),
            "next_normal": torch.where(act_nxt.unsqueeze(-1), n_nxt, torch.zeros_like(n_nxt)),
            "next_vel": torch.where(act_nxt.unsqueeze(-1), v_nxt, torch.zeros_like(v_nxt)),
            "targets_remaining": targets_rem,
            "next_active": act_nxt,
        }

    def mark_hits_and_advance(self, elapsed_s: torch.Tensor, hit_now: torch.Tensor) -> torch.Tensor:
        rows = self._row_arange
        idx = self.slot_idx
        if bool(hit_now.any()):
            h_rows = torch.where(hit_now)[0]
            self.hit_fired[h_rows, idx[h_rows]] = True

        t_cur = self.target_times[rows, idx]
        can_adv = (idx < (self.M - 1)) & (elapsed_s >= (t_cur + self.followthrough_s))
        adv_ids = torch.where(can_adv)[0]
        if adv_ids.numel():
            self.slot_idx[adv_ids] += 1
        return adv_ids


def build_asymmetric_observations(
    *,
    base_pos_court: torch.Tensor,
    base_quat_w: torch.Tensor,
    base_lin_vel_w: torch.Tensor,
    base_ang_vel_w: torch.Tensor,
    base_lin_vel_b: torch.Tensor,
    base_ang_vel_b: torch.Tensor,
    projected_gravity_b: torch.Tensor,
    heading_xy: torch.Tensor,
    q18_off: torch.Tensor,
    qd18: torch.Tensor,
    prev_act18: torch.Tensor,
    foot_contact: torch.Tensor,
    ee_pos_court: torch.Tensor,
    ee_vel_court: torch.Tensor,
    ee_normal_court: torch.Tensor,
    mocap_ball_pos_court: torch.Tensor,
    mocap_ball_vel_court: torch.Tensor,
    mocap_ball_present: torch.Tensor,
    gt_ball_pos_court: torch.Tensor,
    gt_ball_vel_court: torch.Tensor,
    gt_ball_present: torch.Tensor,
    est_target_pos_court: torch.Tensor,
    gt_target_pos_court: torch.Tensor,
    target_normal_court: torch.Tensor,
    target_vel_court: torch.Tensor,
    time_to_hit: torch.Tensor,
    target_visible_cmd: torch.Tensor,
    dr_params5: torch.Tensor,
    t_hidden: torch.Tensor,
    t_hidden_next: torch.Tensor,
    next_cmd9: torch.Tensor,
    targets_remaining: torch.Tensor,
    target_active: torch.Tensor,
    next_active: torch.Tensor,
    noise_cfg: ObservationNoiseConfig | None = None,
    mocap_cfg: MocapPerceptionConfig | None = None,
    q_enc_bias18: torch.Tensor | None = None,
    vel_bias3: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble exact 104D Mocap causal Actor obs & 132D privileged/preemptive Critic obs."""
    n = base_pos_court.shape[0]
    vis_f = target_visible_cmd.float().unsqueeze(-1)

    # Live racket & shuttlecock kinematics expressed in base orientation frame.
    # CRITICAL: BOTH `rkt_v_b` and `cmd_v_b` (as well as `m_ball_v_b` and `m_rel_bv`) are
    # WORLD-ABSOLUTE velocities rotated into base orientation (`R_base^T v^world`), so when
    # running at speed (`v_racket^world = v_base^world + omega x r + v_arm^rel`), the policy
    # directly observes & controls true world impact velocity without frame mismatch!
    rkt_p_b = quat_inverse_rotate(base_quat_w, ee_pos_court - base_pos_court)
    rkt_n_b = quat_inverse_rotate(base_quat_w, ee_normal_court)
    rkt_v_b = quat_inverse_rotate(base_quat_w, ee_vel_court)

    # Real-time shuttlecock in base orientation frame (mocap for actor, exact GT for critic)
    m_pres_f = mocap_ball_present.float().unsqueeze(-1)
    m_ball_p_b = quat_inverse_rotate(base_quat_w, mocap_ball_pos_court - base_pos_court) * m_pres_f
    m_ball_v_b = quat_inverse_rotate(base_quat_w, mocap_ball_vel_court) * m_pres_f
    m_rel_bp = (m_ball_p_b - rkt_p_b) * m_pres_f
    m_rel_bv = (m_ball_v_b - rkt_v_b) * m_pres_f

    g_pres_f = gt_ball_present.float().unsqueeze(-1)
    g_ball_p_b = quat_inverse_rotate(base_quat_w, gt_ball_pos_court - base_pos_court) * g_pres_f
    g_ball_v_b = quat_inverse_rotate(base_quat_w, gt_ball_vel_court) * g_pres_f
    g_rel_bp = (g_ball_p_b - rkt_p_b) * g_pres_f
    g_rel_bv = (g_ball_v_b - rkt_v_b) * g_pres_f

    # Target swing command in base frame (relative EE error `p*_EE - p_EE`, ETH arm-DR-robust form!)
    cmd_pos_rel_est_b = quat_inverse_rotate(base_quat_w, est_target_pos_court - ee_pos_court) * vis_f
    cmd_pos_rel_gt_b = quat_inverse_rotate(base_quat_w, gt_target_pos_court - ee_pos_court) * vis_f
    cmd_n_b = quat_inverse_rotate(base_quat_w, target_normal_court) * vis_f
    cmd_v_b = quat_inverse_rotate(base_quat_w, target_vel_court) * vis_f
    t_rem_vis = time_to_hit.clamp(-0.6, 2.5).unsqueeze(-1) * vis_f

    # Clean noiseless block for privileged critic (104D)
    clean_shared = torch.cat(
        (
            base_lin_vel_b,
            base_ang_vel_b,
            projected_gravity_b,
            heading_xy,
            base_pos_court[:, :2],
            q18_off,
            qd18,
            prev_act18,
            foot_contact.float(),
            rkt_p_b,
            rkt_n_b,
            rkt_v_b,
            g_ball_p_b,
            g_ball_v_b,
            g_pres_f,
            g_rel_bp,
            g_rel_bv,
            cmd_pos_rel_gt_b,
            cmd_n_b,
            cmd_v_b,
            t_rem_vis,
            vis_f,
        ),
        dim=-1,
    )

    # Noisy causal actor observation (104D)
    v_b_n = base_lin_vel_b.clone()
    w_b_n = base_ang_vel_b.clone()
    g_b_n = projected_gravity_b.clone()
    h_n = heading_xy.clone()
    xy_n = base_pos_court[:, :2].clone()
    q_n = q18_off.clone()
    qd_n = qd18.clone()

    if vel_bias3 is not None:
        v_b_n = v_b_n + vel_bias3
    if q_enc_bias18 is not None:
        q_n = q_n + q_enc_bias18

    if noise_cfg is not None and noise_cfg.enabled:
        v_b_n = v_b_n + torch.randn_like(v_b_n) * noise_cfg.base_lin_vel_std
        w_b_n = w_b_n + torch.randn_like(w_b_n) * noise_cfg.base_ang_vel_std
        g_b_n = g_b_n + torch.randn_like(g_b_n) * noise_cfg.gravity_std
        g_b_n = g_b_n / g_b_n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q_n = q_n + torch.randn_like(q_n) * noise_cfg.joint_pos_std
        qd_n = qd_n + torch.randn_like(qd_n) * noise_cfg.joint_vel_std

    if mocap_cfg is not None and mocap_cfg.add_mocap_noise:
        xy_n = xy_n + torch.randn_like(xy_n) * mocap_cfg.robot_pose_xy_noise_std_m
        h_n = h_n + torch.randn_like(h_n) * mocap_cfg.robot_yaw_noise_std_rad
        h_n = h_n / h_n.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    actor_obs = torch.cat(
        (
            v_b_n,
            w_b_n,
            g_b_n,
            h_n,
            xy_n,
            q_n,
            qd_n,
            prev_act18,
            foot_contact.float(),
            rkt_p_b,
            rkt_n_b,
            rkt_v_b,
            m_ball_p_b,
            m_ball_v_b,
            m_pres_f,
            m_rel_bp,
            m_rel_bv,
            cmd_pos_rel_est_b,
            cmd_n_b,
            cmd_v_b,
            t_rem_vis,
            vis_f,
        ),
        dim=-1,
    )

    critic_extra = torch.cat(
        (
            ee_pos_court,
            ee_vel_court,
            ee_normal_court,
            dr_params5,
            t_hidden.unsqueeze(-1),
            t_hidden_next.unsqueeze(-1),
            next_cmd9,
            targets_remaining.unsqueeze(-1),
            target_active.float().unsqueeze(-1),
            next_active.float().unsqueeze(-1),
        ),
        dim=-1,
    )
    critic_obs = torch.cat((clean_shared, critic_extra), dim=-1)

    if actor_obs.shape != (n, ACTOR_OBS_DIM) or critic_obs.shape != (n, CRITIC_OBS_DIM):
        raise RuntimeError(
            f"Observation shape mismatch: actor={tuple(actor_obs.shape)} (expected {ACTOR_OBS_DIM}), "
            f"critic={tuple(critic_obs.shape)} (expected {CRITIC_OBS_DIM})"
        )

    actor_obs = torch.nan_to_num(actor_obs, nan=0.0, posinf=15.0, neginf=-15.0)
    critic_obs = torch.nan_to_num(critic_obs, nan=0.0, posinf=15.0, neginf=-15.0)
    return actor_obs, critic_obs


def create_eth_normal_hit_env(cfg: EthNormalHitConfig):
    """Instantiate the native Isaac Lab `EthNormalHitEnv` (requires active `AppLauncher`)."""
    quad_root = str(Path(cfg.quadsmash_code_root).expanduser().resolve())
    if quad_root not in sys.path:
        sys.path.insert(0, quad_root)
    exec_root = Path(cfg.g07_execution_root).expanduser().resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi
    from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset
    from quadsmash.tasks.stand.jump_env import JumpEnv, JumpEnvCfg
    from .config import resolve_robot_usd_path

    robot_usd = resolve_robot_usd_path(cfg)
    env_cfg = JumpEnvCfg()
    env_cfg.robot.spawn.usd_path = str(robot_usd)
    env_cfg = apply_neutral_arm_reset(env_cfg)
    if cfg.robot.use_badminton_ready_arm_default:
        for i, qv in enumerate(cfg.robot.badminton_ready_arm_rad):
            env_cfg.robot.init_state.joint_pos[f"joint{i + 1}"] = float(qv)

    env_cfg.scene.num_envs = int(cfg.np3o.num_envs)
    env_cfg.scene.env_spacing = float(cfg.env_spacing_m)
    env_cfg.ground_size_m = tuple(float(v) for v in cfg.ground_size_m)
    env_cfg.sim.device = str(cfg.physics_device)
    env_cfg.sim.dt = float(cfg.robot.physics_dt_s)
    decim = max(1, int(round(cfg.robot.control_dt_s / cfg.robot.physics_dt_s)))
    env_cfg.decimation = decim
    env_cfg.sim.render_interval = decim
    env_cfg.episode_length_s = float(cfg.episode_length_s)
    env_cfg.event_goal_enabled = False
    env_cfg.seed = int(cfg.np3o.seed)
    env_cfg.observation_space = ACTOR_OBS_DIM
    env_cfg.state_space = CRITIC_OBS_DIM
    env_cfg.action_space = ACT_DIM

    class EthNormalHitEnv(JumpEnv):
        """100 Hz Multi-Target Whole-Body Mocap Normal Badminton Env on Go2 + PiPER + AXFORCE80."""

        def __init__(self, jump_cfg, eth_cfg: EthNormalHitConfig):
            self._eth_ready = False
            self.eth_cfg = eth_cfg
            self.robot_usd_path = str(jump_cfg.robot.spawn.usd_path)
            super().__init__(jump_cfg)

            n, dev = self.num_envs, self.device
            self.final_observation = torch.zeros((n, ACTOR_OBS_DIM), device=dev)
            self.final_critic_observation = torch.zeros((n, CRITIC_OBS_DIM), device=dev)
            self.default_q18 = self.robot.data.default_joint_pos[0, self.joint_ids].clone()
            self.limits18 = self.robot.data.joint_pos_limits[0, self.joint_ids].clone()

            self.foot_ids_ordered, self.foot_names_ordered = self.robot.find_bodies(
                ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
            )
            sensor_names = list(self.feet_contact.body_names)
            self.sensor_foot_perm = torch.tensor(
                [sensor_names.index(nm) for nm in self.foot_names_ordered],
                dtype=torch.long,
                device=dev,
            )
            self.racket_normal_local = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=dev)

            self._configure_actuators()

            self.traj_pool = ShuttleTrajectoryPool(eth_cfg.targets, device=dev, seed=eth_cfg.np3o.seed + 17)
            self.mocap_tracker = MocapShuttleTracker(
                n, eth_cfg.mocap, device=dev, nominal_drag_k=resolve_shuttle_drag_k(eth_cfg.targets)
            )
            self.bms_monitor = Go2BMSMonitor(
                n, dt_s=eth_cfg.robot.control_dt_s, tau_limit_nm=eth_cfg.constraints.bms_sum12_tau_limit_nm, device=dev
            )
            self.curriculum = CurriculumManager(eth_cfg.curriculum)
            self.scheduler = MultiTargetSchedule(
                n, eth_cfg.targets, eth_cfg.curriculum, self.traj_pool, device=dev
            )
            self.reward_engine = EthNormalHitRewardEngine(
                eth_cfg.rewards,
                eth_cfg.constraints,
                eth_cfg.targets,
                eth_cfg.robot,
                device=dev,
            )

            self.act18 = torch.zeros((n, ACT_DIM), device=dev)
            self.prev_act18 = torch.zeros((n, ACT_DIM), device=dev)
            self.prev_prev_act18 = torch.zeros((n, ACT_DIM), device=dev)
            self.delayed_act18 = torch.zeros((n, ACT_DIM), device=dev)
            self.cmd_q18 = self.default_q18.unsqueeze(0).repeat(n, 1)
            self.prev_qd18 = torch.zeros((n, ACT_DIM), device=dev)
            self.qdd18 = torch.zeros((n, ACT_DIM), device=dev)
            self.prev_body_vz = torch.zeros((n, self.robot.num_bodies), device=dev)
            self.link_acc_z_sq_sum = torch.zeros(n, device=dev)
            self.prev_base_dist = torch.zeros(n, device=dev)
            self.feet_air_time = torch.zeros((n, 4), device=dev)
            self.body_contact_now = torch.zeros(n, dtype=torch.bool, device=dev)
            self.ready_pos_xy = (
                torch.tensor(eth_cfg.targets.court_home_xy_m, dtype=torch.float32, device=dev)
                .unsqueeze(0)
                .repeat(n, 1)
            )

            # Cached mocap & GT shuttle state
            self.last_mocap_ball_pos = torch.zeros((n, 3), device=dev)
            self.last_mocap_ball_vel = torch.zeros((n, 3), device=dev)
            self.last_mocap_ball_pres = torch.zeros(n, dtype=torch.bool, device=dev)
            self.last_gt_ball_pos = torch.zeros((n, 3), device=dev)
            self.last_gt_ball_vel = torch.zeros((n, 3), device=dev)
            self.last_gt_ball_pres = torch.zeros(n, dtype=torch.bool, device=dev)
            self.last_costs = torch.zeros((n, NUM_COSTS), device=dev)
            self.last_reward_terms: dict[str, torch.Tensor] = {}
            self.last_diagnostics: dict[str, torch.Tensor] = {}
            self._just_reset = torch.ones(n, dtype=torch.bool, device=dev)

            # Domain randomization per-env tensors
            self.coulomb18 = torch.zeros((n, ACT_DIM), device=dev)
            self.viscous18 = torch.zeros((n, ACT_DIM), device=dev)
            self.kp18 = torch.zeros((n, ACT_DIM), device=dev)
            self.kd18 = torch.zeros((n, ACT_DIM), device=dev)
            self.use_delay = torch.zeros(n, dtype=torch.bool, device=dev)
            self.added_mass_kg = torch.zeros(n, device=dev)
            self.q_enc_bias18 = torch.zeros((n, ACT_DIM), device=dev)
            self.vel_bias3 = torch.zeros((n, 3), device=dev)
            self.push_timer_s = torch.full((n,), float(eth_cfg.domain_rand.push_interval_s), device=dev)
            self.dr_params5 = torch.zeros((n, 5), device=dev)

            # Deterministic evaluation / DEV_VAL hooks
            self.eval_deterministic_mocap = False
            self.eval_manual_target_override = False

            all_ids = torch.arange(n, dtype=torch.long, device=dev)
            self._eth_ready = True
            self._randomize_dr(all_ids)
            self.scheduler.resample(
                all_ids,
                difficulty=self.curriculum.difficulty,
                forecast_lock_delay_range_s=eth_cfg.mocap.forecast_lock_delay_range_s,
                target_pred_noise_std_m=eth_cfg.mocap.target_pred_noise_std_m if eth_cfg.mocap.add_mocap_noise else 0.0,
            )

        def _configure_actuators(self) -> None:
            rc = self.eth_cfg.robot
            n, dev = self.num_envs, self.device
            all_ids = torch.arange(n, dtype=torch.long, device=dev)
            jids = list(self.joint_ids)
            ht_ids, calf_ids, arm_ids = jids[:8], jids[8:12], jids[12:18]

            eff = self.robot.data.joint_effort_limits.clone()
            vel = self.robot.data.joint_vel_limits.clone()
            kp = self.robot.data.joint_stiffness.clone()
            kd = self.robot.data.joint_damping.clone()

            eff[:, ht_ids] = float(rc.go2_hip_thigh_effort_nm)
            eff[:, calf_ids] = float(rc.go2_calf_effort_nm)
            vel[:, ht_ids] = float(rc.go2_hip_thigh_vel_rad_s)
            vel[:, calf_ids] = float(rc.go2_calf_vel_rad_s)
            kp[:, jids[:12]] = float(rc.go2_kp)
            kd[:, jids[:12]] = float(rc.go2_kd)

            if rc.piper_real_caps:
                eff[:, arm_ids] = torch.tensor(rc.piper_effort_nm, device=dev, dtype=eff.dtype)[None, :]
                vel[:, arm_ids] = torch.tensor(rc.piper_vel_rad_s, device=dev, dtype=vel.dtype)[None, :]
            kp[:, arm_ids] = float(rc.piper_kp)
            kd[:, arm_ids] = float(rc.piper_kd)

            self.robot.write_joint_effort_limit_to_sim(eff, env_ids=all_ids)
            self.robot.write_joint_velocity_limit_to_sim(vel, env_ids=all_ids)
            self.robot.write_joint_stiffness_to_sim(kp, env_ids=all_ids)
            self.robot.write_joint_damping_to_sim(kd, env_ids=all_ids)

            for name in ("legs", "arm"):
                act = self.robot.actuators.get(name)
                if act is None:
                    continue
                for attr, src in (
                    ("effort_limit_sim", eff),
                    ("effort_limit", eff),
                    ("velocity_limit_sim", vel),
                    ("velocity_limit", vel),
                    ("stiffness", kp),
                    ("damping", kd),
                ):
                    buf = getattr(act, attr, None)
                    if buf is not None:
                        buf.copy_(src[:, act.joint_indices])

            self.effort_limits18 = eff[0, self.joint_ids].clone()
            self.vel_limits18 = vel[0, self.joint_ids].clone()

        def _randomize_dr(self, env_ids: torch.Tensor) -> None:
            k = int(env_ids.numel())
            if k == 0:
                return
            dev = self.device
            dr = self.eth_cfg.domain_rand
            rc = self.eth_cfg.robot

            if dr.enabled and (not self.eval_deterministic_mocap):
                self.coulomb18[env_ids, :12] = torch.empty((k, 12), device=dev).uniform_(*dr.leg_coulomb_nm_range)
                self.viscous18[env_ids, :12] = torch.empty((k, 12), device=dev).uniform_(*dr.leg_viscous_nms_range)
                self.coulomb18[env_ids, 12:] = torch.empty((k, 6), device=dev).uniform_(*dr.arm_coulomb_nm_range)
                self.viscous18[env_ids, 12:] = torch.empty((k, 6), device=dev).uniform_(*dr.arm_viscous_nms_range)
                leg_kp_s = torch.empty((k, 12), device=dev).uniform_(*dr.leg_kp_scale_range)
                leg_kd_s = torch.empty((k, 12), device=dev).uniform_(*dr.leg_kd_scale_range)
                arm_kp_s = torch.empty((k, 6), device=dev).uniform_(*dr.arm_kp_scale_range)
                arm_kd_s = torch.empty((k, 6), device=dev).uniform_(*dr.arm_kd_scale_range)
                self.use_delay[env_ids] = torch.rand(k, device=dev) < float(dr.action_delay_prob)
                self.added_mass_kg[env_ids] = torch.empty(k, device=dev).uniform_(*dr.added_mass_kg_range)
                roll_t = torch.empty(k, device=dev).uniform_(*dr.com_roll_torque_nm_range)
                pitch_t = torch.empty(k, device=dev).uniform_(*dr.com_pitch_torque_nm_range)
                self.q_enc_bias18[env_ids] = torch.randn((k, ACT_DIM), device=dev) * float(dr.joint_encoder_bias_std_rad)
                self.vel_bias3[env_ids] = torch.randn((k, 3), device=dev) * float(dr.base_vel_bias_std_mps)
            else:
                self.coulomb18[env_ids] = 0.0
                self.viscous18[env_ids] = 0.0
                leg_kp_s = torch.ones((k, 12), device=dev)
                leg_kd_s = torch.ones((k, 12), device=dev)
                arm_kp_s = torch.ones((k, 6), device=dev)
                arm_kd_s = torch.ones((k, 6), device=dev)
                self.use_delay[env_ids] = False
                self.added_mass_kg[env_ids] = 0.0
                roll_t = torch.zeros(k, device=dev)
                pitch_t = torch.zeros(k, device=dev)
                self.q_enc_bias18[env_ids] = 0.0
                self.vel_bias3[env_ids] = 0.0

            self.kp18[env_ids, :12] = float(rc.go2_kp) * leg_kp_s
            self.kd18[env_ids, :12] = float(rc.go2_kd) * leg_kd_s
            self.kp18[env_ids, 12:] = float(rc.piper_kp) * arm_kp_s
            self.kd18[env_ids, 12:] = float(rc.piper_kd) * arm_kd_s

            kp_full = self.robot.data.joint_stiffness[env_ids].clone()
            kd_full = self.robot.data.joint_damping[env_ids].clone()
            kp_full[:, self.joint_ids] = self.kp18[env_ids]
            kd_full[:, self.joint_ids] = self.kd18[env_ids]
            with torch.inference_mode():
                self.robot.write_joint_stiffness_to_sim(kp_full, env_ids=env_ids)
                self.robot.write_joint_damping_to_sim(kd_full, env_ids=env_ids)
            for name in ("legs", "arm"):
                act = self.robot.actuators.get(name)
                if act is not None:
                    if getattr(act, "stiffness", None) is not None:
                        act.stiffness[env_ids] = kp_full[:, act.joint_indices]
                    if getattr(act, "damping", None) is not None:
                        act.damping[env_ids] = kd_full[:, act.joint_indices]

            forces = torch.zeros((k, 1, 3), device=dev)
            torques = torch.zeros((k, 1, 3), device=dev)
            forces[:, 0, 2] = -9.81 * self.added_mass_kg[env_ids]
            torques[:, 0, 0] = roll_t
            torques[:, 0, 1] = pitch_t
            self.robot.set_external_force_and_torque(forces, torques, body_ids=[0], env_ids=env_ids)

            self.dr_params5[env_ids, 0] = self.added_mass_kg[env_ids]
            self.dr_params5[env_ids, 1] = self.coulomb18[env_ids, :12].mean(dim=-1)
            self.dr_params5[env_ids, 2] = leg_kp_s.mean(dim=-1)
            self.dr_params5[env_ids, 3] = arm_kp_s.mean(dim=-1)
            self.dr_params5[env_ids, 4] = self.use_delay[env_ids].float()

        def _pre_physics_step(self, actions_18: torch.Tensor) -> None:
            rc = self.eth_cfg.robot
            act = actions_18.clamp(-rc.action_clip, rc.action_clip)
            exec_act = torch.where(self.use_delay.unsqueeze(-1), self.delayed_act18, act)
            self.delayed_act18.copy_(act)

            self.prev_prev_act18.copy_(self.prev_act18)
            self.prev_act18.copy_(self.act18)
            self.act18.copy_(act)

            self.prev_qd18.copy_(self.robot.data.joint_vel[:, self.joint_ids])
            self.prev_body_vz.copy_(self.robot.data.body_link_lin_vel_w[:, :, 2])

            elapsed = self.episode_length_buf.float() * self.step_dt
            sched = self.scheduler.current_state(elapsed)
            base_xy = (self.robot.data.root_pos_w - self.scene.env_origins)[:, :2]
            standoff = sched["target_pos"][:, :2].clone()
            high_z_frac = ((sched["target_pos"][:, 2] - 1.26) / 0.18).clamp(0.0, 1.0)
            eff_standoff_x = float(self.eth_cfg.rewards.base_approach_standoff_x_m) * (1.0 - 0.72 * high_z_frac)
            standoff[:, 0] = (standoff[:, 0] - eff_standoff_x).clamp_max(
                self.eth_cfg.targets.net_plane_x_m - self.eth_cfg.constraints.net_safety_margin_m
            )
            self.prev_base_dist.copy_((base_xy - standoff).norm(dim=-1))

            leg_tgt = self.default_q18[:12].unsqueeze(0) + float(rc.leg_action_scale_rad) * exec_act[:, :12]
            arm_tgt = self.default_q18[12:].unsqueeze(0) + float(rc.arm_action_scale_rad) * exec_act[:, 12:]
            if rc.enforce_arm_slew_rate:
                cur_arm = self.robot.data.joint_pos[:, self.joint_ids[12:]]
                max_step = float(rc.arm_max_slew_rad_s) * self.step_dt
                arm_tgt = cur_arm + (arm_tgt - cur_arm).clamp(-max_step, max_step)

            full_tgt = torch.cat((leg_tgt, arm_tgt), dim=-1)
            full_tgt.clamp_(min=self.limits18[:, 0], max=self.limits18[:, 1])
            self.cmd_q18.copy_(full_tgt)

            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = self.cmd_q18

            dr = self.eth_cfg.domain_rand
            if dr.enabled and dr.push_enabled and (not self.eval_manual_target_override) and (not self.eval_deterministic_mocap):
                self.push_timer_s -= self.step_dt
                push_ids = torch.where(self.push_timer_s <= 0.0)[0]
                if push_ids.numel():
                    k = push_ids.numel()
                    vel = self.robot.data.root_vel_w[push_ids].clone()
                    vel[:, 0:2] += torch.empty((k, 2), device=self.device).uniform_(
                        -dr.push_vel_xy_max_mps, dr.push_vel_xy_max_mps
                    )
                    with torch.inference_mode():
                        self.robot.write_root_velocity_to_sim(vel, env_ids=push_ids)
                    self.push_timer_s[push_ids] = torch.empty(k, device=self.device).uniform_(
                        0.75 * dr.push_interval_s, 1.25 * dr.push_interval_s
                    )

        def _apply_action(self) -> None:
            if self.eth_cfg.domain_rand.enabled and (not self.eval_deterministic_mocap):
                qd = self.robot.data.joint_vel[:, self.joint_ids]
                tau_drag = self.coulomb18 * torch.tanh(qd / 0.10) + self.viscous18 * qd
                dq_drag = -tau_drag / self.kp18.clamp_min(10.0)
                self.targets[:, self.joint_ids] = self.cmd_q18 + dq_drag
            else:
                self.targets[:, self.joint_ids] = self.cmd_q18
            self.robot.set_joint_position_target(self.targets)
            force = self.feet_contact.data.net_forces_w.norm(dim=-1)
            self.observed_foot_contact.copy_(force[:, self.sensor_foot_perm] > 1.0)

        def _update_mocap_and_kinematics(self) -> dict[str, torch.Tensor]:
            d = self.robot.data
            elapsed = self.episode_length_buf.float() * self.step_dt
            sched = self.scheduler.current_state(elapsed)

            qd_now = d.joint_vel[:, self.joint_ids]
            vz_now = d.body_link_lin_vel_w[:, :, 2]
            raw_qdd = (qd_now - self.prev_qd18) / self.step_dt
            raw_az = (vz_now - self.prev_body_vz) / self.step_dt
            valid_acc = (~self._just_reset).float()
            self.qdd18.copy_(raw_qdd * valid_acc.unsqueeze(-1))
            self.link_acc_z_sq_sum.copy_(raw_az.square().sum(dim=-1) * valid_acc)
            self._just_reset.zero_()

            gt_pos, gt_vel, in_flight = self.traj_pool.query(
                sched["traj_id"], sched["target_pos"], sched["time_to_hit"]
            )
            in_flight = in_flight & sched["target_active"]
            self.last_gt_ball_pos.copy_(gt_pos)
            self.last_gt_ball_vel.copy_(gt_vel)
            self.last_gt_ball_pres.copy_(in_flight)

            m_pos, m_vel, m_pres = self.mocap_tracker.observe(
                gt_pos,
                gt_vel,
                in_flight,
                dt_s=self.step_dt,
                add_noise=not self.eval_deterministic_mocap,
            )
            self.last_mocap_ball_pos.copy_(m_pos)
            self.last_mocap_ball_vel.copy_(m_vel)
            self.last_mocap_ball_pres.copy_(m_pres)
            return sched

        def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
            d = self.robot.data
            roll, pitch, _ = euler_xyz_from_quat(d.root_quat_w)
            roll = wrap_to_pi(roll)
            pitch = wrap_to_pi(pitch)
            body_force = sum(s.data.force_matrix_w.norm(dim=-1).sum((1, 2)) for s in self.ground_sensors)
            self.body_contact_now = body_force > 1.0

            bad_pose = (
                (d.root_pos_w[:, 2] < float(self.eth_cfg.min_base_height_m))
                | (roll.abs() > math.radians(self.eth_cfg.max_roll_deg))
                | (pitch.abs() > math.radians(self.eth_cfg.max_pitch_deg))
                | (~torch.isfinite(d.root_state_w).all(dim=-1))
                | (~torch.isfinite(d.joint_pos).all(dim=-1))
            )
            if self.eth_cfg.terminate_on_body_ground:
                bad_pose = bad_pose | self.body_contact_now
            timeout = self.episode_length_buf >= self.max_episode_length
            return bad_pose, timeout

        def _get_rewards(self) -> torch.Tensor:
            sched = self._update_mocap_and_kinematics()
            d = self.robot.data
            base_pos_court = d.root_pos_w - self.scene.env_origins
            base_quat = d.root_link_quat_w
            omega_w = d.root_com_ang_vel_w
            base_vel_w = d.root_com_lin_vel_w - torch.linalg.cross(
                omega_w, quat_rotate(base_quat, d.body_com_pos_b[:, 0])
            )
            fwd_w = quat_rotate(base_quat, self.racket_normal_local.expand(self.num_envs, -1))
            heading_xy = fwd_w[:, :2] / fwd_w[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)

            ee_pos_court = d.body_link_pos_w[:, self.racket_body_id] - self.scene.env_origins
            ee_quat = d.body_link_quat_w[:, self.racket_body_id]
            ee_normal_court = quat_rotate(ee_quat, self.racket_normal_local.expand(self.num_envs, -1))
            ee_vel_court = d.body_link_lin_vel_w[:, self.racket_body_id]
            foot_z_w = d.body_pos_w[:, self.foot_ids_ordered, 2]

            tau18 = d.applied_torque[:, self.joint_ids]
            _sum12, bms_surge_s = self.bms_monitor.update(tau18[:, :12])
            first_contact = self.observed_foot_contact & (self.feet_air_time > 0.0)
            feet_first_air = torch.where(first_contact, self.feet_air_time, torch.zeros_like(self.feet_air_time))
            self.feet_air_time.copy_(
                torch.where(
                    self.observed_foot_contact,
                    torch.zeros_like(self.feet_air_time),
                    self.feet_air_time + self.step_dt,
                )
            )

            inp = RewardInputs(
                base_pos_court=base_pos_court,
                base_lin_vel_w=base_vel_w,
                base_ang_vel_w=omega_w,
                projected_gravity_b=d.projected_gravity_b,
                base_heading_xy=heading_xy,
                q18=d.joint_pos[:, self.joint_ids],
                q18_default=self.default_q18,
                q18_limits=self.limits18,
                qd18=d.joint_vel[:, self.joint_ids],
                qdd18=self.qdd18,
                tau18=tau18,
                effort_limits18=self.effort_limits18,
                vel_limits18=self.vel_limits18,
                act18=self.act18,
                prev_act18=self.prev_act18,
                prev_prev_act18=self.prev_prev_act18,
                ee_pos_court=ee_pos_court,
                ee_normal_court=ee_normal_court,
                ee_vel_court=ee_vel_court,
                foot_contact=self.observed_foot_contact,
                foot_z_w=foot_z_w,
                body_collision=self.body_contact_now,
                link_acc_z_sq_sum=self.link_acc_z_sq_sum,
                target_pos_court=sched["target_pos"],
                target_normal_court=sched["target_normal"],
                target_vel_court=sched["target_vel"],
                incoming_vel_court=sched["incoming_vel"],
                time_to_hit_s=sched["time_to_hit"],
                target_active=sched["target_active"],
                target_visible_cmd=sched["target_registered"],
                hit_step_mask=sched["hit_now"],
                terminated=self.reset_terminated,
                bms_cont_surge_s=bms_surge_s,
                prev_base_dist_to_standoff=self.prev_base_dist,
                feet_first_contact_air_s=feet_first_air,
                target_aim_xy=sched["target_aim_xy"],
                ready_pos_xy=self.ready_pos_xy,
            )

            total_rew, costs, terms, diag = self.reward_engine.compute(
                inp, difficulty=self.curriculum.difficulty
            )
            self.last_costs.copy_(costs)
            self.last_reward_terms = terms
            self.last_diagnostics = diag

            if not self.eval_manual_target_override:
                self.curriculum.record_hits(diag["ee_pos_err_m"], diag["hit_mask"])
                elapsed = self.episode_length_buf.float() * self.step_dt
                adv_ids = self.scheduler.mark_hits_and_advance(elapsed, sched["hit_now"])
                if adv_ids.numel():
                    self.mocap_tracker.reset(adv_ids)
            return total_rew

        def _get_observations(self) -> dict[str, torch.Tensor]:
            if not self._eth_ready:
                return {
                    "policy": torch.zeros((self.num_envs, ACTOR_OBS_DIM), device=self.device),
                    "critic": torch.zeros((self.num_envs, CRITIC_OBS_DIM), device=self.device),
                }
            d = self.robot.data
            elapsed = self.episode_length_buf.float() * self.step_dt
            sched = self.scheduler.current_state(elapsed)

            base_pos_court = d.root_pos_w - self.scene.env_origins
            base_quat = d.root_link_quat_w
            omega_w = d.root_com_ang_vel_w
            base_vel_w = d.root_com_lin_vel_w - torch.linalg.cross(
                omega_w, quat_rotate(base_quat, d.body_com_pos_b[:, 0])
            )
            base_lin_vel_b = quat_inverse_rotate(base_quat, base_vel_w)
            base_ang_vel_b = quat_inverse_rotate(base_quat, omega_w)
            fwd_w = quat_rotate(base_quat, self.racket_normal_local.expand(self.num_envs, -1))
            heading_xy = fwd_w[:, :2] / fwd_w[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)

            ee_pos_court = d.body_link_pos_w[:, self.racket_body_id] - self.scene.env_origins
            ee_quat = d.body_link_quat_w[:, self.racket_body_id]
            ee_normal_court = quat_rotate(ee_quat, self.racket_normal_local.expand(self.num_envs, -1))
            ee_vel_court = d.body_link_lin_vel_w[:, self.racket_body_id]
            next_cmd9 = torch.cat((sched["next_pos"], sched["next_normal"], sched["next_vel"]), dim=-1)

            est_tgt = sched["target_pos"] if self.eval_deterministic_mocap else sched["target_pos_est"]

            actor_obs, critic_obs = build_asymmetric_observations(
                base_pos_court=base_pos_court,
                base_quat_w=base_quat,
                base_lin_vel_w=base_vel_w,
                base_ang_vel_w=omega_w,
                base_lin_vel_b=base_lin_vel_b,
                base_ang_vel_b=base_ang_vel_b,
                projected_gravity_b=d.projected_gravity_b,
                heading_xy=heading_xy,
                q18_off=d.joint_pos[:, self.joint_ids] - self.default_q18.unsqueeze(0),
                qd18=d.joint_vel[:, self.joint_ids],
                prev_act18=self.act18,
                foot_contact=self.observed_foot_contact,
                ee_pos_court=ee_pos_court,
                ee_vel_court=ee_vel_court,
                ee_normal_court=ee_normal_court,
                mocap_ball_pos_court=self.last_mocap_ball_pos,
                mocap_ball_vel_court=self.last_mocap_ball_vel,
                mocap_ball_present=self.last_mocap_ball_pres,
                gt_ball_pos_court=self.last_gt_ball_pos,
                gt_ball_vel_court=self.last_gt_ball_vel,
                gt_ball_present=self.last_gt_ball_pres,
                est_target_pos_court=est_tgt,
                gt_target_pos_court=sched["target_pos"],
                target_normal_court=sched["target_normal"],
                target_vel_court=sched["target_vel"],
                time_to_hit=sched["time_to_hit"],
                target_visible_cmd=sched["target_registered"],
                dr_params5=self.dr_params5,
                t_hidden=sched["t_hidden"],
                t_hidden_next=sched["t_hidden_next"],
                next_cmd9=next_cmd9,
                targets_remaining=sched["targets_remaining"],
                target_active=sched["target_active"],
                next_active=sched["next_active"],
                noise_cfg=None if self.eval_deterministic_mocap else self.eth_cfg.obs_noise,
                mocap_cfg=None if self.eval_deterministic_mocap else self.eth_cfg.mocap,
                q_enc_bias18=None if self.eval_deterministic_mocap else self.q_enc_bias18,
                vel_bias3=None if self.eval_deterministic_mocap else self.vel_bias3,
            )
            return {"policy": actor_obs, "critic": critic_obs}

        def step(self, actions: torch.Tensor):
            result = super().step(actions)
            self.extras["final_critic_observation"] = self.final_critic_observation
            self.extras["costs"] = self.last_costs
            self.extras["reward_terms"] = self.last_reward_terms
            self.extras["diagnostics"] = self.last_diagnostics
            return result

        @torch.inference_mode()
        def _reset_idx(self, env_ids: torch.Tensor) -> None:
            if env_ids.numel() == 0:
                return
            if self._inside_step and self._eth_ready:
                pre = self._get_observations()
                self.final_critic_observation[env_ids] = pre["critic"][env_ids]

            super()._reset_idx(env_ids)
            if not self._eth_ready:
                return

            k = env_ids.numel()
            dev = self.device
            tcfg = self.eth_cfg.targets

            root = self.robot.data.default_root_state[env_ids].clone()
            root[:, :3] += self.scene.env_origins[env_ids]
            root[:, 0] += float(tcfg.court_home_xy_m[0])
            root[:, 1] += float(tcfg.court_home_xy_m[1])
            self.ready_pos_xy[env_ids, 0] = float(tcfg.court_home_xy_m[0])
            self.ready_pos_xy[env_ids, 1] = float(tcfg.court_home_xy_m[1])
            if not self.eval_manual_target_override:
                rjit = float(tcfg.ready_pos_jitter_xy_m)
                if rjit > 0.0:
                    self.ready_pos_xy[env_ids, 0] += torch.empty(k, device=dev).uniform_(-rjit, rjit)
                    self.ready_pos_xy[env_ids, 1] += torch.empty(k, device=dev).uniform_(-rjit, rjit)
                    self.ready_pos_xy[env_ids, 0].clamp_(
                        tcfg.target_x_range_m[0] + 0.2,
                        tcfg.net_plane_x_m - self.eth_cfg.constraints.net_safety_margin_m - 0.15,
                    )
                    self.ready_pos_xy[env_ids, 1].clamp_(-1.1, 1.1)
                jit = float(tcfg.init_xy_jitter_m)
                root[:, 0] += torch.empty(k, device=dev).uniform_(-jit, jit)
                root[:, 1] += torch.empty(k, device=dev).uniform_(-jit, jit)
                yaw = torch.empty(k, device=dev).uniform_(-tcfg.init_yaw_jitter_rad, tcfg.init_yaw_jitter_rad)

                # Mix 25% simulated post-jump-smash `wm_settle` end states for smooth Jump -> Normal handover
                pj_mask = torch.rand(k, device=dev) < float(tcfg.post_jump_reset_prob)
                roll = torch.zeros(k, device=dev)
                pitch = torch.zeros(k, device=dev)
                if bool(pj_mask.any()):
                    pj_n = int(pj_mask.sum().item())
                    t_lo = math.radians(tcfg.post_jump_tilt_deg_range[0])
                    t_hi = math.radians(tcfg.post_jump_tilt_deg_range[1])
                    ang = torch.empty(pj_n, device=dev).uniform_(t_lo, t_hi)
                    phi = torch.empty(pj_n, device=dev).uniform_(0.0, 2.0 * math.pi)
                    roll[pj_mask] = ang * torch.cos(phi)
                    pitch[pj_mask] = ang * torch.sin(phi)
                    # Residual landing horizontal velocity (0.10-0.25 m/s) & angular vel (<= 0.45 rad/s)
                    v_mag = torch.empty(pj_n, device=dev).uniform_(*tcfg.post_jump_vel_xy_range_mps)
                    v_dir = torch.empty(pj_n, device=dev).uniform_(0.0, 2.0 * math.pi)
                    root[pj_mask, 7] = v_mag * torch.cos(v_dir)
                    root[pj_mask, 8] = v_mag * torch.sin(v_dir)
                    root[pj_mask, 9] = torch.empty(pj_n, device=dev).uniform_(-0.08, 0.04)
                    root[pj_mask, 10:13] = torch.empty((pj_n, 3), device=dev).uniform_(-0.40, 0.40)

                cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
                cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
                cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
                root[:, 3:7] = torch.stack(
                    (
                        cr * cp * cy + sr * sp * sy,
                        sr * cp * cy - cr * sp * sy,
                        cr * sp * cy + sr * cp * sy,
                        cr * cp * sy - sr * sp * cy,
                    ),
                    dim=-1,
                )
            else:
                pj_mask = torch.zeros(k, dtype=torch.bool, device=dev)
            self.robot.write_root_state_to_sim(root, env_ids=env_ids)

            q = self.robot.data.default_joint_pos[env_ids].clone()
            qd = torch.zeros_like(q)
            if not self.eval_manual_target_override:
                q[:, self.joint_ids[:12]] += torch.empty((k, 12), device=dev).uniform_(-0.05, 0.05)
                q[:, self.joint_ids[12:]] += torch.empty((k, 6), device=dev).uniform_(-0.08, 0.08)
                if bool(pj_mask.any()):
                    pj_rows = torch.where(pj_mask)[0]
                    pj_n = int(pj_rows.numel())
                    # Post-smash non-neutral retracted/follow-through PiPER arm pose (kept safely above torso/dock!)
                    arm_jit = float(tcfg.post_jump_arm_jitter_rad)
                    arm_jids_t = torch.as_tensor(self.joint_ids[12:], dtype=torch.long, device=dev)
                    all_jids_t = torch.as_tensor(self.joint_ids, dtype=torch.long, device=dev)
                    q_arm = q[pj_rows.unsqueeze(1), arm_jids_t.unsqueeze(0)] + torch.empty(
                        (pj_n, 6), device=dev
                    ).uniform_(-arm_jit, arm_jit)
                    # Keep shoulder/elbow (joint2/joint3) in collision-free upright arc above ExpansionDock & MountPlate
                    q_arm[:, 1] = q_arm[:, 1].clamp(0.85, 2.05)
                    q_arm[:, 2] = q_arm[:, 2].clamp(-2.75, -1.35)
                    q[pj_rows.unsqueeze(1), arm_jids_t.unsqueeze(0)] = q_arm
                    # Residual landing joint velocities <= 0.60 rad/s (matching wm_settle <= 0.68 rad/s)
                    qd_lim = float(tcfg.post_jump_qd_max_rad_s)
                    qd[pj_rows.unsqueeze(1), all_jids_t.unsqueeze(0)] = torch.empty(
                        (pj_n, ACT_DIM), device=dev
                    ).uniform_(-qd_lim, qd_lim)
                limits = self.robot.data.joint_pos_limits[env_ids]
                q.clamp_(min=limits[..., 0], max=limits[..., 1])
            self.robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)
            self.targets[env_ids] = q
            self.robot.set_joint_position_target(self.targets[env_ids], env_ids=env_ids)
            self.sim.forward()

            self._randomize_dr(env_ids)
            if not self.eval_manual_target_override:
                self.scheduler.resample(
                    env_ids,
                    difficulty=self.curriculum.difficulty,
                    forecast_lock_delay_range_s=self.eth_cfg.mocap.forecast_lock_delay_range_s,
                    target_pred_noise_std_m=(
                        self.eth_cfg.mocap.target_pred_noise_std_m if self.eth_cfg.mocap.add_mocap_noise else 0.0
                    ),
                )
            self.mocap_tracker.reset(env_ids)
            self.bms_monitor.reset(env_ids)
            self.feet_air_time[env_ids] = 0.0

            self.act18[env_ids] = 0.0
            self.prev_act18[env_ids] = 0.0
            self.prev_prev_act18[env_ids] = 0.0
            self.delayed_act18[env_ids] = 0.0
            self.cmd_q18[env_ids] = q[:, self.joint_ids]
            self.prev_qd18[env_ids] = 0.0
            self.qdd18[env_ids] = 0.0
            self.prev_body_vz[env_ids] = 0.0
            self.link_acc_z_sq_sum[env_ids] = 0.0
            self.body_contact_now[env_ids] = False
            self.last_mocap_ball_pos[env_ids] = 0.0
            self.last_mocap_ball_vel[env_ids] = 0.0
            self.last_mocap_ball_pres[env_ids] = False
            self.last_gt_ball_pos[env_ids] = 0.0
            self.last_gt_ball_vel[env_ids] = 0.0
            self.last_gt_ball_pres[env_ids] = False
            self.last_costs[env_ids] = 0.0
            self.push_timer_s[env_ids] = torch.empty(k, device=dev).uniform_(
                0.5 * self.eth_cfg.domain_rand.push_interval_s,
                1.5 * self.eth_cfg.domain_rand.push_interval_s,
            )
            self._just_reset[env_ids] = True

    return EthNormalHitEnv(env_cfg, cfg)
