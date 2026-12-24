#!/usr/bin/env python3
"""Step 29: Zero-Wait Simultaneous Move + Oblique Jump-Smash Controller & Environment.

Eliminates the 2.00 s pre-launch RunInBridge wait completely:
  - Ball launch (`initialize_rally_launch`) and robot motion start SIMULTANEOUSLY at `t_sim = 0.00 s`
    (`rally_preparation_seconds = 0.0`, `ball_present = 1` from tick 0!).
  - Robot starts upright standing (`default_q`, `z = 0.323 m`, `v = 0`) at `(x_ready + dx, y_ready + dy)`
    covering both zero-offset (`d = 0`) and Zone A simultaneous offsets (`d in [0, 0.30] m`).
  - Uses a compact strictly-causal 64D `SimultaneousLungeTakeoffNet` active from `t_sim = 0.00 s`
    through takeoff/flight/landing (±0.75 rad leg / ±0.40 rad arm during crouch+lunge+takeoff,
    ±0.40 rad leg / ±0.35 rad arm post-takeoff, zero arm post-release) layered cleanly on top of:
      1) Verified non-slamming `0.18 s` high-damped standing crouch + takeoff pitch-leveling prior
         + `<= 4.7 rad/s` hardware-legal arm pre-windup (`init00` reaches z=0.70 m, level pitch, BMS safe!)
      2) Step 28's 4-regime `CausalHighZGatedDualActor` + `Go2BMS69SoCGuard`.

100% causal from public 794D observation + causal RK4 ball forecast. Zero privileged state, zero teleport!
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from clean_highjump_controller import (
    apply_2147_com_rebalance,
    apply_causal_posthit_landing_settle_kd,
    compute_causal_height_adaptive_push,
    decode_norm_to_q,
    encode_q_to_norm,
    update_leg_pd_and_calf_effort,
)

# Nominal zero-wait standing ready center (measured from Step 28 t_rel=0.20..0.35 s winning trajectories)
DEFAULT_READY_X_M = 0.642
DEFAULT_READY_Y_M = 0.006
SIM_OBS_DIM = 64
SIM_ACT_DIM = 18

# Verified non-slamming crouch prior (derived from Step 28 t=0.20s minus gravity-sag bias)
# and constant causal pre-jump arm windup pose (max delta 1.40 rad over 0.30 s = 4.67 rad/s < 5.0 rad/s!)
Q_CROUCH_PRIOR_LEG = (
    0.060, -0.003, 0.008, -0.039,
    1.038, 0.910, 1.511, 1.429,
    -1.773, -1.715, -1.710, -1.586,
)
Q_WINDUP_PRIOR_ARM = (-0.960, 1.240, -2.220, -1.550, -1.000, -0.950)


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    u = x.clamp(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


class RunningObsNorm(nn.Module):
    def __init__(self, dim: int = SIM_OBS_DIM, eps: float = 1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1])
        if flat.shape[0] < 2:
            return
        bm = flat.mean(dim=0)
        bv = flat.var(dim=0, unbiased=False)
        bc = float(flat.shape[0])
        delta = bm - self.mean
        tot = self.count + bc
        self.mean.copy_(self.mean + delta * (bc / tot))
        m2 = self.var * self.count + bv * bc + delta.square() * (self.count * bc / tot)
        self.var.copy_((m2 / tot).clamp_min(1e-4))
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / (self.var.sqrt() + 1e-3)).clamp(-8.0, 8.0)


def extract_sim_obs58(
    public_obs: torch.Tensor,
    *,
    t_sim: torch.Tensor,
    j_clock: torch.Tensor,
    rc: Any,
) -> torch.Tensor:
    """Strictly causal 64D observation from public 794D obs + causal RK4 ball forecast (active at t_sim=0!)."""
    n = public_obs.shape[0]
    dev = public_obs.device
    dt = public_obs.dtype

    v_b = public_obs[:, 0:3]
    w_b = public_obs[:, 3:6]
    g_b = public_obs[:, 6:9]
    leg_q = public_obs[:, 9:21]
    arm_q = public_obs[:, 21:27]
    leg_qd = public_obs[:, 27:39]
    feet = public_obs[:, 57:61]
    ball_p = public_obs[:, 61:64]
    ball_v = public_obs[:, 64:67]
    ball_pres = public_obs[:, 67:68]
    goal_b = public_obs[:, 760:763]  # exact causal (strike_goal_w - root_pos_w) in body frame!
    fwd_b = public_obs[:, 763:766]   # exact causal court +X heading in body frame!

    ev_t = torch.where(rc.planned, rc.event_time, torch.full((n,), 2.75, device=dev, dtype=dt))
    tgt_off = torch.where(rc.planned[:, None], rc.target_offset_world, torch.zeros((n, 3), device=dev, dtype=dt))
    t_to_hit = (ev_t - j_clock).clamp(-1.5, 1.5)[:, None]
    local_t = ((j_clock - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t - 2.75)) * rc.parameters[:, 4]).clamp(-1.0, 3.0)[:, None]
    ts_c = t_sim.clamp(0.0, 3.0)[:, None]
    ph = (t_sim / 0.65).clamp(0.0, 1.0) * math.pi
    sin_ph = torch.sin(ph)[:, None]
    cos_ph = torch.cos(ph)[:, None]

    obs64 = torch.cat((
        v_b, w_b, g_b,                                      # 9
        leg_q, arm_q, leg_qd,                               # 30 (39)
        feet,                                               # 4  (43)
        goal_b, fwd_b,                                      # 6  (49)
        ball_p * ball_pres, ball_v * ball_pres, ball_pres,  # 7  (56)
        tgt_off,                                            # 3  (59)
        ts_c, t_to_hit, local_t, sin_ph, cos_ph,            # 5  (64)
    ), dim=-1)
    return torch.nan_to_num(obs64, nan=0.0, posinf=5.0, neginf=-5.0)


class SimultaneousLungeTakeoffNet(nn.Module):
    """Causal 18D residual network for Zero-Wait Standing Crouch -> Oblique Lunge -> Takeoff -> Catch.

    Active from t_sim = 0.00 s throughout the entire episode with phase-appropriate action scales:
      - Grounded crouch + oblique lunge + takeoff (t_sim < 0.56 s): ±0.75 rad legs, ±0.40 rad arm
      - Airborne strike + landing catch/stabilization (t_sim >= 0.56 s): ±0.40 rad legs, ±0.35 rad arm
    Zero-initialized final layer so Iteration 0 starts cleanly on the verified z=0.70 m standing prior!
    """

    def __init__(
        self,
        obs_dim: int = SIM_OBS_DIM,
        leg_scale_takeoff_rad: float = 0.75,
        arm_scale_takeoff_rad: float = 0.40,
        leg_scale_post_rad: float = 0.40,
        arm_scale_post_rad: float = 0.35,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.obs_norm = RunningObsNorm(obs_dim)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, SIM_ACT_DIM),
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        self.leg_scale_takeoff_rad = float(leg_scale_takeoff_rad)
        self.arm_scale_takeoff_rad = float(arm_scale_takeoff_rad)
        self.leg_scale_post_rad = float(leg_scale_post_rad)
        self.arm_scale_post_rad = float(arm_scale_post_rad)

    def raw_mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(self.obs_norm(obs))

    def rad_delta(
        self,
        raw_action: torch.Tensor,
        t_sim: torch.Tensor,
        released: torch.Tensor,
    ) -> torch.Tensor:
        """Convert bounded [-1, 1] raw action into joint-angle delta in radians."""
        a = raw_action.clamp(-1.0, 1.0)
        w_post = smoothstep((t_sim - 0.56) / 0.14)
        w_post = torch.maximum(w_post, released.to(dtype=t_sim.dtype))
        s_leg = (1.0 - w_post) * self.leg_scale_takeoff_rad + w_post * self.leg_scale_post_rad
        s_arm = (1.0 - w_post) * self.arm_scale_takeoff_rad + w_post * self.arm_scale_post_rad
        s_arm = torch.where(released, torch.zeros_like(s_arm), s_arm)
        d_leg = a[:, :12] * s_leg[:, None]
        d_arm = a[:, 12:] * s_arm[:, None]
        return torch.cat((d_leg, d_arm), dim=-1)


class SimTemporalCritic(nn.Module):
    def __init__(self, obs_dim: int = SIM_OBS_DIM, meta_dim: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + meta_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, norm_obs: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((norm_obs, meta), dim=-1)).squeeze(-1)


def compute_standing_prior_q_base(
    q_s28: torch.Tensor,
    default_q: torch.Tensor,
    t_sim: torch.Tensor,
    public_obs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Verified non-slamming standing crouch + tilt-free causal oblique-lunge prior + pitch trim + legal arm windup.

    Verified at 21.4696 kg:
      - Uses exact rotational dot-product projection onto `(fwd_b, cross(-g_b, fwd_b))` from `public_obs`
        so the horizontal displacement error `(ex_b, ey_b)` has ZERO Z-to-XY pitch/roll coupling!
      - Soft 2.5 cm deadzone makes the oblique feedforward identically ZERO at d=0 (zero interference!),
        while cancelling Zone A (±0.30 m) offsets down to ±1-2 cm with level roll/pitch and full jump height.
    """
    n = q_s28.shape[0]
    dev = q_s28.device
    dt = q_s28.dtype

    q_stand = default_q[:12][None, :].expand(n, -1)
    q_crouch = torch.tensor(Q_CROUCH_PRIOR_LEG, device=dev, dtype=dt)[None, :].expand(n, -1)
    u_c = smoothstep(t_sim / 0.18)[:, None]
    u_b = smoothstep((t_sim - 0.18) / 0.12)[:, None]
    q_leg = torch.lerp(torch.lerp(q_stand, q_crouch, u_c), q_s28[:, :12], u_b).clone()

    # Takeoff pitch-leveling prior (cancels nose-down torque from standing-start crouch transition)
    w_p = (smoothstep((t_sim - 0.28) / 0.06) * (1.0 - smoothstep((t_sim - 0.50) / 0.08)))[:, None]
    q_leg[:, 8:10] += 0.52 * w_p
    q_leg[:, 10:12] -= 0.52 * w_p

    # Tilt-free causal 2-phase oblique-jump feedforward (ZERO pitch/roll contamination, ZERO at d=0!)
    if public_obs is not None:
        g_b = public_obs[:, 6:9]
        goal_b = public_obs[:, 760:763]
        fwd_b = public_obs[:, 763:766]
        u_z_b = -g_b / g_b.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        fwd_u = fwd_b / fwd_b.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        left_u = torch.linalg.cross(u_z_b, fwd_u, dim=-1)
        left_u = left_u / left_u.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        # Exact court-frame horizontal displacement (p_ready* - p_root) free of any Z/pitch/roll projection
        dx_w = (goal_b * fwd_u).sum(dim=-1) - (1.10 - DEFAULT_READY_X_M)
        dy_w = (goal_b * left_u).sum(dim=-1) - (0.00 - DEFAULT_READY_Y_M)
        # Rotate into robot horizontal heading frame via yaw from fwd_u
        h_norm = torch.hypot(fwd_u[:, 0], fwd_u[:, 1]).clamp_min(1e-4)
        cos_y = fwd_u[:, 0] / h_norm
        sin_y = -fwd_u[:, 1] / h_norm
        ex_raw = cos_y * dx_w + sin_y * dy_w
        ey_raw = -sin_y * dx_w + cos_y * dy_w
        # Soft 2.5 cm deadzone -> strictly 0.0 at d=0, linear up to ±0.30 m in Zone A
        ex = (torch.sign(ex_raw) * (ex_raw.abs() - 0.025).clamp_min(0.0)).clamp(-0.30, 0.30)[:, None]
        ey = (torch.sign(ey_raw) * (ey_raw.abs() - 0.025).clamp_min(0.0)).clamp(-0.30, 0.30)[:, None]
        w_cr = (smoothstep(t_sim / 0.12) * (1.0 - smoothstep((t_sim - 0.30) / 0.08)))[:, None]
        w_pu = (smoothstep((t_sim - 0.28) / 0.06) * (1.0 - smoothstep((t_sim - 0.48) / 0.08)))[:, None]
        q_leg[:, 0:4] += (1.45 * w_cr - 1.05 * w_pu) * ey
        q_leg[:, 4:8] += (0.32 * w_cr + 0.28 * w_pu) * ex
        q_leg[:, 8] += (0.48 * w_pu[:, 0]) * ey[:, 0]
        q_leg[:, 10] += (0.48 * w_pu[:, 0]) * ey[:, 0]
        q_leg[:, 9] -= (0.48 * w_pu[:, 0]) * ey[:, 0]
        q_leg[:, 11] -= (0.48 * w_pu[:, 0]) * ey[:, 0]

    # Hardware-legal (<=4.67 rad/s) pre-windup arm ramp into Step 28's strike windup
    q_arm_def = default_q[12:][None, :].expand(n, -1)
    q_arm_win = torch.tensor(Q_WINDUP_PRIOR_ARM, device=dev, dtype=dt)[None, :].expand(n, -1)
    u_aw = (t_sim / 0.30).clamp(0.0, 1.0)[:, None]
    u_as = smoothstep((t_sim - 0.28) / 0.12)[:, None]
    q_arm = torch.lerp(torch.lerp(q_arm_def, q_arm_win, u_aw), q_s28[:, 12:], u_as)

    return torch.cat((q_leg, q_arm), dim=-1)


def apply_zero_wait_pd_and_bms(
    env,
    act_state: dict[str, Any],
    bms_guard: Any,
    rc: Any,
    jobs: torch.Tensor,
    t_sim: torch.Tensor,
    jc: torch.Tensor,
    rg: torch.Tensor,
    lrt: torch.Tensor,
    res_s28: torch.Tensor,
    meta_c: dict[str, Any],
    active_mask: torch.Tensor,
) -> torch.Tensor:
    """Apply causal height-adaptive push + 21.47kg CoM rebalance + BMS guard + high-damped crouch PD."""
    kp_l, kd_l, cf_l, _ = compute_causal_height_adaptive_push(
        rc, jc, active_mask=active_mask,
        dz_thr_m=float(meta_c.get("dz_thr", 0.024)), dz_span_m=float(meta_c.get("dz_span", 0.085)),
        base_calf_nm=23.5, max_calf_nm=float(meta_c.get("calf_nm", 40.5)),
        base_kp=25.0, max_kp=float(meta_c.get("push_kp", 31.8)),
        base_kd=0.50, min_kd=float(meta_c.get("push_kd", 0.44)),
        push_lo=float(meta_c.get("push_local_lo", 1.04)), push_hi=float(meta_c.get("push_local_hi", 1.21)),
    )
    kd_l = apply_causal_posthit_landing_settle_kd(kd_l, jobs, jc, rg, lrt, meta_c, active_mask=active_mask, rc=rc)
    res_s28, kp_l, kd_l, cf_l = apply_2147_com_rebalance(rc, jc, res_s28, kp_l, kd_l, cf_l, meta_c, active_mask=active_mask)

    # High-damped controlled standing-to-crouch stiffness/damping (t_sim < 0.30 s, verified zero low_root deaths!)
    w_early = (1.0 - smoothstep((t_sim - 0.18) / 0.12)) * active_mask.to(dtype=t_sim.dtype)
    if bool((w_early > 0.0).any()):
        kp_add = 20.0 * w_early
        kd_add = 1.50 * w_early
        if kp_l.ndim == 1:
            kp_l = kp_l + kp_add
        else:
            kp_l = kp_l + kp_add[:, None]
        if kd_l.ndim == 1:
            kd_l = kd_l + kd_add
        else:
            kd_l = kd_l + kd_add[:, None]

    cf_l = bms_guard.clamp_calf_for_bms(cf_l, base_calf_nm=23.5)
    update_leg_pd_and_calf_effort(env, act_state, kp_l, kd_l, cf_l)
    return res_s28


def build_zero_wait_env_class():
    """Return a SuperMimicEnvV1 + FrozenPanelEnv subclass with exact t_launch = 0.00 s (zero pre-wait)."""
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1

    class ZeroWaitSimultaneousEnv(SuperMimicEnvV1, FrozenPanelEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.court_config = dict(self.court_config)
            self.court_config["rally_preparation_seconds"] = 0.0
            self.step_snap: dict[str, torch.Tensor] = {}

        def _pre_physics_step(self, final_actions: torch.Tensor):
            self._sm_final_action = final_actions.detach().clone()
            self.action_delta.copy_((final_actions.clamp(-1.0, 1.0) - self.last_action).square().sum(1))
            self._record_action(final_actions)
            self.action_clip_count += (final_actions.abs() > 1.0).sum(1)
            limits = self.robot.data.joint_pos_limits[:, self.joint_ids]
            targets = limits[..., 0] + 0.5 * (self.last_action + 1.0) * (limits[..., 1] - limits[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = targets
            self._sm_joint_targets = self.targets[:, self.joint_ids].detach().clone()
            self._contact_bonus.zero_()
            if self._v4_ready and self.cases is not None:
                ids = torch.where(~self.launch_done)[0]
                if len(ids):
                    self.initialize_rally_launch(ids)

        def _get_dones(self):
            terminated, timed_out = super()._get_dones()
            d = self.robot.data
            g_b = d.projected_gravity_b
            roll = torch.atan2(g_b[:, 1], -g_b[:, 2])
            pitch = torch.asin(g_b[:, 0].clamp(-1.0, 1.0))
            pos = d.root_pos_w - self.scene.env_origins
            vel = d.root_link_lin_vel_w
            rkt_p = d.body_link_pos_w[:, self.racket_body_id] - self.scene.env_origins
            rkt_q = d.body_link_quat_w[:, self.racket_body_id]
            jvel_leg = d.joint_vel[:, self.joint_ids[:12]].abs().amax(dim=-1)
            jvel_all = d.joint_vel[:, self.joint_ids].abs().amax(dim=-1)
            n_feet = self.observed_foot_contact.sum(dim=-1)
            r = self.contact_recovery
            low_root = (
                terminated & (~timed_out) & (~self.terminated_success)
                & (~self.body_ground_seen) & (~self.rally.robot_net_fault) & (pos[:, 2] < 0.12)
            )
            self.step_snap = dict(
                pos=pos.detach().clone(),
                vel=vel.detach().clone(),
                roll=roll.detach().clone(),
                pitch=pitch.detach().clone(),
                rkt_p=rkt_p.detach().clone(),
                rkt_q=rkt_q.detach().clone(),
                jvel_leg=jvel_leg.detach().clone(),
                jvel_all=jvel_all.detach().clone(),
                n_feet=n_feet.detach().clone(),
                strict_s=r.longest_stable.detach().clone(),
                relaxed_s=r.relaxed_longest.detach().clone(),
                body=self.body_ground_seen.detach().clone(),
                net=self.rally.robot_net_fault.detach().clone(),
                low_root=low_root.detach().clone(),
                applied_torque=d.applied_torque.detach().clone(),
            )
            return terminated, timed_out

    return ZeroWaitSimultaneousEnv


def sample_zone_a_offsets(
    n_groups: int,
    rng: Any,
    *,
    max_radius_m: float = 0.30,
    zero_frac: float = 0.25,
    yaw_deg_max: float = 0.0,
) -> tuple[Any, Any, Any]:
    """Sample `(dx, dy, dyaw_rad)` per serve group: `zero_frac` at d=0, rest uniform-radial Zone A."""
    import numpy as np
    dx = np.zeros(n_groups, dtype=np.float32)
    dy = np.zeros(n_groups, dtype=np.float32)
    dyaw = np.zeros(n_groups, dtype=np.float32)
    n_zero = int(round(n_groups * zero_frac))
    if max_radius_m > 1e-4 and n_zero < n_groups:
        m = n_groups - n_zero
        r = rng.uniform(0.02, max_radius_m, size=m)
        theta = rng.uniform(0.0, 2.0 * math.pi, size=m)
        n_card = int(0.4 * m)
        card_angles = np.array([0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi], dtype=np.float64)
        theta[:n_card] = card_angles[rng.integers(0, 4, size=n_card)]
        dx[n_zero:] = (r * np.cos(theta)).astype(np.float32)
        dy[n_zero:] = (r * np.sin(theta)).astype(np.float32)
    if yaw_deg_max > 0.0:
        dyaw[n_zero:] = np.radians(rng.uniform(-yaw_deg_max, yaw_deg_max, size=n_groups - n_zero)).astype(np.float32)
    return dx, dy, dyaw
