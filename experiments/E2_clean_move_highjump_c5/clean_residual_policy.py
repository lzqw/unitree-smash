"""Compact Strictly-Causal 3-Head Residual Policy & Decoupled World Model for
Clean Standing-Start 45.4 Nm High-Jump Smash + Dynamic Stepping Recovery.

Architecture (100% causal from public 794D observation + causal RK4 ball forecast):
  - Compact 90D causal state vector `extract_causal_obs90(...)`:
      * body lin_vel (3), body ang_vel (3), projected_gravity (3)          =  9
      * leg joint pos offset (12), arm joint pos offset (6)                = 18
      * leg joint vel (12), arm joint vel (6)                              = 18
      * foot contact (4)                                                   =  4
      * racket body pos (3), racket body normal (3), racket body vel (3)   =  9
      * ball body pos (3), ball body vel (3), ball_present (1)             =  7
      * ball_minus_racket body pos (3), rel vel (3)                        =  6
      * goal_rel_body (3), target_offset_world (3)                         =  6
      * phase/timing features (t_to_hit, t_since_crouch, in_crouch,
        in_push, in_air, had_contact, released, in_rec, t_since_release)   =  9
      * yaw_err_est (2: sin/cos from forward vec obs[:,763:766]),
        base_z_est (2: height proxy from goal_rel_body_z & crouch_flag)    =  4
      Total = 90D (strictly causal, invariant to absolute court shift (dx, dy)!)

  - 3 cleanly gated residual heads (zero-initialized output layers so iter 0 == clean base!):
      1. TakeoffHead (12D legs, active during crouch & push-off, scale = 0.30 rad)
      2. ApproachHead (18D = 12D airborne legs + 6D arm, active takeoff->release,
         scale = [0.28 rad legs, 0.50 rad arm])
      3. RecoveryHead (12D legs ONLY — arm strictly 0 for 40ms+ post-release,
         active post-release/landing on top of loco_ppo_v2_polish dynamic balancer,
         scale = 0.32 rad)

  - Decoupled Auxiliary World Model `CleanTransitionWorldModel`:
      * Predicts 1-step dynamics `Δs_next (90D)`, immediate shaped progress reward,
        and terminal safety/contact logits from `(s_t, a_18)` to provide auxiliary
        representation learning + trust-region imagined gradient guidance!
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.distributions import Normal


OBS_DIM = 90
ACT_DIM = 18


class ObsNormalizer(nn.Module):
    def __init__(self, dim: int = OBS_DIM, eps: float = 1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1])
        if flat.shape[0] < 2:
            return
        b_mean = flat.mean(dim=0)
        b_var = flat.var(dim=0, unbiased=False)
        b_cnt = float(flat.shape[0])
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        new_mean = self.mean + delta * (b_cnt / tot)
        m2 = self.var * self.count + b_var * b_cnt + delta.square() * (self.count * b_cnt / tot)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot).clamp_min(1e-4))
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / (self.var.sqrt() + 1e-3)).clamp(-8.0, 8.0)


def extract_causal_obs90(
    public_obs: torch.Tensor,
    *,
    j_clock: torch.Tensor,
    event_time: torch.Tensor,
    t_crouch0: torch.Tensor,
    target_offset_world: torch.Tensor,
    in_crouch: torch.Tensor,
    in_push: torch.Tensor,
    in_air: torch.Tensor,
    had_contact: torch.Tensor,
    released: torch.Tensor,
    in_rec: torch.Tensor,
    release_time_local: torch.Tensor,
) -> torch.Tensor:
    """Build strictly causal 90D observation from public 794D obs + causal forecast."""
    n = public_obs.shape[0]
    dev = public_obs.device
    dt = public_obs.dtype

    v_b = public_obs[:, 0:3]
    w_b = public_obs[:, 3:6]
    g_b = public_obs[:, 6:9]
    leg_q = public_obs[:, 9:21]
    arm_q = public_obs[:, 21:27]
    leg_qd = public_obs[:, 27:39]
    arm_qd = public_obs[:, 39:45]
    rkt_p = public_obs[:, 45:48]
    rkt_n = public_obs[:, 48:51]
    rkt_v = public_obs[:, 51:54]
    feet = public_obs[:, 57:61]
    ball_p = public_obs[:, 61:64]
    ball_v = public_obs[:, 64:67]
    ball_pres = public_obs[:, 67:68]
    # Zero out stale ball relative vec when ball not present
    rel_bp = (ball_p - rkt_p) * ball_pres
    rel_bv = (ball_v - rkt_v) * ball_pres
    goal_b = public_obs[:, 760:763]
    fwd_b = public_obs[:, 763:766]

    t_to_hit = (event_time - j_clock).clamp(-1.5, 1.5)[:, None]
    t_since_c0 = torch.where(t_crouch0 < 50.0, (j_clock - t_crouch0).clamp(-0.5, 3.0), torch.full((n,), -0.5, device=dev, dtype=dt))[:, None]
    t_since_rel = torch.where(released, (j_clock - release_time_local).clamp(0.0, 3.0), torch.zeros(n, device=dev, dtype=dt))[:, None]

    flags = torch.stack((
        in_crouch.to(dt),
        in_push.to(dt),
        in_air.to(dt),
        had_contact.to(dt),
        released.to(dt),
        in_rec.to(dt),
    ), dim=-1)

    # Causal heading proxy (sin/cos of yaw relative to court +X from public fwd_b)
    yaw_proxy = fwd_b[:, :2]
    # Height/goal vertical proxy (strictly causal from public goal_b & up=-g_b)
    up_b = -g_b
    z_to_goal = (goal_b * up_b).sum(dim=-1, keepdim=True).clamp(-2.0, 2.5)
    x_to_goal = (goal_b * fwd_b).sum(dim=-1, keepdim=True).clamp(-2.0, 2.5)

    obs90 = torch.cat((
        v_b, w_b, g_b,               # 9
        leg_q, arm_q,                # 18 (27)
        leg_qd, arm_qd,              # 18 (45)
        feet,                        # 4  (49)
        rkt_p, rkt_n, rkt_v,         # 9  (58)
        ball_p * ball_pres, ball_v * ball_pres, ball_pres,  # 7 (65)
        rel_bp, rel_bv,              # 6  (71)
        goal_b, target_offset_world, # 6  (77)
        t_to_hit, t_since_c0, t_since_rel, flags,           # 9 (86)
        yaw_proxy, z_to_goal, x_to_goal,                    # 4 (90)
    ), dim=-1)
    return torch.nan_to_num(obs90, nan=0.0, posinf=5.0, neginf=-5.0)


def build_phase_gates(
    *,
    in_crouch: torch.Tensor,
    in_push: torch.Tensor,
    in_air: torch.Tensor,
    in_rec: torch.Tensor,
    released: torch.Tensor,
    t_to_hit: torch.Tensor,
    ball_present: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return smooth, mutually-clean causal gates (g_takeoff [N,1], g_approach [N,18], g_rec [N,1])."""
    g_takeoff = ((in_crouch | in_push) & (~released) & (~in_rec)).float()[:, None]
    # Approach gate: legs active airborne pre-release; arm active from 0.35s before hit through release!
    pre_hit_arm = ball_present & (~released) & (~in_rec) & (t_to_hit <= 0.38) & (t_to_hit >= -0.15)
    air_leg = in_air & (~released) & (~in_rec)
    g_app_leg = air_leg.float()[:, None].expand(-1, 12)
    g_app_arm = (air_leg | pre_hit_arm).float()[:, None].expand(-1, 6)
    g_approach = torch.cat((g_app_leg, g_app_arm), dim=-1)
    g_rec = (in_rec | released).float()[:, None]
    return g_takeoff, g_approach, g_rec


class Clean3HeadResidualActorCritic(nn.Module):
    """3-Head strictly-causal residual actor + GAE value critic."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        takeoff_scale_rad: float = 0.28,
        approach_leg_scale_rad: float = 0.28,
        approach_arm_scale_rad: float = 0.50,
        recovery_leg_scale_rad: float = 0.32,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.obs_norm = ObsNormalizer(obs_dim)

        def make_head(out_dim: int, hidden=(256, 128)):
            net = nn.Sequential(
                nn.Linear(obs_dim, hidden[0]),
                nn.LayerNorm(hidden[0]),
                nn.ELU(),
                nn.Linear(hidden[0], hidden[1]),
                nn.LayerNorm(hidden[1]),
                nn.ELU(),
                nn.Linear(hidden[1], out_dim),
            )
            for m in net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(m.bias)
            # Zero-init output so iteration 0 matches clean calibrated base identically!
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            return net

        self.takeoff_head = make_head(12, (192, 96))
        self.approach_head = make_head(18, (256, 128))
        self.recovery_head = make_head(12, (192, 96))

        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ELU(),
            nn.Linear(128, 1),
        )
        for m in self.critic.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

        self.register_buffer("takeoff_scale", torch.full((12,), float(takeoff_scale_rad)))
        self.register_buffer(
            "approach_scale",
            torch.cat((torch.full((12,), float(approach_leg_scale_rad)), torch.full((6,), float(approach_arm_scale_rad)))),
        )
        self.register_buffer("recovery_scale", torch.full((12,), float(recovery_leg_scale_rad)))

        # Smooth initial exploration std (avoids early KL explosion while keeping crisp arm/takeoff exploration)
        init_log_std = torch.tensor([-2.45] * 12 + [-1.95] * 6, dtype=torch.float32)
        self.log_std = nn.Parameter(init_log_std)

    def raw_mean_rad(
        self,
        obs90: torch.Tensor,
        g_takeoff: torch.Tensor,
        g_approach: torch.Tensor,
        g_rec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mean_delta_q_rad [N,18], active_scale_rad [N,18])."""
        x = self.obs_norm(obs90)
        tk_rad = torch.tanh(self.takeoff_head(x)) * self.takeoff_scale[None, :]
        ap_rad = torch.tanh(self.approach_head(x)) * self.approach_scale[None, :]
        rc_rad = torch.tanh(self.recovery_head(x)) * self.recovery_scale[None, :]

        zeros6 = torch.zeros((obs90.shape[0], 6), device=obs90.device, dtype=obs90.dtype)
        tk_18 = torch.cat((tk_rad, zeros6), dim=-1)
        rc_18 = torch.cat((rc_rad, zeros6), dim=-1)

        mean_rad = g_takeoff * tk_18 + g_approach * ap_rad + g_rec * rc_18

        # Active exploration scale per joint (zero when all gates are off, e.g. calm pre-crouch wait!)
        s_tk = g_takeoff * torch.cat((self.takeoff_scale, torch.zeros(6, device=obs90.device)))[None, :]
        s_ap = g_approach * self.approach_scale[None, :]
        s_rc = g_rec * torch.cat((self.recovery_scale, torch.zeros(6, device=obs90.device)))[None, :]
        active_scale = torch.maximum(torch.maximum(s_tk, s_ap), s_rc)
        return mean_rad, active_scale

    def dist_and_value(
        self,
        obs90: torch.Tensor,
        g_takeoff: torch.Tensor,
        g_approach: torch.Tensor,
        g_rec: torch.Tensor,
    ) -> tuple[Normal, torch.Tensor, torch.Tensor]:
        mean_rad, active_scale = self.raw_mean_rad(obs90, g_takeoff, g_approach, g_rec)
        # Std in radians proportional to active_scale so exploration respects phase gates!
        base_std = self.log_std.clamp(-3.5, -0.7).exp()[None, :]
        std_rad = (active_scale * base_std).clamp(min=1e-4)
        val = self.critic(self.obs_norm(obs90)).squeeze(-1)
        return Normal(mean_rad, std_rad), val, active_scale

    def act_deterministic(
        self,
        obs90: torch.Tensor,
        g_takeoff: torch.Tensor,
        g_approach: torch.Tensor,
        g_rec: torch.Tensor,
    ) -> torch.Tensor:
        mean_rad, _ = self.raw_mean_rad(obs90, g_takeoff, g_approach, g_rec)
        return mean_rad


class CleanTransitionWorldModel(nn.Module):
    """SuperMimic-style 1-step physical transition & auxiliary outcome world model.

    Predicts:
      - next_delta_obs90 (90D)
      - immediate dense/event reward (1D)
      - auxiliary safety/contact quality signal (2D: upright_margin, racket_ball_closeness)
    """

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, obs_dim + 3),
        )

    def forward(self, norm_obs: torch.Tensor, act_rad: torch.Tensor):
        out = self.net(torch.cat((norm_obs, act_rad * 2.0), dim=-1))
        d_obs = out[:, :OBS_DIM]
        pred_r = out[:, OBS_DIM]
        pred_aux = out[:, OBS_DIM + 1 : OBS_DIM + 3]  # [upright_gz, -ball_racket_dist]
        return d_obs, pred_r, pred_aux
