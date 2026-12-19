"""Phase 3 19-DoF Whole-Body + COTS QDD Whip-Wrist Actor-Critic (`109D -> 19D`).

Supports lossless warm-start from our rock-solid 18-DoF `R8-v7` locomotion + PiPER checkpoint:
  - Copies `104D` running obs-norm stats, trunk input weights, `12D` leg head, and `6D` PiPER head verbatim.
  - Cleanly adds 5 extra causal obs channels (`q_whip`, `qd_whip`, `a_prev_whip`, `v_req_mag/15`, `power_flag`)
    and the 7th arm/wrist output (`racket_whip_joint`, `scale = 1.75 rad`) with small-gain zero-perturbation init.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.distributions import Normal

from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, RunningObsNorm, _build_mlp_blocks

P3_ACT_DIM = 19          # 12 Go2 legs + 6 PiPER arm + 1 COTS QDD Whip Wrist
P3_ARM_ACT_DIM = 7       # 6 PiPER + 1 QDD Whip Wrist
P3_EXTRA_OBS_DIM = 10    # q_whip, qd_whip/24, a_prev_whip, cmd_vel_full_b(3)/15, v_req_mag/15, power_flag, base_abs_xy_scaled(2)
P3_ACTOR_OBS_DIM = ACTOR_OBS_DIM + P3_EXTRA_OBS_DIM   # 114
P3_CRITIC_OBS_DIM = CRITIC_OBS_DIM + P3_EXTRA_OBS_DIM  # 142


class Phase3WhipActor(nn.Module):
    """19-DoF whole-body badminton actor with decoupled Leg (12D) & Arm+QDD-Wrist (7D) heads."""

    def __init__(
        self,
        obs_dim: int = P3_ACTOR_OBS_DIM,
        hidden_dims: tuple[int, ...] = (512, 256, 128),
        activation: str = "elu",
        use_layer_norm: bool = True,
        init_leg_std: float = 0.28,
        init_arm_std: float = 0.32,
        init_whip_std: float = 0.55,
        min_log_std: float = -3.2,
        max_log_std: float = 0.25,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = P3_ACT_DIM
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)

        self.trunk, h_dim = _build_mlp_blocks(obs_dim, hidden_dims, activation, use_layer_norm)
        self.leg_head = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.LayerNorm(h_dim),
            nn.ELU(),
            nn.Linear(h_dim, 12),
        )
        self.arm_head = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.LayerNorm(h_dim),
            nn.ELU(),
            nn.Linear(h_dim, P3_ARM_ACT_DIM),
        )
        nn.init.uniform_(self.leg_head[-1].weight, -0.01, 0.01)
        nn.init.zeros_(self.leg_head[-1].bias)
        nn.init.uniform_(self.arm_head[-1].weight, -0.01, 0.01)
        nn.init.zeros_(self.arm_head[-1].bias)

        init_stds = torch.cat([
            torch.full((12,), float(init_leg_std)),
            torch.full((6,), float(init_arm_std)),
            torch.full((1,), float(init_whip_std)),
        ])
        self.log_std = nn.Parameter(init_stds.log())

    def forward(self, obs_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs_norm)
        leg_mu = torch.tanh(self.leg_head(h))
        arm_mu = torch.tanh(self.arm_head(h))
        mu = torch.cat((leg_mu, arm_mu), dim=-1)
        log_std = self.log_std.clamp(self.min_log_std, self.max_log_std).expand_as(mu)
        return mu, log_std.exp()


class Phase3WhipAgent(nn.Module):
    """Asymmetric 19-DoF Actor-Critic (`109D` causal actor, `137D` privileged critic)."""

    def __init__(self, obs_dim: int = P3_ACTOR_OBS_DIM, critic_dim: int = P3_CRITIC_OBS_DIM):
        super().__init__()
        self.actor_obs_norm = RunningObsNorm(obs_dim)
        self.critic_obs_norm = RunningObsNorm(critic_dim)
        self.actor = Phase3WhipActor(obs_dim=obs_dim)
        c_trunk, c_h = _build_mlp_blocks(critic_dim, (512, 256, 128), "elu", True)
        self.critic = nn.Sequential(c_trunk, nn.Linear(c_h, 1))

    @torch.no_grad()
    def act(self, obs_actor: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs_n = self.actor_obs_norm(obs_actor)
        mu, std = self.actor(obs_n)
        if deterministic:
            return mu, torch.zeros(obs_actor.shape[0], device=obs_actor.device), mu
        dist = Normal(mu, std)
        raw = dist.sample()
        logp = dist.log_prob(raw).sum(dim=-1)
        return raw.clamp(-1.0, 1.0), logp, mu

    def evaluate_actions(
        self, obs_actor: torch.Tensor, obs_critic: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, std = self.actor(self.actor_obs_norm(obs_actor))
        dist = Normal(mu, std)
        logp = dist.log_prob(actions).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        val = self.critic(self.critic_obs_norm(obs_critic)).squeeze(-1)
        return logp, ent, val

    @torch.no_grad()
    def value(self, obs_critic: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_obs_norm(obs_critic)).squeeze(-1)

    @torch.no_grad()
    def load_warmstart_from_18dof(self, ckpt_path: Path) -> dict[str, Any]:
        """Losslessly transfer 18-DoF R8-v7 locomotion + PiPER weights into 19-DoF `Phase3WhipAgent`."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src_actor = ckpt.get("ema_actor_state_dict") or ckpt.get("actor_state_dict") or {}
        full_sd = ckpt.get("agent_state_dict") or {}
        if not src_actor and full_sd:
            src_actor = {k[len("actor."):]: v for k, v in full_sd.items() if k.startswith("actor.")}

        # 1. RunningObsNorm (actor: first 104 dims from `obs_norm.*`; critic: first 132 dims from `critic.obs_norm.*`)
        obs_norm_copied = 0
        for buf_name in ("mean", "var"):
            k_a = f"obs_norm.{buf_name}"
            if k_a in src_actor:
                getattr(self.actor_obs_norm, buf_name)[:ACTOR_OBS_DIM].copy_(src_actor[k_a][:ACTOR_OBS_DIM])
                obs_norm_copied += 1
            k_c = f"critic.obs_norm.{buf_name}"
            if k_c in full_sd:
                getattr(self.critic_obs_norm, buf_name)[:CRITIC_OBS_DIM].copy_(full_sd[k_c][:CRITIC_OBS_DIM])
        if "obs_norm.count" in src_actor:
            self.actor_obs_norm.count.copy_(src_actor["obs_norm.count"])
        if "critic.obs_norm.count" in full_sd:
            self.critic_obs_norm.count.copy_(full_sd["critic.obs_norm.count"])

        # 2. Actor trunk + decoupled leg/arm heads (handling 104->109 input and 6->7 arm output cleanly)
        copied = 0
        for name, param in self.actor.named_parameters():
            if name not in src_actor:
                continue
            src = src_actor[name]
            if param.shape == src.shape:
                param.copy_(src)
                copied += 1
            elif name == "trunk.0.weight" and src.shape[1] == ACTOR_OBS_DIM:
                param.zero_()
                param[:, :ACTOR_OBS_DIM].copy_(src)
                copied += 1
            elif name == "arm_head.3.weight" and src.shape[0] == 6:
                param[:6].copy_(src)
                nn.init.uniform_(param[6:], -0.01, 0.01)
                copied += 1
            elif name == "arm_head.3.bias" and src.shape[0] == 6:
                param[:6].copy_(src)
                param[6:].zero_()
                copied += 1
            elif name == "log_std" and src.shape[0] == ACT_DIM:
                param[:12].copy_(src[:12].clamp(-2.8, -1.7))  # Keep R8-v7 converged leg std crisp!
                param[12:18].copy_(src[12:18].clamp(-2.4, -1.2))
                param[18] = torch.tensor(0.18).log()          # Crisp residual around causal QDD whip prior!
                copied += 1

        return {
            "source": str(ckpt_path),
            "copied_tensors": copied,
            "obs_norm_copied": obs_norm_copied,
            "target_act_dim": P3_ACT_DIM,
        }
