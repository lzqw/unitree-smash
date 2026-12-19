"""Smash-Inspired Unified LayerNorm Actor-Critic + Decoupled Leg/Arm Heads + SuperMimic World Model.

Combines the proven architecture of `E2_clean_move_highjump_c5` (`Clean3HeadResidualActorCritic`,
`CleanTransitionWorldModel`, `ArmApproachCriticAndWM`) with ETH's Asymmetric Actor-Critic:
  - `ObsNormalizer`: Welford running normalizer (`clip ±8.0`) separately for 104D actor & 132D critic obs.
  - `EthBadmintonActor`:
      * Input: 104D strictly-causal Mocap + proprioception + live racket + ball-relative + target obs.
      * Shared `Linear -> LayerNorm -> ELU` trunk `(512, 256, 128)`.
      * Decoupled `leg_head (128 -> 128 -> 12)` and `arm_head (128 -> 128 -> 6)` with optional
        `tanh` bounding (zero dual-actor mode averaging, crisp independent leg/arm capacity!).
      * Separate initial leg/arm exploration std + optional state-dependent log-std head (ETH Fig. S4).
      * Zero-dependency pure-NumPy `.npz` export supporting LayerNorm, decoupled heads, and `tanh`!
  - `PrivilegedValueCritic` & `PrivilegedCostCritics`:
      * Input: 132D privileged + preemptive MDP observations (`LayerNorm + ELU`).
  - `NormalHitTransitionWorldModel`:
      * Exact analogue of `CleanTransitionWorldModel` (`LayerNorm + SiLU`, `384x384`) predicting
        `delta_norm_obs (104D)`, `pred_reward (1D)`, `pred_aux (2D: [upright_gz, -ee_target_dist])`
        plus an auxiliary actor-obs value head `V_obs(norm_obs)` for 1-step trust-region imagined gradients!
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


ACTOR_OBS_DIM = 104
CRITIC_EXTRA_DIM = 28
CRITIC_OBS_DIM = ACTOR_OBS_DIM + CRITIC_EXTRA_DIM  # 132
ACT_DIM = 18
NUM_COSTS = 4

ACTOR_OBS_SLICES: dict[str, slice] = {
    "v_b": slice(0, 3),
    "w_b": slice(3, 6),
    "g_b": slice(6, 9),
    "heading_xy": slice(9, 11),
    "p_court_xy": slice(11, 13),
    "q_off": slice(13, 31),
    "qd": slice(31, 49),
    "a_prev": slice(49, 67),
    "foot_contact": slice(67, 71),
    "racket_state_b": slice(71, 80),  # rkt_p_b(3), rkt_n_b(3), rkt_v_b(3)
    "ball_state_b": slice(80, 87),  # mocap ball_p_b(3), ball_v_b(3), ball_present(1)
    "ball_rel_rkt_b": slice(87, 93),  # (ball_p - rkt_p)_b(3), (ball_v - rkt_v)_b(3)
    "cmd_pos_rel_b": slice(93, 96),  # (p*_EE - p_EE)_b(3)
    "cmd_normal_b": slice(96, 99),  # n*_EE_b(3)
    "cmd_vel_b": slice(99, 102),  # v*_EE_b(3)
    "t_to_hit": slice(102, 103),
    "target_valid": slice(103, 104),
}

CRITIC_EXTRA_SLICES: dict[str, slice] = {
    "p_court_ee": slice(104, 107),
    "v_court_ee": slice(107, 110),
    "n_court_racket": slice(110, 113),
    "dr_params": slice(113, 118),
    "t_hidden": slice(118, 119),
    "t_hidden_next": slice(119, 120),
    "cmd_next": slice(120, 129),
    "targets_remaining": slice(129, 130),
    "T_active": slice(130, 131),
    "T_next_active": slice(131, 132),
}


def _make_activation(name: str) -> nn.Module:
    key = name.strip().lower()
    if key == "elu":
        return nn.ELU()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation {name!r}")


def _build_mlp_blocks(
    in_dim: int,
    hidden_dims: tuple[int, ...],
    activation: str,
    use_layer_norm: bool,
) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    cur = int(in_dim)
    for h in hidden_dims:
        h = int(h)
        layers.append(nn.Linear(cur, h))
        if use_layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(_make_activation(activation))
        cur = h
    return nn.Sequential(*layers), cur


class RunningObsNorm(nn.Module):
    """Welford running mean/variance observation normalizer (clip ±8.0 like clean_residual_policy.py)."""

    def __init__(self, dim: int, eps: float = 1e-4, clip: float = 8.0):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(self.eps, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1]).float()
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
        normed = (x - self.mean) / (self.var.sqrt() + 1e-3)
        return normed.clamp(-self.clip, self.clip)


class EthBadmintonActor(nn.Module):
    """Unified 18-DoF whole-body badminton actor with LayerNorm + decoupled Leg/Arm heads."""

    def __init__(
        self,
        obs_dim: int = ACTOR_OBS_DIM,
        act_dim: int = ACT_DIM,
        hidden_dims: tuple[int, ...] = (512, 256, 128),
        activation: str = "elu",
        use_layer_norm: bool = True,
        decoupled_leg_arm_heads: bool = True,
        use_tanh_action_bound: bool = True,
        state_dependent_std: bool = True,
        init_leg_noise_std: float = 0.35,
        init_arm_noise_std: float = 0.45,
        min_log_std: float = -3.2,
        max_log_std: float = 0.2,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.activation_name = str(activation)
        self.use_layer_norm = bool(use_layer_norm)
        self.decoupled_leg_arm_heads = bool(decoupled_leg_arm_heads)
        self.use_tanh_action_bound = bool(use_tanh_action_bound)
        self.state_dependent_std = bool(state_dependent_std)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)

        self.obs_norm = RunningObsNorm(self.obs_dim)
        self.trunk, trunk_out = _build_mlp_blocks(
            self.obs_dim, self.hidden_dims, self.activation_name, self.use_layer_norm
        )

        if self.decoupled_leg_arm_heads:
            head_h = trunk_out
            leg_pre, _ = _build_mlp_blocks(trunk_out, (head_h,), self.activation_name, self.use_layer_norm)
            arm_pre, _ = _build_mlp_blocks(trunk_out, (head_h,), self.activation_name, self.use_layer_norm)
            self.leg_head = nn.Sequential(*list(leg_pre), nn.Linear(head_h, 12))
            self.arm_head = nn.Sequential(*list(arm_pre), nn.Linear(head_h, self.act_dim - 12))
            self.mean_head = None
        else:
            self.leg_head = None
            self.arm_head = None
            self.mean_head = nn.Linear(trunk_out, self.act_dim)

        init_ls_vec = torch.tensor(
            [math.log(max(1e-3, init_leg_noise_std))] * 12
            + [math.log(max(1e-3, init_arm_noise_std))] * (self.act_dim - 12),
            dtype=torch.float32,
        )
        if self.state_dependent_std:
            self.log_std_head = nn.Linear(trunk_out, self.act_dim)
            self.log_std = None
        else:
            self.log_std_head = None
            self.log_std = nn.Parameter(init_ls_vec.clone())

        self._init_weights(init_ls_vec)

    def _init_weights(self, init_log_std_vec: torch.Tensor) -> None:
        for block in (self.trunk, self.leg_head, self.arm_head):
            if block is None:
                continue
            for m in block.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(m.bias)
        if self.decoupled_leg_arm_heads:
            assert self.leg_head is not None and self.arm_head is not None
            nn.init.orthogonal_(self.leg_head[-1].weight, gain=0.01)
            nn.init.zeros_(self.leg_head[-1].bias)
            nn.init.orthogonal_(self.arm_head[-1].weight, gain=0.01)
            nn.init.zeros_(self.arm_head[-1].bias)
        else:
            assert self.mean_head is not None
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)

        if self.log_std_head is not None:
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            with torch.no_grad():
                self.log_std_head.bias.copy_(init_log_std_vec)

    def _raw_from_trunk(self, h: torch.Tensor) -> torch.Tensor:
        if self.decoupled_leg_arm_heads:
            assert self.leg_head is not None and self.arm_head is not None
            return torch.cat((self.leg_head(h), self.arm_head(h)), dim=-1)
        assert self.mean_head is not None
        return self.mean_head(h)

    def _mean_from_trunk(self, h: torch.Tensor) -> torch.Tensor:
        raw = self._raw_from_trunk(h)
        return torch.tanh(raw) if self.use_tanh_action_bound else raw

    def forward_mean_logstd_raw(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(self.obs_norm(obs))
        raw = self._raw_from_trunk(h)
        mean = torch.tanh(raw) if self.use_tanh_action_bound else raw
        if self.log_std_head is not None:
            log_std = self.log_std_head(h).clamp(self.min_log_std, self.max_log_std)
        else:
            assert self.log_std is not None
            log_std = self.log_std.clamp(self.min_log_std, self.max_log_std).expand_as(mean)
        return mean, log_std, raw

    def forward_mean_logstd(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std, _raw = self.forward_mean_logstd_raw(obs)
        return mean, log_std

    def mean_action(self, obs: torch.Tensor) -> torch.Tensor:
        return self._mean_from_trunk(self.trunk(self.obs_norm(obs)))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mean_action(obs)

    def dist(self, obs: torch.Tensor) -> Normal:
        mean, log_std = self.forward_mean_logstd(obs)
        return Normal(mean, log_std.exp())


class PrivilegedValueCritic(nn.Module):
    """Asymmetric privileged reward critic V_R(s_priv) with LayerNorm + ELU."""

    def __init__(
        self,
        critic_obs_dim: int = CRITIC_OBS_DIM,
        hidden_dims: tuple[int, ...] = (512, 256, 128),
        activation: str = "elu",
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.obs_dim = int(critic_obs_dim)
        self.obs_norm = RunningObsNorm(self.obs_dim)
        trunk, out_d = _build_mlp_blocks(self.obs_dim, hidden_dims, activation, use_layer_norm)
        self.net = nn.Sequential(*list(trunk), nn.Linear(out_d, 1))
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)

    def forward(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.net(self.obs_norm(critic_obs)).squeeze(-1)


class PrivilegedCostCritics(nn.Module):
    """Multi-head privileged cost critics V_{C_k}(s_priv) >= 0 for N-P3O constraints."""

    def __init__(
        self,
        critic_obs_dim: int = CRITIC_OBS_DIM,
        num_costs: int = NUM_COSTS,
        hidden_dims: tuple[int, ...] = (512, 256, 128),
        activation: str = "elu",
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.obs_dim = int(critic_obs_dim)
        self.num_costs = int(num_costs)
        self.obs_norm = RunningObsNorm(self.obs_dim)
        trunk, out_d = _build_mlp_blocks(self.obs_dim, hidden_dims, activation, use_layer_norm)
        self.net = nn.Sequential(*list(trunk), nn.Linear(out_d, self.num_costs))
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.1)

    def forward(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.softplus(self.net(self.obs_norm(critic_obs)))


class NormalHitTransitionWorldModel(nn.Module):
    """SuperMimic-style 1-step transition & outcome world model (mirrors `CleanTransitionWorldModel`).

    Predicts from `(norm_actor_obs [104D], act18)`:
      - `delta_norm_obs` (104D): 1-step normalized causal state transition
      - `pred_reward` (1D): immediate step reward
      - `pred_aux` (2D): `[upright_gz (+1 upright), -ee_target_dist]`
    Also hosts a lightweight causal state value head `obs_value_head(norm_actor_obs)` trained
    on the same GAE returns so 1-step imagined rollouts can bootstrap `V(next_norm_obs)` cleanly!
    """

    def __init__(
        self,
        obs_dim: int = ACTOR_OBS_DIM,
        act_dim: int = ACT_DIM,
        hidden_dims: tuple[int, ...] = (384, 384),
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        trunk, out_d = _build_mlp_blocks(self.obs_dim + self.act_dim, hidden_dims, "silu", True)
        self.wm_net = nn.Sequential(*list(trunk), nn.Linear(out_d, self.obs_dim + 3))
        v_trunk, v_out = _build_mlp_blocks(self.obs_dim, (256, 128), "elu", True)
        self.obs_value_head = nn.Sequential(*list(v_trunk), nn.Linear(v_out, 1))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.wm_net[-1].weight, gain=0.1)
        nn.init.orthogonal_(self.obs_value_head[-1].weight, gain=1.0)

    def forward(
        self, norm_obs: torch.Tensor, act18: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.wm_net(torch.cat((norm_obs, act18), dim=-1))
        d_obs = out[:, : self.obs_dim]
        pred_r = out[:, self.obs_dim]
        pred_aux = out[:, self.obs_dim + 1 : self.obs_dim + 3]
        return d_obs, pred_r, pred_aux

    def obs_value(self, norm_obs: torch.Tensor) -> torch.Tensor:
        return self.obs_value_head(norm_obs).squeeze(-1)


class AsymmetricEthAgent(nn.Module):
    """Container bundling Unified Leg/Arm Actor, Privileged Reward Critic, and Privileged Cost Critics."""

    def __init__(
        self,
        actor_obs_dim: int = ACTOR_OBS_DIM,
        critic_obs_dim: int = CRITIC_OBS_DIM,
        act_dim: int = ACT_DIM,
        num_costs: int = NUM_COSTS,
        actor_hidden_dims: tuple[int, ...] = (512, 256, 128),
        critic_hidden_dims: tuple[int, ...] = (512, 256, 128),
        activation: str = "elu",
        use_layer_norm: bool = True,
        decoupled_leg_arm_heads: bool = True,
        use_tanh_action_bound: bool = True,
        state_dependent_std: bool = True,
        init_leg_noise_std: float = 0.35,
        init_arm_noise_std: float = 0.45,
        min_log_std: float = -3.2,
        max_log_std: float = 0.2,
    ):
        super().__init__()
        self.actor = EthBadmintonActor(
            obs_dim=actor_obs_dim,
            act_dim=act_dim,
            hidden_dims=actor_hidden_dims,
            activation=activation,
            use_layer_norm=use_layer_norm,
            decoupled_leg_arm_heads=decoupled_leg_arm_heads,
            use_tanh_action_bound=use_tanh_action_bound,
            state_dependent_std=state_dependent_std,
            init_leg_noise_std=init_leg_noise_std,
            init_arm_noise_std=init_arm_noise_std,
            min_log_std=min_log_std,
            max_log_std=max_log_std,
        )
        self.critic = PrivilegedValueCritic(
            critic_obs_dim=critic_obs_dim,
            hidden_dims=critic_hidden_dims,
            activation=activation,
            use_layer_norm=use_layer_norm,
        )
        self.cost_critics = PrivilegedCostCritics(
            critic_obs_dim=critic_obs_dim,
            num_costs=num_costs,
            hidden_dims=critic_hidden_dims,
            activation=activation,
            use_layer_norm=use_layer_norm,
        )

    @torch.no_grad()
    def update_normalizers(self, actor_obs: torch.Tensor, critic_obs: torch.Tensor) -> None:
        self.actor.obs_norm.update(actor_obs)
        self.critic.obs_norm.update(critic_obs)
        self.cost_critics.obs_norm.update(critic_obs)

    @torch.no_grad()
    def act_and_evaluate(
        self, actor_obs: torch.Tensor, critic_obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.actor.forward_mean_logstd(actor_obs)
        std = log_std.exp()
        dist = Normal(mean, std)
        act = dist.sample()
        logp = dist.log_prob(act).sum(dim=-1)
        val = self.critic(critic_obs)
        cost_val = self.cost_critics(critic_obs)
        return act, logp, mean, std, val, cost_val


def _pack_sequential_to_dict(seq: nn.Sequential, prefix: str, payload: dict[str, Any]) -> int:
    """Serialize Linear (+ optional LayerNorm) blocks inside an nn.Sequential into NumPy arrays."""
    idx = 0
    mods = list(seq)
    i = 0
    while i < len(mods):
        m = mods[i]
        if isinstance(m, nn.Linear):
            payload[f"{prefix}_w{idx}"] = m.weight.detach().cpu().numpy().astype(np.float32)
            payload[f"{prefix}_b{idx}"] = m.bias.detach().cpu().numpy().astype(np.float32)
            if i + 1 < len(mods) and isinstance(mods[i + 1], nn.LayerNorm):
                ln = mods[i + 1]
                payload[f"{prefix}_ln_w{idx}"] = ln.weight.detach().cpu().numpy().astype(np.float32)
                payload[f"{prefix}_ln_b{idx}"] = ln.bias.detach().cpu().numpy().astype(np.float32)
                payload[f"{prefix}_ln_eps{idx}"] = np.float32(ln.eps)
                payload[f"{prefix}_has_ln{idx}"] = np.int64(1)
                i += 1
            else:
                payload[f"{prefix}_has_ln{idx}"] = np.int64(0)
            idx += 1
        i += 1
    payload[f"{prefix}_num_layers"] = np.int64(idx)
    return idx


def export_actor_numpy(
    actor: EthBadmintonActor,
    npz_path: Path,
    *,
    leg_action_scale_rad: float,
    arm_action_scale_rad: float,
    action_clip: float,
    control_dt_s: float,
    default_q18: np.ndarray | list[float],
    source_ckpt_path: Path | None = None,
) -> Path:
    """Export deterministic actor (incl. LayerNorm, decoupled heads & tanh) to pure-NumPy `.npz`."""
    npz_path = Path(npz_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": "eth-normal-hit-mocap-numpy-v2",
        "obs_dim": np.int64(actor.obs_dim),
        "act_dim": np.int64(actor.act_dim),
        "activation": actor.activation_name,
        "decoupled_leg_arm_heads": np.int64(1 if actor.decoupled_leg_arm_heads else 0),
        "use_tanh_action_bound": np.int64(1 if actor.use_tanh_action_bound else 0),
        "leg_action_scale_rad": np.float64(leg_action_scale_rad),
        "arm_action_scale_rad": np.float64(arm_action_scale_rad),
        "action_clip": np.float64(action_clip),
        "control_dt_s": np.float64(control_dt_s),
        "default_q18": np.asarray(default_q18, dtype=np.float32).reshape(18),
        "obs_mean": actor.obs_norm.mean.detach().cpu().numpy().astype(np.float32),
        "obs_var": actor.obs_norm.var.detach().cpu().numpy().astype(np.float32),
        "obs_clip": np.float32(actor.obs_norm.clip),
    }
    if source_ckpt_path is not None and Path(source_ckpt_path).exists():
        payload["source_pt"] = str(Path(source_ckpt_path).resolve())
        payload["source_sha256"] = hashlib.sha256(Path(source_ckpt_path).read_bytes()).hexdigest()

    _pack_sequential_to_dict(actor.trunk, "trunk", payload)
    if actor.decoupled_leg_arm_heads:
        assert actor.leg_head is not None and actor.arm_head is not None
        _pack_sequential_to_dict(actor.leg_head, "leg", payload)
        _pack_sequential_to_dict(actor.arm_head, "arm", payload)
    else:
        assert actor.mean_head is not None
        payload["mean_w0"] = actor.mean_head.weight.detach().cpu().numpy().astype(np.float32)
        payload["mean_b0"] = actor.mean_head.bias.detach().cpu().numpy().astype(np.float32)

    np.savez(npz_path, **payload)
    return npz_path


class NumpyEthNormalHitPolicy:
    """Pure-NumPy deterministic 100 Hz inference engine matching `EthBadmintonActor.mean_action`."""

    def __init__(self, npz_path: Path):
        self._data = np.load(Path(npz_path), allow_pickle=False)
        d = self._data
        self.schema = str(d["schema"])
        self.obs_dim = int(d["obs_dim"])
        self.act_dim = int(d["act_dim"])
        self.activation = str(d["activation"]).lower()
        self.decoupled_leg_arm_heads = bool(int(d["decoupled_leg_arm_heads"]))
        self.use_tanh_action_bound = bool(int(d["use_tanh_action_bound"]))
        self.leg_action_scale_rad = float(d["leg_action_scale_rad"])
        self.arm_action_scale_rad = float(d["arm_action_scale_rad"])
        self.action_clip = float(d["action_clip"])
        self.control_dt_s = float(d["control_dt_s"])
        self.default_q18 = d["default_q18"].astype(np.float32)
        self.obs_mean = d["obs_mean"].astype(np.float32)
        self.obs_inv_std = (1.0 / (np.sqrt(d["obs_var"].astype(np.float32)) + 1e-3)).astype(np.float32)
        self.obs_clip = float(d["obs_clip"])

        self.trunk_blocks = self._load_blocks("trunk")
        if self.decoupled_leg_arm_heads:
            self.leg_blocks = self._load_blocks("leg")
            self.arm_blocks = self._load_blocks("arm")
            self.mean_w = None
            self.mean_b = None
        else:
            self.leg_blocks = None
            self.arm_blocks = None
            self.mean_w = d["mean_w0"].astype(np.float32)
            self.mean_b = d["mean_b0"].astype(np.float32)

    def _load_blocks(self, prefix: str) -> list[dict[str, Any]]:
        d = self._data
        n = int(d[f"{prefix}_num_layers"])
        blocks = []
        for i in range(n):
            b: dict[str, Any] = {
                "w": d[f"{prefix}_w{i}"].astype(np.float32),
                "b": d[f"{prefix}_b{i}"].astype(np.float32),
                "has_ln": bool(int(d[f"{prefix}_has_ln{i}"])),
            }
            if b["has_ln"]:
                b["ln_w"] = d[f"{prefix}_ln_w{i}"].astype(np.float32)
                b["ln_b"] = d[f"{prefix}_ln_b{i}"].astype(np.float32)
                b["ln_eps"] = float(d[f"{prefix}_ln_eps{i}"])
            blocks.append(b)
        return blocks

    def _act_fn(self, x: np.ndarray) -> np.ndarray:
        if self.activation == "elu":
            return np.where(x > 0.0, x, np.expm1(np.clip(x, -40.0, 0.0)))
        if self.activation == "relu":
            return np.maximum(x, 0.0)
        if self.activation == "tanh":
            return np.tanh(x)
        if self.activation == "silu":
            return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
        raise ValueError(f"Unsupported activation {self.activation!r}")

    def _run_blocks(self, x: np.ndarray, blocks: list[dict[str, Any]], activate_last: bool) -> np.ndarray:
        h = x
        for i, blk in enumerate(blocks):
            h = h @ blk["w"].T + blk["b"]
            if blk["has_ln"]:
                mu = h.mean(axis=-1, keepdims=True)
                var = ((h - mu) ** 2).mean(axis=-1, keepdims=True)
                h = (h - mu) / np.sqrt(var + blk["ln_eps"]) * blk["ln_w"] + blk["ln_b"]
            if activate_last or i < len(blocks) - 1:
                h = self._act_fn(h)
        return h

    def act(self, actor_obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(actor_obs, dtype=np.float32)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[None, :]
        h = np.clip((arr - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)
        h = self._run_blocks(h, self.trunk_blocks, activate_last=True)
        if self.decoupled_leg_arm_heads:
            assert self.leg_blocks is not None and self.arm_blocks is not None
            leg = self._run_blocks(h, self.leg_blocks, activate_last=False)
            arm = self._run_blocks(h, self.arm_blocks, activate_last=False)
            raw = np.concatenate((leg, arm), axis=-1)
        else:
            assert self.mean_w is not None and self.mean_b is not None
            raw = h @ self.mean_w.T + self.mean_b
        out = np.tanh(raw) if self.use_tanh_action_bound else raw
        return out[0] if squeeze else out

    def joint_targets(self, actor_obs: np.ndarray) -> np.ndarray:
        raw = np.clip(self.act(actor_obs), -self.action_clip, self.action_clip)
        scales = np.concatenate(
            (np.full(12, self.leg_action_scale_rad, dtype=np.float32), np.full(6, self.arm_action_scale_rad, dtype=np.float32))
        )
        return self.default_q18 + scales * raw
