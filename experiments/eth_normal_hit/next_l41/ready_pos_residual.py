"""P0-4 Active Post-Hit `ready_pos_xy` Repositioning via Zero-Regression Gated Residual Leg Head.

Implements `01_MASTER_PLAN.md` §6.2 Option 2:
  - Keeps the 104D hitting core (`R8` guarded champion) 100% FROZEN -> BIT-FOR-BIT ZERO REGRESSION
    during active ball approach & swing (`gate == 0.0` for `t_to_hit in [-0.15 s, +1.05 s]`).
  - During post-hit recovery / idle / far pre-ball intervals (`not target_valid` or `t_to_hit < -0.25 s`
    or `t_to_hit > 1.20 s`), smoothly ramps `gate -> 1.0` and applies a compact body-frame residual
    leg policy `delta_leg = ReadyPosResidualHead(proprio_45, rel_ready_xy_b, dist_ready)` steering
    the quadruped cleanly to ANY tactical `ready_pos_xy` (`center_ready=(0.42,0)`,
    `left_cover=(0.50,+0.58)`, `right_cover=(0.50,-0.58)`) while settling into planted 4-foot `S_hub`
    upon arrival, all under the identical 1 kHz `DualGuardModule` (`<=8.5 A` arm, `<=42 A` leg).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn


RESIDUAL_OBS_DIM = 48  # 3(v_b)+3(w_b)+3(g_b)+12(q_leg)+12(qd_leg)+12(prev_leg)+2(rel_ready_b)+1(dist)


def compute_reposition_gate_torch(
    target_valid: torch.Tensor,
    time_to_hit_s: torch.Tensor,
    *,
    post_hit_start_s: float = -0.15,
    post_hit_full_s: float = -0.25,
    pre_hit_full_s: float = 1.25,
    pre_hit_off_s: float = 1.05,
) -> torch.Tensor:
    """Compute smooth `[0, 1]` repositioning gate (strictly 0.0 throughout active approach/swing)."""
    tv = target_valid > 0.5
    # Post-hit ramp: 0 at -0.15 s -> 1 at -0.25 s
    post_g = ((float(post_hit_start_s) - time_to_hit_s) / max(1e-3, float(post_hit_start_s - post_hit_full_s))).clamp(0.0, 1.0)
    # Long pre-hit ramp: 0 at 1.05 s -> 1 at 1.25 s
    pre_g = ((time_to_hit_s - float(pre_hit_off_s)) / max(1e-3, float(pre_hit_full_s - pre_hit_off_s))).clamp(0.0, 1.0)
    active_g = torch.maximum(post_g, pre_g)
    return torch.where(tv, active_g, torch.ones_like(active_g))


def compute_reposition_gate_np(
    target_valid: bool,
    time_to_hit_s: float,
    *,
    post_hit_start_s: float = -0.15,
    post_hit_full_s: float = -0.25,
    pre_hit_full_s: float = 1.25,
    pre_hit_off_s: float = 1.05,
) -> float:
    if not target_valid:
        return 1.0
    post_g = max(0.0, min(1.0, (post_hit_start_s - time_to_hit_s) / max(1e-3, post_hit_start_s - post_hit_full_s)))
    pre_g = max(0.0, min(1.0, (time_to_hit_s - pre_hit_off_s) / max(1e-3, pre_hit_full_s - pre_hit_off_s)))
    return max(post_g, pre_g)


def build_residual_obs_from_actor_obs_torch(
    obs104: torch.Tensor,
    base_pos_xy: torch.Tensor,
    base_yaw: torch.Tensor,
    ready_pos_xy: torch.Tensor,
) -> torch.Tensor:
    """Extract 45D leg proprio from `obs104` + body-frame `rel_ready_xy_b` (2D) + `dist` (1D) -> `(N, 48)`.

    Exact `obs104` layout (`eth_normal_hit_env.py:420-428`):
      [0:3]   base_lin_vel_b (3)
      [3:6]   base_ang_vel_b (3)
      [6:9]   projected_gravity_b (3)
      [9:11]  heading_xy (2)
      [11:13] base_pos_court_xy (2)
      [13:25] q_leg - default_q_leg (12)
      [31:43] qd_leg (12)
      [49:61] prev_act_leg (12)
    """
    dx = ready_pos_xy[:, 0] - base_pos_xy[:, 0]
    dy = ready_pos_xy[:, 1] - base_pos_xy[:, 1]
    cy = torch.cos(base_yaw)
    sy = torch.sin(base_yaw)
    rel_x_b = (cy * dx + sy * dy).clamp(-2.0, 2.0)
    rel_y_b = (-sy * dx + cy * dy).clamp(-2.0, 2.0)
    dist = torch.hypot(dx, dy).clamp(0.0, 2.5).unsqueeze(-1)
    return torch.cat(
        (
            obs104[:, 0:9],
            obs104[:, 13:25],
            obs104[:, 31:43],
            obs104[:, 49:61],
            rel_x_b.unsqueeze(-1),
            rel_y_b.unsqueeze(-1),
            dist,
        ),
        dim=-1,
    )


class ReadyPosResidualHead(nn.Module):
    """Lightweight zero-initialized gated residual leg head `(48 -> 128 -> 128 -> 12)`."""

    def __init__(self, hidden_dim: int = 128, max_delta_act: float = 0.85, init_std: float = 0.16):
        super().__init__()
        self.max_delta_act = float(max_delta_act)
        self.net = nn.Sequential(
            nn.Linear(RESIDUAL_OBS_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
        )
        self.out = nn.Linear(hidden_dim, 12)
        # Zero-init output layer so iter-0 matches frozen 104D hitting policy identically!
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.log_std = nn.Parameter(torch.full((12,), math.log(max(0.04, float(init_std)))))

    def mean_delta(self, res_obs48: torch.Tensor) -> torch.Tensor:
        h = self.net(res_obs48)
        return self.max_delta_act * torch.tanh(self.out(h))

    def act_and_logp(self, res_obs48: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = self.mean_delta(res_obs48)
        std = self.log_std.clamp(math.log(0.03), math.log(0.50)).exp().unsqueeze(0).expand_as(mu)
        if deterministic:
            return mu, torch.zeros(mu.shape[0], device=mu.device), mu
        dist = torch.distributions.Normal(mu, std)
        sample = dist.sample().clamp(-self.max_delta_act, self.max_delta_act)
        logp = dist.log_prob(sample).sum(dim=-1)
        return sample, logp, mu

    def evaluate_logp_entropy(self, res_obs48: torch.Tensor, delta_act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu = self.mean_delta(res_obs48)
        std = self.log_std.clamp(math.log(0.03), math.log(0.50)).exp().unsqueeze(0).expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        return dist.log_prob(delta_act).sum(dim=-1), dist.entropy().sum(dim=-1)


class ReadyPosValueNet(nn.Module):
    """Lightweight critic `(48 -> 128 -> 128 -> 1)` for PPO training of `ReadyPosResidualHead`."""

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(RESIDUAL_OBS_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, res_obs48: torch.Tensor) -> torch.Tensor:
        return self.net(res_obs48).squeeze(-1)


class GatedReadyPosActor(nn.Module):
    """Drop-in wrapper combining a FROZEN 104D hitting actor with `ReadyPosResidualHead`."""

    def __init__(self, base_actor: nn.Module, residual_head: ReadyPosResidualHead):
        super().__init__()
        self.base_actor = base_actor
        self.residual_head = residual_head
        for p in self.base_actor.parameters():
            p.requires_grad_(False)
        self.base_actor.eval()

    @torch.no_grad()
    def act_deterministic(
        self,
        obs104: torch.Tensor,
        base_pos_xy: torch.Tensor,
        base_yaw: torch.Tensor,
        ready_pos_xy: torch.Tensor,
        target_valid: torch.Tensor | None = None,
        time_to_hit_s: torch.Tensor | None = None,
    ) -> torch.Tensor:
        base_act18 = self.base_actor.mean_action(obs104) if hasattr(self.base_actor, "mean_action") else self.base_actor.act_deterministic(obs104)
        tv = obs104[:, 103] if target_valid is None else target_valid
        t_rem = obs104[:, 102] if time_to_hit_s is None else time_to_hit_s
        gate = compute_reposition_gate_torch(tv, t_rem)
        if not bool((gate > 1e-6).any()):
            return base_act18
        res_obs = build_residual_obs_from_actor_obs_torch(obs104, base_pos_xy, base_yaw, ready_pos_xy)
        delta_leg = self.residual_head.mean_delta(res_obs)
        out = base_act18.clone()
        out[:, :12] = (out[:, :12] + gate.unsqueeze(-1) * delta_leg).clamp(-1.0, 1.0)
        return out

    def save_residual_checkpoint(self, path: str, *, base_checkpoint_path: str, metrics: dict[str, Any] | None = None) -> None:
        torch.save(
            {
                "schema": "eth-normal-hit-ready-pos-residual-v1",
                "base_checkpoint_path": str(base_checkpoint_path),
                "residual_state_dict": self.residual_head.state_dict(),
                "max_delta_act": self.residual_head.max_delta_act,
                "metrics": metrics or {},
            },
            path,
        )

    @classmethod
    def load_residual_head(cls, path: str, device: str | torch.device = "cpu") -> ReadyPosResidualHead:
        d = torch.load(path, map_location=device, weights_only=False)
        head = ReadyPosResidualHead(max_delta_act=float(d.get("max_delta_act", 0.85))).to(device)
        head.load_state_dict(d["residual_state_dict"], strict=True)
        head.eval()
        return head


class VirtualWaypointReadyPosController:
    """Zero-shot, zero-regression P0-4 active `ready_pos_xy` repositioning via frozen 104D R8 policy.

    Exploits the fact that the frozen 104D R8 policy is ALREADY a 2.2 m/s omnidirectional court
    runner that positions the robot base at `(cmd_x - 0.28, cmd_y)` and plants all 4 feet when
    `target_valid == 0`:
      - Inside active ball window (`target_valid == 1` and `t_to_hit in [-0.18, +1.05]`):
        returns the frozen 104D R8 action BIT-FOR-BIT UNCHANGED (zero hitting regression!).
      - Post-hit / idle (`gate == 1.0`): if `dist(base_xy, ready_pos_xy) > arrive_radius_m`,
        feeds a virtual waypoint `p_virt = (ready_x + standoff_x_m, ready_y, 1.10)` with calm
        `t_rem in [0.45, 0.95] s` (well outside arm-whip window) into the frozen 104D actor's
        leg head while holding the arm cleanly at neutral ready pose (`act[12:18] = 0`).
      - Once `dist <= arrive_radius_m` (with hysteresis), sets `target_valid = 0` so R8 immediately
        plants all 4 feet into `S_hub`!
    """

    def __init__(
        self,
        *,
        standoff_x_m: float = 0.28,
        arrive_radius_m: float = 0.12,
        leave_radius_m: float = 0.20,
        post_hit_start_s: float = -0.22,
        max_step_carrot_m: float = 0.65,
    ):
        self.standoff_x_m = float(standoff_x_m)
        self.arrive_radius_m = float(arrive_radius_m)
        self.leave_radius_m = float(leave_radius_m)
        self.post_hit_start_s = float(post_hit_start_s)
        self.max_step_carrot_m = float(max_step_carrot_m)
        self._arrived_mask: torch.Tensor | None = None
        self._arm_prev: torch.Tensor | None = None

    def reset(self) -> None:
        self._arrived_mask = None
        self._arm_prev = None

    @staticmethod
    def _quat_inv_rot_torch(q_wxyz: torch.Tensor, v_w: torch.Tensor) -> torch.Tensor:
        w = q_wxyz[:, 0:1]
        xyz = -q_wxyz[:, 1:4]
        t = 2.0 * torch.linalg.cross(xyz, v_w, dim=-1)
        return v_w + w * t + torch.linalg.cross(xyz, t, dim=-1)

    @torch.no_grad()
    def act_batch(
        self,
        base_actor: nn.Module,
        obs104: torch.Tensor,
        *,
        base_pos_w: torch.Tensor,
        base_quat_wxyz: torch.Tensor,
        ee_pos_w: torch.Tensor,
        ready_pos_xy: torch.Tensor,
        allow_reposition_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return `(N, 18)` action with BIT-FOR-BIT zero regression during active hitting."""
        n = obs104.shape[0]
        dev = obs104.device
        if self._arrived_mask is None or self._arrived_mask.shape[0] != n or self._arrived_mask.device != dev:
            self._arrived_mask = torch.zeros(n, dtype=torch.bool, device=dev)
        if self._arm_prev is None or self._arm_prev.shape[0] != n or self._arm_prev.device != dev:
            self._arm_prev = torch.zeros((n, 6), dtype=torch.float32, device=dev)

        tv = obs104[:, 103] > 0.5
        t_rem = obs104[:, 102]
        # NEVER activate before a ball is hit! Strictly post-hit (`t_rem < -0.22`) or explicitly idle (`~tv` & allowed)
        reposition_active = (~tv) | (t_rem < self.post_hit_start_s)
        if allow_reposition_mask is not None:
            reposition_active = reposition_active & allow_reposition_mask

        act_base = base_actor.mean_action(obs104) if hasattr(base_actor, "mean_action") else base_actor.act_deterministic(obs104)
        if not bool(reposition_active.any()):
            self._arrived_mask.zero_()
            self._arm_prev.copy_(act_base[:, 12:])
            return act_base

        d_xy = ready_pos_xy - base_pos_w[:, :2]
        dist = torch.hypot(d_xy[:, 0], d_xy[:, 1])
        self._arrived_mask = torch.where(
            reposition_active,
            (self._arrived_mask & (dist <= self.leave_radius_m)) | (dist <= self.arrive_radius_m),
            torch.zeros_like(self._arrived_mask),
        )
        need_move = reposition_active & (~self._arrived_mask)
        need_plant = reposition_active & self._arrived_mask

        obs_mod = obs104.clone()
        if bool(need_move.any()):
            # Smooth carrot clamped to `max_step_carrot_m` ahead of current base -> calm, zero-fall jog!
            scale = (self.max_step_carrot_m / dist.clamp_min(1e-4)).clamp_max(1.0)
            carrot_xy = base_pos_w[:, :2] + d_xy * scale.unsqueeze(-1)
            p_virt = torch.stack(
                (carrot_xy[:, 0] + self.standoff_x_m, carrot_xy[:, 1], torch.full_like(carrot_xy[:, 0], 1.10)),
                dim=-1,
            )
            rel_cmd_b = self._quat_inv_rot_torch(base_quat_wxyz, p_virt - ee_pos_w)
            n_virt_w = torch.tensor([[0.85, 0.0, 0.5268]], dtype=torch.float32, device=dev).expand(n, 3)
            n_virt_b = self._quat_inv_rot_torch(base_quat_wxyz, n_virt_w)
            # Calm fixed `t_virt = 0.85 s` so legs jog smoothly at ~0.75 m/s without lateral roll-over!
            t_virt = torch.full((n,), 0.85, dtype=torch.float32, device=dev)
            obs_mod[need_move, 80:93] = 0.0
            obs_mod[need_move, 93:96] = rel_cmd_b[need_move]
            obs_mod[need_move, 96:99] = n_virt_b[need_move]
            obs_mod[need_move, 99:102] = 0.0
            obs_mod[need_move, 102] = t_virt[need_move]
            obs_mod[need_move, 103] = 1.0

        if bool(need_plant.any()):
            obs_mod[need_plant, 80:104] = 0.0

        act_mod = base_actor.mean_action(obs_mod) if hasattr(base_actor, "mean_action") else base_actor.act_deterministic(obs_mod)
        # Smooth 100 ms exponential arm return to neutral ready pose (`0.0`) -> zero recoil whip!
        arm_smooth = 0.88 * self._arm_prev
        act_mod_calm = act_mod.clone()
        act_mod_calm[:, 12:] = arm_smooth
        out = torch.where(reposition_active.unsqueeze(-1), act_mod_calm, act_base)
        self._arm_prev.copy_(out[:, 12:])
        return out


class LocoReadyPosController:
    """Zero-regression P0-4 active `ready_pos_xy` repositioning powered by calibrated `loco_v4_sprint_champion.pt`.

    - Active hit window (`allow_reposition_mask == False` or `t_rem >= post_hit_start_s`):
      returns frozen 104D R8 hitting action BIT-FOR-BIT UNCHANGED (`0.0%` hitting regression!).
    - Post-hit / idle: smoothly delegates legs to `BasicLocomotionPolicy` (`loco_v4_sprint_champion.pt`,
      already calibrated on `Go2_Piper_measured_calibrated.usda` 21.470 kg!) with smooth arm return
      to badminton-ready neutral pose (`default_q18[12:]`), zero micro-stepping, and 1 kHz DualGuard!
    """

    def __init__(
        self,
        num_envs: int,
        device: torch.device,
        *,
        post_hit_start_s: float = -0.22,
        loco_ckpt: str = "/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/loco_v4_sprint_champion.pt",
        exec_root: str = "/home/autodrive/LZQW/unitree_smash",
    ):
        from pathlib import Path
        from eth_normal_hit.next_l41.real_jump_adapter import ensure_allowed_jump_paths
        ensure_allowed_jump_paths()
        from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz

        self._yaw_fn = yaw_from_quat_wxyz
        self.num_envs = int(num_envs)
        self.device = device
        self.post_hit_start_s = float(post_hit_start_s)
        loco_cfg = BasicLocomotionConfig(
            kp_x=3.40, kd_x=0.20, vx_max_fwd=1.50, vx_max_bwd=1.15,
            kp_y=3.60, kd_y=0.20, vy_max=1.15, ki_xy=1.80, i_max_mps=0.20, i_radius_m=0.22,
            kp_yaw=2.80, kd_yaw=0.22, wz_max=0.95, deadband_pos_m=0.02, deadband_yaw_rad=0.03,
            ramp_delay_s=0.00, ramp_duration_s=0.05, walk_actor_gain=1.15,
            arm_prepose_mode="neutral", settle_ticks=999999, settle_leg_blend_alpha=0.0,
        )
        self.loco = BasicLocomotionPolicy(
            self.num_envs, self.device, cfg=loco_cfg, locomotion_checkpoint=Path(loco_ckpt),
            manifest_path=Path(exec_root) / "configs/g07_go2_walk_transfer.json",
            execution_root=Path(exec_root),
        )
        self._arm_prev = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=device)
        self._pub69 = torch.zeros((self.num_envs, 69), dtype=torch.float32, device=device)
        self._zero_yaw = torch.zeros(self.num_envs, dtype=torch.float32, device=device)
        self._arrived = torch.zeros(self.num_envs, dtype=torch.bool, device=device)

    def reset(self) -> None:
        self.loco.reset()
        self._arm_prev.zero_()
        self._arrived.zero_()

    @torch.no_grad()
    def act_batch(
        self,
        base_actor: nn.Module,
        obs104: torch.Tensor,
        *,
        base_pos_w: torch.Tensor,
        base_quat_wxyz: torch.Tensor,
        ready_pos_xy: torch.Tensor,
        default_q18: torch.Tensor,
        limits18: torch.Tensor,
        allow_reposition_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(act18_eth, reposition_active_mask)` with bit-for-bit zero hitting regression."""
        tv = obs104[:, 103] > 0.5
        t_rem = obs104[:, 102]
        reposition_active = (~tv) | (t_rem < self.post_hit_start_s)
        if allow_reposition_mask is not None:
            reposition_active = reposition_active & allow_reposition_mask

        act_base = base_actor.mean_action(obs104) if hasattr(base_actor, "mean_action") else base_actor.act_deterministic(obs104)
        if not bool(reposition_active.any()):
            self._arrived.zero_()
            self._arm_prev.copy_(act_base[:, 12:])
            return act_base, reposition_active

        dist = torch.hypot(ready_pos_xy[:, 0] - base_pos_w[:, 0], ready_pos_xy[:, 1] - base_pos_w[:, 1])
        self._arrived = torch.where(
            reposition_active,
            (self._arrived & (dist <= 0.20)) | (dist <= 0.13),
            torch.zeros_like(self._arrived),
        )
        walk_mask = reposition_active & (~self._arrived)
        plant_mask = reposition_active & self._arrived

        # Assemble exact 69D `public_obs` frame expected by `BasicLocomotionPolicy`
        self._pub69.zero_()
        self._pub69[:, 0:9] = obs104[:, 0:9]
        self._pub69[:, 9:27] = obs104[:, 13:31]
        self._pub69[:, 27:39] = obs104[:, 31:43]
        self._pub69[:, 57:61] = obs104[:, 67:71]

        yaw_now = self._yaw_fn(base_quat_wxyz)
        m_act_sm, _ = self.loco.act(
            public_obs=self._pub69,
            root_xy=base_pos_w[:, :2],
            root_yaw=yaw_now,
            target_xy=ready_pos_xy,
            target_yaw=self._zero_yaw,
            default_joint_pos=default_q18,
            joint_limits=limits18,
            active_mask=walk_mask,
        )
        q_des_leg = limits18[:12, 0] + 0.5 * (m_act_sm[:, :12].clamp(-1.0, 1.0) + 1.0) * (limits18[:12, 1] - limits18[:12, 0])
        act_leg_walk = ((q_des_leg - default_q18[:12]) / 0.75).clamp(-1.0, 1.0)

        # Once arrived at `ready_pos_xy` (`<= 0.13 m`), hand back to R8 idle stance to plant all 4 feet in `S_hub`!
        if bool(plant_mask.any()):
            obs_idle = obs104.clone()
            obs_idle[plant_mask, 80:104] = 0.0
            act_plant = base_actor.mean_action(obs_idle) if hasattr(base_actor, "mean_action") else base_actor.act_deterministic(obs_idle)
            act_leg_rep = torch.where(plant_mask.unsqueeze(-1), act_plant[:, :12], act_leg_walk)
        else:
            act_leg_rep = act_leg_walk

        arm_smooth = 0.88 * self._arm_prev
        act_loco = torch.cat((act_leg_rep, arm_smooth), dim=-1)
        out = torch.where(reposition_active.unsqueeze(-1), act_loco, act_base)
        self._arm_prev.copy_(out[:, 12:])
        return out, reposition_active
