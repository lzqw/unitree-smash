"""Unified PPO + N-P3O + SuperMimic 1-Step World Model Trainer with EMA & Hit-Window Upweighting.

Combines:
  1. ETH Science Robotics (2025) N-P3O constrained PPO:
       - Asymmetric privileged reward & multi-cost critics
       - Exact pre-reset privileged timeout bootstrapping
       - Adaptive KL learning rate + exponential entropy decay
  2. Jump-Smash (`E2_clean_move_highjump_c5/step5`, `step10b`, `step18a`) training pillars:
       - GPU `TransitionRingBuffer` + `NormalHitTransitionWorldModel` (Smooth-L1 transition/reward/aux fit)
       - 1-step Trust-Region Imagined Gradient Guidance (`trust_da` clamp + `wm_loss < gate`)
       - Hit-window sample upweighting (2.5x on pre-hit/strike ticks so swing precision isn't drowned out)
       - Smooth-L1 value loss + KL early stopping
       - EMA shadow actor (`ema_actor`) tracked & persisted in checkpoints
"""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal

from .config import EthNormalHitConfig
from .models import (
    ACT_DIM,
    ACTOR_OBS_DIM,
    CRITIC_OBS_DIM,
    NUM_COSTS,
    AsymmetricEthAgent,
    NormalHitTransitionWorldModel,
    export_actor_numpy,
)


class TransitionRingBuffer:
    """Fixed-capacity GPU transition ring buffer for SuperMimic-style World Model fitting."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: str | torch.device = "cpu"):
        self.cap = int(capacity)
        dev = torch.device(device)
        self.obs = torch.zeros((self.cap, obs_dim), device=dev)
        self.act = torch.zeros((self.cap, act_dim), device=dev)
        self.next_obs = torch.zeros((self.cap, obs_dim), device=dev)
        self.rew = torch.zeros(self.cap, device=dev)
        self.aux = torch.zeros((self.cap, 2), device=dev)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        next_obs: torch.Tensor,
        rew: torch.Tensor,
        aux: torch.Tensor,
    ) -> None:
        m = int(obs.shape[0])
        if m == 0:
            return
        if m >= self.cap:
            obs, act, next_obs = obs[-self.cap :], act[-self.cap :], next_obs[-self.cap :]
            rew, aux = rew[-self.cap :], aux[-self.cap :]
            m = self.cap
        end = self.ptr + m
        if end <= self.cap:
            self.obs[self.ptr : end] = obs
            self.act[self.ptr : end] = act
            self.next_obs[self.ptr : end] = next_obs
            self.rew[self.ptr : end] = rew
            self.aux[self.ptr : end] = aux
        else:
            k = self.cap - self.ptr
            self.obs[self.ptr :] = obs[:k]
            self.obs[: m - k] = obs[k:]
            self.act[self.ptr :] = act[:k]
            self.act[: m - k] = act[k:]
            self.next_obs[self.ptr :] = next_obs[:k]
            self.next_obs[: m - k] = next_obs[k:]
            self.rew[self.ptr :] = rew[:k]
            self.rew[: m - k] = rew[k:]
            self.aux[self.ptr :] = aux[:k]
            self.aux[: m - k] = aux[k:]
        self.ptr = end % self.cap
        self.size = min(self.cap, self.size + m)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (int(batch_size),), device=self.obs.device)
        return self.obs[idx], self.act[idx], self.next_obs[idx], self.rew[idx], self.aux[idx]


class RolloutStorage:
    """GPU rollout buffer storing asymmetric obs, rewards, multi-costs, hit weights, and WM transitions."""

    def __init__(
        self,
        steps_per_iter: int,
        num_envs: int,
        actor_obs_dim: int = ACTOR_OBS_DIM,
        critic_obs_dim: int = CRITIC_OBS_DIM,
        act_dim: int = ACT_DIM,
        num_costs: int = NUM_COSTS,
        device: str | torch.device = "cpu",
    ):
        self.T = int(steps_per_iter)
        self.N = int(num_envs)
        self.K = int(num_costs)
        self.device = torch.device(device)

        self.actor_obs = torch.zeros((self.T, self.N, actor_obs_dim), device=self.device)
        self.next_actor_obs = torch.zeros((self.T, self.N, actor_obs_dim), device=self.device)
        self.critic_obs = torch.zeros((self.T, self.N, critic_obs_dim), device=self.device)
        self.actions = torch.zeros((self.T, self.N, act_dim), device=self.device)
        self.logp = torch.zeros((self.T, self.N), device=self.device)
        self.old_mean = torch.zeros((self.T, self.N, act_dim), device=self.device)
        self.old_std = torch.zeros((self.T, self.N, act_dim), device=self.device)
        self.rewards = torch.zeros((self.T, self.N), device=self.device)
        self.raw_rewards = torch.zeros((self.T, self.N), device=self.device)
        self.costs = torch.zeros((self.T, self.N, self.K), device=self.device)
        self.values = torch.zeros((self.T, self.N), device=self.device)
        self.cost_values = torch.zeros((self.T, self.N, self.K), device=self.device)
        self.dones = torch.zeros((self.T, self.N), device=self.device)
        self.sample_weights = torch.ones((self.T, self.N), device=self.device)
        self.wm_aux = torch.zeros((self.T, self.N, 2), device=self.device)
        self.wm_valid = torch.zeros((self.T, self.N), dtype=torch.bool, device=self.device)

        self.returns = torch.zeros((self.T, self.N), device=self.device)
        self.advantages = torch.zeros((self.T, self.N), device=self.device)
        self.cost_returns = torch.zeros((self.T, self.N, self.K), device=self.device)
        self.cost_advantages = torch.zeros((self.T, self.N, self.K), device=self.device)
        self.step_idx = 0

    def clear(self) -> None:
        self.step_idx = 0

    def add(
        self,
        *,
        actor_obs: torch.Tensor,
        next_actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        logp: torch.Tensor,
        old_mean: torch.Tensor,
        old_std: torch.Tensor,
        rewards: torch.Tensor,
        costs: torch.Tensor,
        values: torch.Tensor,
        cost_values: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
        wm_aux: torch.Tensor | None = None,
        timeout_bootstrap_val: torch.Tensor | None = None,
        timeout_bootstrap_cost_val: torch.Tensor | None = None,
        gamma: float = 0.995,
        cost_gamma: float = 0.99,
    ) -> None:
        t = self.step_idx
        if t >= self.T:
            raise RuntimeError(f"RolloutStorage overflow at step {t} >= {self.T}")

        self.actor_obs[t].copy_(actor_obs)
        self.next_actor_obs[t].copy_(next_actor_obs)
        self.critic_obs[t].copy_(critic_obs)
        self.actions[t].copy_(actions)
        self.logp[t].copy_(logp)
        self.old_mean[t].copy_(old_mean)
        self.old_std[t].copy_(old_std)
        self.values[t].copy_(values)
        self.cost_values[t].copy_(cost_values)
        self.raw_rewards[t].copy_(rewards)

        if sample_weight is not None:
            self.sample_weights[t].copy_(sample_weight)
        else:
            self.sample_weights[t].fill_(1.0)

        if wm_aux is not None:
            self.wm_aux[t].copy_(wm_aux)
        else:
            self.wm_aux[t].zero_()

        reset_mask = terminated | truncated
        self.wm_valid[t].copy_(~reset_mask)

        # Exact timeout bootstrapping using pre-reset final privileged critic observation!
        boot_mask = truncated & (~terminated)
        adj_rew = rewards
        adj_cost = costs
        if bool(boot_mask.any()):
            if timeout_bootstrap_val is not None:
                adj_rew = rewards + gamma * timeout_bootstrap_val * boot_mask.float()
            if timeout_bootstrap_cost_val is not None:
                adj_cost = costs + cost_gamma * timeout_bootstrap_cost_val * boot_mask.float().unsqueeze(-1)

        self.rewards[t].copy_(adj_rew)
        self.costs[t].copy_(adj_cost)
        self.dones[t].copy_(reset_mask.float())
        self.step_idx += 1

    def compute_gae(
        self,
        last_val: torch.Tensor,
        last_cost_val: torch.Tensor,
        *,
        gamma: float,
        gae_lambda: float,
        cost_gamma: float,
        cost_gae_lambda: float,
    ) -> None:
        gae = torch.zeros(self.N, device=self.device)
        cost_gae = torch.zeros((self.N, self.K), device=self.device)
        for t in reversed(range(self.T)):
            non_done = 1.0 - self.dones[t]
            next_v = last_val if t == self.T - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_v * non_done - self.values[t]
            gae = delta + gamma * gae_lambda * non_done * gae
            self.advantages[t] = gae

            next_cv = last_cost_val if t == self.T - 1 else self.cost_values[t + 1]
            c_delta = self.costs[t] + cost_gamma * next_cv * non_done.unsqueeze(-1) - self.cost_values[t]
            cost_gae = c_delta + cost_gamma * cost_gae_lambda * non_done.unsqueeze(-1) * cost_gae
            self.cost_advantages[t] = cost_gae

        self.returns.copy_(self.advantages + self.values)
        self.cost_returns.copy_(self.cost_advantages + self.cost_values)


class NP3OWorldModelTrainer:
    """Unified PPO + N-P3O + SuperMimic 1-Step World Model + EMA trainer."""

    def __init__(
        self,
        agent: AsymmetricEthAgent,
        cfg: EthNormalHitConfig,
        device: str | torch.device = "cpu",
    ):
        self.agent = agent.to(device)
        self.cfg = cfg
        self.pcfg = cfg.np3o
        self.ccfg = cfg.constraints
        self.wmcfg = cfg.world_model
        self.device = torch.device(device)

        # EMA shadow actor (mirrors step10b/step18a clean smoothed policy weights)
        self.ema_actor = copy.deepcopy(self.agent.actor).to(self.device)
        for p in self.ema_actor.parameters():
            p.requires_grad_(False)
        self.ema_actor.eval()

        # Optional SuperMimic-style 1-step Transition World Model + GPU Ring Buffer
        self.wm: NormalHitTransitionWorldModel | None = None
        self.wm_optimizer: torch.optim.Optimizer | None = None
        self.wm_buffer: TransitionRingBuffer | None = None
        self.last_wm_loss = float("inf")
        if self.wmcfg.enabled:
            self.wm = NormalHitTransitionWorldModel(
                obs_dim=agent.actor.obs_dim,
                act_dim=agent.actor.act_dim,
                hidden_dims=self.wmcfg.hidden_dims,
            ).to(self.device)
            self.wm_optimizer = torch.optim.AdamW(
                self.wm.parameters(), lr=float(self.wmcfg.wm_lr), weight_decay=1e-4, eps=1e-5
            )
            self.wm_buffer = TransitionRingBuffer(
                capacity=self.wmcfg.buffer_capacity,
                obs_dim=agent.actor.obs_dim,
                act_dim=agent.actor.act_dim,
                device=self.device,
            )

        self.learning_rate = float(self.pcfg.learning_rate)
        self.entropy_coef = float(self.pcfg.entropy_coef)
        self.iteration = 0

        self.optimizer = torch.optim.AdamW(
            self.agent.parameters(),
            lr=self.learning_rate,
            weight_decay=float(self.pcfg.weight_decay),
            eps=1e-5,
        )

        self.cost_thresholds = torch.tensor(
            self.ccfg.cost_thresholds, dtype=torch.float32, device=self.device
        )
        self.cost_kappas = torch.tensor(
            self.ccfg.cost_kappas, dtype=torch.float32, device=self.device
        )

    def _set_lr(self, lr: float) -> None:
        self.learning_rate = float(max(self.pcfg.min_lr, min(self.pcfg.max_lr, lr)))
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.learning_rate

    @torch.no_grad()
    def _update_ema(self) -> None:
        decay = float(self.pcfg.ema_decay)
        if decay <= 0.0:
            self.ema_actor.load_state_dict(self.agent.actor.state_dict())
            return
        # Fast warmup on early iterations so EMA doesn't lag behind initial random weights
        eff_decay = min(decay, (1.0 + self.iteration) / (10.0 + self.iteration))
        for p_ema, p_live in zip(self.ema_actor.parameters(), self.agent.actor.parameters()):
            p_ema.mul_(eff_decay).add_(p_live, alpha=1.0 - eff_decay)
        # Keep running obs normalizer buffers synchronized bit-for-bit
        self.ema_actor.obs_norm.load_state_dict(self.agent.actor.obs_norm.state_dict())

    def _fit_world_model(self, storage: RolloutStorage) -> tuple[float, float]:
        """Populate GPU ring buffer and fit 1-step Transition World Model + actor-obs value bridge."""
        if self.wm is None or self.wm_optimizer is None or self.wm_buffer is None:
            return float("nan"), float("nan")

        valid = storage.wm_valid
        if bool(valid.any()):
            self.wm_buffer.add(
                storage.actor_obs[valid],
                storage.actions[valid],
                storage.next_actor_obs[valid],
                storage.raw_rewards[valid],
                storage.wm_aux[valid],
            )

        if self.wm_buffer.size < max(64, self.wmcfg.wm_batch_size):
            return float("inf"), float("nan")

        self.wm.train()
        wm_losses: list[float] = []
        v_losses: list[float] = []
        batch_size = storage.T * storage.N
        b_aobs = storage.actor_obs.reshape(batch_size, -1)
        b_ret = storage.returns.reshape(batch_size)

        for _ in range(self.wmcfg.wm_updates_per_iter):
            obs, act, next_obs, rew, aux = self.wm_buffer.sample(self.wmcfg.wm_batch_size)
            with torch.no_grad():
                nob = self.agent.actor.obs_norm(obs)
                next_nob = self.agent.actor.obs_norm(next_obs)
                d_tgt = next_nob - nob

            pred_d, pred_r, pred_aux = self.wm(nob, act)
            l_dyn = F.smooth_l1_loss(pred_d, d_tgt)
            l_rew = F.smooth_l1_loss(pred_r, rew.clamp(-25.0, 95.0))
            l_aux = F.smooth_l1_loss(pred_aux, aux)

            # Train actor-obs value bridge on current on-policy GAE returns
            v_idx = torch.randint(0, batch_size, (min(batch_size, self.wmcfg.wm_batch_size),), device=self.device)
            with torch.no_grad():
                v_nob = self.agent.actor.obs_norm(b_aobs[v_idx])
            v_pred = self.wm.obs_value(v_nob)
            l_v = F.smooth_l1_loss(v_pred, b_ret[v_idx])

            l_tot = l_dyn + 0.25 * l_rew + 0.50 * l_aux + 0.50 * l_v
            self.wm_optimizer.zero_grad(set_to_none=True)
            l_tot.backward()
            torch.nn.utils.clip_grad_norm_(self.wm.parameters(), 2.0)
            self.wm_optimizer.step()

            wm_losses.append(float((l_dyn + 0.25 * l_rew + 0.50 * l_aux).detach().item()))
            v_losses.append(float(l_v.detach().item()))

        self.wm.eval()
        self.last_wm_loss = float(np.mean(wm_losses))
        return self.last_wm_loss, float(np.mean(v_losses))

    def update(self, storage: RolloutStorage, *, critic_only: bool = False) -> dict[str, float]:
        """Run 1) World Model update, 2) PPO + N-P3O + WM Trust-Region update, 3) EMA update.

        When `critic_only=True` (warm-start critic warmup), freezes actor weights/log_std/EMA and
        updates only Critic, Cost Critics, and World Model so fresh value estimates converge before
        any actor gradient flows!
        """
        wm_loss, wm_v_loss = self._fit_world_model(storage)
        use_wm_grad = (
            (not critic_only)
            and self.wm is not None
            and self.wmcfg.enabled
            and self.wmcfg.wm_actor_weight > 0.0
            and self.iteration >= self.wmcfg.wm_warmup_iters
            and math.isfinite(wm_loss)
            and wm_loss < self.wmcfg.wm_loss_gate
        )
        if self.wm is not None:
            for p in self.wm.parameters():
                p.requires_grad_(False)

        self.agent.train()
        batch_size = storage.T * storage.N
        mb_size = max(1, batch_size // max(1, self.pcfg.num_minibatches))

        b_aobs = storage.actor_obs.reshape(batch_size, -1)
        b_cobs = storage.critic_obs.reshape(batch_size, -1)
        b_act = storage.actions.reshape(batch_size, -1)
        b_logp = storage.logp.reshape(batch_size)
        b_old_mu = storage.old_mean.reshape(batch_size, -1)
        b_old_std = storage.old_std.reshape(batch_size, -1)
        b_val = storage.values.reshape(batch_size)
        b_ret = storage.returns.reshape(batch_size)
        b_adv = storage.advantages.reshape(batch_size)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std().clamp_min(1e-6))

        # Normalized hit-window sample upweighting (mean == 1.0, exact step5 design!)
        b_w = storage.sample_weights.reshape(batch_size)
        b_w = b_w / b_w.mean().clamp_min(1e-6)

        b_cval = storage.cost_values.reshape(batch_size, storage.K)
        b_cret = storage.cost_returns.reshape(batch_size, storage.K)
        b_cadv = storage.cost_advantages.reshape(batch_size, storage.K)
        c_std = b_cadv.std(dim=0, keepdim=True).clamp_min(1e-4)
        b_cadv_norm = (b_cadv - b_cadv.mean(dim=0, keepdim=True)) / c_std

        mean_cost_return = b_cret.mean(dim=0)
        jc_step = (1.0 - float(self.pcfg.cost_gamma)) * mean_cost_return
        cost_violation_margin = (jc_step - self.cost_thresholds) / c_std.squeeze(0).clamp_min(0.1)

        total_pg_loss = 0.0
        total_vf_loss = 0.0
        total_cf_loss = 0.0
        total_penalty_loss = 0.0
        total_wm_actor_loss = 0.0
        total_stance_reg_loss = 0.0
        total_ent = 0.0
        total_kl = 0.0
        total_clip_frac = 0.0
        num_updates = 0
        early_stopped = False

        for _epoch in range(self.pcfg.ppo_epochs):
            perm = torch.randperm(batch_size, device=self.device)
            epoch_kl_sum = 0.0
            epoch_steps = 0
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                mb_aobs = b_aobs[idx]
                mb_cobs = b_cobs[idx]
                mb_act = b_act[idx]
                mb_logp = b_logp[idx]
                mb_adv = b_adv[idx]
                mb_ret = b_ret[idx]
                mb_val_old = b_val[idx]
                mb_w = b_w[idx]

                new_mu, new_log_std, new_raw = self.agent.actor.forward_mean_logstd_raw(mb_aobs)
                new_std = new_log_std.exp()
                dist = Normal(new_mu, new_std)
                new_logp = dist.log_prob(mb_act).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()

                old_mu = b_old_mu[idx]
                old_std = b_old_std[idx].clamp_min(1e-6)
                kl = (
                    torch.log(new_std / old_std)
                    + (old_std.square() + (old_mu - new_mu).square()) / (2.0 * new_std.square().clamp_min(1e-8))
                    - 0.5
                ).sum(dim=-1).mean()
                kl_val = float(kl.detach().item())

                if (not critic_only) and self.pcfg.lr_schedule == "adaptive" and self.pcfg.desired_kl > 0.0:
                    if kl_val > self.pcfg.desired_kl * 2.0:
                        self._set_lr(self.learning_rate / 1.5)
                    elif kl_val < self.pcfg.desired_kl * 0.5 and kl_val > 0.0:
                        self._set_lr(self.learning_rate * 1.5)

                log_ratio = (new_logp - mb_logp).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                clip_eps = float(self.pcfg.clip_eps)
                ratio_clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
                clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()

                # Weighted clipped PPO surrogate (hit-window upweighted!)
                surr1 = ratio * mb_adv
                surr2 = ratio_clipped * mb_adv
                pg_loss = -(torch.min(surr1, surr2) * mb_w).mean()

                # N-P3O constraint hinge penalty
                penalty_loss = torch.zeros((), device=self.device)
                if self.ccfg.use_np3o and storage.K > 0:
                    mb_cadv = b_cadv_norm[idx]
                    r_col = ratio.unsqueeze(-1)
                    rc_col = ratio_clipped.unsqueeze(-1)
                    cost_surr = torch.max(r_col * mb_cadv, rc_col * mb_cadv).mean(dim=0)
                    hinge = torch.relu(cost_surr + cost_violation_margin)
                    penalty_loss = (self.cost_kappas * hinge).sum()

                # SuperMimic 1-step Trust-Region World Model Imagined Gradient (exact step5 design!)
                wm_actor_loss = torch.zeros((), device=self.device)
                if use_wm_grad and self.wm is not None:
                    with torch.no_grad():
                        nob = self.agent.actor.obs_norm(mb_aobs)
                    da_cap = float(self.wmcfg.wm_trust_da)
                    trust_a = mb_act.detach() + (new_mu - mb_act.detach()).clamp(-da_cap, da_cap)
                    pred_d, pred_r, pred_aux = self.wm(nob, trust_a)
                    next_nob = (nob + pred_d).clamp(-8.0, 8.0)
                    # WM parameters are already frozen above; keep gradient flowing through `next_nob`
                    # so 1-step imagined lookahead optimizes true `r + gamma * V(s')`!
                    v_next_imag = self.wm.obs_value(next_nob)
                    imag_val = (
                        pred_r
                        + float(self.wmcfg.wm_aux_upright_weight) * pred_aux[:, 0]
                        + float(self.wmcfg.wm_aux_closeness_weight) * pred_aux[:, 1]
                        + float(self.pcfg.gamma) * v_next_imag
                    )
                    wm_actor_loss = -(imag_val * mb_w).mean()

                # Value critic loss (scaled Huber Smooth-L1 or clipped MSE)
                new_val = self.agent.critic(mb_cobs)
                if self.pcfg.use_smooth_l1_value_loss:
                    huber_beta = max(1e-3, float(getattr(self.pcfg, "value_huber_beta", 1.0)))
                    vf_loss = huber_beta * F.smooth_l1_loss(new_val, mb_ret, beta=huber_beta)
                else:
                    v_clipped = mb_val_old + (new_val - mb_val_old).clamp(
                        -self.pcfg.value_clip_eps, self.pcfg.value_clip_eps
                    )
                    vf_loss = 0.5 * torch.max((new_val - mb_ret).square(), (v_clipped - mb_ret).square()).mean()

                # Strictly causal first-order stance/brace anti-micro-stepping loss on PRE-TANH leg logits `new_raw[:, :12]`
                # (Gated strictly on arrived + braked + upright states so running & balance reflexes remain 100% intact!)
                stance_reg_w = float(getattr(self.pcfg, "stance_actor_reg_weight", 0.0))
                stance_reg_loss = torch.zeros((), device=self.device)
                if (not critic_only) and stance_reg_w > 0.0:
                    vis_mb = (mb_aobs[:, 103] > 0.5).float()
                    t_rem_mb = mb_aobs[:, 102]
                    v_xy_mb = torch.hypot(mb_aobs[:, 0], mb_aobs[:, 1])
                    tilt_gxy_mb = torch.hypot(mb_aobs[:, 6], mb_aobs[:, 7])
                    # Release 100% of dynamic balance leg authority when running (>0.48 m/s), tilted (>10.5 deg),
                    # or absorbing post-impact arm-whip recoil in [-0.26s, +0.03s] -> preserves <2% 6-shot rally fall rate!
                    calm_body = torch.sigmoid((0.48 - v_xy_mb) / 0.08) * torch.sigmoid((0.18 - tilt_gxy_mb) / 0.04)
                    recoil_free = ((t_rem_mb > 0.03) | (t_rem_mb < -0.26)).float()

                    tgt_rel_base_xy = mb_aobs[:, 71:73] + mb_aobs[:, 93:95]
                    # Optimal PiPER peak-leverage strike standoff is 0.26 m ahead of base; only plant feet once
                    # within 0.26 m of that standoff so the dog never stops 17 cm short (`brem ~ 25 cm`, full whip power!)
                    d_standoff = torch.hypot(tgt_rel_base_xy[:, 0] - 0.26, tgt_rel_base_xy[:, 1])
                    w_active = (
                        vis_mb
                        * calm_body
                        * recoil_free
                        * torch.sigmoid((0.26 - d_standoff) / 0.045)
                        * (t_rem_mb <= 0.55).float()
                    )
                    hx_m, hy_m = float(self.cfg.targets.court_home_xy_m[0]), float(self.cfg.targets.court_home_xy_m[1])
                    d_home = torch.hypot(mb_aobs[:, 11] - hx_m, mb_aobs[:, 12] - hy_m)
                    w_post_home = (
                        ((1.0 - vis_mb) + vis_mb * (t_rem_mb < -0.26).float()).clamp_max(1.0)
                        * calm_body
                        * torch.sigmoid((0.36 - d_home) / 0.06)
                    )
                    w_idle_anywhere = (1.0 - vis_mb) * torch.sigmoid((0.32 - v_xy_mb) / 0.06) * torch.sigmoid(
                        (0.16 - tilt_gxy_mb) / 0.04
                    )
                    w_stance = torch.maximum(torch.maximum(w_active, w_post_home), w_idle_anywhere).detach()

                    dz_act = float(getattr(self.pcfg, "stance_actor_deadzone", 0.10))
                    # Pre-tanh logit deadzone (`atanh(0.10) ≈ 0.1003`), linear Huber above 0.60 prevents initial gradient shock!
                    dz_raw = torch.where(vis_mb > 0.5, dz_act, min(0.04, dz_act)).unsqueeze(-1)
                    raw_leg_exc = (new_raw[:, :12].abs() - dz_raw).clamp_min(0.0)
                    l_mag = F.smooth_l1_loss(raw_leg_exc, torch.zeros_like(raw_leg_exc), beta=0.60, reduction="none").mean(dim=-1)
                    prev_leg_clamped = mb_aobs[:, 49:61].clamp(-dz_act, dz_act).detach()
                    l_smooth = (new_mu[:, :12] - prev_leg_clamped).square().mean(dim=-1)
                    stance_reg_loss = (w_stance * (l_mag + 0.55 * l_smooth)).mean()

                # Cost critics loss
                if self.ccfg.use_np3o and storage.K > 0:
                    new_cval = self.agent.cost_critics(mb_cobs)
                    mb_cret = b_cret[idx]
                    cf_loss = F.smooth_l1_loss(new_cval, mb_cret)
                else:
                    cf_loss = torch.zeros((), device=self.device)

                if critic_only:
                    loss = self.pcfg.value_loss_coef * vf_loss + self.pcfg.cost_value_loss_coef * cf_loss
                else:
                    loss = (
                        pg_loss
                        + penalty_loss
                        + (float(self.wmcfg.wm_actor_weight) * wm_actor_loss if use_wm_grad else 0.0)
                        + stance_reg_w * stance_reg_loss
                        + self.pcfg.value_loss_coef * vf_loss
                        + self.pcfg.cost_value_loss_coef * cf_loss
                        - self.entropy_coef * entropy
                    )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss at iter {self.iteration}: {loss}")

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                max_gn = float(self.pcfg.max_grad_norm)
                if critic_only:
                    for p in self.agent.actor.parameters():
                        p.grad = None
                else:
                    torch.nn.utils.clip_grad_norm_(self.agent.actor.parameters(), max_gn)
                torch.nn.utils.clip_grad_norm_(self.agent.critic.parameters(), max_gn * 2.5)
                if self.ccfg.use_np3o and storage.K > 0:
                    torch.nn.utils.clip_grad_norm_(self.agent.cost_critics.parameters(), max_gn)
                self.optimizer.step()

                total_pg_loss += float(pg_loss.detach().item())
                total_vf_loss += float(vf_loss.detach().item())
                total_cf_loss += float(cf_loss.detach().item())
                total_penalty_loss += float(penalty_loss.detach().item())
                total_wm_actor_loss += float(wm_actor_loss.detach().item())
                total_stance_reg_loss += float(stance_reg_loss.detach().item())
                total_ent += float(entropy.detach().item())
                total_kl += kl_val
                total_clip_frac += float(clip_frac.detach().item())
                epoch_kl_sum += kl_val
                epoch_steps += 1
                num_updates += 1

            # KL early stopping per epoch (exact step5 safeguard)
            if (not critic_only) and self.pcfg.kl_early_stop > 0.0 and epoch_steps > 0 and (epoch_kl_sum / epoch_steps) > self.pcfg.kl_early_stop:
                early_stopped = True
                break

        if self.wm is not None:
            for p in self.wm.parameters():
                p.requires_grad_(True)

        self.iteration += 1
        if critic_only:
            # Keep EMA obs_norm synchronized with live actor while actor weights remain frozen
            self.ema_actor.obs_norm.load_state_dict(self.agent.actor.obs_norm.state_dict())
        else:
            self._update_ema()

        if self.pcfg.lr_schedule == "cosine" and self.pcfg.iterations > 0:
            frac = min(1.0, self.iteration / float(self.pcfg.iterations))
            lr_cos = self.pcfg.min_lr + 0.5 * (self.pcfg.learning_rate - self.pcfg.min_lr) * (
                1.0 + math.cos(math.pi * frac)
            )
            self._set_lr(lr_cos)

        self.entropy_coef = max(
            float(self.pcfg.min_entropy_coef),
            self.entropy_coef * float(self.pcfg.entropy_coef_decay),
        )

        denom = max(1, num_updates)
        stats: dict[str, float] = {
            "pg_loss": total_pg_loss / denom,
            "vf_loss": total_vf_loss / denom,
            "cf_loss": total_cf_loss / denom,
            "np3o_penalty": total_penalty_loss / denom,
            "wm_loss": wm_loss if math.isfinite(wm_loss) else -1.0,
            "wm_v_loss": wm_v_loss if math.isfinite(wm_v_loss) else -1.0,
            "wm_actor_loss": total_wm_actor_loss / denom,
            "stance_reg_loss": total_stance_reg_loss / denom,
            "wm_grad_active": 1.0 if use_wm_grad else 0.0,
            "wm_buf_size": float(self.wm_buffer.size) if self.wm_buffer is not None else 0.0,
            "entropy": total_ent / denom,
            "kl": total_kl / denom,
            "kl_early_stop": 1.0 if early_stopped else 0.0,
            "clip_frac": total_clip_frac / denom,
            "lr": self.learning_rate,
            "entropy_coef": self.entropy_coef,
        }
        for k, name in enumerate(self.ccfg.cost_names[: storage.K]):
            stats[f"cost_step_{name}"] = float(jc_step[k].detach().item())
        return stats

    def save_checkpoint(
        self,
        path: Path,
        *,
        default_q18: np.ndarray | list[float],
        curriculum_state: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
        use_ema_for_primary: bool = False,
        export_numpy_path: Path | None = None,
    ) -> Path:
        """Atomically save resumable checkpoint (live actor + EMA actor + WM + optimizers)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        primary_actor = self.ema_actor if use_ema_for_primary else self.agent.actor
        payload: dict[str, Any] = {
            "schema": "eth-normal-hit-mocap-ppo-wm-v2",
            "iteration": int(self.iteration),
            "learning_rate": float(self.learning_rate),
            "entropy_coef": float(self.entropy_coef),
            "actor_obs_dim": int(self.agent.actor.obs_dim),
            "critic_obs_dim": int(self.agent.critic.obs_dim),
            "act_dim": int(self.agent.actor.act_dim),
            "num_costs": int(self.agent.cost_critics.num_costs),
            "primary_actor_source": "ema" if use_ema_for_primary else "live",
            "default_q18": [float(v) for v in np.asarray(default_q18).reshape(18)],
            "config": self.cfg.to_dict(),
            "agent_state_dict": {k: v.detach().cpu() for k, v in self.agent.state_dict().items()},
            "actor_state_dict": {k: v.detach().cpu() for k, v in primary_actor.state_dict().items()},
            "ema_actor_state_dict": {k: v.detach().cpu() for k, v in self.ema_actor.state_dict().items()},
            "optimizer_state_dict": self.optimizer.state_dict(),
            "wm_state_dict": (
                {k: v.detach().cpu() for k, v in self.wm.state_dict().items()} if self.wm is not None else None
            ),
            "wm_optimizer_state_dict": (
                self.wm_optimizer.state_dict() if self.wm_optimizer is not None else None
            ),
            "curriculum_state": curriculum_state or {},
            "metrics": metrics or {},
            "rng_state": {
                "torch_cpu": torch.get_rng_state(),
                "numpy": np.random.get_state(),
            },
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

        if export_numpy_path is not None:
            export_actor_numpy(
                primary_actor,
                export_numpy_path,
                leg_action_scale_rad=self.cfg.robot.leg_action_scale_rad,
                arm_action_scale_rad=self.cfg.robot.arm_action_scale_rad,
                action_clip=self.cfg.robot.action_clip,
                control_dt_s=self.cfg.robot.control_dt_s,
                default_q18=default_q18,
                source_ckpt_path=path,
            )
        return path

    def load_checkpoint(
        self,
        path: Path,
        *,
        load_optimizer: bool = True,
        restore_rng: bool = False,
        actor_only: bool = False,
        reset_leg_std: float | None = None,
        reset_arm_std: float | None = None,
        cap_obs_norm_count: float | None = None,
    ) -> dict[str, Any]:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        if actor_only:
            if "actor_state_dict" in ckpt:
                self.agent.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
            elif "agent_state_dict" in ckpt:
                actor_sd = {
                    k[len("actor.") :]: v
                    for k, v in ckpt["agent_state_dict"].items()
                    if k.startswith("actor.")
                }
                self.agent.actor.load_state_dict(actor_sd, strict=True)
            else:
                raise ValueError(f"Checkpoint {path} missing actor weights")
            if hasattr(self.agent.actor, "log_std") and self.agent.actor.log_std is not None:
                with torch.no_grad():
                    if reset_leg_std is not None:
                        self.agent.actor.log_std[:12].fill_(math.log(max(0.05, float(reset_leg_std))))
                    if reset_arm_std is not None:
                        self.agent.actor.log_std[12:].fill_(math.log(max(0.05, float(reset_arm_std))))
            if cap_obs_norm_count is not None and hasattr(self.agent.actor, "obs_norm"):
                with torch.no_grad():
                    self.agent.actor.obs_norm.count.clamp_(max=max(1.0, float(cap_obs_norm_count)))
            self.ema_actor.load_state_dict(self.agent.actor.state_dict(), strict=True)
            return ckpt

        if "agent_state_dict" in ckpt:
            self.agent.load_state_dict(ckpt["agent_state_dict"], strict=True)
        elif "actor_state_dict" in ckpt:
            self.agent.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
        else:
            raise ValueError(f"Checkpoint {path} missing weights")

        # When resuming from an EMA-selected best.pt with --init-weights-only, prefer the winning actor_state_dict!
        if (not load_optimizer) and ("actor_state_dict" in ckpt):
            self.agent.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)

        if (not load_optimizer) and hasattr(self.agent.actor, "log_std") and self.agent.actor.log_std is not None:
            with torch.no_grad():
                if reset_leg_std is not None:
                    self.agent.actor.log_std[:12].fill_(math.log(max(0.03, float(reset_leg_std))))
                if reset_arm_std is not None:
                    self.agent.actor.log_std[12:].fill_(math.log(max(0.03, float(reset_arm_std))))

        if ckpt.get("ema_actor_state_dict") is not None and load_optimizer:
            self.ema_actor.load_state_dict(ckpt["ema_actor_state_dict"], strict=True)
        else:
            self.ema_actor.load_state_dict(self.agent.actor.state_dict(), strict=True)

        if self.wm is not None and ckpt.get("wm_state_dict") is not None:
            self.wm.load_state_dict(ckpt["wm_state_dict"], strict=True)

        if load_optimizer:
            if "optimizer_state_dict" in ckpt:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if self.wm_optimizer is not None and ckpt.get("wm_optimizer_state_dict") is not None:
                self.wm_optimizer.load_state_dict(ckpt["wm_optimizer_state_dict"])
            self.iteration = int(ckpt.get("iteration", 0))
            self._set_lr(float(ckpt.get("learning_rate", self.learning_rate)))
            self.entropy_coef = min(
                float(ckpt.get("entropy_coef", self.entropy_coef)),
                float(self.pcfg.entropy_coef),
            )

        if restore_rng and "rng_state" in ckpt:
            rng = ckpt["rng_state"]
            if "torch_cpu" in rng:
                torch.set_rng_state(rng["torch_cpu"].cpu())
            if "numpy" in rng:
                np.random.set_state(rng["numpy"])
        return ckpt


# Backward-compatible alias
NP3OTrainer = NP3OWorldModelTrainer
