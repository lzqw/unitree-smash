"""Core Models & Stochastic PUCT Tree Search for Physics-Grounded Embodied AlphaZero.

Implements Sections 2.2 & 3.1-3.3 of the Embodied AlphaZero Technical Report:
  1. `GMMInitiationOODBarrier`: M-component GMM Mahalanobis distance `d_k^OOD(s_self)` (Eq. 6)
     and composite feasibility/net-drift/OOD legality mask `M(S_t, a)` (Eq. 7).
  2. `TransitionPhysicalChanceModel` (`M_phys`, Eq. 8) & `NaturalTransitionPrior` (`P_nat`, Eq. 13):
     Sub-0.2ms physics-anchored MLP calibrated on PhysX counterfactual rollouts.
  3. `OpponentReachabilityModel` (`T_opp`, Eq. 9-10): Momentum-aware reach time `T_reach`,
     forced-error win probability `P_opp_miss`, and pressure-conditioned opponent return generator.
  4. `DualTowerAlphaZeroNet` (`f_theta = (p_theta, v_theta, Q_theta)`, Eq. 11-12 & 16):
     Skill-count-agnostic State-Action Dual-Tower network supporting dynamic skill registration.
  5. `EmbodiedStochasticMCTS` (Eq. 12-15): Naturalness-weighted Stochastic PUCT with Physical
     Chance Nodes, adversarial Opponent Nodes, exact expected Bellman backup `Q_exp`, and
     pre-commitment value hysteresis gate `delta_hyst`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ..shuttle_perception import solve_ballistic_return_command
from .esmsg import (
    INIT_MANIFOLD_DIM,
    OPP_BELIEF_DIM,
    OPP_STATE_DIM,
    SELF_STATE_DIM,
    ActionCatalog,
    ESMSGConfig,
    MacroGameState,
    TacticalAction,
    _rk4_step_np,
    build_causal_trajectory_cluster_rk4,
    compute_action_interception_features,
)

MAX_SKILL_SLOTS = 8
MAX_ZONE_SLOTS = 12
MAX_REC_SLOTS = 6


class GMMInitiationOODBarrier:
    """Multi-component Gaussian Mixture Mahalanobis Initiation OOD Barrier `d_k^OOD` (Eq. 6-7)."""

    def __init__(self, num_components: int = 3, reg_cov: float = 1e-2):
        self.num_components = max(1, int(num_components))
        self.reg_cov = float(reg_cov)
        # skill_id -> (means [M, 15], inv_covs [M, 15, 15])
        self._models: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def fit_skill(self, skill_id: int, x_init_samples: np.ndarray, *, n_iters: int = 20, seed: int = 42) -> None:
        """Fit an M-component regularized GMM via EM on successful skill entry features `(N, 15)`."""
        x = np.asarray(x_init_samples, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, INIT_MANIFOLD_DIM)
        n, d = x.shape
        assert d == INIT_MANIFOLD_DIM
        m = min(self.num_components, max(1, n // 6))
        rng = np.random.default_rng(int(seed) + int(skill_id))

        if n <= m:
            means = np.repeat(x.mean(axis=0, keepdims=True), m, axis=0)
            cov = np.eye(d, dtype=np.float64) * max(0.08, self.reg_cov)
            inv_covs = np.repeat(np.linalg.inv(cov)[None, :, :], m, axis=0)
            self._models[int(skill_id)] = (means.astype(np.float32), inv_covs.astype(np.float32))
            return

        perm = rng.choice(n, size=m, replace=False)
        means = x[perm].copy()
        base_var = np.var(x, axis=0) + self.reg_cov
        covs = np.repeat(np.diag(base_var)[None, :, :], m, axis=0)
        weights = np.full(m, 1.0 / m, dtype=np.float64)

        for _ in range(int(n_iters)):
            log_prob = np.zeros((n, m), dtype=np.float64)
            for k in range(m):
                cov_reg = covs[k] + np.eye(d) * self.reg_cov
                try:
                    sign, logdet = np.linalg.slogdet(cov_reg)
                    inv_c = np.linalg.inv(cov_reg)
                    if sign <= 0:
                        raise np.linalg.LinAlgError
                except np.linalg.LinAlgError:
                    cov_reg = np.diag(np.diag(cov_reg) + 0.05)
                    _, logdet = np.linalg.slogdet(cov_reg)
                    inv_c = np.linalg.inv(cov_reg)
                diff = x - means[k]
                maha2 = np.sum((diff @ inv_c) * diff, axis=-1)
                log_prob[:, k] = math.log(max(1e-8, weights[k])) - 0.5 * (d * math.log(2.0 * math.pi) + logdet + maha2)

            lp_max = np.max(log_prob, axis=1, keepdims=True)
            resp = np.exp(np.clip(log_prob - lp_max, -40.0, 0.0))
            resp /= np.maximum(1e-12, np.sum(resp, axis=1, keepdims=True))

            nk = np.maximum(1e-6, np.sum(resp, axis=0))
            weights = nk / float(n)
            for k in range(m):
                w_col = resp[:, k : k + 1]
                means[k] = np.sum(w_col * x, axis=0) / nk[k]
                diff = x - means[k]
                covs[k] = ((w_col * diff).T @ diff) / nk[k] + np.eye(d) * self.reg_cov

        inv_covs = np.zeros((m, d, d), dtype=np.float32)
        for k in range(m):
            inv_covs[k] = np.linalg.inv(covs[k] + np.eye(d) * self.reg_cov).astype(np.float32)
        self._models[int(skill_id)] = (means.astype(np.float32), inv_covs)

    def ood_distance(self, skill_id: int, s_self: np.ndarray) -> float:
        """Compute minimum Mahalanobis distance `d_k^OOD(s_self)` across GMM components (Eq. 6)."""
        s = np.asarray(s_self, dtype=np.float32).reshape(SELF_STATE_DIM)
        x_init = np.concatenate((s[3:6], s[6:9], s[9:12], s[17:23]), axis=0)
        if int(skill_id) not in self._models:
            # Conservative analytical fallback before Phase 0 fit
            v_xy = float(np.linalg.norm(s[3:5]))
            w_norm = float(np.linalg.norm(s[6:9]))
            tilt_rad = math.acos(float(np.clip(-s[11], -1.0, 1.0)))
            scale = 1.65 if int(skill_id) == 2 else 1.0
            return float(scale * (1.2 * v_xy + 0.6 * w_norm + 4.5 * tilt_rad))

        means, inv_covs = self._models[int(skill_id)]
        diffs = x_init[None, :] - means  # (M, 15)
        # Normalize by sqrt(15 / 3) = sqrt(5) so d_OOD lives on a clean ~[0.5, 6.0] standard-sigma scale
        maha2 = np.einsum("mi,mij,mj->m", diffs, inv_covs, diffs) / 5.0
        return float(math.sqrt(max(0.0, float(np.min(maha2)))))

    def compute_action_legality_and_geometry(
        self,
        state: MacroGameState,
        catalog: ActionCatalog,
        cfg: ESMSGConfig,
        *,
        shooting_iters: int = 2,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate composite mask `M(S_t, a)` (Eq. 7), geometry `c_a (N_A, 10)`, and `d_OOD (N_A,)` (<0.2ms batched!)."""
        n_a = len(catalog)
        mask = np.zeros(n_a, dtype=np.float32)
        c_mat = np.zeros((n_a, 10), dtype=np.float32)
        ood_vec = np.zeros(n_a, dtype=np.float32)

        x_base = float(state.s_self[0])
        vx_base = float(state.s_self[3])
        p_base_xy = state.s_self[0:2]
        v_base_xy = state.s_self[3:5]
        ee_nom_xy = p_base_xy + 0.20 * v_base_xy + np.array([0.24, 0.0], dtype=np.float32)

        ts = state.traj_ball.times_s
        ps = state.traj_ball.positions_m
        vs = state.traj_ball.velocities_mps

        # 1. Select optimal interception point ONCE per skill (instead of 14 redundant trajectory scans!)
        skill_oods: dict[int, float] = {}
        skill_hits: dict[int, tuple[bool, np.ndarray, np.ndarray, float, float]] = {}
        for sid, sk in catalog.skills.items():
            skill_oods[sid] = self.ood_distance(sid, state.s_self)
            m_sk = (
                (ts >= sk.min_time_to_hit_s)
                & (ps[:, 2] >= sk.z_range_m[0])
                & (ps[:, 2] <= sk.z_range_m[1])
                & (vs[:, 2] < -0.35)
                & (ps[:, 0] >= sk.x_range_m[0])
                & (ps[:, 0] <= sk.x_range_m[1])
                & (np.abs(ps[:, 1]) <= sk.y_abs_max_m)
            )
            if not np.any(m_sk):
                skill_hits[sid] = (False, np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32), -1.0, -1.0)
                continue
            idxs = np.where(m_sk)[0]
            cand_p = ps[idxs]
            cand_t = ts[idxs]
            cand_v = vs[idxs]
            dist_xy = np.linalg.norm(cand_p[:, :2] - ee_nom_xy[None, :], axis=-1)
            denom = np.maximum(0.10, 1.65 * np.maximum(0.08, cand_t - 0.22))
            cost = np.square(dist_xy / denom) + 2.2 * np.square(cand_p[:, 2] - sk.z_sweet_m)
            bl = int(np.argmin(cost))
            t_hit = float(cand_t[bl])
            reach_margin = t_hit - (float(dist_xy[bl]) / 1.65 + 0.22)
            skill_hits[sid] = (reach_margin >= -0.22, cand_p[bl].astype(np.float32), cand_v[bl].astype(np.float32), t_hit, reach_margin)

        # 2. Batch-solve ballistic commands ONCE per unique (skill_id, zone_id) pair!
        zone_cmd_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        nh_batch_keys: list[tuple[int, int]] = []
        nh_p_list, nh_v_list, nh_aim_list = [], [], []
        for sid, sk in catalog.skills.items():
            feas, p_hit, v_in, _th, _rm = skill_hits[sid]
            if not feas and sk.name != "eth_normal_hit":
                continue
            for zid, (_zname, aim_tup) in sk.landing_zones.items():
                aim_xy = np.array(aim_tup, dtype=np.float32)
                if sk.name == "jump_smash":
                    dx = max(1.0, float(aim_xy[0] - p_hit[0]))
                    dy = float(aim_xy[1] - p_hit[1])
                    dz = -float(p_hit[2]) * 0.85
                    d_vec = np.array([dx, dy, dz], dtype=np.float32)
                    n_c = d_vec / max(1e-6, float(np.linalg.norm(d_vec)))
                    zone_cmd_cache[(sid, zid)] = (n_c, (4.60 * n_c).astype(np.float32))
                else:
                    if cfg.shuttle_physics_mode == "eth_real":
                        is_drop = aim_xy[0] < 2.70
                        max_x = min(2.65, max(1.98, float(p_hit[0]) + 3.05)) if is_drop else max(2.75, float(p_hit[0]) + 3.55)
                        aim_xy[0] = min(float(aim_xy[0]), max_x)
                    nh_batch_keys.append((sid, zid))
                    nh_p_list.append(p_hit)
                    nh_v_list.append(v_in)
                    nh_aim_list.append(aim_xy)

        if nh_batch_keys:
            spd_hi = 4.35 if cfg.shuttle_physics_mode == "eth_real" else 6.20
            n_bt, v_bt = solve_ballistic_return_command(
                torch.from_numpy(np.stack(nh_p_list, axis=0)),
                torch.from_numpy(np.stack(nh_v_list, axis=0)),
                torch.from_numpy(np.stack(nh_aim_list, axis=0)),
                net_x_m=cfg.net_x_m,
                net_clearance_z_m=cfg.net_top_z_m + 0.30,
                drag_k=cfg.drag_k,
                restitution=cfg.restitution,
                tangential_retention=cfg.tangential_retention,
                speed_bounds=(-0.8, spd_hi),
                shooting_iters=int(shooting_iters),
            )
            n_np = n_bt.numpy().astype(np.float32)
            v_np = v_bt.numpy().astype(np.float32)
            for idx_k, key in enumerate(nh_batch_keys):
                zone_cmd_cache[key] = (n_np[idx_k], v_np[idx_k])

        best_fallback_id = 1
        best_fallback_score = 1e9

        for aid, act in enumerate(catalog.actions):
            if act.is_defer:
                ood_vec[aid] = 0.0
                defer_ok = (
                    state.allow_defer
                    and state.traj_ball.cov_trace >= cfg.defer_cov_trace_min
                    and float(ts[-1]) >= cfg.defer_min_time_to_hit_s
                )
                mask[aid] = 1.0 if defer_ok else 0.0
                continue

            sk = catalog.skills[act.skill_id]
            d_ood = skill_oods[act.skill_id]
            ood_vec[aid] = d_ood
            feas, p_hit, _v_in, t_hit, reach_margin = skill_hits[act.skill_id]
            n_cmd, v_cmd = zone_cmd_cache.get(
                (act.skill_id, act.zone_id),
                (np.array([1.0, 0.0, 0.0], dtype=np.float32), np.zeros(3, dtype=np.float32)),
            )
            c_mat[aid, 0:3] = p_hit
            c_mat[aid, 3:6] = n_cmd
            c_mat[aid, 6:9] = v_cmd
            c_mat[aid, 9] = max(0.0, t_hit)

            pred_front_x = x_base + max(0.0, vx_base) * sk.t_approach_s + sk.dx_drift_m
            net_safe = pred_front_x <= sk.x_safe_net_m
            ood_safe = d_ood <= sk.ood_threshold_eta

            if net_safe and ood_safe and feas:
                mask[aid] = 1.0

            if sk.name == "eth_normal_hit" and act.zone_id == 1 and act.recovery_id == 0:
                fb_score = d_ood + (0.0 if net_safe else 5.0) - reach_margin
                if fb_score < best_fallback_score:
                    best_fallback_score = fb_score
                    best_fallback_id = aid

        if float(mask.sum()) < 0.5:
            mask[best_fallback_id] = 1.0
        return mask, c_mat, ood_vec


@dataclass
class PhysicalChancePrediction:
    """Output tuple of `TransitionPhysicalChanceModel` `M_phys` (Section 3.1 Eq. 8)."""

    p_legal: float
    p_fall: float
    p_land_xy: np.ndarray  # (2,)
    t_flight_s: float
    s_next_self: np.ndarray  # (29,)
    t_recovery_s: float
    c_trans: float


def encode_m_phys_features(
    s_self: np.ndarray,
    k_prev: int,
    action: TacticalAction,
    c_a: np.ndarray,
    ood_dist: float,
) -> np.ndarray:
    """Encode `(s_self, k_prev, a, c_a, d_OOD)` into a 56D compact feature vector for `M_phys` (<0.1ms)."""
    kp_oh = np.zeros(MAX_SKILL_SLOTS, dtype=np.float32)
    kp_oh[min(MAX_SKILL_SLOTS - 1, max(0, int(k_prev)))] = 1.0
    ka_oh = np.zeros(MAX_SKILL_SLOTS, dtype=np.float32)
    ka_oh[min(MAX_SKILL_SLOTS - 1, max(0, int(action.skill_id)))] = 1.0
    aim = np.asarray(action.aim_xy_m, dtype=np.float32).reshape(2)
    rdy = np.asarray(action.ready_xy_m, dtype=np.float32).reshape(2)
    return np.concatenate(
        (
            np.asarray(s_self, dtype=np.float32).reshape(SELF_STATE_DIM),
            kp_oh,
            ka_oh,
            aim,
            rdy,
            np.asarray(c_a, dtype=np.float32).reshape(10),
            np.array([float(ood_dist)], dtype=np.float32),
        ),
        axis=0,
    )


class TransitionPhysicalChanceModel(nn.Module):
    """Physics-anchored + Counterfactual-MLP Physical Chance Node `M_phys` (<0.15 ms inference, Eq. 8).

    Combines exact aerodynamic/kinematic baseline physics (flight times, landing coords, S_hub recovery)
    with learned neural residuals trained on 1 kHz / 16 kHz PhysX counterfactual execution records!
    """

    FEAT_DIM = SELF_STATE_DIM + MAX_SKILL_SLOTS * 2 + 2 + 2 + 10 + 1  # 60

    def __init__(self, hidden_dim: int = 128, cfg: ESMSGConfig | None = None):
        super().__init__()
        self.cfg = cfg or ESMSGConfig()
        self.net = nn.Sequential(
            nn.Linear(self.FEAT_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 7),  # [d_logit_legal, d_logit_fall, dx_land, dy_land, dt_flight, dt_rec, dc_trans]
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.is_calibrated = False

    def _analytical_anchor(
        self,
        s_self: np.ndarray,
        k_prev: int,
        action: TacticalAction,
        c_a: np.ndarray,
        ood_dist: float,
    ) -> PhysicalChancePrediction:
        p_hit = c_a[0:3]
        t_hit = max(0.15, float(c_a[9]))
        p_base_xy = s_self[0:2]
        v_base_xy = s_self[3:5]
        dist_to_hit = float(np.linalg.norm(p_hit[:2] - (p_base_xy + 0.18 * v_base_xy)))
        req_v = dist_to_hit / max(0.20, t_hit)

        is_smash = action.skill_name == "jump_smash"
        is_drop = (not is_smash) and (action.zone_name == "front_drop")
        switched = (int(k_prev) != 0) and (int(k_prev) != int(action.skill_id))

        if is_smash:
            # Calibrated to 16 kHz Real-Shuttle Step 32B (`M0_d0_anchor` / `exp2_jump_smash_ours`):
            # ~82-94% legal downward smash, T_flight = 0.418 s, d_land = 1.94 m, <1.5% fall inside S_hub!
            base_logit = 2.25 - 1.25 * max(0.0, dist_to_hit - 0.36) - 0.40 * max(0.0, ood_dist - 2.4)
            if switched:
                base_logit -= 0.12
            fall_logit = -5.4 + 0.75 * max(0.0, ood_dist - 3.4) + 0.85 * max(0.0, req_v - 1.55)
            t_flight = 0.418 + 0.02 * max(0.0, float(action.aim_xy_m[0]) - 3.30)
            t_rec = 0.68
            c_trans = (0.34 if switched else 0.20) + 0.05 * ood_dist
            land_xy = np.array([float(action.aim_xy_m[0]), float(action.aim_xy_m[1])], dtype=np.float32)
        else:
            # Calibrated to 16 kHz / 1 kHz Real-Shuttle eth_normal_hit (~82-92% legal, T_flight ~ 0.74-1.02 s)
            high_pen = 0.25 if float(p_hit[2]) > 1.32 else 0.0
            drop_pen = 0.16 if is_drop else 0.0
            base_logit = 1.95 - 0.95 * max(0.0, req_v - 1.35) - 0.28 * max(0.0, ood_dist - 2.6) - high_pen - drop_pen
            fall_logit = -6.0 + 0.55 * max(0.0, ood_dist - 4.0)
            if self.cfg.shuttle_physics_mode == "eth_real":
                max_x = min(2.75, max(2.05, float(p_hit[0]) + 3.25)) if is_drop else max(2.85, float(p_hit[0]) + 3.85)
                lx = min(float(action.aim_xy_m[0]), max_x)
                t_flight = 0.86 if is_drop else (0.98 + 0.08 * max(0.0, lx - 3.40))
            else:
                lx = float(action.aim_xy_m[0])
                t_flight = 0.88 if is_drop else 1.18
            land_xy = np.array([lx, float(action.aim_xy_m[1])], dtype=np.float32)
            rec_dist = float(np.linalg.norm(p_hit[:2] - np.asarray(action.ready_xy_m, dtype=np.float32)))
            t_rec = 0.36 + 0.24 * rec_dist
            c_trans = (0.20 if switched else 0.06) + 0.04 * ood_dist + 0.04 * rec_dist

        p_legal = float(1.0 / (1.0 + math.exp(-float(np.clip(base_logit, -8.0, 8.0)))))
        p_fall = float(1.0 / (1.0 + math.exp(-float(np.clip(fall_logit, -9.0, 6.0)))))

        # Post-hit robot state converged toward `action.ready_xy_m` inside S_hub
        s_next = s_self.copy().astype(np.float32)
        rdy = np.asarray(action.ready_xy_m, dtype=np.float32)
        # Blend from hit standoff toward recovery ready position depending on flight time available
        standoff_hit = np.array([min(1.06, float(p_hit[0]) - 0.24), float(p_hit[1])], dtype=np.float32)
        alpha_rec = float(np.clip(t_flight / max(0.35, t_rec + 0.25), 0.35, 0.92))
        s_next[0:2] = (1.0 - alpha_rec) * standoff_hit + alpha_rec * rdy
        s_next[2] = 0.315
        rem_vec = rdy - s_next[0:2]
        rem_norm = float(np.linalg.norm(rem_vec))
        s_next[3:5] = (rem_vec / max(1e-4, rem_norm)) * min(0.24, rem_norm * 0.8) if rem_norm > 0.03 else 0.0
        s_next[5:9] = 0.0
        s_next[9:12] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        s_next[12] = 0.0
        s_next[13:17] = 1.0  # 4 feet grounded in S_hub!
        s_next[23:29] = 0.0

        return PhysicalChancePrediction(
            p_legal=p_legal,
            p_fall=p_fall,
            p_land_xy=land_xy,
            t_flight_s=float(t_flight),
            s_next_self=s_next,
            t_recovery_s=float(t_rec),
            c_trans=float(max(0.0, c_trans)),
        )

    @torch.no_grad()
    def predict(
        self,
        s_self: np.ndarray,
        k_prev: int,
        action: TacticalAction,
        c_a: np.ndarray,
        ood_dist: float,
    ) -> PhysicalChancePrediction:
        if action.is_defer:
            return PhysicalChancePrediction(
                p_legal=1.0,
                p_fall=0.0,
                p_land_xy=np.zeros(2, dtype=np.float32),
                t_flight_s=0.10,
                s_next_self=s_self.copy().astype(np.float32),
                t_recovery_s=0.10,
                c_trans=0.01,
            )
        base = self._analytical_anchor(s_self, k_prev, action, c_a, ood_dist)
        if not self.is_calibrated:
            return base

        feat = encode_m_phys_features(s_self, k_prev, action, c_a, ood_dist)
        t_in = torch.from_numpy(feat).to(next(self.net.parameters()).device).unsqueeze(0)
        res = self.net(t_in)[0].cpu().numpy()

        leg_logit = math.log(max(1e-5, base.p_legal) / max(1e-5, 1.0 - base.p_legal)) + float(res[0])
        fall_logit = math.log(max(1e-6, base.p_fall) / max(1e-6, 1.0 - base.p_fall)) + float(res[1])
        p_leg = float(1.0 / (1.0 + math.exp(-float(np.clip(leg_logit, -8.0, 8.0)))))
        p_fl = float(1.0 / (1.0 + math.exp(-float(np.clip(fall_logit, -9.0, 6.0)))))
        land_xy = np.array(
            [
                float(np.clip(base.p_land_xy[0] + 0.50 * res[2], 1.55, 8.10)),
                float(np.clip(base.p_land_xy[1] + 0.50 * res[3], -2.55, 2.55)),
            ],
            dtype=np.float32,
        )
        t_fl = float(np.clip(base.t_flight_s + 0.25 * res[4], 0.26, 1.85))
        t_rc = float(np.clip(base.t_recovery_s + 0.25 * res[5], 0.20, 1.50))
        c_tr = float(max(0.0, base.c_trans + 0.25 * res[6]))
        return PhysicalChancePrediction(
            p_legal=p_leg,
            p_fall=p_fl,
            p_land_xy=land_xy,
            t_flight_s=t_fl,
            s_next_self=base.s_next_self,
            t_recovery_s=t_rc,
            c_trans=c_tr,
        )

    @torch.no_grad()
    def predict_batch(
        self,
        s_self: np.ndarray,
        k_prev: int,
        actions: list[TacticalAction],
        c_mat_rows: np.ndarray,
        ood_vals: np.ndarray,
    ) -> list[PhysicalChancePrediction]:
        """Single batched forward pass across all valid actions (<0.2 ms total for 14 actions!)."""
        bases = [
            self.predict(s_self, k_prev, act, c_mat_rows[i], float(ood_vals[i]))
            if (act.is_defer or (not self.is_calibrated))
            else self._analytical_anchor(s_self, k_prev, act, c_mat_rows[i], float(ood_vals[i]))
            for i, act in enumerate(actions)
        ]
        if not self.is_calibrated:
            return bases

        cal_idx = [i for i, act in enumerate(actions) if not act.is_defer]
        if not cal_idx:
            return bases
        feats = np.stack(
            [encode_m_phys_features(s_self, k_prev, actions[i], c_mat_rows[i], float(ood_vals[i])) for i in cal_idx],
            axis=0,
        )
        t_in = torch.from_numpy(feats).to(next(self.net.parameters()).device)
        res_all = self.net(t_in).cpu().numpy()
        out = list(bases)
        for j, i in enumerate(cal_idx):
            base = bases[i]
            res = res_all[j]
            leg_logit = math.log(max(1e-5, base.p_legal) / max(1e-5, 1.0 - base.p_legal)) + float(res[0])
            fall_logit = math.log(max(1e-6, base.p_fall) / max(1e-6, 1.0 - base.p_fall)) + float(res[1])
            out[i] = PhysicalChancePrediction(
                p_legal=float(1.0 / (1.0 + math.exp(-float(np.clip(leg_logit, -8.0, 8.0))))),
                p_fall=float(1.0 / (1.0 + math.exp(-float(np.clip(fall_logit, -9.0, 6.0))))),
                p_land_xy=np.array(
                    [
                        float(np.clip(base.p_land_xy[0] + 0.50 * res[2], 1.55, 8.10)),
                        float(np.clip(base.p_land_xy[1] + 0.50 * res[3], -2.55, 2.55)),
                    ],
                    dtype=np.float32,
                ),
                t_flight_s=float(np.clip(base.t_flight_s + 0.25 * res[4], 0.26, 1.85)),
                s_next_self=base.s_next_self,
                t_recovery_s=float(np.clip(base.t_recovery_s + 0.25 * res[5], 0.20, 1.50)),
                c_trans=float(max(0.0, base.c_trans + 0.25 * res[6])),
            )
        return out


class NaturalTransitionPrior(nn.Module):
    """Natural skill transition prior `P_nat(k_a | s_self, k_prev)` (Section 3.3 Eq. 13)."""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(SELF_STATE_DIM + MAX_SKILL_SLOTS, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, MAX_SKILL_SLOTS),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.is_trained = False

    @torch.no_grad()
    def skill_priors(self, s_self: np.ndarray, k_prev: int, skill_ids: list[int]) -> dict[int, float]:
        if not self.is_trained:
            # Physics-informed smooth transition prior before supervised fit:
            # slight continuity preference + calm velocity preference for jump-smash initiation
            v_xy = float(np.linalg.norm(s_self[3:5]))
            raw: dict[int, float] = {}
            for sid in skill_ids:
                w = 1.15 if (int(k_prev) == int(sid) and int(k_prev) != 0) else 1.0
                if int(sid) == 2 and v_xy > 0.75:
                    w *= 0.65
                raw[int(sid)] = w
            tot = max(1e-8, sum(raw.values()))
            return {sid: val / tot for sid, val in raw.items()}

        kp = np.zeros(MAX_SKILL_SLOTS, dtype=np.float32)
        kp[min(MAX_SKILL_SLOTS - 1, max(0, int(k_prev)))] = 1.0
        x = np.concatenate((np.asarray(s_self, dtype=np.float32).reshape(SELF_STATE_DIM), kp), axis=0)
        t_x = torch.from_numpy(x).to(next(self.net.parameters()).device).unsqueeze(0)
        logits = self.net(t_x)[0].cpu().numpy()
        vals = {int(sid): math.exp(float(np.clip(logits[min(MAX_SKILL_SLOTS - 1, int(sid))], -10.0, 10.0))) for sid in skill_ids}
        tot = max(1e-8, sum(vals.values()))
        return {sid: v / tot for sid, v in vals.items()}


class OpponentReachabilityModel:
    """Opponent Reachability, Forced-Error Probability & Adversarial Return Generator `T_opp` (Eq. 9-10)."""

    def __init__(self, cfg: ESMSGConfig | None = None, *, alpha_opp: float = 5.6):
        self.cfg = cfg or ESMSGConfig()
        self.alpha_opp = float(alpha_opp)

    def compute_reach_time(
        self,
        s_opp: np.ndarray,
        p_land_xy: np.ndarray,
        theta_opp: np.ndarray,
    ) -> float:
        """Exact Eq. 9: reaction delay + sprint time + momentum-reversal braking time."""
        p_opp = np.asarray(s_opp[0:2], dtype=np.float64)
        v_opp = np.asarray(s_opp[2:4], dtype=np.float64)
        p_land = np.asarray(p_land_xy, dtype=np.float64).reshape(2)

        v_max = max(1.5, float(theta_opp[0]))
        a_max = max(2.0, float(theta_opp[1]))
        tau_react = max(0.08, float(theta_opp[2]))

        dp = p_land - p_opp
        dist = float(np.linalg.norm(dp))
        # Effective arm+racket lunge reach (~0.35 m) + finite-acceleration triangular/trapezoidal sprint kinematics
        eff_dist = max(0.0, dist - 0.35)
        d_crit = (v_max * v_max) / (2.0 * a_max)
        if eff_dist <= d_crit:
            t_sprint = math.sqrt(2.0 * eff_dist / a_max)
        else:
            t_sprint = (v_max / (2.0 * a_max)) + (eff_dist / v_max)
        along_dot = float(np.dot(dp, v_opp)) / (dist + 1e-4)
        t_help = min(0.45 * t_sprint, max(0.0, along_dot) / (2.0 * a_max))
        rev_dot = max(0.0, float(-np.dot(dp, v_opp)))
        t_rev = rev_dot / (dist * a_max + 1e-4)
        return float(tau_react + max(0.0, t_sprint - t_help) + t_rev)

    def forced_miss_prob(
        self,
        s_opp: np.ndarray,
        p_land_xy: np.ndarray,
        t_flight_s: float,
        theta_opp: np.ndarray,
    ) -> tuple[float, float]:
        """Exact Eq. 10: returns `(P_opp_miss, T_reach)`."""
        t_reach = self.compute_reach_time(s_opp, p_land_xy, theta_opp)
        margin = t_reach - float(t_flight_s)
        p_miss = 1.0 / (1.0 + math.exp(-float(np.clip(self.alpha_opp * margin, -12.0, 12.0))))
        return float(p_miss), float(t_reach)

    def opponent_counter_kill_prob(
        self,
        state: MacroGameState,
        chance_pred: PhysicalChancePrediction,
    ) -> float:
        """Probability that an unpressured opponent directly finishes the point against our open court.

        Captures two core badminton tactical truths:
          1. Feeding a low-pressure center ball (`T_reach << T_flight`) allows the opponent to smash/kill.
          2. Poor post-hit recovery pre-positioning (`r*` leaving >1.4m open court exposed) increases counter-kill loss.
        """
        _pm, t_reach = self.forced_miss_prob(
            state.s_opp, chance_pred.p_land_xy, chance_pred.t_flight_s, state.theta_opp
        )
        slack_s = float(chance_pred.t_flight_s - t_reach)  # Large positive when opponent has abundant prep time
        our_xy = chance_pred.s_next_self[0:2]
        open_y = (-1.24 if float(our_xy[1]) >= 0.0 else +1.24) if self.cfg.shuttle_physics_mode == "eth_real" else (-1.45 if float(our_xy[1]) >= 0.0 else +1.45)
        back_open_x = -0.02 if self.cfg.shuttle_physics_mode == "eth_real" else -0.92
        front_pivot_x = 0.46 if self.cfg.shuttle_physics_mode == "eth_real" else 0.25
        open_x = back_open_x if float(our_xy[0]) > front_pivot_x else +0.76
        open_gap_m = float(np.hypot(open_x - float(our_xy[0]), open_y - float(our_xy[1])))

        # Sigmoid over opponent preparation slack + open-court exposure gap
        logit = -2.35 + 3.40 * (slack_s - 0.36) + 1.15 * max(0.0, open_gap_m - 1.32)
        return float(np.clip(1.0 / (1.0 + math.exp(-float(np.clip(logit, -8.0, 8.0)))), 0.01, 0.62))

    def generate_opponent_responses(
        self,
        state: MacroGameState,
        chance_pred: PhysicalChancePrediction,
        *,
        rng: np.random.Generator | None = None,
    ) -> list[tuple[float, MacroGameState]]:
        """Generate `(branch_prob, S_next)` opponent return branches when opponent saves (`1 - P_opp_miss`).

        Key physical tactical dynamic (Section 3.1.2):
          - Under heavy time/displacement pressure (`T_reach - T_flight > -0.18 s`), opponent is forced into a
            passive defensive lift -> high probability of a front/mid-court high clear (`x ~ 0.98 m, z ~ 1.78 m`)
            that unlocks our Jump-Smash finisher on shot `t+1`!
          - Under low pressure (`T_reach << T_flight`), opponent attacks our open court corner furthest from
            `s_next_self` (`p_ready`), punishing poor recovery pre-positioning or reckless jump-smashes!
        """
        _p_miss, t_reach = self.forced_miss_prob(
            state.s_opp, chance_pred.p_land_xy, chance_pred.t_flight_s, state.theta_opp
        )
        pressure = float(np.clip((t_reach - chance_pred.t_flight_s + 0.34) / 0.42, 0.06, 0.92))

        p_land = chance_pred.p_land_xy
        p_opp_prev = state.s_opp[0:2]
        dp = p_land - p_opp_prev
        d_norm = float(np.linalg.norm(dp))
        # Opponent arrives near p_land carrying velocity along dp, then starts drifting back toward (4.5, 0.0)
        v_arr = (dp / max(1e-4, d_norm)) * min(float(state.theta_opp[0]) * 0.55, d_norm / max(0.30, chance_pred.t_flight_s))
        s_opp_next_high = np.array([p_land[0], p_land[1], v_arr[0] * 0.45, v_arr[1] * 0.45, 1.0], dtype=np.float32)
        s_opp_next_atk = np.array([p_land[0], p_land[1], -0.5, -0.35 * np.sign(p_land[1]), 2.0], dtype=np.float32)

        # Attack target aims away from our post-hit position `s_next_self[0:2]` inside physical court envelope!
        our_xy = chance_pred.s_next_self[0:2]
        open_y = (-1.24 if float(our_xy[1]) >= 0.0 else +1.24) if self.cfg.shuttle_physics_mode == "eth_real" else (-1.45 if float(our_xy[1]) >= 0.0 else +1.45)
        back_open_x = -0.02 if self.cfg.shuttle_physics_mode == "eth_real" else -0.92
        front_pivot_x = 0.46 if self.cfg.shuttle_physics_mode == "eth_real" else 0.25
        open_x = back_open_x if float(our_xy[0]) > front_pivot_x else +0.76

        drag_k = self.cfg.drag_k
        p0_ball = np.array([float(np.clip(p_land[0], 1.80, 7.60)), float(np.clip(p_land[1], -2.2, 2.2)), 1.15], dtype=np.float32)

        # Branch 1: Passive high front-court lift (sets up Jump-Smash at x ~ 0.96..1.08 m, z ~ 1.74 m!)
        v0_high = self._solve_incoming_launch_vel(p0_ball, target_xyz=np.array([1.00, 0.16 * np.sign(-p_land[1]), 1.74]), t_flight=1.16, drag_k=drag_k)
        traj_high = build_causal_trajectory_cluster_rk4(p0_ball, v0_high, drag_k=drag_k, horizon_s=1.55, dt_s=0.035, obs_frames=10)
        st_high = MacroGameState(
            s_self=chance_pred.s_next_self.copy(),
            s_opp=s_opp_next_high,
            traj_ball=traj_high,
            k_prev=int(state.k_prev),
            theta_opp=state.theta_opp.copy(),
            shot_index=state.shot_index + 1,
            allow_defer=False,
        )

        # Branch 2: Aggressive corner drive/clear to our open court!
        v0_atk = self._solve_incoming_launch_vel(p0_ball, target_xyz=np.array([open_x, open_y, 1.04]), t_flight=0.96, drag_k=drag_k)
        traj_atk = build_causal_trajectory_cluster_rk4(p0_ball, v0_atk, drag_k=drag_k, horizon_s=1.42, dt_s=0.035, obs_frames=10)
        st_atk = MacroGameState(
            s_self=chance_pred.s_next_self.copy(),
            s_opp=s_opp_next_atk,
            traj_ball=traj_atk,
            k_prev=int(state.k_prev),
            theta_opp=state.theta_opp.copy(),
            shot_index=state.shot_index + 1,
            allow_defer=False,
        )

        if rng is not None:
            # Sample single realized next state during actual rally simulation
            pick_high = bool(rng.random() < pressure)
            return [(1.0, st_high if pick_high else st_atk)]
        return [(pressure, st_high), (1.0 - pressure, st_atk)]

    def batch_generate_leaf_summaries(
        self,
        state: MacroGameState,
        cps: list[PhysicalChancePrediction],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized `(2*U, 3)` batched RK4 leaf summary generator (<0.45 ms total for all zones!).

        Returns:
          - `pressures`: (U,) branch_0 high-lift probabilities
          - `s_opp_pairs`: (U, 2, 5) `[s_opp_high, s_opp_atk]`
          - `traj_summaries`: (U, 2, 17) 17D trajectory summaries matching `encode_macro_state_vector`
        """
        u_cnt = len(cps)
        pressures = np.zeros(u_cnt, dtype=np.float32)
        s_opp_pairs = np.zeros((u_cnt, 2, 5), dtype=np.float32)
        p0_list = np.zeros((2 * u_cnt, 3), dtype=np.float64)
        tgt_list = np.zeros((2 * u_cnt, 3), dtype=np.float64)
        tf_list = np.zeros(2 * u_cnt, dtype=np.float64)

        p_opp_prev = state.s_opp[0:2]
        is_eth_real = self.cfg.shuttle_physics_mode == "eth_real"
        back_open_x = -0.02 if is_eth_real else -0.92
        front_pivot_x = 0.46 if is_eth_real else 0.25

        for idx, cp in enumerate(cps):
            _pm, t_reach = self.forced_miss_prob(state.s_opp, cp.p_land_xy, cp.t_flight_s, state.theta_opp)
            pressures[idx] = float(np.clip((t_reach - cp.t_flight_s + 0.34) / 0.42, 0.06, 0.92))
            p_land = cp.p_land_xy
            dp = p_land - p_opp_prev
            d_norm = float(np.linalg.norm(dp))
            v_arr = (dp / max(1e-4, d_norm)) * min(float(state.theta_opp[0]) * 0.55, d_norm / max(0.30, cp.t_flight_s))
            s_opp_pairs[idx, 0] = [p_land[0], p_land[1], v_arr[0] * 0.45, v_arr[1] * 0.45, 1.0]
            s_opp_pairs[idx, 1] = [p_land[0], p_land[1], -0.5, -0.35 * np.sign(p_land[1]), 2.0]

            our_xy = cp.s_next_self[0:2]
            open_y = (-1.24 if float(our_xy[1]) >= 0.0 else +1.24) if is_eth_real else (-1.45 if float(our_xy[1]) >= 0.0 else +1.45)
            open_x = back_open_x if float(our_xy[0]) > front_pivot_x else +0.76
            p0_b = [float(np.clip(p_land[0], 1.80, 7.60)), float(np.clip(p_land[1], -2.2, 2.2)), 1.15]

            p0_list[2 * idx] = p0_b
            tgt_list[2 * idx] = [1.00, 0.16 * np.sign(-p_land[1]), 1.74]
            tf_list[2 * idx] = 1.16

            p0_list[2 * idx + 1] = p0_b
            tgt_list[2 * idx + 1] = [open_x, open_y, 1.04]
            tf_list[2 * idx + 1] = 0.96

        # Batched 2-step drag-aware RK4 launch solver across all 2*U branches simultaneously!
        dk = float(self.cfg.drag_k)
        dp_all = tgt_list - p0_list
        tf_col = tf_list[:, None]
        if dk > 0.10:
            l_aero = 1.0 / dk
            vx = np.sign(dp_all[:, 0]) * (l_aero / tf_list) * (np.exp(np.minimum(2.3, np.abs(dp_all[:, 0]) / l_aero)) - 1.0)
            vy = np.sign(dp_all[:, 1]) * (l_aero / tf_list) * (np.exp(np.minimum(1.6, np.abs(dp_all[:, 1]) / l_aero)) - 1.0)
            vz = ((dp_all[:, 2] + 0.5 * 9.81 * tf_list * tf_list) / tf_list) * 1.32
        else:
            vx = dp_all[:, 0] / tf_list
            vy = dp_all[:, 1] / tf_list
            vz = (dp_all[:, 2] + 0.5 * 9.81 * tf_list * tf_list) / tf_list
        v0_all = np.stack((vx, vy, vz), axis=-1)
        scale = 1.45 if dk > 0.10 else 0.95
        dt_shoot = tf_col / 12.0
        for _ in range(2):
            p_s = p0_list.copy()
            v_s = v0_all.copy()
            for _st in range(12):
                p_s, v_s = _rk4_step_np(p_s, v_s, dt_shoot, dk)
            v0_all = v0_all + scale * (tgt_list - p_s) / tf_col
        if dk > 0.10:
            v0_all[:, 2] = np.where(v0_all[:, 2] < 5.5, np.maximum(v0_all[:, 2], 7.2), v0_all[:, 2])

        # Batched forward RK4 trajectory integration (38 steps @ dt=0.04s -> horizon 1.52s)
        n_steps = 38
        dt_f = 0.04
        i_early = n_steps // 4
        i_mid = n_steps // 2
        p_cur = p0_list.copy()
        v_cur = v0_all.copy()
        p_early = np.zeros_like(p_cur)
        v_early = np.zeros_like(v_cur)
        p_mid = np.zeros_like(p_cur)
        v_mid = np.zeros_like(v_cur)
        t_mid = float((i_mid + 1) * dt_f)

        for st_i in range(n_steps):
            alive = (p_cur[:, 2:3] > 0.02)
            p_nxt, v_nxt = _rk4_step_np(p_cur, v_cur, dt_f, dk)
            p_cur = np.where(alive, p_nxt, p_cur)
            v_cur = np.where(alive, v_nxt, 0.0)
            if st_i == i_early:
                p_early = p_cur.copy()
                v_early = v_cur.copy()
            elif st_i == i_mid:
                p_mid = p_cur.copy()
                v_mid = v_cur.copy()
        p_late = p_cur

        # cov_trace for obs_frames=10, pos_noise_std=0.006 -> frame_scale=1.2, sigma2=(0.0072)^2*18=0.000933, trace=3.3*sigma2=0.00308
        meta_cols = np.broadcast_to(np.array([[t_mid, 0.00308]], dtype=np.float32), (2 * u_cnt, 2))
        summaries_flat = np.concatenate(
            (
                p_early.astype(np.float32),
                v_early.astype(np.float32),
                p_mid.astype(np.float32),
                v_mid.astype(np.float32),
                p_late.astype(np.float32),
                meta_cols,
            ),
            axis=-1,
        )  # (2*U, 17)
        return pressures, s_opp_pairs, summaries_flat.reshape(u_cnt, 2, 17)

    @staticmethod
    def _solve_incoming_launch_vel(
        p0: np.ndarray,
        target_xyz: np.ndarray,
        t_flight: float,
        drag_k: float,
    ) -> np.ndarray:
        """Fast pure-NumPy 3-step drag-aware RK4 launch solver (<0.02 ms) from opponent racket `p0` to `target_xyz`."""
        p_init = np.asarray(p0, dtype=np.float64).reshape(3)
        t_tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        dp = t_tgt - p_init
        tf = max(0.45, float(t_flight))
        dk = float(drag_k)
        if dk > 0.10:
            l_aero = 1.0 / dk
            vx = np.sign(dp[0]) * (l_aero / tf) * (math.exp(min(2.3, abs(dp[0]) / l_aero)) - 1.0)
            vy = np.sign(dp[1]) * (l_aero / tf) * (math.exp(min(1.6, abs(dp[1]) / l_aero)) - 1.0)
            vz = ((dp[2] + 0.5 * 9.81 * tf * tf) / tf) * 1.32
        else:
            vx = dp[0] / tf
            vy = dp[1] / tf
            vz = (dp[2] + 0.5 * 9.81 * tf * tf) / tf

        v0 = np.array([vx, vy, vz], dtype=np.float64)
        n_st = 16
        dt = tf / n_st
        scale = 1.45 if dk > 0.10 else 0.95
        for _ in range(3):
            p = p_init.copy()
            v = v0.copy()
            for _s in range(n_st):
                p, v = _rk4_step_np(p, v, dt, dk)
            v0 = v0 + scale * (t_tgt - p) / tf
        if v0[2] < 5.5 and dk > 0.10:
            v0[2] = max(v0[2], 7.2)
        return v0.astype(np.float32)


def encode_macro_state_vector(state: MacroGameState) -> np.ndarray:
    """Encode `MacroGameState` `S_t` into a fixed 57D input vector for State Tower `E_s`."""
    tb = state.traj_ball
    n_t = len(tb.times_s)
    i_early = min(n_t - 1, max(0, n_t // 4))
    i_mid = min(n_t - 1, max(0, n_t // 2))
    i_late = n_t - 1
    traj_summary = np.concatenate(
        (
            tb.positions_m[i_early],
            tb.velocities_mps[i_early],
            tb.positions_m[i_mid],
            tb.velocities_mps[i_mid],
            tb.positions_m[i_late],
            np.array([float(tb.times_s[i_mid]), float(tb.cov_trace)], dtype=np.float32),
        ),
        axis=0,
    )  # 17D
    kp_oh = np.zeros(3, dtype=np.float32)
    kp_oh[min(2, max(0, int(state.k_prev)))] = 1.0
    return np.concatenate(
        (
            np.asarray(state.s_self, dtype=np.float32).reshape(SELF_STATE_DIM),  # 29
            np.asarray(state.s_opp, dtype=np.float32).reshape(OPP_STATE_DIM),  # 5
            np.asarray(state.theta_opp, dtype=np.float32).reshape(OPP_BELIEF_DIM),  # 3
            kp_oh,  # 3
            traj_summary.astype(np.float32),  # 17
        ),
        axis=0,
    )  # Total = 57D


class DualTowerAlphaZeroNet(nn.Module):
    """Skill-Count-Agnostic State-Action Dual-Tower Network `f_theta = (p_theta, v_theta, Q_theta)` (Eq. 11-12, 16)."""

    STATE_IN_DIM = 57

    def __init__(self, state_emb_dim: int = 128, action_emb_dim: int = 64):
        super().__init__()
        self.state_emb_dim = int(state_emb_dim)
        self.action_emb_dim = int(action_emb_dim)

        self.state_tower = nn.Sequential(
            nn.Linear(self.STATE_IN_DIM, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, self.state_emb_dim),
            nn.LayerNorm(self.state_emb_dim),
            nn.SiLU(),
        )

        self.skill_emb = nn.Embedding(MAX_SKILL_SLOTS, 16)
        self.zone_emb = nn.Embedding(MAX_ZONE_SLOTS, 16)
        self.rec_emb = nn.Embedding(MAX_REC_SLOTS, 8)
        # Action continuous inputs: c_a (10) + d_OOD (1) + is_defer (1) = 12 -> + 16 + 16 + 8 = 52
        self.action_tower = nn.Sequential(
            nn.Linear(52, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, self.action_emb_dim),
            nn.LayerNorm(self.action_emb_dim),
            nn.SiLU(),
        )

        fusion_dim = self.state_emb_dim + self.action_emb_dim
        self.policy_head = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        # Discrete Q-head Q_theta(S, a) for Stage 1 Exact Discrete CQL cold-start (Eq. 16)
        self.q_head = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(self.state_emb_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def encode_actions(
        self,
        catalog: ActionCatalog,
        c_mat: torch.Tensor,
        ood_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Encode all `N_A` actions `(B, N_A, 64)` independently of total action count `N_A`."""
        bsz, n_a, _ = c_mat.shape
        dev = c_mat.device
        s_ids = torch.tensor(
            [min(MAX_SKILL_SLOTS - 1, max(0, a.skill_id)) for a in catalog.actions], dtype=torch.long, device=dev
        ).unsqueeze(0).expand(bsz, n_a)
        z_ids = torch.tensor(
            [min(MAX_ZONE_SLOTS - 1, max(0, a.zone_id + 1)) for a in catalog.actions], dtype=torch.long, device=dev
        ).unsqueeze(0).expand(bsz, n_a)
        r_ids = torch.tensor(
            [min(MAX_REC_SLOTS - 1, max(0, a.recovery_id + 1)) for a in catalog.actions], dtype=torch.long, device=dev
        ).unsqueeze(0).expand(bsz, n_a)
        defer_f = torch.tensor(
            [1.0 if a.is_defer else 0.0 for a in catalog.actions], dtype=torch.float32, device=dev
        ).view(1, n_a, 1).expand(bsz, n_a, 1)

        x_act = torch.cat(
            (
                self.skill_emb(s_ids),
                self.zone_emb(z_ids),
                self.rec_emb(r_ids),
                c_mat,
                ood_vec.unsqueeze(-1),
                defer_f,
            ),
            dim=-1,
        )
        return self.action_tower(x_act)

    def forward(
        self,
        state_vec: torch.Tensor,
        catalog: ActionCatalog,
        c_mat: torch.Tensor,
        ood_vec: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(probs [B, N_A], value [B], q_values [B, N_A])`."""
        e_s = self.state_tower(state_vec)  # (B, 128)
        e_a = self.encode_actions(catalog, c_mat, ood_vec)  # (B, N_A, 64)
        e_s_exp = e_s.unsqueeze(1).expand(-1, e_a.shape[1], -1)
        fused = torch.cat((e_s_exp, e_a), dim=-1)

        logits = self.policy_head(fused).squeeze(-1)
        masked_logits = torch.where(valid_mask > 0.5, logits, torch.full_like(logits, -1e9))
        probs = F.softmax(masked_logits, dim=-1)

        val = torch.tanh(self.value_head(e_s).squeeze(-1))
        q_vals = torch.tanh(self.q_head(fused).squeeze(-1)) * 1.25
        return probs, val, q_vals

    @torch.no_grad()
    def predict_values_only(self, state_vecs: torch.Tensor) -> torch.Tensor:
        """Ultra-fast leaf value evaluation `v_theta(S_next)` (skips Action Tower & ballistic solves!)."""
        return torch.tanh(self.value_head(self.state_tower(state_vecs)).squeeze(-1))


@dataclass
class _EdgeStats:
    visits: int = 0
    q_sum: float = 0.0
    prior_tilde: float = 0.0
    chance_pred: PhysicalChancePrediction | None = None
    leaf_neg_v_opp: float | None = None
    opp_branches: list[tuple[float, MacroGameState]] | None = None
    opp_children: list["_DecisionNode | None"] | None = None

    @property
    def q_mean(self) -> float:
        return self.q_sum / self.visits if self.visits > 0 else 0.0


@dataclass
class _DecisionNode:
    state: MacroGameState
    valid_mask: np.ndarray
    c_mat: np.ndarray
    ood_vec: np.ndarray
    v_net: float
    edges: dict[int, _EdgeStats]


class EmbodiedStochasticMCTS:
    """Naturalness-Weighted Stochastic PUCT MCTS with Physical Chance & Opponent Nodes (Section 3.3)."""

    def __init__(
        self,
        catalog: ActionCatalog,
        cfg: ESMSGConfig,
        net: DualTowerAlphaZeroNet,
        ood_barrier: GMMInitiationOODBarrier,
        m_phys: TransitionPhysicalChanceModel,
        p_nat: NaturalTransitionPrior,
        t_opp: OpponentReachabilityModel,
        *,
        device: str = "cpu",
    ):
        self.catalog = catalog
        self.cfg = cfg
        self.net = net
        self.ood_barrier = ood_barrier
        self.m_phys = m_phys
        self.p_nat = p_nat
        self.t_opp = t_opp
        self.device = torch.device(device)

    def _expand_node(
        self,
        state: MacroGameState,
        *,
        lambda_p: float,
        shooting_iters: int = 2,
    ) -> _DecisionNode:
        mask, c_mat, ood_vec = self.ood_barrier.compute_action_legality_and_geometry(
            state, self.catalog, self.cfg, shooting_iters=shooting_iters
        )
        s_vec = encode_macro_state_vector(state)

        with torch.no_grad():
            p_t, v_t, _q_t = self.net(
                torch.from_numpy(s_vec).to(self.device).unsqueeze(0),
                self.catalog,
                torch.from_numpy(c_mat).to(self.device).unsqueeze(0),
                torch.from_numpy(ood_vec).to(self.device).unsqueeze(0),
                torch.from_numpy(mask).to(self.device).unsqueeze(0),
            )
            p_pol = p_t[0].cpu().numpy()
            v_val = float(v_t[0].item())

        # Natural transition prior modification P_tilde(S, a) (Eq. 13)
        skill_ids = sorted(self.catalog.skills.keys())
        nat_map = self.p_nat.skill_priors(state.s_self, state.k_prev, skill_ids) if lambda_p > 1e-6 else {}

        raw_tilde = np.zeros(len(self.catalog), dtype=np.float64)
        for aid, act in enumerate(self.catalog.actions):
            if mask[aid] < 0.5:
                continue
            p_base = max(1e-6, float(p_pol[aid]))
            if lambda_p > 1e-6 and not act.is_defer:
                pn = nat_map.get(act.skill_id, 1.0 / max(1, len(skill_ids)))
                raw_tilde[aid] = p_base * ((pn + 1e-3) ** float(lambda_p))
            else:
                raw_tilde[aid] = p_base

        tot = float(raw_tilde.sum())
        if tot <= 1e-12:
            raw_tilde = mask.astype(np.float64) / max(1.0, float(mask.sum()))
        else:
            raw_tilde /= tot

        valid_aids = [aid for aid in range(len(self.catalog)) if mask[aid] > 0.5]
        valid_acts = [self.catalog[aid] for aid in valid_aids]
        batch_cp = self.m_phys.predict_batch(
            state.s_self,
            state.k_prev,
            valid_acts,
            c_mat[valid_aids],
            ood_vec[valid_aids],
        )

        # Batch leaf opponent-return state value evaluation in ONE vectorized NumPy + PyTorch pass (<0.5 ms!),
        # deduplicating opponent trajectory RK4 integration across identical (skill_id, zone_id) landing zones!
        phys_indices = [idx for idx, act in enumerate(valid_acts) if not act.is_defer]
        leaf_vals_map: dict[int, float] = {}
        if phys_indices:
            unique_keys: list[tuple[int, int]] = []
            unique_cps: list[PhysicalChancePrediction] = []
            key_to_uidx: dict[tuple[int, int], int] = {}
            for idx in phys_indices:
                act = valid_acts[idx]
                zkey = (act.skill_id, act.zone_id)
                if zkey not in key_to_uidx:
                    key_to_uidx[zkey] = len(unique_keys)
                    unique_keys.append(zkey)
                    unique_cps.append(batch_cp[idx])

            pressures, s_opp_pairs, traj_sums = self.t_opp.batch_generate_leaf_summaries(state, unique_cps)
            leaf_s_batch = np.zeros((2 * len(phys_indices), 57), dtype=np.float32)
            leaf_p0 = np.zeros(len(phys_indices), dtype=np.float32)
            theta_f = np.asarray(state.theta_opp, dtype=np.float32).reshape(OPP_BELIEF_DIM)

            for pair_i, idx in enumerate(phys_indices):
                act = valid_acts[idx]
                cp_i = batch_cp[idx]
                uidx = key_to_uidx[(act.skill_id, act.zone_id)]
                leaf_p0[pair_i] = pressures[uidx]
                kp_oh = np.zeros(3, dtype=np.float32)
                kp_oh[min(2, max(0, int(act.skill_id)))] = 1.0
                s_self_next = cp_i.s_next_self

                r0 = 2 * pair_i
                r1 = r0 + 1
                leaf_s_batch[r0, 0:29] = s_self_next
                leaf_s_batch[r0, 29:34] = s_opp_pairs[uidx, 0]
                leaf_s_batch[r0, 34:37] = theta_f
                leaf_s_batch[r0, 37:40] = kp_oh
                leaf_s_batch[r0, 40:57] = traj_sums[uidx, 0]

                leaf_s_batch[r1, 0:29] = s_self_next
                leaf_s_batch[r1, 29:34] = s_opp_pairs[uidx, 1]
                leaf_s_batch[r1, 34:37] = theta_f
                leaf_s_batch[r1, 37:40] = kp_oh
                leaf_s_batch[r1, 40:57] = traj_sums[uidx, 1]

            with torch.no_grad():
                v_all = self.net.predict_values_only(torch.from_numpy(leaf_s_batch).to(self.device)).cpu().numpy()
            for pair_i, idx in enumerate(phys_indices):
                p0 = float(leaf_p0[pair_i])
                leaf_vals_map[idx] = p0 * float(v_all[2 * pair_i]) + (1.0 - p0) * float(v_all[2 * pair_i + 1])

        edges = {
            aid: _EdgeStats(
                visits=0,
                q_sum=0.0,
                prior_tilde=float(raw_tilde[aid]),
                chance_pred=batch_cp[idx],
                leaf_neg_v_opp=leaf_vals_map.get(idx),
            )
            for idx, aid in enumerate(valid_aids)
        }
        return _DecisionNode(
            state=state,
            valid_mask=mask,
            c_mat=c_mat,
            ood_vec=ood_vec,
            v_net=v_val,
            edges=edges,
        )

    def _select_puct_action(self, node: _DecisionNode) -> int:
        """Exact Eq. 12: select valid action maximizing `Q(S, a) + c_puct * P_tilde(S, a) * sqrt(sum N) / (1 + N)`."""
        total_n = sum(e.visits for e in node.edges.values())
        sqrt_tot = math.sqrt(max(1.0, float(total_n)))
        best_aid = -1
        best_ucb = -1e18
        for aid, edge in node.edges.items():
            ucb = edge.q_mean + float(self.cfg.c_puct) * edge.prior_tilde * (sqrt_tot / (1.0 + edge.visits))
            if ucb > best_ucb:
                best_ucb = ucb
                best_aid = aid
        return best_aid

    def _simulate(
        self,
        node: _DecisionNode,
        *,
        depth: int,
        max_depth: int,
        lambda_style: float,
        lambda_p: float,
    ) -> float:
        """Recursive Stochastic MCTS simulation returning expected value from OUR zero-sum perspective."""
        if depth >= max_depth:
            return node.v_net

        aid = self._select_puct_action(node)
        edge = node.edges[aid]
        act = self.catalog[aid]

        if act.is_defer:
            # Root DEFER waits 100 ms -> slight observation refinement bonus without physical risk
            q_exp = float(np.clip(node.v_net + 0.02 * node.state.traj_ball.cov_trace - 0.01, -1.0, 1.0))
            edge.visits += 1
            edge.q_sum += q_exp
            return q_exp

        if edge.chance_pred is None:
            edge.chance_pred = self.m_phys.predict(
                node.state.s_self,
                node.state.k_prev,
                act,
                node.c_mat[aid],
                float(node.ood_vec[aid]),
            )
        cp = edge.chance_pred

        p_miss, _t_reach = self.t_opp.forced_miss_prob(
            node.state.s_opp, cp.p_land_xy, cp.t_flight_s, node.state.theta_opp
        )
        p_opp_kill = self.t_opp.opponent_counter_kill_prob(node.state, cp)

        # Evaluate continuation value `-V_opp(S_next) == +V_self(S_next)` across opponent return branches
        # Standard progressive MCTS leaf expansion: initial visits use batched `v_theta(S_next)` (<0.05 ms),
        # while top contenders (`edge.visits >= 7`) expand depth+1 child trees with fast analytical geometry (<0.4 ms)!
        if (
            depth + 1 >= max_depth
            or edge.visits < 7
            or node.state.shot_index + 1 >= self.cfg.max_rally_shots
        ):
            if edge.leaf_neg_v_opp is None:
                branches = self.t_opp.generate_opponent_responses(node.state, cp, rng=None)
                s_batch = []
                probs_b = []
                for prob_b, st_b in branches:
                    st_b.k_prev = act.skill_id
                    probs_b.append(float(prob_b))
                    s_batch.append(encode_macro_state_vector(st_b))
                vals = self.net.predict_values_only(torch.from_numpy(np.stack(s_batch, axis=0)).to(self.device)).cpu().numpy()
                edge.leaf_neg_v_opp = float(sum(p * float(v) for p, v in zip(probs_b, vals)))
            neg_v_opp = edge.leaf_neg_v_opp
        else:
            if edge.opp_branches is None:
                branches = self.t_opp.generate_opponent_responses(node.state, cp, rng=None)
                for _pb, st_b in branches:
                    st_b.k_prev = act.skill_id
                edge.opp_branches = branches
                edge.opp_children = [None] * len(branches)
            assert edge.opp_children is not None
            u = (edge.visits * 0.61803398875) % 1.0
            acc = 0.0
            chosen_idx = len(edge.opp_branches) - 1
            for idx_b, (prob_b, _st_b) in enumerate(edge.opp_branches):
                acc += prob_b
                if u <= acc:
                    chosen_idx = idx_b
                    break
            if edge.opp_children[chosen_idx] is None:
                edge.opp_children[chosen_idx] = self._expand_node(
                    edge.opp_branches[chosen_idx][1], lambda_p=lambda_p, shooting_iters=0
                )
            chosen_child = edge.opp_children[chosen_idx]
            assert chosen_child is not None
            neg_v_opp = self._simulate(
                chosen_child,
                depth=depth + 1,
                max_depth=max_depth,
                lambda_style=lambda_style,
                lambda_p=lambda_p,
            )

        # Exact Eq. 14: 1-step Expected Bellman Backup across Physical Chance Node & Opponent Node!
        fault_term = (1.0 - cp.p_legal) * (-1.0 - float(self.cfg.beta_fall) * cp.p_fall)
        opp_save_cont = p_opp_kill * (-1.0) + (1.0 - p_opp_kill) * (float(self.cfg.gamma) * neg_v_opp)
        legal_term = cp.p_legal * (
            p_miss * 1.0
            + (1.0 - p_miss) * opp_save_cont
            - float(lambda_style) * cp.c_trans
        )
        q_exp = float(np.clip(fault_term + legal_term, -2.5, 1.2))
        edge.visits += 1
        edge.q_sum += q_exp
        return q_exp

    def search(
        self,
        state: MacroGameState,
        *,
        n_sims: int | None = None,
        temperature: float = 0.0,
        lambda_style: float | None = None,
        lambda_p: float | None = None,
        current_committed_action_id: int | None = None,
        max_depth: int = 1,
    ) -> dict[str, Any]:
        """Run `N_sim` Stochastic MCTS simulations (<8 ms @ 40 sims) and return improved policy `pi_MCTS` & `a*`."""
        t0 = time.perf_counter()
        sims = int(self.cfg.n_mcts_sims if n_sims is None else n_sims)
        lam_s = float(self.cfg.lambda_style if lambda_style is None else lambda_style)
        lam_p = float(self.cfg.lambda_prior_nat if lambda_p is None else lambda_p)

        root = self._expand_node(state, lambda_p=lam_p)
        for _ in range(max(1, sims)):
            self._simulate(root, depth=0, max_depth=max_depth, lambda_style=lam_s, lambda_p=lam_p)

        n_a = len(self.catalog)
        counts = np.zeros(n_a, dtype=np.float64)
        q_vals = np.full(n_a, -2.0, dtype=np.float32)
        for aid, edge in root.edges.items():
            counts[aid] = float(edge.visits)
            q_vals[aid] = float(edge.q_mean)

        if temperature <= 1e-3:
            best_aid = int(np.argmax(counts))
            pi_mcts = np.zeros(n_a, dtype=np.float32)
            pi_mcts[best_aid] = 1.0
        else:
            inv_t = 1.0 / float(temperature)
            powered = np.power(counts, inv_t)
            tot = float(powered.sum())
            pi_mcts = (powered / max(1e-12, tot)).astype(np.float32)
            best_aid = int(np.argmax(pi_mcts))

        # Pre-commitment value hysteresis gate (Section 3.3: prevents sensor-noise action oscillation!)
        if (
            current_committed_action_id is not None
            and int(current_committed_action_id) in root.edges
            and int(current_committed_action_id) != best_aid
        ):
            q_curr = float(root.edges[int(current_committed_action_id)].q_mean)
            q_new = float(root.edges[best_aid].q_mean)
            if q_new <= q_curr + float(self.cfg.hysteresis_delta_q):
                best_aid = int(current_committed_action_id)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "action_id": best_aid,
            "action": self.catalog[best_aid],
            "pi_mcts": pi_mcts,
            "visit_counts": counts.astype(np.int32),
            "q_values": q_vals,
            "valid_mask": root.valid_mask,
            "root_value": float(root.v_net),
            "c_a": root.c_mat[best_aid],
            "ood_dist": float(root.ood_vec[best_aid]),
            "latency_ms": round(float(elapsed_ms), 3),
        }
