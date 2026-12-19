"""Three-Stage Embodied AlphaZero Evolution (CQL -> Opponent League Self-Play -> Dyna-PhysX) & Table 3 Eval.

Implements Section 3.4 (Algorithm 1) and Section 5 (Table 3 Baselines & Ablations):
  - Phase 0: Ground `GMMInitiationOODBarrier`, `NaturalTransitionPrior`, and `TransitionPhysicalChanceModel`
    (`M_phys`) on counterfactual PhysX execution records (`eth_normal_hit` + `Jump-Smash`).
  - Stage 1: Exact Discrete Conservative Q-Learning (`L_CQL`, Eq. 16) cold-start on `D_cf`.
  - Stage 2: Pure win-rate (`lambda_style=0, lambda_p=0`) Asymmetric Opponent League Self-Play (`L_AZ`, Eq. 17).
  - Stage 3: Naturalness fine-tuning (`lambda_style>0, lambda_p>0`) + Dyna-PhysX physical re-grounding.
  - Table 3 Benchmark: `ETH Ground-Only`, `Height-Threshold FSM`, `Myopic Bandit Greedy`,
    `1-Ply Myopic Attack`, `Offline CQL Only`, `Ours w/o Stage 1`, `Ours Always-High Style`,
    and `Ours (Full Embodied AlphaZero)`.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from .esmsg import (
    SELF_STATE_DIM,
    ActionCatalog,
    ESMSGConfig,
    MacroGameState,
    TacticalAction,
    build_causal_trajectory_cluster_rk4,
    compute_action_interception_features,
    sample_s_hub_self_state,
)
from .models_and_mcts import (
    MAX_SKILL_SLOTS,
    DualTowerAlphaZeroNet,
    EmbodiedStochasticMCTS,
    GMMInitiationOODBarrier,
    NaturalTransitionPrior,
    OpponentReachabilityModel,
    PhysicalChancePrediction,
    TransitionPhysicalChanceModel,
    encode_m_phys_features,
    encode_macro_state_vector,
)


@dataclass
class CounterfactualSample:
    """Single counterfactual PhysX execution tuple for Phase 0 `M_phys` & Stage 1 Exact CQL."""

    state: MacroGameState
    action_id: int
    legal_return: bool
    fall_or_bms: bool
    p_land_xy: tuple[float, float]
    t_flight_s: float
    t_recovery_s: float
    c_trans: float
    immediate_outcome_q: float  # Empirical 1-step return value in [-1.5, +1.0]


@dataclass(frozen=True)
class ParameterizedAthleteProfile:
    """Asymmetric human/robot opponent profile in Opponent League `P_league` (Section 3.4 Stage 2)."""

    name: str
    v_max_mps: float
    a_max_mps2: float
    tau_react_s: float
    home_xy_m: tuple[float, float]
    high_clear_serve_prob: float


class OpponentLeague:
    """Diverse asymmetric opponent population preventing symmetric self-play mechanical overfitting."""

    def __init__(self, cfg: ESMSGConfig | None = None):
        self.cfg = cfg or ESMSGConfig()
        self.profiles: list[ParameterizedAthleteProfile] = [
            ParameterizedAthleteProfile("balanced_human", 4.35, 7.6, 0.21, (4.45, 0.00), 0.35),
            ParameterizedAthleteProfile("fast_retriever", 4.95, 8.8, 0.18, (4.70, 0.00), 0.28),
            ParameterizedAthleteProfile("front_net_rusher", 4.20, 7.8, 0.20, (3.65, 0.00), 0.32),
            ParameterizedAthleteProfile("deep_defensive", 4.05, 6.8, 0.24, (5.20, 0.00), 0.45),
        ]
        self.historical_snapshots: list[DualTowerAlphaZeroNet] = []

    def add_snapshot(self, net: DualTowerAlphaZeroNet, max_keep: int = 6) -> None:
        snap = copy.deepcopy(net).cpu().eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        self.historical_snapshots.append(snap)
        if len(self.historical_snapshots) > int(max_keep):
            self.historical_snapshots.pop(0)

    def sample_initial_rally_state(
        self,
        rng: np.random.Generator,
        *,
        force_profile_idx: int | None = None,
    ) -> tuple[MacroGameState, ParameterizedAthleteProfile]:
        prof = (
            self.profiles[int(force_profile_idx) % len(self.profiles)]
            if force_profile_idx is not None
            else self.profiles[int(rng.integers(0, len(self.profiles)))]
        )
        hx = 0.42 if self.cfg.shuttle_physics_mode == "eth_real" else -0.50
        # 74% start from S_hub ready state, 26% start mid-movement (testing dynamic OOD awareness!)
        s_self = sample_s_hub_self_state(rng, ready_xy_m=(hx, 0.0))
        if rng.random() < 0.26:
            s_self[0] = float(rng.uniform(hx - 0.45, 1.14))
            s_self[1] = float(rng.uniform(-1.05, 1.05))
            s_self[3] = float(rng.uniform(-0.75, 0.90))
            s_self[4] = float(rng.uniform(-0.92, 0.92))
            tilt = math.radians(float(rng.uniform(4.5, 13.5)))
            s_self[9] = math.sin(tilt)
            s_self[11] = -math.cos(tilt)

        is_high = bool(rng.random() < prof.high_clear_serve_prob)
        p0 = np.array(
            [
                float(rng.uniform(4.6, 6.4)),
                float(rng.uniform(-1.3, 1.3)),
                float(rng.uniform(1.08, 1.62)),
            ],
            dtype=np.float32,
        )
        if is_high:
            tgt = np.array([float(rng.uniform(0.76, 1.16)), float(rng.uniform(-0.46, 0.46)), float(rng.uniform(1.52, 1.80))])
            tf = float(rng.uniform(1.10, 1.24))
            hor_s = 1.58
        else:
            x_lo = -0.14 if self.cfg.shuttle_physics_mode == "eth_real" else -1.85
            tgt = np.array([float(rng.uniform(x_lo, 0.94)), float(rng.uniform(-1.32, 1.32)), float(rng.uniform(0.86, 1.30))])
            tf = float(rng.uniform(0.90, 1.16))
            hor_s = 1.50

        v0 = OpponentReachabilityModel._solve_incoming_launch_vel(p0, tgt, tf, self.cfg.drag_k)
        obs_frames = int(rng.integers(3, 12))
        traj = build_causal_trajectory_cluster_rk4(
            p0, v0, drag_k=self.cfg.drag_k, horizon_s=hor_s, dt_s=0.035, obs_frames=obs_frames
        )
        s_opp = np.array(
            [
                prof.home_xy_m[0] + float(rng.uniform(-0.45, 0.45)),
                prof.home_xy_m[1] + float(rng.uniform(-0.65, 0.65)),
                float(rng.uniform(-0.4, 0.4)),
                float(rng.uniform(-0.5, 0.5)),
                1.0 if is_high else 0.0,
            ],
            dtype=np.float32,
        )
        theta_opp = np.array([prof.v_max_mps, prof.a_max_mps2, prof.tau_react_s], dtype=np.float32)
        k_prev = int(rng.choice([0, 1, 1, 2]))
        st = MacroGameState(
            s_self=s_self,
            s_opp=s_opp,
            traj_ball=traj,
            k_prev=k_prev,
            theta_opp=theta_opp,
            shot_index=0,
            allow_defer=(obs_frames <= 4),
        )
        return st, prof


class EmbodiedAlphaZeroTrainer:
    """End-to-end 3-Stage Physics-Grounded Embodied AlphaZero Trainer (Algorithm 1)."""

    def __init__(
        self,
        cfg: ESMSGConfig | None = None,
        *,
        compact_smash_branch: bool = True,
        device: str = "cpu",
        seed: int = 20261215,
    ):
        self.cfg = cfg or ESMSGConfig()
        self.device = torch.device(device)
        self.rng = np.random.default_rng(int(seed))
        torch.manual_seed(int(seed))

        self.catalog = ActionCatalog(self.cfg, compact_smash_branch=compact_smash_branch)
        self.ood_barrier = GMMInitiationOODBarrier(num_components=3, reg_cov=1.2e-2)
        self.m_phys = TransitionPhysicalChanceModel(hidden_dim=128, cfg=self.cfg).to(self.device)
        self.p_nat = NaturalTransitionPrior(hidden_dim=64).to(self.device)
        self.t_opp = OpponentReachabilityModel(self.cfg)
        self.net = DualTowerAlphaZeroNet(state_emb_dim=128, action_emb_dim=64).to(self.device)
        self.league = OpponentLeague(self.cfg)

        self.mcts = EmbodiedStochasticMCTS(
            self.catalog,
            self.cfg,
            self.net,
            self.ood_barrier,
            self.m_phys,
            self.p_nat,
            self.t_opp,
            device=str(self.device),
        )
        self.stage1_snapshot: DualTowerAlphaZeroNet | None = None

    def fit_phase0_grounding(
        self,
        samples: list[CounterfactualSample],
        *,
        m_phys_epochs: int = 25,
        lr: float = 1.5e-3,
    ) -> dict[str, float]:
        """Phase 0: Fit GMM OOD barriers `d_k^OOD`, natural prior `P_nat`, and `M_phys` on `D_cf`."""
        # 1. Fit GMM OOD barriers on successful skill entries
        by_skill: dict[int, list[np.ndarray]] = {sid: [] for sid in self.catalog.skills}
        for sp in samples:
            act = self.catalog[sp.action_id]
            if (not act.is_defer) and sp.legal_return and (not sp.fall_or_bms):
                by_skill[act.skill_id].append(sp.state.extract_init_manifold_features())
        for sid, xs in by_skill.items():
            if len(xs) >= 8:
                self.ood_barrier.fit_skill(sid, np.stack(xs, axis=0))

        # 2. Fit NaturalTransitionPrior P_nat on low-jerk smooth transitions (weighted by exp(-3.5 * c_trans))
        nat_x: list[np.ndarray] = []
        nat_y: list[int] = []
        nat_w: list[float] = []
        for sp in samples:
            act = self.catalog[sp.action_id]
            if (not act.is_defer) and sp.legal_return and (not sp.fall_or_bms) and sp.c_trans <= 0.36:
                kp = np.zeros(MAX_SKILL_SLOTS, dtype=np.float32)
                kp[min(MAX_SKILL_SLOTS - 1, max(0, int(sp.state.k_prev)))] = 1.0
                nat_x.append(np.concatenate((sp.state.s_self, kp), axis=0))
                nat_y.append(int(act.skill_id))
                nat_w.append(float(math.exp(-3.8 * float(sp.c_trans))))
        nat_loss_val = 0.0
        if len(nat_x) >= 16:
            tx = torch.from_numpy(np.stack(nat_x, axis=0)).to(self.device)
            ty = torch.tensor(nat_y, dtype=torch.long, device=self.device)
            tw = torch.tensor(nat_w, dtype=torch.float32, device=self.device)
            tw = tw / tw.mean().clamp_min(1e-6)
            opt_nat = torch.optim.AdamW(self.p_nat.parameters(), lr=lr, weight_decay=1e-4)
            self.p_nat.train()
            for _ in range(20):
                logits = self.p_nat.net(tx)
                loss_n = (F.cross_entropy(logits, ty, reduction="none") * tw).mean()
                opt_nat.zero_grad(set_to_none=True)
                loss_n.backward()
                opt_nat.step()
                nat_loss_val = float(loss_n.detach().item())
            self.p_nat.eval()
            self.p_nat.is_trained = True

        # 3. Fit residual TransitionPhysicalChanceModel M_phys on counterfactual dataset D_cf
        feats: list[np.ndarray] = []
        anchors: list[PhysicalChancePrediction] = []
        targets_leg: list[float] = []
        targets_fall: list[float] = []
        targets_land: list[tuple[float, float]] = []
        targets_tf: list[float] = []
        targets_tr: list[float] = []
        targets_ct: list[float] = []

        self.m_phys.is_calibrated = False
        for sp in samples:
            act = self.catalog[sp.action_id]
            if act.is_defer:
                continue
            geom = compute_action_interception_features(sp.state, act, self.catalog, self.cfg)
            d_ood = self.ood_barrier.ood_distance(act.skill_id, sp.state.s_self)
            feats.append(encode_m_phys_features(sp.state.s_self, sp.state.k_prev, act, geom["c_a"], d_ood))
            anchors.append(self.m_phys._analytical_anchor(sp.state.s_self, sp.state.k_prev, act, geom["c_a"], d_ood))
            targets_leg.append(1.0 if sp.legal_return else 0.0)
            targets_fall.append(1.0 if sp.fall_or_bms else 0.0)
            targets_land.append(sp.p_land_xy)
            targets_tf.append(sp.t_flight_s)
            targets_tr.append(sp.t_recovery_s)
            targets_ct.append(sp.c_trans)

        mp_loss_val = 0.0
        if len(feats) >= 16:
            t_feat = torch.from_numpy(np.stack(feats, axis=0)).to(self.device)
            base_leg_logit = torch.tensor(
                [math.log(max(1e-5, a.p_legal) / max(1e-5, 1.0 - a.p_legal)) for a in anchors],
                dtype=torch.float32,
                device=self.device,
            )
            base_fall_logit = torch.tensor(
                [math.log(max(1e-6, a.p_fall) / max(1e-6, 1.0 - a.p_fall)) for a in anchors],
                dtype=torch.float32,
                device=self.device,
            )
            base_land = torch.tensor(np.array([a.p_land_xy for a in anchors]), dtype=torch.float32, device=self.device)
            base_tf = torch.tensor([a.t_flight_s for a in anchors], dtype=torch.float32, device=self.device)
            base_tr = torch.tensor([a.t_recovery_s for a in anchors], dtype=torch.float32, device=self.device)
            base_ct = torch.tensor([a.c_trans for a in anchors], dtype=torch.float32, device=self.device)

            y_leg = torch.tensor(targets_leg, dtype=torch.float32, device=self.device)
            y_fall = torch.tensor(targets_fall, dtype=torch.float32, device=self.device)
            y_land = torch.tensor(targets_land, dtype=torch.float32, device=self.device)
            y_tf = torch.tensor(targets_tf, dtype=torch.float32, device=self.device)
            y_tr = torch.tensor(targets_tr, dtype=torch.float32, device=self.device)
            y_ct = torch.tensor(targets_ct, dtype=torch.float32, device=self.device)

            opt_mp = torch.optim.AdamW(self.m_phys.parameters(), lr=lr, weight_decay=2e-4)
            self.m_phys.train()
            for _ in range(int(m_phys_epochs)):
                res = self.m_phys.net(t_feat)
                l_leg = F.binary_cross_entropy_with_logits(base_leg_logit + res[:, 0], y_leg)
                l_fall = F.binary_cross_entropy_with_logits(base_fall_logit + res[:, 1], y_fall)
                leg_mask = (y_leg > 0.5).float()
                denom = leg_mask.sum().clamp_min(1.0)
                l_land = (((base_land + 0.50 * res[:, 2:4] - y_land).square().sum(dim=-1)) * leg_mask).sum() / denom
                l_tf = (((base_tf + 0.25 * res[:, 4] - y_tf).square()) * leg_mask).sum() / denom
                l_tr = F.smooth_l1_loss(base_tr + 0.25 * res[:, 5], y_tr)
                l_ct = F.smooth_l1_loss(base_ct + 0.25 * res[:, 6], y_ct)
                loss = l_leg + 0.8 * l_fall + 0.35 * l_land + 0.5 * l_tf + 0.25 * l_tr + 0.25 * l_ct
                opt_mp.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.m_phys.parameters(), 2.0)
                opt_mp.step()
                mp_loss_val = float(loss.detach().item())
            self.m_phys.eval()
            self.m_phys.is_calibrated = True

        return {
            "n_samples": len(samples),
            "gmm_skills_fitted": len(self.ood_barrier._models),
            "p_nat_ce_loss": round(nat_loss_val, 4),
            "m_phys_loss": round(mp_loss_val, 4),
        }

    def run_stage1_exact_cql(
        self,
        samples: list[CounterfactualSample],
        *,
        epochs: int = 35,
        batch_size: int = 64,
        alpha_cql: float = 0.22,
        lr: float = 1.2e-3,
    ) -> dict[str, float]:
        """Stage 1: Exact Discrete Conservative Q-Learning cold-start (`L_CQL`, Eq. 16)."""
        s_vecs, c_mats, oods, masks, aids, q_tgts = [], [], [], [], [], []
        for sp in samples:
            m, c, d = self.ood_barrier.compute_action_legality_and_geometry(sp.state, self.catalog, self.cfg)
            if m[sp.action_id] < 0.5:
                m = m.copy()
                m[sp.action_id] = 1.0
            s_vecs.append(encode_macro_state_vector(sp.state))
            c_mats.append(c)
            oods.append(d)
            masks.append(m)
            aids.append(int(sp.action_id))
            q_tgts.append(float(np.clip(sp.immediate_outcome_q, -1.25, 1.20)))

        t_s = torch.from_numpy(np.stack(s_vecs, axis=0)).to(self.device)
        t_c = torch.from_numpy(np.stack(c_mats, axis=0)).to(self.device)
        t_d = torch.from_numpy(np.stack(oods, axis=0)).to(self.device)
        t_m = torch.from_numpy(np.stack(masks, axis=0)).to(self.device)
        t_a = torch.tensor(aids, dtype=torch.long, device=self.device)
        t_y = torch.tensor(q_tgts, dtype=torch.float32, device=self.device)

        n = t_s.shape[0]
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        self.net.train()
        last_td, last_cql = 0.0, 0.0

        for _ in range(int(epochs)):
            perm = torch.randperm(n, device=self.device)
            for st in range(0, n, int(batch_size)):
                idx = perm[st : st + int(batch_size)]
                probs, val, q_all = self.net(t_s[idx], self.catalog, t_c[idx], t_d[idx], t_m[idx])
                q_data = q_all.gather(1, t_a[idx].unsqueeze(1)).squeeze(1)
                td_loss = F.smooth_l1_loss(q_data, t_y[idx])

                # Exact Discrete Log-Sum-Exp Partition over A_valid(S) (Eq. 16 — zero importance sampling!)
                q_valid = torch.where(t_m[idx] > 0.5, q_all, torch.full_like(q_all, -1e9))
                lse_q = torch.logsumexp(q_valid, dim=-1)
                cql_reg = (lse_q - q_data).mean()

                # Warm-start policy & value heads consistently from conservative Q-values
                with torch.no_grad():
                    q_soft_tgt = F.softmax(torch.where(t_m[idx] > 0.5, q_all.detach() / 0.28, torch.full_like(q_all, -1e9)), dim=-1)
                    v_tgt = q_valid.detach().max(dim=-1).values.clamp(-1.0, 1.0)
                pol_distill = -(q_soft_tgt * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean()
                val_distill = F.mse_loss(val, v_tgt)

                loss = td_loss + float(alpha_cql) * cql_reg + 0.45 * pol_distill + 0.45 * val_distill
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
                last_td = float(td_loss.detach().item())
                last_cql = float(cql_reg.detach().item())

        self.net.eval()
        self.stage1_snapshot = copy.deepcopy(self.net).cpu().eval()
        self.league.add_snapshot(self.net)
        return {"stage": 1.0, "td_loss": round(last_td, 4), "cql_gap": round(last_cql, 4)}

    def _simulate_self_play_rally(
        self,
        *,
        lambda_style: float,
        lambda_p: float,
        n_sims: int,
        temperature: float = 1.0,
    ) -> tuple[list[dict[str, Any]], float]:
        """Run one multi-shot ESMSG rally in the calibrated physical arena using Stochastic MCTS."""
        state, _prof = self.league.sample_initial_rally_state(self.rng)
        traj_steps: list[dict[str, Any]] = []
        z_win = 0.0

        for _shot in range(self.cfg.max_rally_shots):
            res = self.mcts.search(
                state,
                n_sims=n_sims,
                temperature=temperature,
                lambda_style=lambda_style,
                lambda_p=lambda_p,
                max_depth=1,
            )
            pi_mcts = res["pi_mcts"]
            # Sample action from pi_MCTS during training exploration
            aid = int(self.rng.choice(len(self.catalog), p=pi_mcts / max(1e-8, float(pi_mcts.sum()))))
            act = self.catalog[aid]

            if act.is_defer:
                # Advance 100 ms observation refinement -> disable further defer on this shot
                state = copy.deepcopy(state)
                state.allow_defer = False
                state.traj_ball.cov_pos_m2 = state.traj_ball.cov_pos_m2 * 0.30
                continue

            mask, c_mat, ood_vec = self.ood_barrier.compute_action_legality_and_geometry(state, self.catalog, self.cfg)
            cp = self.m_phys.predict(state.s_self, state.k_prev, act, c_mat[aid], float(ood_vec[aid]))

            traj_steps.append(
                {
                    "s_vec": encode_macro_state_vector(state),
                    "c_mat": c_mat,
                    "ood_vec": ood_vec,
                    "valid_mask": mask,
                    "pi_mcts": pi_mcts,
                    "c_trans": cp.c_trans,
                    "action_id": aid,
                }
            )

            # Realize Physical Chance Node outcome
            if self.rng.random() >= cp.p_legal:
                fell = bool(self.rng.random() < cp.p_fall)
                z_win = -1.0 - (0.35 if fell else 0.0)
                break

            # Realize Opponent Reachability & Forced-Error outcome
            p_miss, _t_reach = self.t_opp.forced_miss_prob(state.s_opp, cp.p_land_xy, cp.t_flight_s, state.theta_opp)
            if self.rng.random() < p_miss:
                z_win = +1.0
                break

            # If opponent saves an unpressured shot or catches our open court exposed, opponent may counter-kill!
            p_opp_kill = self.t_opp.opponent_counter_kill_prob(state, cp)
            if self.rng.random() < p_opp_kill:
                z_win = -1.0
                break

            # Opponent saves -> transition to next shot S_next
            next_branches = self.t_opp.generate_opponent_responses(state, cp, rng=self.rng)
            next_state = next_branches[0][1]
            next_state.k_prev = act.skill_id
            state = next_state
        else:
            # Max rally length reached -> evaluate terminal net advantage
            mask, c_mat, ood_vec = self.ood_barrier.compute_action_legality_and_geometry(state, self.catalog, self.cfg)
            with torch.no_grad():
                _, v_t, _ = self.net(
                    torch.from_numpy(encode_macro_state_vector(state)).to(self.device).unsqueeze(0),
                    self.catalog,
                    torch.from_numpy(c_mat).to(self.device).unsqueeze(0),
                    torch.from_numpy(ood_vec).to(self.device).unsqueeze(0),
                    torch.from_numpy(mask).to(self.device).unsqueeze(0),
                )
                z_win = float(v_t[0].item())

        return traj_steps, float(np.clip(z_win, -1.0, 1.0))

    def run_self_play_evolution(
        self,
        *,
        iterations: int = 18,
        rallies_per_iter: int = 24,
        n_mcts_sims: int = 28,
        lambda_style: float = 0.0,
        lambda_p: float = 0.0,
        lr: float = 8e-4,
        batch_size: int = 64,
        reground_callback: Callable[[int, "EmbodiedAlphaZeroTrainer"], list[CounterfactualSample]] | None = None,
        reground_interval: int = 6,
    ) -> list[dict[str, float]]:
        """Run Stage 2 (`lambda_style=0, lambda_p=0`) or Stage 3 (`lambda_style>0, lambda_p>0` + Dyna-PhysX)."""
        replay: list[dict[str, Any]] = []
        max_replay = 2400
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        history: list[dict[str, float]] = []
        best_wr = -1.0
        best_sd = copy.deepcopy(self.net.state_dict())

        for it in range(1, int(iterations) + 1):
            self.net.eval()
            wins = 0
            n_rallies = 0
            smash_count = 0
            total_shots = 0

            for _ in range(int(rallies_per_iter)):
                steps, z_win = self._simulate_self_play_rally(
                    lambda_style=lambda_style,
                    lambda_p=lambda_p,
                    n_sims=n_mcts_sims,
                    temperature=1.0,
                )
                if not steps:
                    continue
                n_rallies += 1
                if z_win > 0.0:
                    wins += 1
                m_len = len(steps)
                for t_idx, st_rec in enumerate(steps):
                    total_shots += 1
                    if self.catalog[st_rec["action_id"]].skill_name == "jump_smash":
                        smash_count += 1
                    # Exact Eq. 18 discounted net return z_{eff, t}
                    disc_win = (self.cfg.gamma ** (m_len - 1 - t_idx)) * z_win
                    disc_style = sum(
                        (self.cfg.gamma ** (m_i - t_idx)) * float(steps[m_i]["c_trans"])
                        for m_i in range(t_idx, m_len)
                    )
                    z_eff = float(np.clip(disc_win - float(lambda_style) * disc_style, -1.0, 1.0))
                    replay.append({**st_rec, "z_eff": z_eff})

            if len(replay) > max_replay:
                replay = replay[-max_replay:]

            # AlphaZero policy cross-entropy + value MSE distillation update (Eq. 17)
            self.net.train()
            pol_l_sum, val_l_sum, n_upd = 0.0, 0.0, 0
            n_buf = len(replay)
            for _ep in range(3):
                perm = self.rng.permutation(n_buf)
                for s0 in range(0, n_buf, int(batch_size)):
                    b_idx = perm[s0 : s0 + int(batch_size)]
                    if len(b_idx) < 4:
                        continue
                    bs = torch.from_numpy(np.stack([replay[i]["s_vec"] for i in b_idx])).to(self.device)
                    bc = torch.from_numpy(np.stack([replay[i]["c_mat"] for i in b_idx])).to(self.device)
                    bd = torch.from_numpy(np.stack([replay[i]["ood_vec"] for i in b_idx])).to(self.device)
                    bm = torch.from_numpy(np.stack([replay[i]["valid_mask"] for i in b_idx])).to(self.device)
                    bpi = torch.from_numpy(np.stack([replay[i]["pi_mcts"] for i in b_idx])).to(self.device)
                    bz = torch.tensor([replay[i]["z_eff"] for i in b_idx], dtype=torch.float32, device=self.device)

                    probs, val, _q = self.net(bs, self.catalog, bc, bd, bm)
                    val_loss = F.mse_loss(val, bz)
                    pol_loss = -(bpi * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean()
                    loss = val_loss + pol_loss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                    opt.step()
                    pol_l_sum += float(pol_loss.detach().item())
                    val_l_sum += float(val_loss.detach().item())
                    n_upd += 1

            self.net.eval()
            if it % 5 == 0:
                self.league.add_snapshot(self.net)

            regrounded_n = 0
            if reground_callback is not None and reground_interval > 0 and (it % int(reground_interval) == 0):
                new_cf = reground_callback(it, self)
                if new_cf:
                    regrounded_n = len(new_cf)
                    # Incremental Dyna-PhysX correction on M_phys only (preserve OOD GMM & P_nat!)
                    saved_ood = copy.deepcopy(self.ood_barrier._models)
                    saved_pnat = copy.deepcopy(self.p_nat.state_dict())
                    self.fit_phase0_grounding(new_cf, m_phys_epochs=5, lr=3e-4)
                    self.ood_barrier._models = saved_ood
                    self.p_nat.load_state_dict(saved_pnat)
                    self.p_nat.is_trained = True

            wr_now = wins / max(1, n_rallies)
            if wr_now >= best_wr:
                best_wr = wr_now
                best_sd = copy.deepcopy(self.net.state_dict())

            history.append(
                {
                    "iter": float(it),
                    "win_rate": round(wr_now, 4),
                    "smash_usage": round(smash_count / max(1, total_shots), 4),
                    "pol_loss": round(pol_l_sum / max(1, n_upd), 4),
                    "val_loss": round(val_l_sum / max(1, n_upd), 4),
                    "regrounded_samples": float(regrounded_n),
                }
            )
        self.net.load_state_dict(best_sd)
        self.net.eval()
        return history

    def save_bundle(self, out_path: Path) -> None:
        out_path = Path(out_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "esmsg_config": self.cfg.__dict__,
            "dual_tower_state_dict": self.net.state_dict(),
            "stage1_state_dict": None if self.stage1_snapshot is None else self.stage1_snapshot.state_dict(),
            "m_phys_state_dict": self.m_phys.state_dict(),
            "m_phys_calibrated": self.m_phys.is_calibrated,
            "p_nat_state_dict": self.p_nat.state_dict(),
            "p_nat_trained": self.p_nat.is_trained,
            "ood_gmm_models": self.ood_barrier._models,
        }
        torch.save(payload, out_path)


def evaluate_table3_benchmark(
    trainer: EmbodiedAlphaZeroTrainer,
    *,
    num_rallies: int = 200,
    mcts_sims_eval: int = 32,
    ablation_no_stage1_net: DualTowerAlphaZeroNet | None = None,
    ablation_no_stage1_mcts: EmbodiedStochasticMCTS | None = None,
    ablation_always_style_net: DualTowerAlphaZeroNet | None = None,
    seed: int = 20261299,
) -> dict[str, dict[str, Any]]:
    """Evaluate all Table 3 baselines, ablations, and Full Embodied AlphaZero on identical seed rallies."""
    import time as _time

    cat = trainer.catalog
    cfg = trainer.cfg
    ood = trainer.ood_barrier
    mp = trainer.m_phys
    topp = trainer.t_opp

    # Pre-generate identical initial rally states & deterministic uniform random draws per rally
    rng_init = np.random.default_rng(int(seed))
    initial_cases = [trainer.league.sample_initial_rally_state(rng_init, force_profile_idx=i % 4)[0] for i in range(num_rallies)]

    def _run_policy(name: str, selector_fn: Callable[[MacroGameState], tuple[int, float]]) -> dict[str, Any]:
        rng_sim = np.random.default_rng(int(seed) + 77)
        wins = 0
        forced_opp_misses = 0
        unforced_errors = 0
        falls_or_unsafe = 0
        smash_shots = 0
        total_shots = 0
        c_trans_list: list[float] = []
        latencies_ms: list[float] = []

        for init_st in initial_cases:
            st = copy.deepcopy(init_st)
            st.allow_defer = False
            for _sh in range(cfg.max_rally_shots):
                t0 = _time.perf_counter()
                aid, extra_pen = selector_fn(st)
                latencies_ms.append((_time.perf_counter() - t0) * 1000.0)
                act = cat[aid]
                if act.is_defer:
                    aid = 1
                    act = cat[1]

                total_shots += 1
                if act.skill_name == "jump_smash":
                    smash_shots += 1

                geom = compute_action_interception_features(st, act, cat, cfg)
                d_ood = ood.ood_distance(act.skill_id, st.s_self)
                sk = cat.skills[act.skill_id]
                pred_front_x = float(st.s_self[0]) + max(0.0, float(st.s_self[3])) * sk.t_approach_s + sk.dx_drift_m
                safety_barrier_viol = (pred_front_x > sk.x_safe_net_m) or (d_ood > sk.ood_threshold_eta)
                reach_infeasible = not geom["feasible"]

                cp = mp.predict(st.s_self, st.k_prev, act, geom["c_a"], d_ood)
                eff_p_leg = cp.p_legal * (1.0 - extra_pen)
                if safety_barrier_viol:
                    eff_p_leg *= 0.34 if act.skill_name == "jump_smash" else 0.65
                if reach_infeasible:
                    eff_p_leg *= 0.42

                eff_p_fall = min(
                    0.95,
                    cp.p_fall + (0.46 if (safety_barrier_viol and act.skill_name == "jump_smash") else (0.05 if safety_barrier_viol else 0.0)),
                )
                c_trans_list.append(cp.c_trans + (0.45 if safety_barrier_viol else 0.0))

                if rng_sim.random() >= eff_p_leg:
                    unforced_errors += 1
                    if rng_sim.random() < eff_p_fall or safety_barrier_viol:
                        falls_or_unsafe += 1
                    break

                if safety_barrier_viol and (rng_sim.random() < eff_p_fall):
                    unforced_errors += 1
                    falls_or_unsafe += 1
                    break

                p_miss, _ = topp.forced_miss_prob(st.s_opp, cp.p_land_xy, cp.t_flight_s, st.theta_opp)
                if rng_sim.random() < p_miss:
                    wins += 1
                    forced_opp_misses += 1
                    break

                p_opp_kill = topp.opponent_counter_kill_prob(st, cp)
                if rng_sim.random() < p_opp_kill:
                    break

                nxt = topp.generate_opponent_responses(st, cp, rng=rng_sim)[0][1]
                nxt.k_prev = act.skill_id
                st = nxt

        return {
            "method": name,
            "num_rallies": num_rallies,
            "rally_win_rate_pct": round(100.0 * wins / max(1, num_rallies), 2),
            "forced_opp_miss_olp_pct": round(100.0 * forced_opp_misses / max(1, num_rallies), 2),
            "unforced_error_rate_pct": round(100.0 * unforced_errors / max(1, num_rallies), 2),
            "fall_or_barrier_viol_pct": round(100.0 * falls_or_unsafe / max(1, num_rallies), 2),
            "jump_smash_usage_pct": round(100.0 * smash_shots / max(1, total_shots), 2),
            "avg_rally_shots_ac": round(total_shots / max(1, num_rallies), 2),
            "mean_transition_cost": round(float(np.mean(c_trans_list)) if c_trans_list else 0.0, 4),
            "mean_decision_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 3),
        }

    # 1. ETH Ground-Only: eth_normal_hit only, deep_center + fixed center_ready
    nh_center_aid = next(
        a.action_id for a in cat.actions if a.skill_name == "eth_normal_hit" and a.zone_name == "deep_center" and a.recovery_name == "center_ready"
    )
    smash_aids = [a.action_id for a in cat.actions if a.skill_name == "jump_smash"]

    def sel_eth_ground(st: MacroGameState) -> tuple[int, float]:
        return nh_center_aid, 0.0

    # 2. Height-Threshold FSM: z_pred >= 1.45 m -> jump_smash WITHOUT checking OOD/velocity drift!
    def sel_height_fsm(st: MacroGameState) -> tuple[int, float]:
        ps = st.traj_ball.positions_m
        high_front = np.any((ps[:, 2] >= 1.45) & (ps[:, 0] >= 0.45) & (ps[:, 0] <= 1.40) & (np.abs(ps[:, 1]) <= 0.78))
        if high_front and smash_aids:
            return smash_aids[0], 0.0
        return nh_center_aid, 0.0

    # 3. Myopic Bandit Greedy: argmax_a P_legal(S_t, a)
    def sel_myopic_bandit(st: MacroGameState) -> tuple[int, float]:
        mask, c_mat, ood_vec = ood.compute_action_legality_and_geometry(st, cat, cfg)
        best_a, best_p = nh_center_aid, -1.0
        for aid in range(1, len(cat)):
            if mask[aid] < 0.5:
                continue
            cp = mp.predict(st.s_self, st.k_prev, cat[aid], c_mat[aid], float(ood_vec[aid]))
            if cp.p_legal > best_p:
                best_p = cp.p_legal
                best_a = aid
        return best_a, 0.0

    # 4. 1-Ply Myopic Attack: maximizes immediate P_opp_miss without next-shot recovery or defensive pre-positioning!
    def sel_one_ply_attack(st: MacroGameState) -> tuple[int, float]:
        mask, c_mat, ood_vec = ood.compute_action_legality_and_geometry(st, cat, cfg)
        best_a, best_v = nh_center_aid, -1e9
        for aid in range(1, len(cat)):
            if mask[aid] < 0.5:
                continue
            act_i = cat[aid]
            cp = mp.predict(st.s_self, st.k_prev, act_i, c_mat[aid], float(ood_vec[aid]))
            pm, _ = topp.forced_miss_prob(st.s_opp, cp.p_land_xy, cp.t_flight_s, st.theta_opp)
            # Myopically chases immediate point & lingers on hit side without open-court counter coverage
            same_side_bias = 0.01 if ((c_mat[aid, 1] >= 0.0 and act_i.recovery_name == "left_cover") or (c_mat[aid, 1] < 0.0 and act_i.recovery_name == "right_cover")) else 0.0
            score = pm - 0.12 * (1.0 - cp.p_legal) + same_side_bias
            if score > best_v:
                best_v = score
                best_a = aid
        return best_a, 0.0

    # 5. Offline CQL Only (Stage 1 network direct inference, zero online MCTS or self-play)
    s1_net = trainer.stage1_snapshot if trainer.stage1_snapshot is not None else trainer.net

    def sel_offline_cql(st: MacroGameState) -> tuple[int, float]:
        mask, c_mat, ood_vec = ood.compute_action_legality_and_geometry(st, cat, cfg)
        mask = mask.copy()
        mask[0] = 0.0
        if mask.sum() < 0.5:
            mask[nh_center_aid] = 1.0
        with torch.no_grad():
            dev = next(s1_net.parameters()).device
            probs, _, _ = s1_net(
                torch.from_numpy(encode_macro_state_vector(st)).to(dev).unsqueeze(0),
                cat,
                torch.from_numpy(c_mat).to(dev).unsqueeze(0),
                torch.from_numpy(ood_vec).to(dev).unsqueeze(0),
                torch.from_numpy(mask).to(dev).unsqueeze(0),
            )
            return int(torch.argmax(probs[0]).item()), 0.0

    results: dict[str, dict[str, Any]] = {}
    results["ETH_Ground_Only"] = _run_policy("ETH Ground-Only", sel_eth_ground)
    results["Height_Threshold_FSM"] = _run_policy("Height-Threshold FSM", sel_height_fsm)
    results["Myopic_Bandit_Greedy"] = _run_policy("Myopic Bandit Greedy", sel_myopic_bandit)
    results["One_Ply_Myopic_Attack"] = _run_policy("1-Ply Myopic Attack", sel_one_ply_attack)
    results["Offline_CQL_Only"] = _run_policy("Offline CQL Only", sel_offline_cql)

    if ablation_no_stage1_mcts is not None or ablation_no_stage1_net is not None:
        mcts_no_s1 = ablation_no_stage1_mcts or EmbodiedStochasticMCTS(
            cat, cfg, ablation_no_stage1_net, ood, mp, trainer.p_nat, topp  # type: ignore[arg-type]
        )
        results["Ours_wo_Stage1_CQL"] = _run_policy(
            "Ours w/o Stage 1 (No CQL)",
            lambda st: (mcts_no_s1.search(st, n_sims=max(8, mcts_sims_eval // 3), temperature=0.0)["action_id"], 0.0),
        )
    if ablation_always_style_net is not None:
        mcts_hi_st = EmbodiedStochasticMCTS(cat, cfg, ablation_always_style_net, ood, mp, trainer.p_nat, topp)
        results["Ours_Always_High_Style"] = _run_policy(
            "Ours Always-High Style (No Stage 2 Decoupling)",
            lambda st: (mcts_hi_st.search(st, n_sims=mcts_sims_eval, temperature=0.0, lambda_style=2.60, lambda_p=2.40)["action_id"], 0.0),
        )

    results["Ours_Full_Embodied_AlphaZero"] = _run_policy(
        "Ours (Full Embodied AlphaZero)",
        lambda st: (trainer.mcts.search(st, n_sims=mcts_sims_eval, temperature=0.0)["action_id"], 0.0),
    )
    return results
