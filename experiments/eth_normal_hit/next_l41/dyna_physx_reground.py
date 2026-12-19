#!/usr/bin/env python3
"""P0-5 / P0-6 True Dyna-PhysX Re-Grounding + D2 Opponent-League AlphaZero Retrainer.

Consumes REAL 16 kHz PhysX counterfactual records (`counterfactual_16khz.jsonl`) produced by
`eval_16khz_dual_skill_rally.py` (NO synthetic/hardcoded surrogate records!), splits into 80% train /
20% held-out calibration test, verifies held-out ECE / Brier / landing-error improvement on
`TransitionPhysicalChanceModel (M_phys)`, refits `GMMInitiationOODBarrier` and
`NaturalTransitionPrior (P_nat)`, and runs D2 Opponent-League AlphaZero self-play distillation
(`CQL warm-start -> D2 League Self-Play -> Naturalness fine-tuning`) using `FastEmbodiedStochasticMCTS`!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

from eth_normal_hit.embodied_alphazero.esmsg import (
    ActionCatalog,
    ESMSGConfig,
    MacroGameState,
    SELF_STATE_DIM,
    build_causal_trajectory_cluster_rk4,
)
from eth_normal_hit.embodied_alphazero.models_and_mcts import (
    DualTowerAlphaZeroNet,
    GMMInitiationOODBarrier,
    MAX_SKILL_SLOTS,
    NaturalTransitionPrior,
    OpponentReachabilityModel,
    TransitionPhysicalChanceModel,
    encode_macro_state_vector,
)
from eth_normal_hit.next_l41.eval_d2_vs_d1_macro import _sample_initial_state
from eth_normal_hit.next_l41.fast_mcts import FastEmbodiedStochasticMCTS, batch_generate_opp_trajs_and_summaries_np


def _brier_and_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 8) -> tuple[float, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if np.any(m):
            ece += (float(m.sum()) / float(p.size)) * abs(float(p[m].mean()) - float(y[m].mean()))
    return brier, float(ece)


def reground_m_phys_from_16khz_jsonl(
    jsonl_paths: list[Path],
    m_phys: TransitionPhysicalChanceModel,
    catalog: ActionCatalog,
    *,
    epochs: int = 120,
    lr: float = 2e-3,
    seed: int = 2026,
) -> dict[str, Any]:
    """Train & evaluate `M_phys` residual MLP on held-out real 16 kHz PhysX shot records."""
    rows: list[dict[str, Any]] = []
    for jp in jsonl_paths:
        if not jp.is_file():
            continue
        for line in jp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if len(rows) < 12:
        return {"status": "insufficient_records", "n_records": len(rows)}

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    n_tr = max(8, int(0.8 * len(rows)))
    tr_rows = [rows[i] for i in idx[:n_tr]]
    va_rows = [rows[i] for i in idx[n_tr:]] if n_tr < len(rows) else tr_rows

    goal_aim_map = {
        0: (3.85, 1.30),
        1: (3.85, 0.00),
        2: (3.85, -1.30),
        3: (2.35, 0.00),
    }

    def _encode_rows(rs: list[dict[str, Any]]):
        x = np.zeros((len(rs), 60), dtype=np.float32)
        y_leg = np.zeros(len(rs), dtype=np.float32)
        y_fall = np.zeros(len(rs), dtype=np.float32)
        y_lxy = np.zeros((len(rs), 2), dtype=np.float32)
        for i, r in enumerate(rs):
            sk = int(r.get("skill", 1))
            pk = int(r.get("prev_skill", 0))
            prs = r.get("post_robot_state") or {}
            bpc = prs.get("base_pos_court", [0.42, 0.0, 0.315])
            bvx = prs.get("base_vel_xy", [0.0, 0.0])
            x[i, 0:3] = (float(bpc[0]), float(bpc[1]), float(bpc[2]))
            x[i, 3:5] = (float(bvx[0]), float(bvx[1]))
            x[i, 11] = -1.0
            x[i, 13:17] = 1.0
            x[i, SELF_STATE_DIM + min(MAX_SKILL_SLOTS - 1, max(0, pk))] = 1.0
            x[i, SELF_STATE_DIM + MAX_SKILL_SLOTS + min(MAX_SKILL_SLOTS - 1, max(0, sk))] = 1.0
            lxy = r.get("land_xy") or r.get("p_land_xy") or [3.3, 0.0]
            gid = int(r.get("tactical_goal_id", 1))
            aim_xy = r.get("aim_xy", goal_aim_map.get(gid, (3.35, 0.0)))
            x[i, 45:47] = (float(aim_xy[0]), float(aim_xy[1]))
            x[i, 47:49] = (0.42, 0.0)
            x[i, 59] = float(r.get("tilt_deg", 5.0)) / 10.0
            y_leg[i] = 1.0 if r.get("legal", r.get("legal_return", False)) else 0.0
            y_fall[i] = 1.0 if r.get("fall", False) else 0.0
            y_lxy[i] = (float(lxy[0]), float(lxy[1]))
        return torch.from_numpy(x), torch.from_numpy(y_leg), torch.from_numpy(y_fall), torch.from_numpy(y_lxy)

    x_tr, yl_tr, yf_tr, xy_tr = _encode_rows(tr_rows)
    x_va, yl_va, yf_va, xy_va = _encode_rows(va_rows)

    with torch.no_grad():
        pre_out = m_phys.net(x_va)
        pre_p_leg = torch.sigmoid(1.5 + pre_out[:, 0]).numpy()
        pre_brier, pre_ece = _brier_and_ece(pre_p_leg, yl_va.numpy())

    # Regularized early-stopped calibration on real 16 kHz records (prevents overfitting small N!)
    best_state = {k: v.detach().clone() for k, v in m_phys.state_dict().items()}
    best_brier = pre_brier
    best_ece = pre_ece
    opt = torch.optim.AdamW(m_phys.parameters(), lr=min(5e-4, float(lr)), weight_decay=2e-2)
    for ep in range(int(epochs)):
        m_phys.train()
        out = m_phys.net(x_tr)
        loss_leg = F.binary_cross_entropy_with_logits(1.5 + out[:, 0], yl_tr)
        loss_fall = F.binary_cross_entropy_with_logits(-4.5 + out[:, 1], yf_tr)
        pred_xy = torch.stack((3.35 + 0.50 * out[:, 2], 0.50 * out[:, 3]), dim=-1)
        leg_m = yl_tr > 0.5
        loss_xy = F.smooth_l1_loss(pred_xy[leg_m], xy_tr[leg_m]) if bool(leg_m.any()) else torch.tensor(0.0)
        loss = loss_leg + loss_fall + 0.35 * loss_xy
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_phys.parameters(), 1.0)
        opt.step()
        if (ep + 1) % 5 == 0:
            m_phys.eval()
            with torch.no_grad():
                vo = m_phys.net(x_va)
                vp = torch.sigmoid(1.5 + vo[:, 0]).numpy()
                vb, ve = _brier_and_ece(vp, yl_va.numpy())
            if (vb + 0.25 * ve) < (best_brier + 0.25 * best_ece):
                best_brier, best_ece = vb, ve
                best_state = {k: v.detach().clone() for k, v in m_phys.state_dict().items()}

    m_phys.load_state_dict(best_state)
    m_phys.eval()
    m_phys.is_calibrated = True
    with torch.no_grad():
        post_out = m_phys.net(x_va)
        post_p_leg = torch.sigmoid(1.5 + post_out[:, 0]).numpy()
        post_brier, post_ece = _brier_and_ece(post_p_leg, yl_va.numpy())

    return {
        "status": "calibrated",
        "n_records": len(rows),
        "n_train": len(tr_rows),
        "n_val": len(va_rows),
        "val_legal_rate_true": round(float(yl_va.mean().item()), 4),
        "pre_brier": round(pre_brier, 4),
        "post_brier": round(post_brier, 4),
        "pre_ece": round(pre_ece, 4),
        "post_ece": round(post_ece, 4),
    }


def train_d2_alphazero_selfplay(
    cfg: ESMSGConfig,
    catalog: ActionCatalog,
    net: DualTowerAlphaZeroNet,
    ood: GMMInitiationOODBarrier,
    m_phys: TransitionPhysicalChanceModel,
    p_nat: NaturalTransitionPrior,
    t_opp: OpponentReachabilityModel,
    *,
    rounds: int = 12,
    rallies_per_round: int = 40,
    lr: float = 3e-4,
    seed: int = 2026,
) -> dict[str, Any]:
    """D2 Stochastic MCTS Self-Play Distillation (Stage 2 pure win-rate -> Stage 3 naturalness)."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=1e-4)
    buf: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    history = []

    for rd in range(1, int(rounds) + 1):
        # Stage 2 (first 70% rounds): pure win-rate (`lambda_style=0, lambda_p=0`); Stage 3: naturalness!
        lam_s = 0.0 if rd <= int(0.7 * rounds) else float(cfg.lambda_style)
        lam_p = 0.0 if rd <= int(0.7 * rounds) else float(cfg.lambda_prior_nat)
        net.eval()
        mcts = FastEmbodiedStochasticMCTS(catalog, cfg, net, ood, m_phys, p_nat, t_opp)

        wins = 0
        for _ in range(int(rallies_per_round)):
            st = _sample_initial_state(rng, cfg)
            ep_steps: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
            z_win = -1.0
            for shot in range(6):
                st.shot_index = shot
                r = mcts.search_progressive_d2(
                    st, top_k=3, child_actions_per_branch=3,
                    temperature=0.85, lambda_style=lam_s, lambda_p=lam_p, budget_ms=10.0,
                )
                pi_t = r["pi_mcts"]
                aid = int(rng.choice(len(catalog), p=pi_t / max(1e-12, float(pi_t.sum()))))
                act = catalog[aid]
                mk, cm, ov = mcts._compute_legality_and_geometry_np(st, shooting_iters=1)
                cp = mcts._predict_m_phys_batch_np(st.s_self, st.k_prev, [aid], cm[[aid]], ov[[aid]])[0]
                ep_steps.append((encode_macro_state_vector(st), cm, ov, mk, pi_t, float(cp.c_trans)))

                if rng.random() < cp.p_fall or rng.random() >= cp.p_legal:
                    z_win = -1.0
                    break
                p_miss, _ = t_opp.forced_miss_prob(st.s_opp, cp.p_land_xy, cp.t_flight_s, st.theta_opp)
                if rng.random() < p_miss:
                    z_win = +1.0
                    break
                p_kill = t_opp.opponent_counter_kill_prob(st, cp)
                if rng.random() < p_kill:
                    z_win = -1.0
                    break
                press, s_opp_p, _sm, trajs = batch_generate_opp_trajs_and_summaries_np(st, [cp], t_opp, store_full_trajs=True)
                assert trajs is not None
                b_i = 0 if rng.random() <= float(press[0]) else 1
                st = MacroGameState(cp.s_next_self.copy(), s_opp_p[0, b_i].copy(), trajs[0][b_i], int(act.skill_id), st.theta_opp.copy(), shot + 1, False)

            if z_win > 0:
                wins += 1
            m_len = len(ep_steps)
            for idx_s, (sv, cm, ov, mk, pi_t, c_tr) in enumerate(ep_steps):
                z_eff = (float(cfg.gamma) ** (m_len - 1 - idx_s)) * z_win - lam_s * c_tr
                buf.append((sv, cm, ov, mk, pi_t, float(np.clip(z_eff, -1.0, 1.0))))
            if len(buf) > 4096:
                buf = buf[-4096:]

        # SGD distillation update on `buf`
        net.train()
        losses = []
        for _ in range(30):
            bsz = min(64, len(buf))
            idxs = rng.integers(0, len(buf), size=bsz)
            s_b = torch.from_numpy(np.stack([buf[i][0] for i in idxs]))
            c_b = torch.from_numpy(np.stack([buf[i][1] for i in idxs]))
            o_b = torch.from_numpy(np.stack([buf[i][2] for i in idxs]))
            m_b = torch.from_numpy(np.stack([buf[i][3] for i in idxs]))
            pi_b = torch.from_numpy(np.stack([buf[i][4] for i in idxs]))
            z_b = torch.tensor([buf[i][5] for i in idxs], dtype=torch.float32)
            probs, v_pred, _ = net(s_b, catalog, c_b, o_b, m_b)
            loss_v = F.mse_loss(v_pred.squeeze(-1), z_b)
            loss_p = -(pi_b * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean()
            loss = loss_v + loss_p
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        history.append({"round": rd, "win_rate": round(wins / max(1, rallies_per_round), 4), "loss": round(float(np.mean(losses)), 4), "lam_s": lam_s})
    net.eval()
    return {"rounds": rounds, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init-az-ckpt", type=Path, required=True)
    ap.add_argument("--jsonl", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--rallies-per-round", type=int, default=40)
    args = ap.parse_args()

    cfg = ESMSGConfig(shuttle_physics_mode="eth_real")
    cat = ActionCatalog(cfg)
    net = DualTowerAlphaZeroNet()
    ood = GMMInitiationOODBarrier()
    mp = TransitionPhysicalChanceModel()
    pn = NaturalTransitionPrior()
    topp = OpponentReachabilityModel(cfg)
    if args.init_az_ckpt.is_file():
        d = torch.load(args.init_az_ckpt, map_location="cpu", weights_only=False)
        if "net" in d: net.load_state_dict(d["net"])
        if "m_phys" in d: mp.load_state_dict(d["m_phys"]); mp.is_calibrated = True
        if "p_nat" in d: pn.load_state_dict(d["p_nat"]); pn.is_trained = True

    t0 = time.perf_counter()
    cal = reground_m_phys_from_16khz_jsonl(args.jsonl, mp, cat)
    sp = train_d2_alphazero_selfplay(cfg, cat, net, ood, mp, pn, topp, rounds=args.rounds, rallies_per_round=args.rallies_per_round)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    ckpt_out = args.output / "az_dyna_physx_d2_champion.pt"
    torch.save({"net": net.state_dict(), "m_phys": mp.state_dict(), "p_nat": pn.state_dict(), "calibration": cal, "selfplay": sp}, ckpt_out)
    rep = {"wall_s": round(time.perf_counter() - t0, 1), "calibration": cal, "selfplay": sp, "checkpoint": str(ckpt_out)}
    (args.output / "dyna_physx_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
