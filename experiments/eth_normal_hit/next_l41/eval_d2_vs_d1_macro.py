#!/usr/bin/env python3
"""Paired Multi-Rally Benchmark (`D2 MCTS` vs `D1 MCTS` vs `Height-FSM` vs `Ground-Only`) on Real AZ Checkpoint.

Evaluates identical serves & identical physical chance random draws across all routers and reports:
  - Paired win rate + 95% bootstrap CI + McNemar flip table (`02_SEARCH_AND_MATCH.md` §5)
  - Real-time D2 latency (`P50 / P95 / P99 / max`), executed-action D2 coverage, and both-branch coverage
  - Skill mix (`normal_hit` vs `jump_smash`), rally length, and fall rate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

from eth_normal_hit.embodied_alphazero.esmsg import (
    ActionCatalog,
    ESMSGConfig,
    MacroGameState,
    build_causal_trajectory_cluster_rk4,
)
from eth_normal_hit.embodied_alphazero.models_and_mcts import (
    DualTowerAlphaZeroNet,
    GMMInitiationOODBarrier,
    NaturalTransitionPrior,
    OpponentReachabilityModel,
    TransitionPhysicalChanceModel,
)
from eth_normal_hit.next_l41.dual_dog_transforms import paired_winrate_bootstrap_ci
from eth_normal_hit.next_l41.fast_mcts import FastEmbodiedStochasticMCTS, batch_generate_opp_trajs_and_summaries_np

DEFAULT_AZ_CKPT = E_ROOT / "runs/champion_physx_real_L41/embodied_alphazero/embodied_alphazero_champion.pt"


def _sample_initial_state(rng: np.random.Generator, cfg: ESMSGConfig) -> MacroGameState:
    s_self = np.zeros(29, dtype=np.float32)
    s_self[0] = float(rng.uniform(0.10, 0.72))
    s_self[1] = float(rng.uniform(-0.85, 0.85))
    s_self[2] = 0.315
    s_self[3] = float(rng.uniform(-0.25, 0.25))
    s_self[4] = float(rng.uniform(-0.25, 0.25))
    s_self[11] = -1.0
    s_self[13:17] = 1.0
    s_opp = np.array([float(rng.uniform(2.6, 3.8)), float(rng.uniform(-1.1, 1.1)), 0.0, 0.0, 0.0], dtype=np.float32)
    theta_opp = np.array([float(rng.uniform(3.2, 4.2)), float(rng.uniform(4.8, 6.2)), float(rng.uniform(0.14, 0.22))], dtype=np.float32)

    # Mix of normal drives (65%) and high clears (35%)
    if rng.random() < 0.35:
        p0 = np.array([float(rng.uniform(2.8, 3.5)), float(rng.uniform(-0.4, 0.4)), 1.25], dtype=np.float32)
        v0 = np.array([float(rng.uniform(-4.8, -3.8)), float(rng.uniform(-0.6, 0.6)), float(rng.uniform(5.2, 6.2))], dtype=np.float32)
    else:
        p0 = np.array([float(rng.uniform(2.6, 3.6)), float(rng.uniform(-1.0, 1.0)), 1.35], dtype=np.float32)
        v0 = np.array([float(rng.uniform(-6.5, -4.5)), float(rng.uniform(-1.6, 1.6)), float(rng.uniform(2.6, 4.0))], dtype=np.float32)
    traj = build_causal_trajectory_cluster_rk4(p0, v0, drag_k=cfg.drag_k, obs_frames=10)
    return MacroGameState(s_self=s_self, s_opp=s_opp, traj_ball=traj, k_prev=1, theta_opp=theta_opp, shot_index=0, allow_defer=False)


def _run_rally_paired(
    init_state: MacroGameState,
    draws: np.ndarray,  # (max_shots, 4) uniform [0,1] shared across routers for low-variance pairing!
    mode: str,
    mcts: FastEmbodiedStochasticMCTS,
    *,
    budget_ms: float = 7.0,
) -> dict[str, Any]:
    st = MacroGameState(
        s_self=init_state.s_self.copy(), s_opp=init_state.s_opp.copy(),
        traj_ball=init_state.traj_ball, k_prev=init_state.k_prev,
        theta_opp=init_state.theta_opp.copy(), shot_index=0, allow_defer=False,
    )
    lats, exec_d2s, both_brs = [], [], []
    smash_cnt = 0
    normal_cnt = 0
    fall = False
    win = 0

    for shot in range(draws.shape[0]):
        st.shot_index = shot
        if mode == "d2_mcts":
            r = mcts.search_progressive_d2(st, top_k=3, child_actions_per_branch=3, budget_ms=budget_ms)
            aid = int(r["action_id"])
            lats.append(float(r["latency_ms"]))
            exec_d2s.append(int(r["executed_d2"]))
            both_brs.append(int(r["executed_both_branches"]))
        elif mode == "d1_mcts":
            r = mcts.search_progressive_d2(st, top_k=3, child_actions_per_branch=3, budget_ms=0.0)
            aid = int(r["action_id"])
            lats.append(float(r["latency_ms"]))
        elif mode == "height_fsm":
            mk, cm, ov = mcts._compute_legality_and_geometry_np(st, shooting_iters=1)
            smash_valid = [a for a in range(len(mcts.catalog)) if mk[a] > 0.5 and mcts.catalog[a].skill_name == "jump_smash"]
            norm_valid = [a for a in range(len(mcts.catalog)) if mk[a] > 0.5 and mcts.catalog[a].skill_name == "eth_normal_hit"]
            aid = smash_valid[0] if smash_valid else (norm_valid[0] if norm_valid else 1)
        elif mode == "ground_only":
            mk, cm, ov = mcts._compute_legality_and_geometry_np(st, shooting_iters=1)
            norm_valid = [a for a in range(len(mcts.catalog)) if mk[a] > 0.5 and mcts.catalog[a].skill_name == "eth_normal_hit"]
            # Pick deep_center center_ready if valid, else first normal
            pref = [a for a in norm_valid if mcts.catalog[a].zone_name == "deep_center" and mcts.catalog[a].recovery_id == 0]
            aid = pref[0] if pref else (norm_valid[0] if norm_valid else 1)
        else:
            raise ValueError(mode)

        act = mcts.catalog[aid]
        if act.skill_name == "jump_smash":
            smash_cnt += 1
        else:
            normal_cnt += 1

        mk, cm, ov = mcts._compute_legality_and_geometry_np(st, shooting_iters=2)
        cp = mcts._predict_m_phys_batch_np(st.s_self, st.k_prev, [aid], cm[[aid]], ov[[aid]])[0]
        u_leg, u_fall, u_miss, u_br = draws[shot]
        if u_fall < cp.p_fall:
            fall = True
            win = 0
            break
        if u_leg >= cp.p_legal:
            win = 0
            break
        p_miss, _ = mcts.t_opp.forced_miss_prob(st.s_opp, cp.p_land_xy, cp.t_flight_s, st.theta_opp)
        if u_miss < p_miss:
            win = 1
            break
        p_kill = mcts.t_opp.opponent_counter_kill_prob(st, cp)
        if u_miss < p_miss + (1.0 - p_miss) * p_kill:
            win = 0
            break

        # Advance to next shot via opponent response branch
        pressures, s_opp_pairs, _sums, trajs = batch_generate_opp_trajs_and_summaries_np(st, [cp], mcts.t_opp, store_full_trajs=True)
        assert trajs is not None
        b_i = 0 if u_br <= float(pressures[0]) else 1
        st = MacroGameState(
            s_self=cp.s_next_self.copy(),
            s_opp=s_opp_pairs[0, b_i].copy(),
            traj_ball=trajs[0][b_i],
            k_prev=int(act.skill_id),
            theta_opp=st.theta_opp.copy(),
            shot_index=shot + 1,
            allow_defer=False,
        )
    else:
        win = 1 if st.s_self[2] > 0.2 else 0

    return {
        "win": win, "shots": shot + 1, "fall": int(fall),
        "smash_cnt": smash_cnt, "normal_cnt": normal_cnt,
        "lats": lats, "exec_d2s": exec_d2s, "both_brs": both_brs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--az-ckpt", type=Path, default=DEFAULT_AZ_CKPT)
    ap.add_argument("--num-rallies", type=int, default=200)
    ap.add_argument("--max-shots", type=int, default=8)
    ap.add_argument("--budget-ms", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    cfg = ESMSGConfig(shuttle_physics_mode="eth_real")
    cat = ActionCatalog(cfg)
    net = DualTowerAlphaZeroNet(); net.eval()
    ood = GMMInitiationOODBarrier()
    mp = TransitionPhysicalChanceModel()
    pn = NaturalTransitionPrior()
    topp = OpponentReachabilityModel(cfg)
    if args.az_ckpt.is_file():
        d = torch.load(args.az_ckpt, map_location="cpu", weights_only=False)
        if "net" in d: net.load_state_dict(d["net"])
        if "m_phys" in d: mp.load_state_dict(d["m_phys"]); mp.is_calibrated = True
        if "p_nat" in d: pn.load_state_dict(d["p_nat"]); pn.is_trained = True
    mcts = FastEmbodiedStochasticMCTS(cat, cfg, net, ood, mp, pn, topp)

    rng = np.random.default_rng(args.seed)
    init_states = [_sample_initial_state(rng, cfg) for _ in range(args.num_rallies)]
    draws_all = rng.random((args.num_rallies, args.max_shots, 4))

    # Warmup
    mcts.search_progressive_d2(init_states[0], top_k=3, child_actions_per_branch=3, budget_ms=args.budget_ms)

    modes = ["d2_mcts", "d1_mcts", "height_fsm", "ground_only"]
    res_by_mode: dict[str, list[dict[str, Any]]] = {}
    summary: dict[str, Any] = {"az_ckpt": str(args.az_ckpt), "num_rallies": args.num_rallies, "modes": {}}
    for m in modes:
        rs = [_run_rally_paired(init_states[i], draws_all[i], m, mcts, budget_ms=args.budget_ms) for i in range(args.num_rallies)]
        res_by_mode[m] = rs
        wins = np.array([r["win"] for r in rs], dtype=np.float64)
        lats = [x for r in rs for x in r["lats"]]
        ed2 = [x for r in rs for x in r["exec_d2s"]]
        bbr = [x for r in rs for x in r["both_brs"]]
        summary["modes"][m] = {
            "win_rate": round(float(wins.mean()), 4),
            "mean_shots": round(float(np.mean([r["shots"] for r in rs])), 2),
            "fall_rate": round(float(np.mean([r["fall"] for r in rs])), 4),
            "smash_shots": int(sum(r["smash_cnt"] for r in rs)),
            "normal_shots": int(sum(r["normal_cnt"] for r in rs)),
            "lat_p50_ms": round(float(np.percentile(lats, 50)), 2) if lats else None,
            "lat_p95_ms": round(float(np.percentile(lats, 95)), 2) if lats else None,
            "lat_p99_ms": round(float(np.percentile(lats, 99)), 2) if lats else None,
            "exec_d2_rate": round(float(np.mean(ed2)), 4) if ed2 else None,
            "both_br_rate": round(float(np.mean(bbr)), 4) if bbr else None,
        }

    w_d2 = np.array([r["win"] for r in res_by_mode["d2_mcts"]])
    summary["paired_vs"] = {
        other: paired_winrate_bootstrap_ci(w_d2, np.array([r["win"] for r in res_by_mode[other]]))
        for other in ("d1_mcts", "height_fsm", "ground_only")
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
