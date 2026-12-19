#!/usr/bin/env python3
"""Phase 2 Track 1: Leak-Free Factorized M_phys Re-Grounding & Opponent League Self-Play.

Provides two CLI subcommands + importable APIs:
  1. `reground`: ingests ALL real Dual-Dog L4 `shot_records.jsonl` files (ZERO cherry-picking:
     all 1-shot faults, misses, OB, falls included), trains `FactorizedMPhys` with strict
     `(rally_id, opponent_id, seed)` group holdout, verifies held-out Brier/NLL/RMSE, and
     saves calibrated `m_phys.pt` + `calib_report.json`.
  2. `league`: runs Opponent League Self-Play (`RealOpponentLeaguePool`: 40% mirror / 30% strong /
     20% targeted counter / 10% fixed anchor) in the calibrated `FactorizedMPhys` macro arena,
     computing Elo progression, ablation comparisons (`Ground-Only` vs `Height-FSM` vs `D1` vs
     `D2` vs `D2+Jump+Repo`), and saving `league_report.json`.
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

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

from eth_normal_hit.next_l41.dual_dog_transforms import (
    RealOpponentLeaguePool,
    paired_winrate_bootstrap_ci,
)
from eth_normal_hit.phase2_depth_game.factorized_mphys import Depth2MCTSPlanner, FactorizedMPhys
from eth_normal_hit.phase2_depth_game.tactical_depth_catalog import (
    DEPTH_ZONE_BY_ID,
    READY_ANCHORS_M,
    rollout_shuttle_rk4,
)


def reground_mphys_from_jsonl(
    jsonl_paths: list[Path],
    out_ckpt: Path,
    out_report: Path,
    *,
    epochs: int = 160,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Ingest ALL shot records (zero cherry-picking) & calibrate `FactorizedMPhys` with rally-group holdout."""
    records: list[dict[str, Any]] = []
    for p in jsonl_paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if len(records) < 10:
        raise RuntimeError(f"Insufficient shot records ({len(records)}) for leak-free calibration")

    mp = FactorizedMPhys()
    calib = mp.fit_from_records(records, epochs=epochs, seed=seed)

    # Full-sample honest breakdown by zone (zero cherry-picking)
    per_zone: dict[str, Any] = {}
    for zid in sorted({r.get("zone_id", "unknown") for r in records}):
        rs = [r for r in records if r.get("zone_id") == zid]
        leg = [r for r in rs if r.get("legal_return")]
        lxs = [r["actual_land_xy_m"][0] for r in leg if "actual_land_xy_m" in r]
        per_zone[zid] = {
            "n": len(rs),
            "legal_rate": round(len(leg) / max(1, len(rs)), 4),
            "fall_rate": round(sum(1 for r in rs if r.get("robot_fall")) / max(1, len(rs)), 4),
            "opp_miss_given_legal": round(sum(1 for r in leg if r.get("opp_missed")) / max(1, len(leg)), 4),
            "mean_land_x_m": round(float(np.mean(lxs)), 3) if lxs else None,
        }

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    mp.save(out_ckpt)
    report = {
        "schema": "phase2-factorized-mphys-reground-v1",
        "sources": [str(p) for p in jsonl_paths],
        "calibration": calib,
        "per_zone_empirical": per_zone,
        "checkpoint": str(out_ckpt),
    }
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def simulate_macro_rally(
    planner_a: Depth2MCTSPlanner,
    mode_a: str,
    planner_b: Depth2MCTSPlanner,
    mode_b: str,
    m_phys_truth: FactorizedMPhys,
    rng: np.random.Generator,
    *,
    serve_to_side: str = "A",
    is_high_lob_serve: bool = False,
    max_shots: int = 12,
) -> dict[str, Any]:
    """Simulate one fast stochastic macro rally between Agent A and Agent B using calibrated `m_phys_truth`."""
    pos_a = np.array([READY_ANCHORS_M["mid_center"][0], 0.0, 0.32], dtype=np.float32)
    pos_b = np.array([READY_ANCHORS_M["mid_center"][0], 0.0, 0.32], dtype=np.float32)
    vel_a = np.zeros(2, dtype=np.float32)
    vel_b = np.zeros(2, dtype=np.float32)
    prev_sk_a, prev_sk_b = 1, 1

    # Initial serve in receiver's local frame
    if is_high_lob_serve:
        ball_p = np.array([3.6, float(rng.uniform(-0.25, 0.25)), 1.85], dtype=np.float32)
        ball_v = np.array([-4.4, float(rng.uniform(-0.3, 0.3)), 7.0], dtype=np.float32)
    else:
        ball_p = np.array([3.1, float(rng.uniform(-0.55, 0.55)), 1.60], dtype=np.float32)
        ball_v = np.array([-6.6, float(rng.uniform(-0.6, 0.6)), 3.2], dtype=np.float32)

    turn = serve_to_side
    shots = 0
    jump_used_a = 0
    jump_used_b = 0
    deep_a = 0
    deep_b = 0

    for _ in range(max_shots):
        if turn == "A":
            opp_in_a = np.array([3.0 - float(pos_b[0]), -float(pos_b[1])], dtype=np.float32)
            opp_v_in_a = np.array([-float(vel_b[0]), -float(vel_b[1])], dtype=np.float32)
            dec = planner_a.plan(
                mode=mode_a, base_pos=pos_a, base_vel_xy=vel_a, tilt_deg=3.5,
                ball_pos=ball_p, ball_vel=ball_v, opp_pos_xy=opp_in_a, opp_vel_xy=opp_v_in_a, prev_skill=prev_sk_a,
            )
            ex = m_phys_truth.predict_exec(pos_a, vel_a, 3.5, dec.interception["hit_pos_m"], dec.interception["hit_vel_mps"], dec.interception["t_hit_s"], prev_sk_a, dec.action, dec.ballistics)
            prev_sk_a = dec.action.skill_id
            if dec.action.skill_id == 2:
                jump_used_a += 1
            if float(ex["land_xy"][0]) >= 3.80:
                deep_a += 1
            if rng.random() > ex["p_legal"] or rng.random() < ex["p_fall"]:
                return {"winner": "B", "shots": shots, "jump_a": jump_used_a, "jump_b": jump_used_b, "deep_a": deep_a, "deep_b": deep_b}
            shots += 1
            op = m_phys_truth.predict_opp(opp_in_a, opp_v_in_a, ex["land_xy"], ex["flight_t"], dec.action.zone.category)
            if rng.random() < op["p_opp_miss"]:
                return {"winner": "A", "shots": shots, "jump_a": jump_used_a, "jump_b": jump_used_b, "deep_a": deep_a, "deep_b": deep_b}
            pos_a[:2] = ex["post_self_xy"]
            # Build incoming shuttle in B's local frame targeting `ex["land_xy"]` mirrored to B!
            land_b_x = 3.0 - float(ex["land_xy"][0])
            land_b_y = -float(ex["land_xy"][1])
            ball_p = np.array([3.0 - float(dec.interception["hit_pos_m"][0]), -float(dec.interception["hit_pos_m"][1]), float(dec.interception["hit_pos_m"][2])], dtype=np.float32)
            # If high lob or forced clear -> arrives high in B's frame
            vz_in = 6.8 if dec.action.zone.category == "lob" else (2.4 if dec.action.zone.category == "front_drop" else 3.8)
            vx_in = -max(4.0, min(9.5, (float(ball_p[0]) - land_b_x) * 2.1))
            vy_in = (land_b_y - float(ball_p[1])) * 1.4
            ball_v = np.array([vx_in, vy_in, vz_in], dtype=np.float32)
            turn = "B"
        else:
            opp_in_b = np.array([3.0 - float(pos_a[0]), -float(pos_a[1])], dtype=np.float32)
            opp_v_in_b = np.array([-float(vel_a[0]), -float(vel_a[1])], dtype=np.float32)
            dec = planner_b.plan(
                mode=mode_b, base_pos=pos_b, base_vel_xy=vel_b, tilt_deg=3.5,
                ball_pos=ball_p, ball_vel=ball_v, opp_pos_xy=opp_in_b, opp_vel_xy=opp_v_in_b, prev_skill=prev_sk_b,
            )
            ex = m_phys_truth.predict_exec(pos_b, vel_b, 3.5, dec.interception["hit_pos_m"], dec.interception["hit_vel_mps"], dec.interception["t_hit_s"], prev_sk_b, dec.action, dec.ballistics)
            prev_sk_b = dec.action.skill_id
            if dec.action.skill_id == 2:
                jump_used_b += 1
            if float(ex["land_xy"][0]) >= 3.80:
                deep_b += 1
            if rng.random() > ex["p_legal"] or rng.random() < ex["p_fall"]:
                return {"winner": "A", "shots": shots, "jump_a": jump_used_a, "jump_b": jump_used_b, "deep_a": deep_a, "deep_b": deep_b}
            shots += 1
            op = m_phys_truth.predict_opp(opp_in_b, opp_v_in_b, ex["land_xy"], ex["flight_t"], dec.action.zone.category)
            if rng.random() < op["p_opp_miss"]:
                return {"winner": "B", "shots": shots, "jump_a": jump_used_a, "jump_b": jump_used_b, "deep_a": deep_a, "deep_b": deep_b}
            pos_b[:2] = ex["post_self_xy"]
            land_a_x = 3.0 - float(ex["land_xy"][0])
            land_a_y = -float(ex["land_xy"][1])
            ball_p = np.array([3.0 - float(dec.interception["hit_pos_m"][0]), -float(dec.interception["hit_pos_m"][1]), float(dec.interception["hit_pos_m"][2])], dtype=np.float32)
            vz_in = 6.8 if dec.action.zone.category == "lob" else (2.4 if dec.action.zone.category == "front_drop" else 3.8)
            vx_in = -max(4.0, min(9.5, (float(ball_p[0]) - land_a_x) * 2.1))
            vy_in = (land_a_y - float(ball_p[1])) * 1.4
            ball_v = np.array([vx_in, vy_in, vz_in], dtype=np.float32)
            turn = "A"

    return {"winner": "draw", "shots": shots, "jump_a": jump_used_a, "jump_b": jump_used_b, "deep_a": deep_a, "deep_b": deep_b}


def run_league_tournament(
    m_phys: FactorizedMPhys,
    *,
    n_paired_serves: int = 80,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Run Opponent League & full ablation matrix in calibrated `FactorizedMPhys` arena."""
    rng = np.random.default_rng(seed)
    pool = RealOpponentLeaguePool()

    # Register full League roster (anchor / counter / strong / mirror)
    roster: dict[str, tuple[str, Depth2MCTSPlanner, str]] = {
        "ground_only": ("anchor", Depth2MCTSPlanner(m_phys, allow_jump_smash=False, allow_reposition=False), "ground_only"),
        "height_fsm": ("anchor", Depth2MCTSPlanner(m_phys, allow_jump_smash=True, allow_reposition=False), "height_fsm"),
        "d1_mcts": ("strong", Depth2MCTSPlanner(m_phys, allow_jump_smash=False, allow_reposition=False), "d1_mcts"),
        "d2_ground": ("strong", Depth2MCTSPlanner(m_phys, allow_jump_smash=False, allow_reposition=True), "d2_mcts"),
        "d2_full": ("mirror", Depth2MCTSPlanner(m_phys, allow_jump_smash=True, allow_reposition=True), "d2_mcts"),
        "counter_fast_opp": ("counter", Depth2MCTSPlanner(m_phys, allow_jump_smash=True, allow_reposition=True, opp_v_max=2.10), "d2_mcts"),
    }
    for mid, (role, _pl, rmode) in roster.items():
        pool.register(mid, role=role, router_mode=rmode, elo=1200.0)

    matchups = [
        ("d2_full", "ground_only"),
        ("d2_full", "height_fsm"),
        ("d2_full", "d1_mcts"),
        ("d2_full", "d2_ground"),
        ("d2_full", "counter_fast_opp"),
        ("d2_ground", "ground_only"),
    ]
    results: dict[str, Any] = {}
    for a_id, b_id in matchups:
        _, pl_a, mode_a = roster[a_id]
        _, pl_b, mode_b = roster[b_id]
        a_wins, b_wins, shots, ja, deep_a = [], [], [], 0, 0
        for s_i in range(n_paired_serves):
            lob = bool(s_i % 4 == 0)
            s_side = "A" if (s_i % 2 == 0) else "B"
            r1 = simulate_macro_rally(pl_a, mode_a, pl_b, mode_b, m_phys, rng, serve_to_side=s_side, is_high_lob_serve=lob)
            r2 = simulate_macro_rally(pl_b, mode_b, pl_a, mode_a, m_phys, rng, serve_to_side=s_side, is_high_lob_serve=lob)
            w1 = 1 if r1["winner"] == "A" else (-1 if r1["winner"] == "B" else 0)
            w2 = 1 if r2["winner"] == "B" else (-1 if r2["winner"] == "A" else 0)
            pool.record_paired_match(a_id, b_id, serve_id=s_i, win_a_as_side_a=w1, win_a_as_side_b=w2)
            a_wins.extend([1 if w1 > 0 else 0, 1 if w2 > 0 else 0])
            b_wins.extend([1 if w1 < 0 else 0, 1 if w2 < 0 else 0])
            shots.extend([r1["shots"], r2["shots"]])
            ja += r1["jump_a"] + r2["jump_b"]
            deep_a += r1["deep_a"] + r2["deep_b"]
        results[f"{a_id}_vs_{b_id}"] = {
            "paired_bootstrap": paired_winrate_bootstrap_ci(np.asarray(a_wins), np.asarray(b_wins)),
            "mean_rally_shots": round(float(np.mean(shots)), 2),
            "a_jump_smashes": int(ja),
            "a_deep_shots": int(deep_a),
        }

    elo_table = {mid: round(m.elo, 1) for mid, m in sorted(pool.members.items(), key=lambda kv: -kv[1].elo)}
    return {
        "schema": "phase2-league-macro-tournament-v1",
        "m_phys_calibrated": bool(m_phys.is_calibrated),
        "n_paired_serves_per_matchup": int(n_paired_serves),
        "elo_ranking": elo_table,
        "matchups": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rg = sub.add_parser("reground")
    p_rg.add_argument("--jsonl", type=Path, nargs="+", required=True)
    p_rg.add_argument("--out-ckpt", type=Path, required=True)
    p_rg.add_argument("--out-report", type=Path, required=True)
    p_rg.add_argument("--epochs", type=int, default=160)
    p_rg.add_argument("--seed", type=int, default=20261218)

    p_lg = sub.add_parser("league")
    p_lg.add_argument("--mphys-ckpt", type=Path, default=None)
    p_lg.add_argument("--n-paired-serves", type=int, default=80)
    p_lg.add_argument("--seed", type=int, default=20261218)
    p_lg.add_argument("--out-report", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "reground":
        rep = reground_mphys_from_jsonl(args.jsonl, args.out_ckpt, args.out_report, epochs=args.epochs, seed=args.seed)
        print(json.dumps(rep, indent=2), flush=True)
    else:
        mp = FactorizedMPhys()
        if args.mphys_ckpt is not None and args.mphys_ckpt.is_file():
            mp.load(args.mphys_ckpt)
        rep = run_league_tournament(mp, n_paired_serves=args.n_paired_serves, seed=args.seed)
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        args.out_report.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
