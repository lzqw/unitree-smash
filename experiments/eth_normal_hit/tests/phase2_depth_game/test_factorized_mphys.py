"""Unit tests for Phase 2 Track 1 `factorized_mphys.py` (Factorized M_phys + Depth-2 MCTS)."""
from __future__ import annotations

import sys
from pathlib import Path

_EXP = Path(__file__).resolve().parents[3]
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))

import numpy as np

from eth_normal_hit.phase2_depth_game.factorized_mphys import (
    Depth2MCTSPlanner,
    FactorizedMPhys,
    build_exec_feature_vec,
    build_opp_feature_vec,
)
from eth_normal_hit.phase2_depth_game.tactical_depth_catalog import build_depth_action_catalog


def test_depth2_mcts_targets_open_corner_away_from_opponent():
    planner = Depth2MCTSPlanner(allow_jump_smash=True, allow_reposition=True)
    # Mid-height incoming drive (stays below 1.55 m jump band); opponent stranded LEFT (`y=+1.55`)!
    p0 = np.array([2.8, 0.0, 1.50], dtype=np.float32)
    v0 = np.array([-6.4, 0.0, 2.3], dtype=np.float32)
    dec = planner.plan(
        mode="d2_mcts",
        base_pos=np.array([0.25, 0.0, 0.32], np.float32),
        base_vel_xy=np.array([0.0, 0.0], np.float32),
        tilt_deg=3.0,
        ball_pos=p0,
        ball_vel=v0,
        opp_pos_xy=np.array([3.6, 1.55], np.float32),
        opp_vel_xy=np.array([0.0, 0.6], np.float32),
    )
    assert dec.search_ms < 50.0, f"MCTS too slow: {dec.search_ms} ms"
    assert dec.candidates_evaluated >= 5
    assert dec.action.skill_id == 1
    # Opponent is on +y side -> optimal reply MUST attack the open -y side (`right`)!
    assert dec.action.aim_xy_m[1] < -0.8, f"Expected open right corner, got {dec.action.zone.zone_id}"


def test_depth2_mcts_triggers_jump_smash_on_high_clear_and_respects_ood_barrier():
    planner = Depth2MCTSPlanner(allow_jump_smash=True, allow_reposition=True)
    # High lob crossing `(0.74, 0.0, 1.78)` with plenty of time -> Jump-Smash!
    p0 = np.array([3.6, 0.0, 1.85], dtype=np.float32)
    v0 = np.array([-4.4, 0.0, 7.0], dtype=np.float32)
    dec_ok = planner.plan(
        mode="d2_mcts",
        base_pos=np.array([0.55, 0.0, 0.32], np.float32),
        base_vel_xy=np.array([0.0, 0.0], np.float32),
        tilt_deg=2.5,
        ball_pos=p0,
        ball_vel=v0,
        opp_pos_xy=np.array([2.9, 0.0], np.float32),
        opp_vel_xy=np.array([0.0, 0.0], np.float32),
    )
    assert dec_ok.action.skill_id == 2, f"Expected Jump-Smash on high lob, got {dec_ok.action.zone.zone_id}"

    # Mid-height forward ball (`z <= 1.48 m`, strictly below jump band) vs deep backcourt opp `(4.6, 0.0)` -> front_drop!
    p_mid = np.array([2.2, 0.0, 1.50], dtype=np.float32)
    v_mid = np.array([-4.5, 0.0, 0.8], dtype=np.float32)
    dec_drop = planner.plan(
        mode="d2_mcts",
        base_pos=np.array([0.55, 0.0, 0.32], np.float32),
        base_vel_xy=np.array([0.0, 0.0], np.float32),
        tilt_deg=2.5,
        ball_pos=p_mid,
        ball_vel=v_mid,
        opp_pos_xy=np.array([4.6, 0.0], np.float32),
        opp_vel_xy=np.array([0.0, 0.0], np.float32),
    )
    assert dec_drop.action.zone.category == "front_drop", f"Expected front_drop vs deep opp, got {dec_drop.action.zone.zone_id}"

    # Same high lob, but robot is dangerously near net with forward momentum -> OOD barrier MUST block jump!
    dec_blocked = planner.plan(
        mode="d2_mcts",
        base_pos=np.array([1.15, 0.0, 0.32], np.float32),
        base_vel_xy=np.array([0.6, 0.0], np.float32),
        tilt_deg=15.0,
        ball_pos=p0,
        ball_vel=v0,
        opp_pos_xy=np.array([2.9, 0.0], np.float32),
        opp_vel_xy=np.array([0.0, 0.0], np.float32),
    )
    assert dec_blocked.action.skill_id == 1, "OOD barrier failed to block unsafe net-adjacent jump!"


def test_factorized_mphys_leak_free_rally_calibration_and_save_load(tmp_path):
    rng = np.random.default_rng(7)
    cat = build_depth_action_catalog()
    recs = []
    for rally_id in range(25):
        for shot_idx in range(3):
            act = cat[1 + (rally_id + shot_idx) % (len(cat) - 1)]
            dist = float(rng.uniform(0.1, 1.8))
            leg = bool(rng.random() < (0.90 if dist < 1.0 else 0.35))
            fall = bool((not leg) and (rng.random() < 0.25))
            opp_dist = float(rng.uniform(0.3, 2.8))
            opp_miss = bool(leg and (rng.random() < (0.75 if opp_dist > 1.8 else 0.15)))
            ef = build_exec_feature_vec(
                np.array([0.2, 0.0, 0.32]), np.array([0.0, 0.2]), 4.0,
                np.array([0.4 + dist * 0.3, dist * 0.5, 1.15]), np.array([-5.0, 0.0, -3.0]),
                0.85, 1, act, 3.1, 1.72,
            )
            of = build_opp_feature_vec(
                np.array([3.6, 0.0]), np.array([0.0, 0.0]),
                np.array([3.6 + opp_dist * 0.5, opp_dist * 0.6]), 0.90, act.zone.category,
            )
            recs.append({
                "rally_id": rally_id, "opponent_id": f"opp_{rally_id % 3}", "seed": 100 + rally_id,
                "exec_feat": ef, "opp_feat": of,
                "legal_return": leg, "robot_fall": fall,
                "aim_xy_m": list(act.aim_xy_m), "actual_land_xy_m": [act.aim_xy_m[0] + 0.1, act.aim_xy_m[1] - 0.05],
                "actual_flight_t_s": 0.92, "pred_flight_t_s": 0.90,
                "post_self_xy_m": list(act.ready_xy_m), "pred_post_self_xy_m": list(act.ready_xy_m),
                "opp_missed": opp_miss, "opp_returned_high_clear": bool(opp_dist > 1.5),
                "opp_return_hit_xyz": [0.45, 0.0, 1.65 if opp_dist > 1.5 else 1.10], "opp_return_t_s": 0.95,
            })

    mp = FactorizedMPhys()
    m = mp.fit_from_records(recs, epochs=40, seed=42)
    assert m["n_total_records"] == 75
    assert m["n_groups_val"] >= 4
    assert 0.0 <= m["val_exec_legal_brier"] <= 0.35
    assert 0.0 <= m["val_opp_miss_brier"] <= 0.35

    ckpt = tmp_path / "mphys.pt"
    mp.save(ckpt)
    mp2 = FactorizedMPhys()
    mp2.load(ckpt)
    assert mp2.is_calibrated
    assert mp2.calib_metrics["n_total_records"] == 75
