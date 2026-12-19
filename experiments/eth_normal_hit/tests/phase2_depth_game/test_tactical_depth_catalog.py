"""Unit tests for Phase 2 Track 1 `tactical_depth_catalog.py`."""
from __future__ import annotations

import sys
from pathlib import Path

_EXP = Path(__file__).resolve().parents[3]
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))

import numpy as np
import pytest

from eth_normal_hit.phase2_depth_game.tactical_depth_catalog import (
    DEPTH_ZONE_BY_ID,
    NET_HEIGHT_M,
    READY_ANCHORS_M,
    build_depth_action_catalog,
    rollout_shuttle_rk4,
    select_optimal_interception_point,
    solve_depth_shot_ballistics,
)


def test_depth_catalog_and_anchors_break_net_clustering():
    actions = build_depth_action_catalog()
    assert len(actions) >= 18
    assert actions[0].is_defer
    # Ready mid-court anchor pulled back from legacy near-net 0.42 m!
    assert READY_ANCHORS_M["mid_center"][0] <= 0.15
    assert READY_ANCHORS_M["mid_left"][1] > 0.50
    assert READY_ANCHORS_M["mid_right"][1] < -0.50
    # Verify both normal-hit (skill_id=1) and real 794D jump-smash (skill_id=2) exist
    skills = {a.skill_id for a in actions if not a.is_defer}
    assert skills == {1, 2}


def test_optimal_elevation_reaches_deep_backcourt_within_guard_speed():
    hit_pos = np.array([0.45, 0.0, 1.12], dtype=np.float32)
    v_in = np.array([-5.2, 0.0, -3.4], dtype=np.float32)
    for zid in ("deep_center", "deep_left", "deep_right", "sharp_diag_left", "sharp_diag_right", "high_lob"):
        z = DEPTH_ZONE_BY_ID[zid]
        sol = solve_depth_shot_ballistics(hit_pos, v_in, z)
        assert sol["feasible"], f"{zid} should be physically feasible from mid-court: {sol}"
        assert sol["net_z_m"] >= z.min_net_clearance_m > NET_HEIGHT_M
        assert sol["v_rkt_speed_mps"] <= z.max_v_rkt_mps
        if z.category == "deep":
            assert sol["land_xy_m"][0] >= 4.15, f"{zid} must reach deep court, got {sol['land_xy_m']}"
            assert 34.0 <= sol["elev_deg"] <= 43.0
        elif z.category == "lob":
            assert sol["net_z_m"] >= 2.18


def test_front_drop_physically_gated_by_height_and_position():
    v_in = np.array([-4.8, 0.0, -3.2], dtype=np.float32)
    # Low backcourt interception -> physically impossible to hit a tight drop over 1.524 m net
    low_back = np.array([-0.50, 0.0, 0.90], dtype=np.float32)
    sol_low = solve_depth_shot_ballistics(low_back, v_in, DEPTH_ZONE_BY_ID["front_drop_left"])
    assert not sol_low["feasible"]

    # High forward interception -> clean net-clearing tight front drop!
    high_fwd = np.array([0.75, 0.0, 1.32], dtype=np.float32)
    sol_hi = solve_depth_shot_ballistics(high_fwd, v_in, DEPTH_ZONE_BY_ID["front_drop_left"])
    assert sol_hi["feasible"], f"High forward drop should be feasible: {sol_hi}"
    assert sol_hi["net_z_m"] >= 1.60
    assert 1.80 <= sol_hi["land_xy_m"][0] <= 2.60


def test_interception_vs_landing_selector_adapts_to_robot_pose_and_locks():
    # Incoming clear from opponent side (`x = 4.2 -> 0.0`)
    p0 = np.array([3.6, 0.2, 2.4], dtype=np.float32)
    v0 = np.array([-8.5, -0.3, 4.2], dtype=np.float32)
    ro = rollout_shuttle_rk4(p0, v0)
    assert ro["crossed_net"] and ro["land_p"][0] < 1.5

    # Dog standing forward should intercept earlier/higher than dog far back
    sel_fwd = select_optimal_interception_point(
        p0, v0, np.array([0.55, 0.0, 0.32]), np.array([0.0, 0.0]), zone=DEPTH_ZONE_BY_ID["deep_center"]
    )
    sel_back = select_optimal_interception_point(
        p0, v0, np.array([-0.90, 0.0, 0.32]), np.array([0.0, 0.0]), zone=DEPTH_ZONE_BY_ID["deep_center"]
    )
    assert sel_fwd["valid"] and sel_back["valid"]
    # Interception point is strictly airborne (`z >= 0.78`), distinct from ground landing (`z ~ 0.05`)
    assert sel_fwd["hit_pos_m"][2] >= 0.78
    assert sel_fwd["hit_pos_m"][0] >= sel_back["hit_pos_m"][0] - 0.05

    # Lock stability inside 0.30 s horizon
    locked_p = np.array([0.30, 0.10, 1.10], dtype=np.float32)
    sel_lock = select_optimal_interception_point(
        p0, v0, np.array([0.0, 0.0, 0.32]), np.array([0.0, 0.0]),
        locked_hit_pos=locked_p, locked_time_to_hit_s=0.22,
    )
    assert sel_lock["locked"]
    assert np.allclose(sel_lock["hit_pos_m"], locked_p)
