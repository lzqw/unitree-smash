"""CPU Unit & Regression Tests for Phase 3 Deep-Court Backcourt Rally, QDD Whip USD, and AlphaZero."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from eth_normal_hit.phase3_deep_rally.models_p3 import (
    P3_ACT_DIM,
    P3_ACTOR_OBS_DIM,
    P3_CRITIC_OBS_DIM,
    Phase3WhipAgent,
)
from eth_normal_hit.phase3_deep_rally.phase3_alphazero import (
    PRO_ATHLETES,
    Depth3AlphaZeroPlanner,
    DualTowerAlphaZeroNet,
    FactorizedMPhysV5,
    simulate_p3_macro_rally,
)
from eth_normal_hit.phase3_deep_rally.phase3_tactical_catalog import (
    PHASE3_ZONE_BY_ID,
    build_phase3_action_catalog,
    finite_mass_outgoing_np,
    solve_p3_ballistic_command,
)
from eth_normal_hit.phase3_deep_rally.physics_ledger_a0_a4 import eval_wrist_mechanism

E_ROOT = Path(__file__).resolve().parents[2]


def test_p3_physics_ledger_finite_mass_and_reflected_inertia() -> None:
    a0 = eval_wrist_mechanism(
        arm_name="A0", arm_mass_kg=4.2, arm_power_w=120.0, arm_base_swing_mps=4.5,
        wrist_motor_vel_rad_s=3.93, wrist_motor_tau_nm=8.0, wrist_motor_rotor_I=0.012,
        ratio_g=1.0, ext_m=0.0, ortho_mounted=False,
    )
    a5 = eval_wrist_mechanism(
        arm_name="A5", arm_mass_kg=4.51, arm_power_w=180.0, arm_base_swing_mps=5.2,
        wrist_motor_vel_rad_s=24.0, wrist_motor_tau_nm=12.0, wrist_motor_rotor_I=0.004,
        ratio_g=1.0, ext_m=0.05, ortho_mounted=True,
    )
    assert a0["carry"]["backcourt_m3p5"] is None
    assert a5["carry"]["backcourt_m3p5"] is not None
    assert a5["carry"]["backcourt_m3p5"]["land_x_m"] > 5.0
    assert a5["carry"]["netlift_p0p9"]["land_x_m"] > 7.2
    assert a5["feasible_torque_85pct"] is True


def test_p3_qdd_wrist_usd_metadata_and_mass_bounds() -> None:
    meta_path = E_ROOT / "phase3_deep_rally/assets/Go2_Piper_QDDWrist_v1_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["enabled_revolute_joints"] == 19
    assert meta["within_go2_edu_rated_payload"] is True
    assert 21.0 < meta["total_mass_kg"] <= 23.0


def test_p3_whip_agent_warmstart_and_forward() -> None:
    ag = Phase3WhipAgent()
    r8 = E_ROOT / "runs/next_l41/R8/r8_leg_only_v7/best_s3.pt"
    if r8.is_file():
        ws = ag.load_warmstart_from_18dof(r8)
        assert ws["copied_tensors"] >= 18
        assert ws["obs_norm_copied"] == 2
    act, lp, mu = ag.act(torch.zeros(4, P3_ACTOR_OBS_DIM))
    val = ag.value(torch.zeros(4, P3_CRITIC_OBS_DIM))
    assert act.shape == (4, P3_ACT_DIM)
    assert lp.shape == (4,)
    assert val.shape == (4,)


def test_p3_tactical_catalog_and_finite_mass_solver() -> None:
    cat = build_phase3_action_catalog()
    assert len(cat) >= 28
    sol = solve_p3_ballistic_command(
        np.array([-3.0, 0.0, 1.25], dtype=np.float32),
        np.array([-4.0, 0.0, -5.2], dtype=np.float32),
        PHASE3_ZONE_BY_ID["back_clear_center"],
    )
    assert sol["pred_legal"] is True
    assert sol["pred_land_xy"][0] >= 5.5
    # Verify finite-mass outgoing speed is strictly lower than infinite-mass ideal
    v_fin = finite_mass_outgoing_np(np.array([-4.0, 0, -5.0]), np.array([0.8, 0, 0.6]), np.array([12.0, 0, 9.0]), m_eff_kg=0.037)
    v_inf = finite_mass_outgoing_np(np.array([-4.0, 0, -5.0]), np.array([0.8, 0, 0.6]), np.array([12.0, 0, 9.0]), m_eff_kg=1e6)
    assert float(np.linalg.norm(v_fin)) < float(np.linalg.norm(v_inf))


def test_p3_depth3_alphazero_and_pro_league_rally() -> None:
    mp = FactorizedMPhysV5()
    net = DualTowerAlphaZeroNet()
    pa = Depth3AlphaZeroPlanner(mp, net, allow_jump=True, opp_profile=PRO_ATHLETES["Pro_ClearDrop"])
    pb = Depth3AlphaZeroPlanner(mp, None, allow_jump=True, opp_profile=PRO_ATHLETES["Pro_ClearDrop"])
    rng = np.random.default_rng(42)
    res = simulate_p3_macro_rally(
        pa, "d3_az_mcts", pb, "Pro_ClearDrop", mp, rng,
        n_sims_a=12, n_sims_b=8, temp_a=0.8, opp_b_profile=PRO_ATHLETES["Pro_ClearDrop"], record_samples=True,
    )
    assert res["winner"] in ("A", "B", "draw")
    assert len(res["samples_a"]) >= 1
    assert res["samples_a"][0]["pi"].shape == (len(pa.actions),)


def test_p3_causal_whip_prior_equivalence_and_sign_symmetry() -> None:
    from eth_normal_hit.phase3_deep_rally.causal_whip_prior import (
        compute_causal_whip_prior_np,
        compute_causal_whip_prior_torch,
    )

    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    n_star = np.array([0.82, 0.0, 0.57], dtype=np.float32)
    for t_rem in (0.40, 0.15, 0.03, 0.0, -0.02, -0.15):
        v_np = compute_causal_whip_prior_np(q_id, n_star, 13.5, t_rem, True)
        v_t = float(compute_causal_whip_prior_torch(
            torch.from_numpy(q_id[None]), torch.from_numpy(n_star[None]), torch.tensor([13.5]),
            torch.tensor([t_rem]), torch.tensor([True]),
        )[0].item())
        assert abs(v_np - v_t) < 1e-4
    # Forehand biomechanics: cocked negative at t_rem=0.20, snapped positive at t_rem=0.00!
    assert compute_causal_whip_prior_np(q_id, n_star, 13.5, 0.20, True) < -0.8
    assert compute_causal_whip_prior_np(q_id, n_star, 13.5, 0.00, True) > 0.3
