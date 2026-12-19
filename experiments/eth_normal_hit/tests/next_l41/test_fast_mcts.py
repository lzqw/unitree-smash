"""Comprehensive unit, parity, tactical, and real-time latency tests for `next_l41.fast_mcts`.

Covers `02_SEARCH_AND_MATCH.md` §2.1 & §2.2:
  1. Pure-NumPy + C++ `libfast_rk4.so` ballistic & RK4 numerical parity (<0.1 deg, <0.01 m/s).
  2. `NumpyAZKernel` vs PyTorch `DualTowerAlphaZeroNet` & `TransitionPhysicalChanceModel` parity (<1e-4).
  3. Exact 3 hand-calculable 2-layer tactical test cases (§2.1):
     - Case 1 (Trap Avoidance): Middle has higher D1 immediate Q, but opponent counter leaves us dead at D2 -> D2 avoids middle!
     - Case 2 (Setup -> Jump Smash): Diagonal pulls opponent out -> passive lift -> D2 sees safe jump smash on shot 2 -> prefers diagonal!
     - Case 3 (Long Recovery Cancels Smash): Same setup, but high recovery/OOD makes jump smash unsafe/costly on shot 2 -> D2 revokes smash setup!
  4. Safe-abort (`allow_safe_abort=True`) returns `action_id=-1, safe_abort=True` when all actions violate hard safety.
  5. Unsafe committed action is NOT protected by hysteresis.
  6. Real-time latency & D2/D3 telemetry (`executed_d2 >= 95%`, `executed_both_branches >= 95%`, fast CPU latency).
"""
from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

_EXP_ROOT = Path(__file__).resolve().parents[2]
if str(_EXP_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT.parent))

from eth_normal_hit.embodied_alphazero.esmsg import (
    ActionCatalog,
    ESMSGConfig,
    MacroGameState,
    ShuttleTrajectoryCluster,
)
from eth_normal_hit.embodied_alphazero.models_and_mcts import (
    DualTowerAlphaZeroNet,
    GMMInitiationOODBarrier,
    NaturalTransitionPrior,
    OpponentReachabilityModel,
    PhysicalChancePrediction,
    TransitionPhysicalChanceModel,
)
from eth_normal_hit.next_l41.fast_mcts import (
    FastEmbodiedStochasticMCTS,
    NumpyAZKernel,
    _FAST_RK4_CLIB,
    _rollout_shuttle_flight_fast_np,
    batch_generate_opp_trajs_and_summaries_np,
    solve_ballistic_return_command_np,
)
from eth_normal_hit.shuttle_perception import solve_ballistic_return_command


def _make_incoming_traj(
    p0: tuple[float, float, float] = (2.8, 0.0, 1.55),
    v0: tuple[float, float, float] = (-5.0, 0.0, 3.5),
    drag_k: float = 1.0 / 4.1,
    n_steps: int = 38,
    dt: float = 0.04,
) -> ShuttleTrajectoryCluster:
    p = np.array(p0, dtype=np.float64)
    v = np.array(v0, dtype=np.float64)
    ps, vs, ts = [], [], []
    for i in range(1, n_steps + 1):
        spd = float(np.linalg.norm(v))
        a = np.array([0.0, 0.0, -9.81]) - drag_k * spd * v
        v = v + a * dt
        p = p + v * dt
        if p[2] < 0.02:
            p[2] = 0.02
            v[:] = 0.0
        ts.append(i * dt)
        ps.append(p.astype(np.float32))
        vs.append(v.astype(np.float32))
    return ShuttleTrajectoryCluster(
        times_s=np.asarray(ts, dtype=np.float32),
        positions_m=np.asarray(ps, dtype=np.float32),
        velocities_mps=np.asarray(vs, dtype=np.float32),
        cov_pos_m2=np.diag(np.array([0.0009, 0.0009, 0.0012], dtype=np.float32)),
        obs_frames=10,
    )


def _make_state(
    x_base: float = 0.42,
    y_base: float = 0.0,
    vx_base: float = 0.0,
    opp_xy: tuple[float, float] = (3.1, 0.0),
    traj: ShuttleTrajectoryCluster | None = None,
) -> MacroGameState:
    s_self = np.zeros(29, dtype=np.float32)
    s_self[0] = x_base
    s_self[1] = y_base
    s_self[2] = 0.315
    s_self[3] = vx_base
    s_self[11] = -1.0
    s_self[13:17] = 1.0
    s_opp = np.array([opp_xy[0], opp_xy[1], 0.0, 0.0, 0.0], dtype=np.float32)
    theta_opp = np.array([3.6, 5.5, 0.18], dtype=np.float32)
    return MacroGameState(
        s_self=s_self,
        s_opp=s_opp,
        traj_ball=traj if traj is not None else _make_incoming_traj(),
        k_prev=1,
        theta_opp=theta_opp,
        shot_index=0,
        allow_defer=False,
    )


def _build_mcts_fixture():
    torch.manual_seed(42)
    cfg = ESMSGConfig(shuttle_physics_mode="eth_real")
    catalog = ActionCatalog(cfg)
    net = DualTowerAlphaZeroNet()
    net.eval()
    ood = GMMInitiationOODBarrier()
    m_phys = TransitionPhysicalChanceModel()
    p_nat = NaturalTransitionPrior()
    t_opp = OpponentReachabilityModel(cfg)
    mcts = FastEmbodiedStochasticMCTS(catalog, cfg, net, ood, m_phys, p_nat, t_opp)
    return cfg, catalog, net, ood, m_phys, p_nat, t_opp, mcts


def test_ballistic_solver_parity_vs_torch():
    rng = np.random.default_rng(7)
    n = 32
    p_hit = np.column_stack([rng.uniform(-0.1, 0.9, n), rng.uniform(-1.3, 1.3, n), rng.uniform(0.85, 1.45, n)])
    v_in = np.column_stack([rng.uniform(-9.0, -3.0, n), rng.uniform(-2.0, 2.0, n), rng.uniform(-4.0, -0.5, n)])
    aim_xy = np.column_stack([rng.uniform(2.1, 3.8, n), rng.uniform(-1.4, 1.4, n)])

    n_np, v_np = solve_ballistic_return_command_np(
        p_hit, v_in, aim_xy,
        net_x_m=1.50, net_clearance_z_m=1.824, drag_k=1.0 / 4.1,
        restitution=0.584, tangential_retention=0.730,
        speed_bounds=(-0.8, 4.35), shooting_iters=2,
    )
    n_t, v_t = solve_ballistic_return_command(
        torch.tensor(p_hit, dtype=torch.float32),
        torch.tensor(v_in, dtype=torch.float32),
        torch.tensor(aim_xy, dtype=torch.float32),
        net_x_m=1.50, net_clearance_z_m=1.824, drag_k=1.0 / 4.1,
        restitution=0.584, tangential_retention=0.730,
        speed_bounds=(-0.8, 4.35), shooting_iters=2,
    )
    cos_err = np.clip(np.sum(n_np * n_t.numpy(), axis=-1), -1.0, 1.0)
    ang_deg = np.degrees(np.arccos(cos_err))
    vel_diff = np.linalg.norm(v_np - v_t.numpy(), axis=-1)
    assert float(ang_deg.max()) < 0.10, f"normal angle error {ang_deg.max():.4f} deg >= 0.1 deg"
    assert float(vel_diff.max()) < 0.01, f"vel error {vel_diff.max():.5f} m/s >= 0.01 m/s"


def test_cpp_vs_numpy_rk4_parity():
    assert _FAST_RK4_CLIB is not None, "Expected libfast_rk4.so to be compiled and loaded"
    rng = np.random.default_rng(11)
    p0 = np.column_stack([rng.uniform(-0.2, 1.0, 16), rng.uniform(-1.2, 1.2, 16), rng.uniform(0.9, 1.6, 16)])
    v0 = np.column_stack([rng.uniform(4.0, 12.0, 16), rng.uniform(-3.0, 3.0, 16), rng.uniform(2.0, 8.0, 16)])
    lx_c, ly_c, nz_c = _rollout_shuttle_flight_fast_np(p0, v0, drag_k=1.0 / 4.1, net_x_m=1.50)
    with patch("eth_normal_hit.next_l41.fast_mcts._FAST_RK4_CLIB", None):
        lx_n, ly_n, nz_n = _rollout_shuttle_flight_fast_np(p0, v0, drag_k=1.0 / 4.1, net_x_m=1.50)
    assert float(np.max(np.abs(lx_c - lx_n))) < 1e-6
    assert float(np.max(np.abs(ly_c - ly_n))) < 1e-6
    assert float(np.max(np.abs(nz_c - nz_n))) < 1e-6


def test_numpy_az_kernel_parity_vs_pytorch():
    cfg, catalog, net, ood, m_phys, p_nat, t_opp, mcts = _build_mcts_fixture()
    rng = np.random.default_rng(123)
    s_vec = rng.normal(size=(57,)).astype(np.float32)
    c_mat = rng.normal(size=(len(catalog), 10)).astype(np.float32)
    ood_v = rng.uniform(0.0, 4.0, size=(len(catalog),)).astype(np.float32)
    mask = np.ones((len(catalog),), dtype=np.float32)
    mask[0] = 0.0

    p_np, v_np = mcts.kernel.eval_node(s_vec, c_mat, ood_v, mask)
    with torch.no_grad():
        s_t = torch.from_numpy(s_vec).unsqueeze(0)
        c_t = torch.from_numpy(c_mat).unsqueeze(0)
        o_t = torch.from_numpy(ood_v).unsqueeze(0)
        m_t = torch.from_numpy(mask).unsqueeze(0)
        p_t_tensor, v_t, _ = net(s_t, catalog, c_t, o_t, m_t)
        p_t = p_t_tensor.squeeze(0).numpy()
        v_t_f = float(v_t.item())
    assert float(np.max(np.abs(p_np - p_t))) < 1e-4
    assert abs(v_np - v_t_f) < 1e-4


def test_hand_calculable_2layer_tactical_scenarios():
    """Exact 3 hand-calculable 2-layer scenarios from `02_SEARCH_AND_MATCH.md` §2.1:
    1. Trap Avoidance: Center has higher D1 immediate Q, but opponent counter leaves us dead at D2 -> D2 picks diagonal.
    2. Setup -> Jump Smash: Diagonal forces high lift enabling safe jump_smash at D2 -> D2 prefers diagonal.
    3. Long Recovery Cancels Smash: High recovery/fall penalty at D2 jump_smash revokes smash preference!
    """
    cfg, catalog, net, ood, m_phys, p_nat, t_opp, mcts = _build_mcts_fixture()
    # Identify a center normal action and a diagonal left normal action + a jump_smash action
    center_aid = next(a.action_id for a in catalog.actions if a.skill_name == "eth_normal_hit" and a.zone_name == "deep_center" and a.recovery_id == 0)
    diag_aid = next(a.action_id for a in catalog.actions if a.skill_name == "eth_normal_hit" and a.zone_name == "deep_left" and a.recovery_id == 0)
    smash_aid = next(a.action_id for a in catalog.actions if a.skill_name == "jump_smash")

    st = _make_state(x_base=0.42, y_base=0.0, opp_xy=(3.1, -0.4))

    # --- Scenario 1: Middle looks great at D1 (p_legal=0.95 vs 0.85), but at D2 middle is trapped (V=-0.90) vs diagonal safe (V=+0.45) ---
    orig_predict = mcts._predict_m_phys_batch_np
    orig_eval_v = mcts.kernel.eval_values_batch
    orig_eval_node = mcts.kernel.eval_node
    orig_eval_nodes_batch = mcts.kernel.eval_nodes_batch

    def _run_scenario(mode: str, smash_risk_p_fall: float = 0.0) -> tuple[int, int, dict]:
        # Make leaf V neutral (0.0) so D1 CANNOT see shot-2 outcomes, while D2 computes exact shot-2 Bellman values!
        def fake_eval_v(s_b):
            return np.zeros((s_b.shape[0],), dtype=np.float32)

        def fake_eval_node(sv, cm, ov, mk):
            p = mk.astype(np.float32) / max(1.0, float(mk.sum()))
            return p, 0.0

        def fake_eval_nodes_batch(svs, cms, ovs, mks):
            p = mks.astype(np.float32) / np.maximum(1.0, mks.sum(axis=-1, keepdims=True))
            return p, np.zeros((svs.shape[0],), dtype=np.float32)

        def fake_m_phys(s_self, k_prev, valid_aids, c_rows, ood_vals):
            out = []
            # Distinguish root (`s_self[0] ≈ 0.42`) vs child after center (`s_self[0] ≈ 0.11`) vs child after diag (`s_self[0] ≈ 0.77`)
            is_after_center = abs(float(s_self[0]) - 0.11) < 0.02
            is_after_diag = abs(float(s_self[0]) - 0.77) < 0.02
            for aid in valid_aids:
                act = catalog[aid]
                sn = s_self.copy()
                if not is_after_center and not is_after_diag:
                    # Root shot 1
                    if aid == center_aid:
                        sn[0] = 0.11
                        p_leg = 0.96 if mode == "trap" else 0.92
                        out.append(PhysicalChancePrediction(p_leg, 0.0, np.array([3.2, 0.0], np.float32), 0.95, sn, 0.40, 0.02))
                    elif aid == diag_aid:
                        sn[0] = 0.77
                        p_leg = 0.88
                        out.append(PhysicalChancePrediction(p_leg, 0.0, np.array([3.5, 1.35], np.float32), 0.95, sn, 0.40, 0.02))
                    else:
                        sn[0] = 0.11
                        out.append(PhysicalChancePrediction(0.45, 0.05, np.array([3.0, 0.0], np.float32), 1.00, sn, 0.50, 0.05))
                elif is_after_center:
                    if mode == "trap":
                        # Opponent counter leaves us almost dead on shot 2!
                        out.append(PhysicalChancePrediction(0.25, 0.10, np.array([3.0, 0.0], np.float32), 1.05, sn, 0.50, 0.05))
                    else:
                        # Neutral medium rally continuation on shot 2
                        out.append(PhysicalChancePrediction(0.84, 0.0, np.array([3.2, 0.0], np.float32), 0.95, sn, 0.40, 0.02))
                else:  # is_after_diag
                    if mode == "trap":
                        # Comfortable rally on shot 2
                        out.append(PhysicalChancePrediction(0.95, 0.0, np.array([3.5, -1.2], np.float32), 0.85, sn, 0.35, 0.02))
                    else:
                        # Scenario 2 & 3: opponent lifted high -> jump_smash available!
                        if act.skill_name == "jump_smash":
                            # Fast kill shot (t_flight=0.35 -> huge p_miss!), UNLESS smash_risk_p_fall is high!
                            out.append(PhysicalChancePrediction(0.96, smash_risk_p_fall, np.array([3.5, -1.3], np.float32), 0.35, sn, 0.65, 0.05))
                        else:
                            out.append(PhysicalChancePrediction(0.75, 0.0, np.array([3.1, 0.0], np.float32), 0.98, sn, 0.45, 0.02))
            return out

        def fake_legality(st_in, shooting_iters=0, precomputed_skill_oods=None, allow_safe_abort=False):
            mk = np.zeros(len(catalog), dtype=np.float32)
            cm = np.zeros((len(catalog), 10), dtype=np.float32)
            ov = np.ones((len(catalog),), dtype=np.float32) * 1.0
            is_after_diag = abs(float(st_in.s_self[0]) - 0.77) < 0.02
            mk[center_aid] = 1.0
            mk[diag_aid] = 1.0
            if is_after_diag and mode == "setup_smash":
                mk[smash_aid] = 1.0
            return mk, cm, ov

        def fake_forced_miss(s_opp_in, p_land_xy, t_flight_s, theta_opp_in):
            # Smash (t_flight=0.35) forces 0.92 miss; normal shots give 0.15 miss (same at root so D1 prefers higher p_legal!)
            if t_flight_s < 0.45:
                return 0.92, 1.10
            return 0.15, 0.65

        def fake_opp_kill(st_in, cp_in):
            return 0.02

        with (
            patch.object(mcts, "_predict_m_phys_batch_np", side_effect=fake_m_phys),
            patch.object(mcts, "_compute_legality_and_geometry_np", side_effect=fake_legality),
            patch.object(mcts.kernel, "eval_values_batch", side_effect=fake_eval_v),
            patch.object(mcts.kernel, "eval_node", side_effect=fake_eval_node),
            patch.object(mcts.kernel, "eval_nodes_batch", side_effect=fake_eval_nodes_batch),
            patch.object(mcts.t_opp, "forced_miss_prob", side_effect=fake_forced_miss),
            patch.object(mcts.t_opp, "opponent_counter_kill_prob", side_effect=fake_opp_kill),
        ):
            # D1 (budget=0 forces pure D1 fallback!)
            res_d1 = mcts.search_progressive_d2(st, top_k=3, budget_ms=0.0, lambda_style=0.0, lambda_p=0.0)
            # D2 (full progressive D2)
            res_d2 = mcts.search_progressive_d2(st, top_k=3, budget_ms=50.0, lambda_style=0.0, lambda_p=0.0)
            return int(res_d1["action_id"]), int(res_d2["action_id"]), res_d2

    # Case 1: D1 falls into the middle trap (`center_aid`), D2 avoids it (`diag_aid`)!
    a1_d1, a1_d2, r1 = _run_scenario("trap")
    assert a1_d1 == center_aid, f"Expected D1 to take myopic center trap, got {a1_d1}"
    assert a1_d2 == diag_aid, f"Expected D2 to avoid center trap and pick diag, got {a1_d2} (q={r1['q_values'][[center_aid, diag_aid]]})"
    assert r1["executed_d2"] and r1["executed_both_branches"]

    # Case 2: D1 prefers safe center (`center_aid`), D2 sees diagonal -> forced lift -> jump_smash kill (`diag_aid`)!
    a2_d1, a2_d2, r2 = _run_scenario("setup_smash", smash_risk_p_fall=0.0)
    assert a2_d1 == center_aid
    assert a2_d2 == diag_aid, f"Expected D2 to choose diagonal setup for shot-2 jump_smash, got {a2_d2}"

    # Case 3: Increase fall/recovery risk on shot-2 jump_smash -> D2 revokes smash setup and falls back to `center_aid`!
    a3_d1, a3_d2, r3 = _run_scenario("setup_smash", smash_risk_p_fall=0.65)
    assert a3_d2 == center_aid, f"Expected D2 to revoke risky jump_smash setup, got {a3_d2} (q={r3['q_values'][[center_aid, diag_aid]]})"


def test_safe_abort_and_unsafe_hysteresis_override():
    cfg, catalog, net, ood, m_phys, p_nat, t_opp, mcts = _build_mcts_fixture()
    # Put robot past net safety line (x=1.45 m) so NO action is safe -> safe_abort=True!
    unsafe_state = _make_state(x_base=1.45, y_base=0.0, vx_base=1.5)
    res_abort = mcts.search_progressive_d2(unsafe_state, allow_safe_abort=True, budget_ms=10.0)
    assert res_abort["safe_abort"] is True
    assert res_abort["action_id"] == -1
    assert res_abort["d2_degraded_reason"] == "safe_abort_empty_valid"

    # Hysteresis must NEVER retain an illegal/unsafe committed action!
    low_traj = _make_incoming_traj(p0=(2.8, 0.0, 1.20), v0=(-6.5, 0.0, 1.2))
    normal_state = _make_state(x_base=0.42, y_base=0.0, traj=low_traj)
    smash_aid = next(a.action_id for a in catalog.actions if a.skill_name == "jump_smash")
    res_hyst = mcts.search_progressive_d2(normal_state, current_committed_action_id=smash_aid, budget_ms=10.0)
    assert res_hyst["valid_mask"][smash_aid] < 0.5
    assert res_hyst["action_id"] != smash_aid
    assert res_hyst["hysteresis_kept"] is False


def test_progressive_d2_and_d3_real_time_telemetry():
    cfg, catalog, net, ood, m_phys, p_nat, t_opp, mcts = _build_mcts_fixture()
    st = _make_state()
    # Warmup
    mcts.search_progressive_d2(st, top_k=3, child_actions_per_branch=3, budget_ms=10.0)

    lats = []
    exec_d2 = 0
    both_br = 0
    for _ in range(30):
        res = mcts.search_progressive_d2(st, top_k=3, child_actions_per_branch=3, budget_ms=8.0)
        lats.append(res["latency_ms"])
        exec_d2 += int(res["executed_d2"])
        both_br += int(res["executed_both_branches"])
        assert res["n_unique_child_states"] >= 2
        assert res["n_child_edges_eval"] >= 4

    assert exec_d2 == 30
    assert both_br == 30
    p50 = float(np.percentile(lats, 50))
    p95 = float(np.percentile(lats, 95))
    assert p50 < 8.0, f"D2 p50 too slow: {p50:.2f} ms"

    # Verify genuine D3 mode increments d3_visits_total > 0
    res_d3 = mcts.search_progressive_d2(st, top_k=2, child_actions_per_branch=3, enable_d3=True, n_post_sims=4, budget_ms=25.0)
    assert res_d3["executed_d2"] is True
    assert res_d3["d3_visits_total"] >= 2
