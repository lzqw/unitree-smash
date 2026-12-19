"""Unit tests for Dual-Dog L4 transforms, Opponent League, PD Ramp Mixer, and Support-Aware Leg Guard."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

_EXP_ROOT = Path(__file__).resolve().parents[2]
if str(_EXP_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT.parent))

from eth_normal_hit.next_l41.dual_dog_transforms import (
    RealOpponentLeaguePool,
    paired_winrate_bootstrap_ci,
    quat_rotate_inv_np,
    side_b_to_world_pos_np,
    transform_s_opp_world_to_side_b_np,
    transform_s_self_world_to_side_b_np,
    world_to_side_b_pos_np,
    world_to_side_b_quat_wxyz_np,
    world_to_side_b_vec_np,
)
from eth_normal_hit.next_l41.gpu_guards import DualGuardModule, LEG_VBUS, LEG_KM
from eth_normal_hit.next_l41.real_jump_adapter import VectorizedPDGainRampMixer


def test_side_b_exact_involution_and_gravity_invariance():
    # Home positions mirror cleanly around net x=1.50: (0.42, 0) <-> (2.58, 0)
    home_a = np.array([0.42, 0.0, 0.315], dtype=np.float32)
    home_b = world_to_side_b_pos_np(home_a)
    assert np.allclose(home_b, np.array([2.58, 0.0, 0.315], dtype=np.float32), atol=1e-6)
    assert np.allclose(side_b_to_world_pos_np(home_b), home_a, atol=1e-6)

    # Arbitrary pose: T_B(T_B(p)) == p, T_B(T_B(v)) == v, gravity projection in body frame is INVARIANT!
    rng = np.random.default_rng(17)
    for _ in range(20):
        q_w = rng.normal(size=4).astype(np.float32)
        q_w /= np.linalg.norm(q_w)
        q_b = world_to_side_b_quat_wxyz_np(q_w)
        q_ww = world_to_side_b_quat_wxyz_np(q_b)
        # Double pi-rotation yields -q_w (identical SO(3) rotation)
        assert np.allclose(q_ww, -q_w, atol=1e-6)
        g_world = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        g_body_a = quat_rotate_inv_np(q_w, g_world)
        g_body_b = quat_rotate_inv_np(q_b, g_world)
        assert np.allclose(g_body_a, g_body_b, atol=1e-5)

    s_self = rng.normal(size=29).astype(np.float32)
    s_self[12] = 0.45
    s_b = transform_s_self_world_to_side_b_np(s_self)
    s_back = transform_s_self_world_to_side_b_np(s_b)
    assert np.allclose(s_back[:12], s_self[:12], atol=1e-5)
    assert np.allclose(s_back[13:], s_self[13:], atol=1e-5)
    assert abs(((s_back[12] - s_self[12] + math.pi) % (2 * math.pi)) - math.pi) < 1e-5

    s_opp = np.array([3.4, 0.9, -1.2, 0.6, 1.0], dtype=np.float32)
    assert np.allclose(transform_s_opp_world_to_side_b_np(transform_s_opp_world_to_side_b_np(s_opp)), s_opp, atol=1e-6)


def test_real_opponent_league_and_bootstrap_ci():
    pool = RealOpponentLeaguePool()
    pool.register("mirror_v1", role="mirror", router_mode="d2_mcts", elo=1300)
    pool.register("strong_v1", role="strong", router_mode="d2_mcts", elo=1350)
    pool.register("counter_v1", role="counter", router_mode="d2_mcts", elo=1280)
    pool.register("anchor_fsm", role="anchor", router_mode="height_fsm", elo=1100)

    rng = np.random.default_rng(99)
    counts = {"mirror": 0, "strong": 0, "counter": 0, "anchor": 0}
    for _ in range(1000):
        m = pool.sample_opponent(rng)
        counts[m.role] += 1
    assert 340 <= counts["mirror"] <= 460
    assert 240 <= counts["strong"] <= 360
    assert 150 <= counts["counter"] <= 250
    assert 60 <= counts["anchor"] <= 140

    pool.record_paired_match("mirror_v1", "anchor_fsm", serve_id=0, win_a_as_side_a=+1, win_a_as_side_b=+1)
    assert pool.members["mirror_v1"].elo > 1300.0
    assert pool.members["anchor_fsm"].elo < 1100.0

    # Paired bootstrap CI test
    a = np.array([1] * 40 + [0] * 10)
    b = np.array([1] * 25 + [0] * 25)
    ci = paired_winrate_bootstrap_ci(a, b, n_boot=2000, seed=1)
    assert ci["statistically_significant_gt0"] is True
    assert ci["flip_table"]["a_only_win"] == 15 and ci["flip_table"]["b_only_win"] == 0


def test_vectorized_pd_gain_ramp_mixer():
    mixer = VectorizedPDGainRampMixer(4, torch.device("cpu"), ramp_duration_s=0.08, dt_s=0.01)
    mixer.reset(init_skill=1)
    # Switch lane 0 to jump_smash (`kp=25, kd=0.50, cf=23.5`) while lanes 1..3 stay normal (`38, 1.25, 35`)
    sk = torch.tensor([2, 1, 1, 1], dtype=torch.long)
    kp_t = torch.tensor([25.0, 38.0, 38.0, 38.0])
    kd_t = torch.tensor([0.50, 1.25, 1.25, 1.25])
    cf_t = torch.tensor([23.5, 35.0, 35.0, 35.0])
    vals = []
    for _ in range(8):
        kp_o, kd_o, cf_o = mixer.step(sk, kp_t, kd_t, cf_t)
        vals.append(float(kp_o[0, 0]))
        assert float(kp_o[1, 0]) == 38.0
    # Smooth monotone ramp from 38 -> 25 over exactly 8 ticks!
    assert vals[0] > vals[3] > vals[-1]
    assert abs(vals[-1] - 25.0) < 1e-5


def test_support_aware_leg_guard_preserves_stance_torque_and_respects_40a():
    q_min_l = torch.full((12,), -2.5)
    q_max_l = torch.full((12,), 2.5)
    q_min_a = torch.full((6,), -2.5)
    q_max_a = torch.full((6,), 2.5)
    guard = DualGuardModule(q_min_l, q_max_l, q_min_a, q_max_a, device="cpu", leg_plan_a=40.0, leg_dv_rad_s=(2.0,)*8 + (3.4,)*4)

    # FL/RL in stance (s=[1, 0, 1, 0]), FR/RR swinging fast at 14 rad/s causing >60 A total request!
    q_pre = torch.zeros((4, 12))
    qd_pre = torch.zeros((4, 12))
    qd_pre[:, [1, 3, 5, 7, 9, 11]] = 12.0  # FR & RR swinging fast
    q_req = torch.full((4, 12), 0.70)      # large torque request on all 12 joints
    sup4 = torch.tensor([[1.0, 0.0, 1.0, 0.0]] * 4)

    q_u, act_u, alpha_u, _ = guard.project_leg(q_req, q_pre, qd_pre)
    q_s, act_s, beta_s, _ = guard.project_leg_support_aware(q_req, q_pre, qd_pre, sup4, support_boost=0.25)

    assert bool(act_u.all()) and bool(act_s.all())
    # Verify strict directional velocity-box <= 40.0 A on support-aware output
    tau_s = torch.clamp(38.0 * (q_s - q_pre) - 1.25 * qd_pre, -guard.leg_eff32, guard.leg_eff32).to(torch.float64)
    v64 = qd_pre.to(torch.float64)
    loss = (tau_s * tau_s).sum(dim=-1) / (LEG_KM * LEG_KM)
    pp = (tau_s * v64 + tau_s.abs() * guard.leg_dv).clamp_min(0.0).sum(dim=-1)
    pn = (-tau_s * v64 + tau_s.abs() * guard.leg_dv).clamp_min(0.0).sum(dim=-1)
    b_dir = torch.maximum((loss + pp) / LEG_VBUS, pn / LEG_VBUS)
    assert float(b_dir.max()) <= 40.0, f"Support-aware guard exceeded 40 A: {b_dir.max()}"

    # Stance legs (idx 0=FL_hip, 2=RL_hip, 8=FL_calf, 10=RL_calf) MUST get strictly MORE torque than uniform!
    tau_u = torch.clamp(38.0 * (q_u - q_pre) - 1.25 * qd_pre, -guard.leg_eff32, guard.leg_eff32)
    assert float(tau_s[:, [0, 2, 8, 10]].abs().mean()) > float(tau_u[:, [0, 2, 8, 10]].abs().mean())
