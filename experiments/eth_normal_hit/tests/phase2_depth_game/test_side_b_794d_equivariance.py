"""Unit tests for Phase 2 Side-B pi-rotation equivariance across 794D Step32B observations,
asymmetric multi-frame history, unilateral yaw/roll/pitch states, and shot-latch reset lifecycle.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

E_ROOT = Path(__file__).resolve().parents[2]
SIM2REAL_ROOT = Path("/home/autodrive/LZQW/unitree_smash_sim2real_test")
for p in (E_ROOT.parent, SIM2REAL_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eth_normal_hit.next_l41.dual_dog_transforms import (
    side_b_to_world_pos_np,
    side_b_to_world_vec_np,
    world_to_side_b_pos_np,
    world_to_side_b_quat_wxyz_np,
    world_to_side_b_vec_np,
)
from sim2real_test.obs_packer import ObsPackerConfig, Sim2RealObsPacker794, quat_wxyz_to_rotmat


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def test_side_b_794d_asymmetric_multiframe_equivariance() -> None:
    """Verify 794D observations match to <1e-5 under exact Z-pi rotation on asymmetric 15-tick trajectories.

    Uses non-zero asymmetric roll, pitch, yaw, lateral velocity, asymmetric unilateral joint angles/actions,
    and off-center incoming ball + goal commands so an erroneous identity transform CANNOT pass.
    """
    rng = np.random.default_rng(20261217)
    default_q18 = np.zeros(18, dtype=np.float64)
    default_q18[4:8] = 0.80
    default_q18[8:12] = -1.50
    cfg = ObsPackerConfig(arm_origin_mode="measured_calibrated")
    packer_a = Sim2RealObsPacker794(default_q18, cfg)
    packer_b = Sim2RealObsPacker794(default_q18, cfg)

    q_init = default_q18 + rng.uniform(-0.15, 0.15, size=18)
    packer_a.reset(q_init[12:])
    packer_b.reset(q_init[12:])

    for tick in range(15):
        # Asymmetric Dog A state in World frame
        pos_a_w = np.array([0.35 + 0.02 * tick, -0.63 + 0.04 * tick, 0.34 + 0.01 * math.sin(tick)], dtype=np.float64)
        quat_a_w = _quat_from_rpy(0.14 * math.sin(tick * 0.4), -0.18 + 0.02 * tick, 0.31 - 0.03 * tick)
        rot_wb_a = quat_wxyz_to_rotmat(quat_a_w)
        vel_a_w = np.array([0.85, -0.72, 0.25 * math.cos(tick * 0.5)], dtype=np.float64)
        gyro_b = np.array([0.45, -0.32, 0.61], dtype=np.float64)  # body-frame gyro is invariant under Z-pi!
        q18 = q_init + 0.05 * np.sin(tick * 0.3 + np.arange(18))
        dq_leg = rng.uniform(-2.5, 2.5, size=12)
        dq_arm = rng.uniform(-2.0, 2.0, size=6)
        fc4 = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float64) if tick % 3 != 0 else np.array([0.0, 0.0, 0.0, 0.0])

        ball_a_w = np.array([2.40 - 0.11 * tick, 0.48 - 0.03 * tick, 1.95 - 0.02 * tick], dtype=np.float64)
        bvel_a_w = np.array([-4.2, -0.85, -1.35], dtype=np.float64)
        goal_p_a_w = np.array([1.10, -0.22, 1.79], dtype=np.float64)
        goal_n_a_w = np.array([0.92, -0.18, -0.35], dtype=np.float64)
        goal_n_a_w /= np.linalg.norm(goal_n_a_w)
        goal_v_a_w = np.array([3.6, -0.5, -1.2], dtype=np.float64)

        # Construct exact Z-pi rotated Dog B world scenario (physical mirror court)
        pos_b_w = side_b_to_world_pos_np(pos_a_w)
        # Rotate quat_a_w by +pi around Z to get Dog B world orientation
        quat_b_w = world_to_side_b_quat_wxyz_np(quat_a_w)
        vel_b_w = side_b_to_world_vec_np(vel_a_w)
        ball_b_w = side_b_to_world_pos_np(ball_a_w)
        bvel_b_w = side_b_to_world_vec_np(bvel_a_w)
        goal_p_b_w = side_b_to_world_pos_np(goal_p_a_w)
        goal_n_b_w = side_b_to_world_vec_np(goal_n_a_w)
        goal_v_b_w = side_b_to_world_vec_np(goal_v_a_w)

        # Verify Dog B's world state is genuinely different from Dog A's world state (non-trivial!)
        assert np.linalg.norm(pos_b_w - pos_a_w) > 1.5
        assert np.linalg.norm(vel_b_w - vel_a_w) > 1.5

        # Now map Dog B's world state back into Dog B's canonical local frame (the runtime transform!)
        pos_b_loc = world_to_side_b_pos_np(pos_b_w)
        quat_b_loc = world_to_side_b_quat_wxyz_np(quat_b_w)
        vel_b_loc = world_to_side_b_vec_np(vel_b_w)
        ball_b_loc = world_to_side_b_pos_np(ball_b_w)
        bvel_b_loc = world_to_side_b_vec_np(bvel_b_w)
        goal_p_b_loc = world_to_side_b_pos_np(goal_p_b_w)
        goal_n_b_loc = world_to_side_b_vec_np(goal_n_b_w)
        goal_v_b_loc = world_to_side_b_vec_np(goal_v_b_w)

        # Note: verify body-frame gravity matches directly from Dog B world quat (invariant without transform!)
        rot_wb_b = quat_wxyz_to_rotmat(quat_b_w)
        g_b_from_world_a = rot_wb_a.T @ np.array([0.0, 0.0, -1.0])
        g_b_from_world_b = rot_wb_b.T @ np.array([0.0, 0.0, -1.0])
        assert np.allclose(g_b_from_world_a, g_b_from_world_b, atol=1e-6)

        obs_a = packer_a.pack(
            tick=tick, elapsed_s=2.0 + 0.01 * tick, q_quad_18=q18, dq_leg_12=dq_leg,
            gyro_b=gyro_b, gravity_b=g_b_from_world_a, root_quat_wxyz=quat_a_w,
            root_pos_w=pos_a_w, root_lin_vel_w=vel_a_w, dq_arm_6_override=dq_arm,
            foot_contact_4=fc4, ball_pos_w=ball_a_w, ball_vel_w=bvel_a_w, ball_present=True,
            goal_t_go_s=0.79 - 0.01 * tick, goal_pos_w=goal_p_a_w, goal_normal_w=goal_n_a_w,
            goal_vel_w=goal_v_a_w, goal_valid=True,
        )
        obs_b = packer_b.pack(
            tick=tick, elapsed_s=2.0 + 0.01 * tick, q_quad_18=q18, dq_leg_12=dq_leg,
            gyro_b=gyro_b, gravity_b=g_b_from_world_b, root_quat_wxyz=quat_b_loc,
            root_pos_w=pos_b_loc, root_lin_vel_w=vel_b_loc, dq_arm_6_override=dq_arm,
            foot_contact_4=fc4, ball_pos_w=ball_b_loc, ball_vel_w=bvel_b_loc, ball_present=True,
            goal_t_go_s=0.79 - 0.01 * tick, goal_pos_w=goal_p_b_loc, goal_normal_w=goal_n_b_loc,
            goal_vel_w=goal_v_b_loc, goal_valid=True,
        )
        assert obs_a.shape == (794,) and obs_b.shape == (794,)
        max_err = float(np.max(np.abs(obs_a - obs_b)))
        assert max_err < 1e-5, f"tick={tick} max_err={max_err}"

        # Unilateral asymmetric action recorded identically on both sides (NO leg-index swap under Z-pi!)
        a_raw = rng.uniform(-0.9, 0.9, size=18).astype(np.float32)
        packer_a.record_action(a_raw)
        packer_b.record_action(a_raw)


def test_shot_latch_reset_clears_all_recovery_flags() -> None:
    """Verify `reset_env_shot_latches` clears `had_contact/released/release_time` without touching other lanes."""
    from eth_normal_hit.phase2_depth_game.real_jump_adapter_v2 import reset_env_shot_latches

    class _MockRally:
        def __init__(self, n: int):
            self.had_contact = torch.ones(n, dtype=torch.bool)
            self.released = torch.ones(n, dtype=torch.bool)
            self.release_time = torch.full((n,), 1.85)

        def reset(self, ids: torch.Tensor) -> None:
            self.had_contact[ids] = False
            self.released[ids] = False
            self.release_time[ids] = float("nan")

    class _MockRec:
        def __init__(self, n: int):
            self.bound = torch.ones(n, dtype=torch.bool)

        def reset(self, ids: torch.Tensor) -> None:
            self.bound[ids] = False

    class _MockEnv:
        def __init__(self, n: int):
            self.rally = _MockRally(n)
            self.contact_recovery = _MockRec(n)
            self.first_string_time = torch.full((n,), 1.80)
            self.first_string_point = torch.ones((n, 3))
            self.reset_events_called = []

        def _sm_reset_events(self, ids: torch.Tensor) -> None:
            self.reset_events_called.extend(ids.tolist())

    env = _MockEnv(4)
    reset_env_shot_latches(env, torch.tensor([1, 3], dtype=torch.long))
    assert env.rally.had_contact.tolist() == [True, False, True, False]
    assert env.rally.released.tolist() == [True, False, True, False]
    assert math.isnan(float(env.rally.release_time[1])) and not math.isnan(float(env.rally.release_time[0]))
    assert env.contact_recovery.bound.tolist() == [True, False, True, False]
    assert math.isnan(float(env.first_string_time[3])) and env.reset_events_called == [1, 3]
