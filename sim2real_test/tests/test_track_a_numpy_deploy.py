"""Unit tests for zero-PyTorch Track-A Pure-NumPy Online RL Jump-Smash (`--track track_a_numpy`)."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from sim2real_test.dual_track_controller import (
    DEFAULT_TRACK_A_NUMPY_WEIGHTS,
    FourRegimeTrackANumpyModel,
    TrackANumpyDeployController,
)
from sim2real_test.hardware_contract import CONTROL_DT_S
from sim2real_test.real_robot_test_runner import build_onboard_obs_1x794, run_dry_run
from sim2real_test.safe_motion_controller import DEFAULT_QUAD_Q18_RAD


def _weights_available() -> bool:
    return DEFAULT_TRACK_A_NUMPY_WEIGHTS.is_file()


@pytest.mark.skipif(not _weights_available(), reason="Exported sim2real_arena_rl_smash_v1.npz not present yet")
def test_track_a_numpy_model_loads_zero_torch_and_fast():
    model = FourRegimeTrackANumpyModel(DEFAULT_TRACK_A_NUMPY_WEIGHTS)
    assert model.actor_nom is not None
    assert model.actor_lf is not None
    assert model.actor_hz is not None
    assert model.actor_ext is not None
    assert model.meta.get("schema") == "quadsmash-track-a-numpy-v1"

    rng = np.random.default_rng(42)
    obs = rng.normal(0.0, 0.2, size=(794,)).astype(np.float32)
    obs[67] = 1.0
    obs[68] = 1.0
    obs[775] = 2.65

    # Warmup + 100-tick latency benchmark
    for _ in range(5):
        _ = model.infer_raw_action(obs, recovery_gate_val=0.0, release_time_s=0.0, target_offset_world=(0.0, 0.08, 0.02))
    dts_ms = []
    for i in range(100):
        t0 = time.perf_counter()
        act = model.infer_raw_action(
            obs,
            recovery_gate_val=1.0 if i > 60 else 0.0,
            release_time_s=2.60,
            target_offset_world=(0.0, 0.09, 0.02),
            event_time_s=2.70,
        )
        dts_ms.append((time.perf_counter() - t0) * 1000.0)
        assert act.shape == (18,)
        assert np.all(np.isfinite(act))
        assert np.all(np.abs(act) <= 1.0 + 1e-9)

    p99 = float(np.percentile(dts_ms, 99))
    assert p99 < 4.0, f"Pure-NumPy 4-regime forward p99 too slow: {p99:.3f} ms"


@pytest.mark.skipif(not _weights_available(), reason="Exported sim2real_arena_rl_smash_v1.npz not present yet")
def test_track_a_numpy_deploy_controller_dry_run_and_live_mocap():
    summary = run_dry_run(
        "stage10a_adv_highz_smash",
        duration_s=3.6,
        track="track_a_numpy",
        policy_npz=DEFAULT_TRACK_A_NUMPY_WEIGHTS,
        rl_residual_scale=0.50,
        piper_lead_s=0.04,
        piper_high_follow=True,
    )
    assert summary["safety_guard_tripped"] is False
    assert summary["loop_latency_ms"]["realtime_100hz_ok"] is True
    assert summary["loop_latency_ms"]["p99"] < 5.0
    assert summary["arm_slew_within_piper_spec"] is True

    # Verify quiet ARMED_WAIT has zero RL residual, while active aerial phase injects bounded RL adaptation
    ctrl_zero = TrackANumpyDeployController(
        DEFAULT_TRACK_A_NUMPY_WEIGHTS, rl_residual_scale=0.0, piper_lead_s=0.04, piper_high_follow=True
    )
    ctrl_rl = TrackANumpyDeployController(
        DEFAULT_TRACK_A_NUMPY_WEIGHTS, rl_residual_scale=0.50, piper_lead_s=0.04, piper_high_follow=True
    )
    ctrl_zero.set_oblique_target_fast((0.44, 0.14, 1.54), nominal_xy=(0.50, 0.0), nominal_z=1.56)
    ctrl_rl.set_oblique_target_fast((0.44, 0.14, 1.54), nominal_xy=(0.50, 0.0), nominal_z=1.56)

    q_meas = DEFAULT_QUAD_Q18_RAD.copy()
    dq_meas = np.zeros(18, dtype=np.float64)
    prev_z = q_meas.copy()
    prev_r = q_meas.copy()
    max_quiet_diff = 0.0
    max_active_diff = 0.0

    for tick in range(220):
        sim_t = tick * CONTROL_DT_S
        obs = build_onboard_obs_1x794(
            gyro_b=np.zeros(3),
            gravity_b=np.array([0.0, 0.0, -1.0]),
            q_quad_18=q_meas,
            dq_quad_18=dq_meas,
            sim_t=sim_t,
        )
        mc = {
            "root_pos_w": np.array([0.02, 0.0, 0.30 + (0.25 if 1.24 <= sim_t <= 1.65 else 0.0)]),
            "root_quat_wxyz": np.array([1.0, 0.0, 0.0, 0.0]),
            "ball_pos_w": np.array([max(0.42, 3.0 - 3.5 * max(0.0, sim_t - 0.8)), 0.14, 1.54 + 0.5 * max(0.0, 1.50 - sim_t)]),
            "ball_vel_w": np.array([-3.5, 0.0, -2.0]),
            "ball_present": sim_t >= 0.70,
            "goal_pos_w": np.array([0.44, 0.14, 1.54]),
            "goal_t_go_s": max(0.0, 1.49 - sim_t),
            "goal_valid": True,
        }
        ff = np.array([0.0, 0.0, 0.0, 0.0]) if (1.26 <= sim_t <= 1.66) else np.array([52.0, 52.0, 52.0, 52.0])
        _, qz = ctrl_zero.step_hardware_packet(tick, sim_t, obs, prev_target_q_18=prev_z, foot_force_4=ff, mocap_state=mc)
        _, qr = ctrl_rl.step_hardware_packet(tick, sim_t, obs, prev_target_q_18=prev_r, foot_force_4=ff, mocap_state=mc)
        diff = float(np.max(np.abs(qr - qz)))
        if sim_t < ctrl_rl.t_crouch0_s - 0.02:
            max_quiet_diff = max(max_quiet_diff, diff)
        elif ctrl_rl.t_crouch0_s + 0.15 <= sim_t <= ctrl_rl.t_rec_s + 0.30:
            max_active_diff = max(max_active_diff, diff)
        prev_z = qz.copy()
        prev_r = qr.copy()
        q_meas = qr.copy()

    assert max_quiet_diff < 1e-6, f"Expected zero RL residual during quiet wait, got {max_quiet_diff:.3e}"
    assert max_active_diff > 1e-3, f"Expected active RL residual during jump/aerial/recovery, got {max_active_diff:.3e}"
    assert max_active_diff <= 0.36, f"RL residual exceeded safe bound: {max_active_diff:.3f} rad"
