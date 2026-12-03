"""Pure-NumPy CPU unit tests for Test Engineering 4 (Stage 9A/9B: Walk + Plant + High-Jump + Smash).

Zero PyTorch / zero GPU / zero mocap required — runs identically on workstation and real-robot laptop.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from sim2real_test.approach_jump_controller import (
    ApproachJumpController,
    benchmark_approach_jump_latency,
    get_approach_jump_stages,
)
from sim2real_test.hardware_contract import CONTROL_DT_S
from sim2real_test.real_robot_test_runner import run_dry_run


def _neutral_obs() -> np.ndarray:
    obs = np.zeros(794, dtype=np.float64)
    obs[8] = -1.0
    return obs


def test_stage9_provenance_zero_training_and_bms_safe_config():
    stages = get_approach_jump_stages()
    assert set(stages.keys()) == {"stage9a_walk_jump_safe", "stage9b_omni_jump_smash"}
    for name, cfg in stages.items():
        ctrl = ApproachJumpController(cfg)
        assert ctrl.provenance["training_performed"] is False
        assert ctrl.provenance["gait_mode"] == "cpg_ik"
        assert cfg.enable_jump is True
        assert cfg.enable_swing is True
        assert cfg.leg_kp == pytest.approx(48.0)
        assert cfg.arm_ready_deg == (0.0, 70.0, -142.0, 0.0, -54.0, 0.0)
        # BMS-safe: zero Go2 feedforward torque (matches real-robot-accepted Stage 6A/6B)
        assert ctrl._jump_ctrl._has_feedforward is False, f"{name} must stay BMS-safe (zero tau_ff)"
        assert ctrl.t_crouch0_s > 100.0
        assert ctrl.t_takeoff_s > 100.0


def test_stage9_ignores_privileged_simulator_velocity():
    cfg = get_approach_jump_stages()["stage9a_walk_jump_safe"]
    c_clean = ApproachJumpController(cfg)
    c_poison = ApproachJumpController(cfg)
    obs_clean = _neutral_obs()
    obs_poison = _neutral_obs()
    obs_poison[0:3] = np.array([42.0, -31.5, 19.8], dtype=np.float64)

    for k in range(880):
        sim_t = k * CONTROL_DT_S
        q1, a1 = c_clean.step_numpy(obs_clean, sim_t)
        q2, a2 = c_poison.step_numpy(obs_poison, sim_t)
        assert np.allclose(q1, q2, atol=0.0, rtol=0.0), f"Privileged velocity leaked at tick {k}"
        assert np.allclose(a1, a2, atol=0.0, rtol=0.0)
        assert c_clean.phase_at_time(sim_t) == c_poison.phase_at_time(sim_t)


def test_stage9_pre_jump_safety_gate_aborts_when_robot_tilted():
    cfg = get_approach_jump_stages()["stage9a_walk_jump_safe"]
    ctrl = ApproachJumpController(cfg)

    # Simulate clean walk, then introduce persistent 15 deg pitch tilt during DECEL_HALT / PLANT_CENTER
    tilt_rad = math.radians(15.0)
    obs_flat = _neutral_obs()
    obs_tilted = _neutral_obs()
    obs_tilted[6] = math.sin(tilt_rad)
    obs_tilted[8] = -math.cos(tilt_rad)

    for k in range(880):
        sim_t = k * CONTROL_DT_S
        obs = obs_flat if sim_t < ctrl._t_walk_sched_end_s else obs_tilted
        q18, _ = ctrl.step_numpy(obs, sim_t)
        assert np.isfinite(q18).all()

    assert ctrl.jump_triggered is False
    assert ctrl.jump_aborted is True
    assert "pre_jump_gate_timeout" in ctrl._jump_abort_reason
    assert ctrl.t_crouch0_s > 100.0
    assert ctrl.t_takeoff_s > 100.0
    assert ctrl.phase_at_time(8.79)[0] == "JUMP_ABORTED_STAND"


@pytest.mark.parametrize(
    "stage_name,duration_s,expected_walk_phases",
    [
        ("stage9a_walk_jump_safe", 8.8, {"STAND_READY", "WALK_FORWARD", "DECEL_HALT", "PLANT_CENTER"}),
        (
            "stage9b_omni_jump_smash",
            12.0,
            {"STAND_READY", "WALK_FORWARD", "STRAFE_LEFT", "ARC_YAW_ALIGN", "DECEL_HALT", "PLANT_CENTER"},
        ),
    ],
)
def test_stage9_full_sequence_and_frozen_post_hold_stability(
    stage_name: str, duration_s: float, expected_walk_phases: set[str]
):
    cfg = get_approach_jump_stages()[stage_name]
    ctrl = ApproachJumpController(cfg, start_from_ready_arm=True)
    obs = _neutral_obs()

    seen_phases: set[str] = set()
    prev_arm = None
    max_arm_slew = 0.0
    n_ticks = int(round(duration_s / CONTROL_DT_S))
    for k in range(n_ticks):
        sim_t = k * CONTROL_DT_S
        pkt, q18 = ctrl.step_hardware_packet(k, sim_t, obs)
        seen_phases.add(pkt.phase_name)
        assert max(abs(x) for x in pkt.go2_tau_ff_nm) == 0.0
        if prev_arm is not None:
            max_arm_slew = max(max_arm_slew, float(np.max(np.abs(q18[12:] - prev_arm) / CONTROL_DT_S)))
        prev_arm = q18[12:].copy()

    assert expected_walk_phases.issubset(seen_phases)
    assert {"RL_CROUCH_JUMP", "RL_AIRBORNE_SWING", "SAFE_LAND_CATCH", "STABLE_RECOVERY"}.issubset(seen_phases)
    assert ctrl.jump_triggered is True
    assert ctrl.jump_aborted is False
    assert ctrl._t_walk_sched_end_s < ctrl.t_crouch0_s < ctrl.t_takeoff_s < ctrl.t_rec_s < duration_s
    assert max_arm_slew <= 2.45

    # Simulate real_robot_test_runner.py Step 3 POST_HOLD (frozen sim_t = duration_s for 2.0 s)
    t_j_before = ctrl.t_jump_start_s
    for h in range(200):
        pkt, q18 = ctrl.step_hardware_packet(n_ticks + h, duration_s, obs)
        assert pkt.phase_name == "STABLE_RECOVERY"
        assert ctrl.t_jump_start_s == t_j_before
        assert np.isfinite(q18).all()


def test_stage9_optional_3d_intercept_target_adaptation():
    cfg = get_approach_jump_stages()["stage9a_walk_jump_safe"]
    ctrl = ApproachJumpController(cfg, intercept_target_xyz=(0.30, 0.16, 1.24))
    assert "intercept_plan" in ctrl.provenance
    assert ctrl.provenance["intercept_plan"]["feasible"] is True
    # Must launch with spine-centered J1_ready = 0 deg (zero roll perturbation), then yaw smash in 0g!
    assert abs(float(ctrl._jump_ctrl._q_ready_arm[0])) < 1e-6
    assert abs(math.degrees(float(ctrl._jump_ctrl._q_smash_arm[0]))) > 10.0


@pytest.mark.parametrize(
    "stage_name,duration_s",
    [
        ("stage9a_walk_jump_safe", 8.8),
        ("stage9b_omni_jump_smash", 12.0),
    ],
)
def test_stage9_dry_run_passes_cleanly(stage_name: str, duration_s: float):
    summary = run_dry_run(stage_name, duration_s=duration_s)
    assert summary["safety_guard_tripped"] is False
    assert summary["safety_warnings_total"] == 0
    assert summary["loop_latency_ms"]["realtime_100hz_ok"] is True
    assert summary["arm_slew_within_piper_spec"] is True
    assert summary["provenance"]["training_performed"] is False


def test_stage9_mlp_fallback_dry_run_passes():
    summary = run_dry_run("stage9a_walk_jump_safe", duration_s=8.8, walk_gait_mode="mlp")
    assert summary["safety_guard_tripped"] is False
    assert summary["safety_warnings_total"] == 0
    assert summary["provenance"]["gait_mode"] == "mlp"


def test_stage9_cpu_latency_budget():
    lat = benchmark_approach_jump_latency("stage9b_omni_jump_smash", warmup_iters=15, measure_iters=120)
    assert lat["realtime_100hz_ready"] is True
    assert lat["p99_ms"] < 10.0
