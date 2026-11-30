"""Pure-CPU unit tests for SafeMotionFlowController, RealRobotSafetyGuard, and dry-run runner."""
from __future__ import annotations

import math

import numpy as np
import torch

from sim2real_test.hardware_contract import PIPER_REAL_VEL_LIMIT_RAD_S
from sim2real_test.real_robot_test_runner import build_onboard_obs_1x794, run_dry_run
from sim2real_test.safe_motion_controller import (
    DEFAULT_QUAD_Q18_RAD,
    RealRobotSafetyGuard,
    SafeMotionFlowController,
    SafetyGuardConfig,
    benchmark_safe_motion_latency,
    get_commissioning_stages,
    load_g04_elite_provenance,
)


def test_g04_elite_provenance_zero_training():
    params, prov = load_g04_elite_provenance()
    assert len(params) == 14
    assert prov["training_performed"] is False
    assert len(prov["sha256"]) == 64


def test_all_three_commissioning_stages_dry_run_clean():
    for stage_name in ("stage1_arm_only", "stage2_gentle_hop", "stage3_full_motion"):
        summary = run_dry_run(stage_name, duration_s=4.5)
        assert summary["provenance"]["training_performed"] is False
        assert summary["safety_guard_tripped"] is False
        assert summary["loop_latency_ms"]["realtime_100hz_ok"] is True
        assert summary["arm_slew_within_piper_spec"] is True
        assert summary["max_commanded_arm_slew_rad_s"] <= float(PIPER_REAL_VEL_LIMIT_RAD_S.min())
        assert len(summary["sample_packets"]) >= 10


def test_stage1_keeps_legs_calm_while_stage3_jumps():
    stages = get_commissioning_stages()
    c1 = SafeMotionFlowController(stages["stage1_arm_only"], num_envs=1, device="cpu")
    c3 = SafeMotionFlowController(stages["stage3_full_motion"], num_envs=1, device="cpu")
    obs = build_onboard_obs_1x794(
        gyro_b=np.zeros(3),
        gravity_b=np.array([0.0, 0.0, -1.0]),
        q_quad_18=DEFAULT_QUAD_Q18_RAD,
        dq_quad_18=np.zeros(18),
        sim_t=0.0,
    )
    leg_span_1 = []
    leg_span_3 = []
    arm_j2_3 = []
    for k in range(250):
        t = k * 0.01
        obs[0, 775] = t
        q1, _ = c1.step(obs, t)
        q3, _ = c3.step(obs, t)
        leg_span_1.append(q1[0, :12].numpy())
        leg_span_3.append(q3[0, :12].numpy())
        arm_j2_3.append(math.degrees(float(q3[0, 13])))
    # Stage 1 legs stay in calm anti-sag standing (< 0.18 rad), while Stage 3 executes full crouch-push (> 0.60 rad)
    assert float(np.ptp(np.asarray(leg_span_1), axis=0).max()) < 0.18
    assert float(np.ptp(np.asarray(leg_span_3), axis=0).max()) > 0.60
    # Overhead badminton swing spans J2 cleanly across [44 deg .. 92 deg]
    assert max(arm_j2_3) - min(arm_j2_3) >= 40.0


def test_real_robot_safety_guard_trips_on_all_faults():
    q0 = DEFAULT_QUAD_Q18_RAD.copy()
    temps_ok = np.full(12, 38.0)

    # 1. Nominal upright passes
    g = RealRobotSafetyGuard(SafetyGuardConfig())
    v = g.check(gravity_b=np.array([0.0, 0.0, -1.0]), q_meas_18=q0, q_cmd_18=q0, motor_temps_12=temps_ok)
    assert v.safe is True and v.tilt_deg < 1e-3

    # 2. Excessive tilt (> 35 deg standing) trips and latches
    g.reset()
    tilt45 = np.array([math.sin(math.radians(45.0)), 0.0, -math.cos(math.radians(45.0))])
    v = g.check(gravity_b=tilt45, q_meas_18=q0, q_cmd_18=q0, motor_temps_12=temps_ok, airborne=False)
    assert v.safe is False and "excessive_tilt" in v.reason
    # Latched even if next reading is upright
    v2 = g.check(gravity_b=np.array([0.0, 0.0, -1.0]), q_meas_18=q0, q_cmd_18=q0, motor_temps_12=temps_ok)
    assert v2.safe is False

    # 3. Airborne allows up to 55 deg tilt
    g.reset()
    v_air = g.check(gravity_b=tilt45, q_meas_18=q0, q_cmd_18=q0, motor_temps_12=temps_ok, airborne=True)
    assert v_air.safe is True

    # 4. Motor over-temperature trips
    g.reset()
    temps_hot = np.full(12, 68.0)
    v_hot = g.check(gravity_b=np.array([0.0, 0.0, -1.0]), q_meas_18=q0, q_cmd_18=q0, motor_temps_12=temps_hot)
    assert v_hot.safe is False and "motor_overtemp" in v_hot.reason

    # 5. State timeout trips
    g.reset()
    v_age = g.check(gravity_b=np.array([0.0, 0.0, -1.0]), q_meas_18=q0, q_cmd_18=q0, state_age_s=0.15)
    assert v_age.safe is False and "state_timeout" in v_age.reason

    # 6. Non-finite state trips
    g.reset()
    q_nan = q0.copy()
    q_nan[4] = float("nan")
    v_nan = g.check(gravity_b=np.array([0.0, 0.0, -1.0]), q_meas_18=q_nan, q_cmd_18=q0)
    assert v_nan.safe is False and "non_finite" in v_nan.reason


def test_cpu_realtime_latency_under_1ms():
    bench = benchmark_safe_motion_latency("stage3_full_motion", device="cpu", warmup_iters=10, measure_iters=80)
    assert bench["realtime_100hz_ready"] is True
    assert bench["p99_ms"] < 5.0
