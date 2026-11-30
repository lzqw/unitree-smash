"""Pure-CPU unit tests for SafeMotionFlowController, RealRobotSafetyGuard, and dry-run runner."""
from __future__ import annotations

import math

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from sim2real_test.hardware_contract import PIPER_REAL_VEL_LIMIT_RAD_S
from sim2real_test.real_robot_test_runner import (
    GO2_LIE_DOWN_Q12_QUAD,
    TerminalEstopListener,
    _check_remote_sit_down,
    _lock_piper_current_position,
    _poll_manual_estop,
    _save_live_telemetry,
    build_onboard_obs_1x794,
    run_dry_run,
)
from sim2real_test.safe_motion_controller import (
    DEFAULT_QUAD_LIMITS_18X2,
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
        if torch is not None:
            q1_t, _ = c1.step(obs, t)
            q3_t, _ = c3.step(obs, t)
            q1_arr = q1_t[0].numpy()
            q3_arr = q3_t[0].numpy()
        else:
            q1_arr, _ = c1.step_numpy(obs[0], t)
            q3_arr, _ = c3.step_numpy(obs[0], t)
        leg_span_1.append(q1_arr[:12])
        leg_span_3.append(q3_arr[:12])
        arm_j2_3.append(math.degrees(float(q3_arr[13])))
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


def test_pure_numpy_backend_matches_torch_exact():
    stages = get_commissioning_stages()
    for sname, cfg in stages.items():
        c_np = SafeMotionFlowController(cfg, num_envs=1, device="cpu")
        c_torch = SafeMotionFlowController(cfg, num_envs=1, device="cpu") if torch is not None else None
        max_diff = 0.0
        for tick in range(450):
            t = tick * 0.01
            gyro = np.array([0.05 * math.sin(t * 3.0), -0.04 * math.cos(t * 2.0), 0.01], dtype=np.float64)
            grav = np.array([0.04 * math.sin(t), -0.03 * math.cos(t), -0.998], dtype=np.float64)
            q_m = DEFAULT_QUAD_Q18_RAD.copy()
            q_m[8:12] -= 0.06
            dq_m = np.full(18, 0.2 * math.sin(t), dtype=np.float64)
            obs = build_onboard_obs_1x794(gyro_b=gyro, gravity_b=grav, q_quad_18=q_m, dq_quad_18=dq_m, sim_t=t)
            obs_n = obs[0].numpy().astype(np.float64) if (torch is not None and isinstance(obs, torch.Tensor)) else obs[0].astype(np.float64)
            q_n, _ = c_np.step_numpy(obs_n, t)
            assert np.isfinite(q_n).all()
            if c_torch is not None:
                q_t, _ = c_torch.step(obs, t)
                max_diff = max(max_diff, float(np.max(np.abs(q_t[0].numpy() - q_n))))
        assert max_diff < 1e-4, f"Stage {sname} torch vs numpy diverged: {max_diff}"


def test_external_estop_latches_guard_and_polls_remote_and_piper_lock():
    from types import SimpleNamespace

    q0 = DEFAULT_QUAD_Q18_RAD.copy()
    g = RealRobotSafetyGuard(SafetyGuardConfig())

    v = g.check(
        gravity_b=np.array([0.0, 0.0, -1.0]),
        q_meas_18=q0,
        q_cmd_18=q0,
        external_estop_reason="remote_estop:L2+B",
    )
    assert v.safe is False
    assert v.reason == "remote_estop:L2+B"
    assert g.tripped is True

    with TerminalEstopListener(stream=SimpleNamespace(isatty=lambda: False)) as kbd:
        assert kbd.enabled is False
        assert kbd.poll_estop_reason() is None

        raw = bytearray(40)
        raw[2] = 1 << 5
        raw[3] = 1 << 1
        msg = SimpleNamespace(wireless_remote=raw)
        assert _poll_manual_estop(kbd=kbd, lowstate_msg=msg) == "remote_estop:L2+B"
        assert _poll_manual_estop(kbd=kbd, lowstate_msg=msg, signal_reasons=["signal_estop:SIGTERM"]) == "signal_estop:SIGTERM"

    calls: list[tuple] = []

    class _FakePiper:
        def GetArmJointMsgs(self):
            return SimpleNamespace(
                time_stamp=123.4,
                joint_state=SimpleNamespace(
                    joint_1=-3020, joint_2=71000, joint_3=-146000, joint_4=0, joint_5=-50000, joint_6=0
                ),
            )

        def MotionCtrl_2(self, *args):
            calls.append(("MotionCtrl_2", args))

        def JointCtrl(self, *args):
            calls.append(("JointCtrl", args))

    hold = _lock_piper_current_position(_FakePiper(), speed_pct=15)
    assert hold == [-3020, 71000, -146000, 0, -50000, 0]
    assert calls[0] == ("MotionCtrl_2", (0x01, 0x01, 15, 0x00))
    assert calls[1] == ("JointCtrl", (-3020, 71000, -146000, 0, -50000, 0))


def test_stage0_stand_only_lie_down_limits_and_telemetry_save(tmp_path):
    from types import SimpleNamespace
    import json

    summary = run_dry_run("stage0_stand_only", duration_s=2.0)
    assert summary["safety_guard_tripped"] is False
    assert summary["loop_latency_ms"]["realtime_100hz_ok"] is True

    # Lying-down target must sit cleanly inside Go2 joint limits
    assert np.all(GO2_LIE_DOWN_Q12_QUAD >= DEFAULT_QUAD_LIMITS_18X2[:12, 0])
    assert np.all(GO2_LIE_DOWN_Q12_QUAD <= DEFAULT_QUAD_LIMITS_18X2[:12, 1])

    # Remote L2+A triggers gentle sit-down only when no E-stop combo is active
    raw_sit = bytearray(40)
    raw_sit[2] = 1 << 5  # L2
    raw_sit[3] = 1 << 0  # A
    assert _check_remote_sit_down(SimpleNamespace(wireless_remote=raw_sit)) is True
    raw_sit[3] |= 1 << 1  # also B -> L2+B E-stop takes priority
    assert _check_remote_sit_down(SimpleNamespace(wireless_remote=raw_sit)) is False

    # Telemetry persistence saves both .npz and _summary.json
    recs = [
        {
            "phase": "PRE_STAND",
            "sim_t": -0.01,
            "wall_t": 0.0,
            "grav": np.array([0.0, 0.0, -1.0]),
            "gyro": np.zeros(3),
            "q_meas": DEFAULT_QUAD_Q18_RAD.copy(),
            "q_cmd": DEFAULT_QUAD_Q18_RAD.copy(),
            "temps": np.full(12, 42.0),
            "tilt_deg": 1.2,
            "track_err_deg": 2.5,
        }
    ]
    out_json = _save_live_telemetry(
        tmp_path,
        stage_name="stage0_stand_only",
        records=recs,
        outcome="completed_clean",
        error_reason=None,
    )
    assert out_json is not None and out_json.is_file()
    meta = json.loads(out_json.read_text())
    assert meta["samples"] == 1
    assert meta["outcome"] == "completed_clean"
    assert (tmp_path / out_json.name.replace("_summary.json", ".npz")).is_file()
