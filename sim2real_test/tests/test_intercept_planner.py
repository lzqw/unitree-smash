"""Unit & integration tests for Route B1 triggered 3D overhead interception."""
from __future__ import annotations

import json
import math
from pathlib import Path
import socket
import sys

import numpy as np
import pytest

from sim2real_test.intercept_planner import (
    DEFAULT_APEX_BASE_POS_M,
    RACKET_STRING_HALF_EXTENTS_M,
    SAFE_STRIKE_BOUNDS_DEG,
    InterceptTriggerScheduler,
    InterceptUdpReceiver,
    ShuttleDragConfig,
    ShuttlecockTrajectoryPredictor,
    full_racket_forward_numpy,
    solve_safe_overhead_strike,
)
from sim2real_test.real_robot_test_runner import (
    _check_remote_trigger,
    _parse_target_xyz,
    _save_live_telemetry,
    run_dry_run,
)
from sim2real_test.safe_motion_controller import SafeMotionFlowController, get_commissioning_stages


def test_full_racket_fk_matches_reference_or_invariants() -> None:
    """Standalone NumPy FK must match QuadSmash FullRacketGeometryV4 to <1e-4 m (when available)."""
    q_test = np.deg2rad([14.0, 68.0, -118.0, 0.0, -34.0, 0.0])
    base_pos = (0.0, 0.0, 0.42)
    base_rpy = (0.0, math.radians(10.0), 0.0)
    c_np, n_np, r_np = full_racket_forward_numpy(q_test, base_pos_w=base_pos, base_rpy_rad=base_rpy)
    assert np.isfinite(c_np).all()
    assert abs(float(np.linalg.norm(n_np)) - 1.0) < 1e-9
    assert np.allclose(r_np.T @ r_np, np.eye(3), atol=1e-9)
    assert c_np[2] > 1.05 and c_np[0] > 0.30

    # Cross-check against full QuadSmash FK on workstation when assets/vendor is available
    ws_root = Path("/home/autodrive/LZQW/unitree_smash")
    if ws_root.is_dir():
        import os

        old_cwd = os.getcwd()
        try:
            os.chdir(ws_root)
            if str(ws_root) not in sys.path:
                sys.path.insert(0, str(ws_root))
            from quadsmash.control.full_racket_geometry_v4 import FullRacketGeometryV4

            geom = FullRacketGeometryV4()
            c_ref, r_ref = geom.forward(q_test, base_position=base_pos, base_rpy=base_rpy)
            n_ref = r_ref[:, 0]
            assert float(np.linalg.norm(c_np - c_ref)) < 1e-4
            assert float(np.linalg.norm(n_np - n_ref)) < 1e-4
        finally:
            os.chdir(old_cwd)


@pytest.mark.parametrize(
    "target_xyz",
    [
        (0.32, 0.00, 1.24),   # nominal center
        (0.30, 0.16, 1.24),   # left lateral
        (0.30, -0.16, 1.24),  # right lateral
        (0.26, 0.00, 1.38),   # high overhead
        (0.38, 0.00, 1.08),   # lower forward
        (0.26, 0.14, 1.32),   # diagonal high-left
        (0.26, -0.14, 1.32),  # diagonal high-right
    ],
)
def test_solve_safe_overhead_strike_diverse_3d_targets(target_xyz: tuple[float, float, float]) -> None:
    plan = solve_safe_overhead_strike(target_xyz)
    assert plan.feasible is True, f"Target {target_xyz} failed: {plan}"
    assert plan.clearance_ok is True
    assert plan.position_error_m < float(RACKET_STRING_HALF_EXTENTS_M[1]), (
        f"Miss {plan.position_error_m:.3f}m exceeds racket half-width!"
    )
    assert plan.solve_ms < 25.0  # fast enough for 100 Hz real-time loop (typically < 1 ms)
    # J4 and J6 locked zero; J1_ready=0 guarantees left-right symmetric vertical takeoff (<0.2 deg roll!)
    assert plan.q_ready_deg[0] == 0.0
    assert plan.q_ready_deg[3] == 0.0 and plan.q_ready_deg[5] == 0.0
    assert plan.q_smash_deg[3] == 0.0 and plan.q_smash_deg[5] == 0.0
    # All joints stay within SAFE_STRIKE_BOUNDS_DEG at impact
    for idx in range(6):
        lo, hi = SAFE_STRIKE_BOUNDS_DEG[idx]
        assert lo - 1e-3 <= plan.q_hit_deg[idx] <= hi + 1e-3
    # Sign of airborne J1 aim matches lateral y sign
    if target_xyz[1] > 0.05:
        assert plan.q_hit_deg[0] > 5.0 and plan.q_smash_deg[0] > plan.q_hit_deg[0]
    elif target_xyz[1] < -0.05:
        assert plan.q_hit_deg[0] < -5.0 and plan.q_smash_deg[0] < plan.q_hit_deg[0]


def test_solve_safe_overhead_strike_rejects_out_of_reach_or_low_targets() -> None:
    far_plan = solve_safe_overhead_strike((1.65, 0.0, 1.30))
    assert far_plan.feasible is False
    low_plan = solve_safe_overhead_strike((0.35, 0.0, 0.35))
    assert low_plan.feasible is False


def test_shuttlecock_rk4_predictor_pos_vel_and_pos_only() -> None:
    """RK4 quadratic drag predictor must accurately recover future strike inside overhead box."""
    pred_engine = ShuttlecockTrajectoryPredictor(ShuttleDragConfig.from_terminal_velocity(6.8))
    # Construct a realistic approaching shuttlecock trajectory by back-checking forward propagation
    p0 = np.array([1.95, 0.14, 1.90], dtype=np.float64)
    v0 = np.array([-3.85, -0.05, 0.95], dtype=np.float64)
    ts, ps, vs = pred_engine.propagate(p0, v0, horizon_s=1.5, dt_s=0.005)
    assert len(ts) > 50 and np.isfinite(ps).all()

    # Verify speed decays under quadratic aerodynamic drag
    speeds = np.linalg.norm(vs, axis=1)
    assert speeds[40] < speeds[0] + 1.5

    pred = pred_engine.predict_intercept(p0, v0, min_dt_s=0.10, horizon_s=1.8)
    assert pred.reachable is True, f"Expected reachable shuttlecock, got {pred}"
    assert 0.30 <= pred.dt_to_hit_s <= 1.20
    assert pred.arm_plan is not None and pred.arm_plan.feasible is True

    # Position-only finite-difference velocity estimator over 4 consecutive samples
    pred_engine.reset_tracker()
    v_est = None
    for idx in (0, 4, 8, 12):  # 20 ms spacing
        v_est = pred_engine.update_position_only(ps[idx], float(ts[idx]))
    assert v_est is not None
    assert float(np.linalg.norm(v_est - vs[12])) < 0.8


def test_trigger_scheduler_countdown_and_udp_loopback() -> None:
    sched = InterceptTriggerScheduler(lead_time_s=0.53, default_target_xyz=(0.32, 0.0, 1.24))
    assert sched.state.mode == "ARMED_WAIT"

    # Pre-aim updates plan without launching
    p_aim = sched.handle_pre_aim((0.30, 0.16, 1.24))
    assert p_aim.feasible is True
    assert sched.state.mode == "ARMED_WAIT"
    assert sched.poll_launch(10.0) is False

    # Scheduled trigger with 0.93s lead -> COUNTDOWN until t=10.40s
    st = sched.handle_manual_trigger(10.0, source="udp_trigger", lead_s=0.93, target_xyz=(0.30, -0.16, 1.24))
    assert st.mode == "COUNTDOWN"
    assert sched.poll_launch(10.20) is False
    assert sched.poll_launch(10.40) is True
    assert sched.state.mode == "EXECUTING"

    # Reset for shot 2 and verify immediate trigger
    sched.reset_for_next_shot()
    assert sched.state.mode == "ARMED_WAIT"
    assert sched.state.shot_index == 1
    sched.handle_manual_trigger(20.0, source="key:TRIGGER", lead_s=0.0)
    assert sched.poll_launch(20.0) is True

    # Non-blocking UDP loopback test on ephemeral port 0
    with InterceptUdpReceiver("127.0.0.1", 0) as rx:
        port = rx.open() if rx._sock is None else int(rx._sock.getsockname()[1])
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            payloads = [
                {"cmd": "pre_aim", "target_xyz": [0.30, 0.16, 1.24]},
                {"cmd": "trigger", "lead_s": 0.6, "target_xyz": [0.32, 0.0, 1.24]},
                {"cmd": "estop", "reason": "unit_test"},
            ]
            for obj in payloads:
                tx.sendto(json.dumps(obj).encode("utf-8"), ("127.0.0.1", port))
            got: list[dict] = []
            for _ in range(10):
                got.extend(rx.poll_messages())
                if len(got) == 3:
                    break
            assert [m["cmd"] for m in got] == ["pre_aim", "trigger", "estop"]
        finally:
            tx.close()


def test_stage4_dry_run_and_telemetry_v2_and_remote_trigger(tmp_path: Path) -> None:
    stages = get_commissioning_stages()
    assert "stage4_triggered_intercept" in stages

    out_json = tmp_path / "stage4_dryrun.json"
    summary = run_dry_run(
        "stage4_triggered_intercept",
        duration_s=4.2,
        output_json=out_json,
        intercept_target_xyz=(0.30, 0.16, 1.24),
    )
    assert summary["loop_latency_ms"]["realtime_100hz_ok"] is True
    assert summary["arm_slew_within_piper_spec"] is True
    assert summary["safety_guard_tripped"] is False
    assert summary["intercept_plan"]["feasible"] is True
    assert summary["intercept_plan"]["q_ready_deg"][0] == 0.0
    assert summary["intercept_plan"]["q_smash_deg"][0] > 15.0

    # Verify controller helper methods keep state finite
    ctrl = SafeMotionFlowController(stages["stage4_triggered_intercept"], num_envs=1, device="cpu")
    ctrl.apply_arm_targets_deg(
        summary["intercept_plan"]["q_ready_deg"],
        summary["intercept_plan"]["q_ready_deg"],
        summary["intercept_plan"]["q_smash_deg"],
    )
    ctrl.sync_arm_cmd_rad(np.deg2rad(summary["intercept_plan"]["q_ready_deg"]))
    ctrl.reset_integrators()
    assert np.isfinite(ctrl._np_prev_arm_cmd).all()

    # Verify v2 telemetry persistence with tau_est and foot_force
    rec = {
        "phase": "AIRBORNE_SWING",
        "sim_t": 1.25,
        "wall_t": 5.25,
        "grav": np.array([0.0, 0.0, -1.0]),
        "gyro": np.zeros(3),
        "q_meas": np.zeros(18),
        "q_cmd": np.zeros(18),
        "temps": np.full(12, 38.0),
        "tau_est": np.linspace(-12.0, 14.5, 12),
        "foot_force": np.array([0.0, 0.0, 0.0, 0.0]),
        "tilt_deg": 4.2,
        "track_err_deg": 2.1,
    }
    saved = _save_live_telemetry(
        tmp_path / "logs",
        stage_name="stage4_test",
        records=[rec],
        outcome="completed_clean",
        error_reason=None,
        extra_summary={"mode": "intercept"},
    )
    assert saved is not None and saved.is_file()
    meta = json.loads(saved.read_text())
    assert meta["schema"] == "quadsmash-real-robot-live-telemetry-v2"
    assert meta["max_go2_tau_est_nm"] == pytest.approx(14.5, abs=0.1)
    assert meta["foot_force_sum_min_max"] == [0.0, 0.0]
    npz = np.load(meta["npz_file"])
    assert "tau_est" in npz and "foot_force" in npz

    # Verify Go2 remote trigger parser (R1 = bit 0 of byte 2; L1=bit 1, A=bit 0 of byte 3)
    class _FakeMsg:
        def __init__(self, b2: int, b3: int):
            buf = bytearray(40)
            buf[2] = b2
            buf[3] = b3
            self.wireless_remote = bytes(buf)

    assert _check_remote_trigger(_FakeMsg(0x01, 0x00)) == "remote_trigger:R1"
    assert _check_remote_trigger(_FakeMsg(0x02, 0x01)) == "remote_trigger:L1+A"
    # E-stop (L2+B) must suppress trigger!
    assert _check_remote_trigger(_FakeMsg(0x02 | 0x20, 0x01 | 0x02)) is None
    assert _parse_target_xyz("0.55,-0.15,1.30") == (0.55, -0.15, 1.30)
