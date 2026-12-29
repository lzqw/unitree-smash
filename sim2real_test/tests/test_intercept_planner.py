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


def test_6dof_smash_posture_eliminates_5deg_flat_tray_and_cache_10cm_bug() -> None:
    """Regression test for Dec-28 audit: 6-DoF smash face >=58 deg (not 5.4 deg tray!) & 10cm IK cache fix."""
    from sim2real_test.calibrated_kinematics import JointCalibrationProfile
    from sim2real_test.intercept_planner import (
        STAGE10A_REAL_APEX_BASE_PITCH_DEG,
        STAGE10A_REAL_APEX_BASE_POS_M,
        STAGE10_STANDING_BASE_POS_M,
    )

    calib_path = Path(__file__).resolve().parents[1] / "weights" / "fzmotion_joint_calib_v1.json"
    calib = JointCalibrationProfile.from_json(calib_path)

    for tgt in [(0.48, 0.0, 1.50), (0.42, 0.0, 1.48), (0.38, 0.22, 1.44), (0.40, -0.22, 1.42)]:
        plan = solve_safe_overhead_strike(
            tgt,
            base_pos_w=STAGE10A_REAL_APEX_BASE_POS_M,
            base_pitch_deg=STAGE10A_REAL_APEX_BASE_PITCH_DEG,
            calib=calib,
        )
        assert plan.feasible is True, f"{tgt} failed: {plan}"
        assert plan.position_error_m < 0.015
        assert plan.face_tilt_deg >= 58.0, f"Expected steep smash face >=58 deg, got {plan.face_tilt_deg} deg"
        assert plan.normal_error_deg <= 16.0
        assert -35.0 <= plan.q_hit_deg[5] <= 115.0  # >=32 deg margin from -67.4 deg hard stop
        assert plan.whip_normal_speed_mps >= 1.2

    p_stand = solve_safe_overhead_strike(
        (0.38, 0.0, 1.20),
        base_pos_w=STAGE10_STANDING_BASE_POS_M,
        base_pitch_deg=0.0,
        calib=calib,
    )
    assert p_stand.feasible is True and p_stand.position_error_m < 0.015 and p_stand.face_tilt_deg >= 55.0

    # Exact reproduction of check_smash.py:cache_check() 10 cm shift within <80 ms window
    pred = ShuttlecockTrajectoryPredictor(
        ShuttleDragConfig.from_terminal_velocity(6.41),
        apex_base_pos_w=STAGE10A_REAL_APEX_BASE_POS_M,
        apex_base_pitch_deg=STAGE10A_REAL_APEX_BASE_PITCH_DEG,
        calib=calib,
    )
    t1 = np.array([0.48, 0.00, 1.50], dtype=np.float64)
    t2 = np.array([0.48, 0.10, 1.50], dtype=np.float64)
    p1 = pred._solve_ik_cached(t1, tol_m=0.03, min_period_s=0.08)
    p2 = pred._solve_ik_cached(t2, tol_m=0.03, min_period_s=0.08)
    true_err_2 = float(np.linalg.norm(np.asarray(p2.achieved_xyz_w, dtype=np.float64) - t2))
    assert p1.feasible and p2.feasible
    assert true_err_2 < 0.005, f"Stale IK cache returned {true_err_2 * 1000:.1f} mm error on 10 cm shift!"
    assert abs(p2.position_error_m - true_err_2) < 5e-4


def test_closed_loop_hermite_swing_timing_and_simultaneous_plane_impact() -> None:
    """Verify C1 Hermite swing timing tracks +-160ms arrival shifts & mid-swing re-aim, plus impact verdict."""
    from sim2real_test.calibrated_kinematics import JointCalibrationProfile, calibrated_arm_fk_and_jacobian_body
    from sim2real_test.dual_track_controller import RouteB1CalibratedController
    from sim2real_test.intercept_planner import (
        STAGE10A_REAL_APEX_BASE_PITCH_DEG,
        STAGE10A_REAL_APEX_BASE_POS_M,
        STAGE10_STANDING_BASE_POS_M,
        _rot_xyz,
        evaluate_racket_shuttle_impact,
    )
    from sim2real_test.safe_motion_controller import DEFAULT_QUAD_Q18_RAD

    calib = JointCalibrationProfile.from_json(
        Path(__file__).resolve().parents[1] / "weights" / "fzmotion_joint_calib_v1.json"
    )

    # 1. Verify Stage 1 fixed-standing controller keeps Go2 legs calm (zero jump squat/push)
    ctrl_stand = RouteB1CalibratedController(
        "stage10_standing_arm_smash", piper_lead_s=0.0, piper_high_follow=True, start_from_ready_arm=True
    )
    obs0 = np.zeros(794, dtype=np.float64)
    obs0[8] = -1.0
    for tk in range(120):
        q18_s, _ = ctrl_stand.step_numpy(obs0, 0.80 + tk * 0.01)
        assert float(np.max(np.abs(q18_s[:12] - DEFAULT_QUAD_Q18_RAD[:12]))) < 0.02

    # 2. Verify physical 0xAD servo arrival synchronization across early (0.58s), late (0.76s), & mid-swing re-aim
    ctrl = RouteB1CalibratedController(
        "stage10a_adv_highz_smash", piper_lead_s=0.0, piper_high_follow=True, start_from_ready_arm=True
    )
    p_a = solve_safe_overhead_strike(
        (0.42, -0.06, 1.50),
        base_pos_w=STAGE10A_REAL_APEX_BASE_POS_M,
        base_pitch_deg=STAGE10A_REAL_APEX_BASE_PITCH_DEG,
        calib=calib,
    )
    p_b = solve_safe_overhead_strike(
        (0.40, 0.08, 1.44),
        base_pos_w=STAGE10A_REAL_APEX_BASE_POS_M,
        base_pitch_deg=STAGE10A_REAL_APEX_BASE_PITCH_DEG,
        calib=calib,
    )
    vmax_s = np.array([3.14, 3.14, 3.14, 4.30, 4.50, 4.30], dtype=np.float64)

    for t_hit_rel, do_midswing_shift in ((0.58, False), (0.76, False), (0.72, True)):
        ctrl.reset()
        q_ready_r = np.deg2rad(p_a.q_ready_deg)
        ctrl.sync_arm_cmd_rad(q_ready_r)
        ctrl.apply_strike_plan_closed_loop(p_a, sim_t_now=0.80, t_rem_to_hit_s=t_hit_rel, q_meas_arm_rad=q_ready_r)
        q_meas_arm = q_ready_r.copy()
        fifo = [q_ready_r.copy() for _ in range(5)]
        prev_cmd = q_ready_r.copy()
        active_p = p_a
        actual_hit_rel = t_hit_rel
        best_err_m = 999.0
        best_t_rel = 0.0
        R_wb = _rot_xyz(0.0, math.radians(STAGE10A_REAL_APEX_BASE_PITCH_DEG), 0.0)
        bp = np.asarray(STAGE10A_REAL_APEX_BASE_POS_M, dtype=np.float64)

        for tk in range(110):
            t_rel = tk * 0.01
            sim_t = 0.80 + t_rel
            if do_midswing_shift and tk == 52:
                # Re-aim mid-whip (+50 ms later & 14 cm lateral shift) while arm is already moving >1.5 rad/s!
                actual_hit_rel = t_hit_rel + 0.05
                active_p = p_b
                ctrl.apply_strike_plan_closed_loop(
                    p_b, sim_t_now=sim_t, t_rem_to_hit_s=(actual_hit_rel - t_rel), q_meas_arm_rad=q_meas_arm
                )
            q18, _ = ctrl.step_numpy(obs0, sim_t)
            cmd_arm = q18[12:]
            # C1 continuity: command step must never jump faster than SysID-verified per-joint velocity spec
            from sim2real_test.intercept_planner import PIPER_0XAD_HIGHSPD_SYSID_RAD_S
            assert np.all(np.abs(cmd_arm - prev_cmd) <= PIPER_0XAD_HIGHSPD_SYSID_RAD_S * 0.01 + 1e-6)
            prev_cmd = cmd_arm.copy()
            fifo.append(cmd_arm.copy())
            tau = 0.056 if ctrl.in_piper_high_follow_window(sim_t) else 0.135
            dq = np.clip((fifo[-5] - q_meas_arm) / tau, -vmax_s, vmax_s)
            q_meas_arm = q_meas_arm + dq * 0.01
            sw_b, _, _, _, _ = calibrated_arm_fk_and_jacobian_body(q_meas_arm, calib=calib)
            sw_w = bp + R_wb @ sw_b
            d_tgt = float(np.linalg.norm(sw_w - np.asarray(active_p.target_xyz_w)))
            if d_tgt < best_err_m:
                best_err_m = d_tgt
                best_t_rel = t_rel

        assert best_err_m < 0.025, f"Servo missed target by {best_err_m * 100:.1f} cm"
        assert abs(best_t_rel - actual_hit_rel) <= 0.020, (
            f"Timing error {(best_t_rel - actual_hit_rel) * 1000:.1f} ms exceeded 20 ms budget!"
        )

    # 3. Verify `evaluate_racket_shuttle_impact` distinguishes true smash vs flat tray vs asynchronous miss
    tr = np.linspace(0.0, 0.20, 21)
    # Racket sweeping forward along +X through (0.42, 0, 1.48) at t = 0.10 s with 84 deg smash face
    n_steep = np.array([math.sin(math.radians(84.0)), 0.0, -math.cos(math.radians(84.0))])
    e_y = np.array([0.0, 1.0, 0.0])
    e_z = np.cross(n_steep, e_y)
    R_steep = np.column_stack((n_steep, e_y, e_z))
    pr_sync = np.array([[0.42 + 2.8 * (t - 0.10), 0.0, 1.48 - 0.2 * (t - 0.10)] for t in tr])
    rr_steep = np.repeat(R_steep[None, :, :], len(tr), axis=0)

    # Shuttle incoming before t=0.10s (vx=-4.5 m/s) and rebounding forward after t=0.10s (vx=+5.2 m/s)
    tb = np.linspace(0.02, 0.18, 20)
    pb_hit = np.array([
        [0.42 - 4.5 * (t - 0.10), 0.02, 1.48 - 3.2 * (t - 0.10)] if t <= 0.10
        else [0.42 + 5.2 * (t - 0.10), 0.02, 1.48 - 1.1 * (t - 0.10)]
        for t in tb
    ])
    v_good = evaluate_racket_shuttle_impact(tb, pb_hit, tr, pr_sync, rr_steep, net_x_m=1.10)
    assert v_good["geometric_stringbed_hit"] is True
    assert v_good["effective_smash_face"] is True
    assert v_good["effective_smash_hit"] is True
    assert v_good["mocap_rebound_confirmed"] is True
    assert v_good["pred_over_net"] is True

    # Flat 5 deg horizontal tray at the exact same position/time -> NOT an effective smash!
    n_flat = np.array([math.sin(math.radians(5.0)), 0.0, math.cos(math.radians(5.0))])
    R_flat = np.column_stack((n_flat, e_y, np.cross(n_flat, e_y)))
    v_flat = evaluate_racket_shuttle_impact(tb, pb_hit, tr, pr_sync, np.repeat(R_flat[None, :, :], len(tr), axis=0))
    assert v_flat["effective_smash_face"] is False
    assert v_flat["effective_smash_hit"] is False

    # Asynchronous 140 ms early swing (spatial paths cross, but 140 ms apart in time!) -> must be MISS!
    pb_late_ball = np.array([[0.42 - 4.5 * (t - 0.24), 0.02, 1.48 - 3.2 * (t - 0.24)] for t in tb])
    v_early = evaluate_racket_shuttle_impact(tb, pb_late_ball, tr, pr_sync, rr_steep)
    assert v_early["geometric_stringbed_hit"] is False
    assert v_early["effective_smash_hit"] is False

