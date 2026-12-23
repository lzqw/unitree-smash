"""P0/P1 Verification Tests: Unified 3-Path FK Parity, 42ms ClockSync Latency Preservation,
FZMotion Coordinate Transform, and Leave-One-Pose-Out (LOO) Calibration Gate."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np

from sim2real_test.calibrated_kinematics import (
    JointCalibrationProfile,
    calibrated_arm_fk_and_jacobian_body,
    quat_wxyz_to_rotmat,
)
from sim2real_test.fzmotion_wholebody_calibrator import (
    RECOMMENDED_16_POSE_CALIB_PLAN,
    _CAD_J2_IN_BASE_M,
    _extract_fzm_capture_latency_s,
    run_solve_joint_calib,
    transform_fzm_world_to_target_frame,
)
from sim2real_test.hardware_contract import (
    build_hardware_packet,
    piper_sdk_to_quad_arm,
    quad_arm_to_piper_sdk,
)
from sim2real_test.intercept_planner import (
    ClockSyncTracker,
    InterceptTriggerScheduler,
    ShuttleDragConfig,
    ShuttlecockTrajectoryPredictor,
    full_racket_forward_numpy,
    solve_safe_overhead_strike,
)
from sim2real_test.mocap.mocap_datalink import (
    MocapUdpPublisher,
    MocapUdpReceiver,
    verify_racket_fk_consistency,
)
from sim2real_test.normal_hit_controller import (
    COURT_HOME_XY,
    _rotmat_to_quat_wxyz,
    calibrated_piper_racket_fk_world,
    rotmat_from_gravity_and_yaw,
)
from sim2real_test.obs_packer import racket_fk_and_jacobian_body
from sim2real_test.safe_motion_controller import DEFAULT_QUAD_LIMITS_18X2

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CALIB_JSON = _REPO_ROOT / "sim2real_test/weights/fzmotion_joint_calib_v1.json"
_SNAP_DIR = _REPO_ROOT / "sim2real_test/live_logs/fzmotion_calib"
_REAL_SNAPS = [
    _SNAP_DIR / "20261223_163840_pose1_lying_current.json",
    _SNAP_DIR / "20261223_164016_pose2_lying_ready.json",
    _SNAP_DIR / "20261223_164147_pose3_standing_ready.json",
]


def _rotmat_to_rpy_xyz(R: np.ndarray) -> tuple[float, float, float]:
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    pitch = math.asin(max(-1.0, min(1.0, float(-R[2, 0]))))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return roll, pitch, yaw


def test_p0_all_three_fk_paths_agree_to_0_01mm_on_real_snapshots() -> None:
    """ALL 3 FK paths (normal_hit, intercept_planner, obs_packer) must match to <0.01 mm & reproduce 2.08 mm."""
    calib = JointCalibrationProfile.from_json(_CALIB_JSON)

    # 1. Verify analytical geometric Jacobian matches central finite differences WITH calibrated MountPlate RPY!
    q_test = np.deg2rad([18.0, 74.0, -124.0, -12.0, -30.0, 22.0])
    _p0, _n0, _R0, J_v, _J_w = calibrated_arm_fk_and_jacobian_body(q_test, calib=calib)
    eps = 1e-6
    J_fd = np.zeros((3, 6), dtype=np.float64)
    for i in range(6):
        qp, qm = q_test.copy(), q_test.copy()
        qp[i] += eps
        qm[i] -= eps
        pp = calibrated_arm_fk_and_jacobian_body(qp, calib=calib)[0]
        pm = calibrated_arm_fk_and_jacobian_body(qm, calib=calib)[0]
        J_fd[:, i] = (pp - pm) / (2.0 * eps)
    assert float(np.max(np.abs(J_v - J_fd))) < 1e-5

    # 2. Verify hardware_contract SDK <-> Model round-trip with calibrated zero offsets
    q_sdk_in = np.deg2rad([0.0, 48.12, -138.09, 0.0, -49.98, 0.0])
    q_mod = piper_sdk_to_quad_arm(q_sdk_in, zero_offset_rad=calib.piper_zero_offset_rad)
    q_sdk_rt = quad_arm_to_piper_sdk(q_mod, zero_offset_rad=calib.piper_zero_offset_rad)
    assert np.allclose(q_sdk_rt, q_sdk_in, atol=1e-12)
    pkt = build_hardware_packet(
        0,
        0.0,
        np.concatenate([np.zeros(12), q_mod]),
        joint_limits_18x2=DEFAULT_QUAD_LIMITS_18X2,
        piper_zero_offset_rad=calib.piper_zero_offset_rad,
    )
    assert np.allclose(pkt.piper_q_sdk_rad, q_sdk_in, atol=1e-6)

    # 3. Replay all 3 real Dec-23 snapshots across ALL THREE FK paths!
    sw_errs_mm: list[float] = []
    nm_errs_deg: list[float] = []
    for sp in _REAL_SNAPS:
        snap = json.loads(sp.read_text(encoding="utf-8"))
        feat = snap["mocap_features"]
        hw = snap["hardware_probe"]
        grav_b = np.asarray(hw["gravity_b"], dtype=np.float64)
        grav_b /= float(np.linalg.norm(grav_b))
        j2_w = np.asarray(feat["J2_mid"], dtype=np.float64)
        hd_w = np.asarray(feat["Head"], dtype=np.float64)
        yaw_head = math.atan2(float(hd_w[1] - j2_w[1]), float(hd_w[0] - j2_w[0]))
        R_wb = rotmat_from_gravity_and_yaw(grav_b, yaw_head)
        base_pos_w = j2_w - R_wb @ _CAD_J2_IN_BASE_M
        base_quat_wxyz = _rotmat_to_quat_wxyz(R_wb)
        base_rpy_rad = _rotmat_to_rpy_xyz(R_wb)

        q_sdk_rad = np.deg2rad(np.asarray(hw["piper"]["q_sdk_deg"], dtype=np.float64))
        q_model_rad = piper_sdk_to_quad_arm(q_sdk_rad, zero_offset_rad=calib.piper_zero_offset_rad)

        # Path A: normal_hit_controller
        p_a, n_a = calibrated_piper_racket_fk_world(q_model_rad, base_pos_w, base_quat_wxyz, calib=calib)
        # Path B: intercept_planner
        p_b, n_b, _R_b = full_racket_forward_numpy(
            q_model_rad, base_pos_w=base_pos_w, base_rpy_rad=base_rpy_rad, calib=calib
        )
        # Path C: obs_packer
        p_loc, n_loc, _, _, _ = racket_fk_and_jacobian_body(q_model_rad, calib=calib)
        R_wb_q = quat_wxyz_to_rotmat(base_quat_wxyz)
        p_c = base_pos_w + R_wb_q @ p_loc
        n_c = R_wb_q @ n_loc

        # All 3 paths MUST agree to < 0.01 mm and < 0.001 deg!
        assert float(np.linalg.norm(p_a - p_b) * 1000.0) < 0.01
        assert float(np.linalg.norm(p_a - p_c) * 1000.0) < 0.01
        assert math.degrees(math.acos(np.clip(float(np.dot(n_a, n_b)), -1.0, 1.0))) < 0.001
        assert math.degrees(math.acos(np.clip(float(np.dot(n_a, n_c)), -1.0, 1.0))) < 0.001

        sw_gt = np.asarray(feat["racket"]["sweetspot"], dtype=np.float64)
        en_gt = np.asarray(feat["racket"]["e_normal"], dtype=np.float64)
        sw_errs_mm.append(float(np.linalg.norm(p_a - sw_gt) * 1000.0))
        nm_errs_deg.append(math.degrees(math.acos(np.clip(abs(float(np.dot(n_a, en_gt))), -1.0, 1.0))))

    # Must match the verified 2.08 mm / 0.44 deg report identically!
    assert abs(float(np.mean(sw_errs_mm)) - 2.08) < 0.05, sw_errs_mm
    assert abs(float(np.mean(nm_errs_deg)) - 0.44) < 0.05, nm_errs_deg

    # Calibrated overhead IK must converge cleanly for center target
    plan_cal = solve_safe_overhead_strike((0.30, 0.0, 1.24), calib=calib)
    assert plan_cal.feasible and plan_cal.position_error_m < 0.015


def test_p0_clock_sync_preserves_42ms_fzmotion_latency_over_223_frames() -> None:
    """223 simulated 119.97 Hz FZMotion packets must preserve true ~42 ms ball_age_ms (NEVER 0 ms!)."""
    rng = np.random.default_rng(20261223)
    dt_fzm = 1.0 / 119.97
    clock_offset_s = 1_766_474_000.0  # arbitrary large PC-to-PC wall-vs-monotonic offset

    # 1. Direct ClockSyncTracker + InterceptTriggerScheduler audit over 223 frames
    sched = InterceptTriggerScheduler(
        predictor=ShuttlecockTrajectoryPredictor(ShuttleDragConfig(), max_ball_age_ms=90.0),
        max_ball_age_ms=90.0,
    )
    ages_ms: list[float] = []
    residuals_ms: list[float] = []
    for k in range(223):
        t_cam_mono = 500.0 + k * dt_fzm
        # Realistic FZMotion measured latency: p50 = 42.03 ms, jitter ~0.3 ms
        cap_lat_s = 0.04203 + float(rng.normal(0.0, 0.0003))
        net_s = 0.0008 + float(rng.normal(0.0, 0.00015))
        t_send_epoch = (t_cam_mono + cap_lat_s) + clock_offset_s
        t_rx_mono = t_cam_mono + cap_lat_s + net_s

        # Realistic flying shuttlecock approaching robot
        p_ball = np.array([2.50 - 6.0 * (k * dt_fzm), 0.0, 1.85], dtype=np.float64)
        v_ball = np.array([-6.0, 0.0, 0.5], dtype=np.float64)
        sched.handle_ball_state(
            t_rx_mono,
            pos_xyz=p_ball,
            vel_xyz=v_ball,
            stamp_s=t_send_epoch,
            capture_latency_s=cap_lat_s,
            seq=k + 1,
        )
        ages_ms.append(float(sched.state.ball_age_ms))
        residuals_ms.append(abs(float(sched.clock_sync.residual_ms)))
        assert sched.state.ball_valid is True

    # True ~42 ms physical camera age MUST be preserved across all 223 frames!
    assert 41.0 <= float(np.median(ages_ms)) <= 43.2, f"Latency swallowed! median={np.median(ages_ms):.2f}ms"
    assert float(np.min(ages_ms)) >= 40.0
    assert float(np.max(residuals_ms)) <= 2.0

    # 2. Verify UDP loopback through MocapUdpPublisher -> MocapUdpReceiver also preserves 42 ms age!
    with MocapUdpReceiver("127.0.0.1", 0) as rx:
        port = rx._sock.getsockname()[1]
        with MocapUdpPublisher("127.0.0.1", port, mocap_fps=120.0) as pub:
            for k in range(5):
                pub.publish_raw_frame(
                    frame_id=2000 + k,
                    t_mocap_s=k * dt_fzm,
                    go2_valid=True,
                    go2_pos_raw=[-0.50, 0.0, 0.315],
                    go2_quat_raw=[1.0, 0.0, 0.0, 0.0],
                    racket_valid=True,
                    racket_pos_raw=[-0.40, 0.0, 1.50],
                    racket_quat_raw=[1.0, 0.0, 0.0, 0.0],
                    shuttle_valid=True,
                    shuttle_pos_raw=[2.0 - 0.05 * k, 0.0, 1.8],
                    capture_latency_s=0.04203,
                )
                time.sleep(0.004)
        mc_state = rx.get_controller_mocap_state(max_age_ms=90.0)
        assert mc_state is not None
        assert 40.0 <= mc_state["frame_age_ms"] <= 65.0
        assert abs(mc_state["capture_latency_ms"] - 42.03) < 0.05

    # 3. Verify hardware timestamp latency extractor on raw FZMotion microsecond fields
    assert abs(_extract_fzm_capture_latency_s({"uCameraSyncTime": 1_000_000, "uBroadcastTime": 1_042_030}) - 0.04203) < 1e-6


def test_p0_fzm_world_to_launch_origin_and_court_transform() -> None:
    """Coordinate transform must map Go2 start pose to (0,0) in launch_origin and (-0.50,0) in court."""
    # Real pose3_standing_ready base position & rotated heading (+90 deg in FZM world)
    ox, oy = -1.957, -0.215
    yaw = math.radians(90.0)
    # Robot base maps cleanly to origin
    p_base_launch = transform_fzm_world_to_target_frame(
        np.array([ox, oy, 0.335]), origin_xy_m=(ox, oy), origin_yaw_rad=yaw, home_xy_m=(0.0, 0.0)
    )
    assert np.allclose(p_base_launch, [0.0, 0.0, 0.335], atol=1e-6)
    p_base_court = transform_fzm_world_to_target_frame(
        np.array([ox, oy, 0.335]), origin_xy_m=(ox, oy), origin_yaw_rad=yaw, home_xy_m=COURT_HOME_XY
    )
    assert np.allclose(p_base_court, [-0.50, 0.0, 0.335], atol=1e-6)

    # A shuttlecock 2.0 m directly in front of the +90 deg robot (+Y_world) must land at (+2.0, 0.0) in launch_origin!
    ball_world = np.array([ox, oy + 2.0, 1.80])
    ball_launch = transform_fzm_world_to_target_frame(
        ball_world, origin_xy_m=(ox, oy), origin_yaw_rad=yaw, home_xy_m=(0.0, 0.0)
    )
    assert np.allclose(ball_launch, [2.0, 0.0, 1.80], atol=1e-6)


def test_p1_loo_cv_catches_3pose_overfit_and_16pose_plan_coverage(tmp_path: Path) -> None:
    """LOO CV must detect the under-constrained 3-pose holdout gap and fail the gate until >=6 diverse poses pass."""
    out_json = tmp_path / "joint_calib_loo_test.json"
    rep = run_solve_joint_calib(_REAL_SNAPS, out_json, run_loo_cv=True)
    loo = rep["leave_one_pose_out_cv"]
    assert loo["enabled"] is True
    assert loo["num_poses"] == 3
    assert loo["loo_gate_passed"] is False  # 3 poses only (2 distinct arm configs) must NOT pass!
    pose1_loo = next(r for r in loo["per_pose"] if r["held_out_label"] == "pose1_lying_current")
    assert pose1_loo["sweetspot_err_mm"] > 12.0  # reproduces ~17.55 mm holdout gap

    # Verify 16-pose plan covers all 6 PiPER joints broadly
    assert len(RECOMMENDED_16_POSE_CALIB_PLAN) == 16
    qs = np.array([p["q_sdk_deg"] for p in RECOMMENDED_16_POSE_CALIB_PLAN], dtype=np.float64)
    spans = qs.max(axis=0) - qs.min(axis=0)
    assert spans[0] >= 80.0  # J1
    assert spans[1] >= 50.0  # J2
    assert spans[2] >= 65.0  # J3
    assert spans[3] >= 70.0  # J4
    assert spans[4] >= 85.0  # J5
    assert spans[5] >= 90.0  # J6
