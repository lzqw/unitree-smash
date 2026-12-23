"""Unit tests for the real-time optical Mocap UDP data-link (`sim2real_test/mocap/mocap_datalink.py`)."""
from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np

from sim2real_test.intercept_planner import InterceptUdpReceiver
from sim2real_test.mocap.mocap_datalink import (
    MOCAP_SCHEMA_V1,
    MocapCoordConfig,
    MocapUdpPublisher,
    MocapUdpReceiver,
    MocapVelocityEstimator,
    _quat_to_rotmat,
    _rotmat_to_quat_wxyz,
    select_shuttlecock_candidate,
    verify_racket_fk_consistency,
)
from sim2real_test.normal_hit_controller import (
    BADMINTON_READY_ARM_RAD,
    calibrated_piper_racket_fk_world,
)


def test_coord_config_zup_mm_and_optitrack_yup_roundtrip(tmp_path: Path) -> None:
    # 1. Nokov/Vicon Z-up millimeters + 90 deg yaw offset + shifted origin
    cfg_z = MocapCoordConfig(
        axis_convention="z_up",
        unit_scale=0.001,
        origin_in_mocap_zup_m=(1.0, 2.0, 0.0),
        yaw_offset_deg=90.0,
    )
    p_court = cfg_z.raw_pos_to_court(np.array([2000.0, 2000.0, 500.0]))
    # Shifted Z-up = (1, 0, 0.5), rotated +90 deg about +Z -> (0, 1, 0.5)
    assert np.allclose(p_court, [0.0, 1.0, 0.5], atol=1e-6)

    # JSON save/load round-trip
    p_json = tmp_path / "coord.json"
    cfg_z.save_json(p_json)
    cfg_z2 = MocapCoordConfig.load_json(p_json)
    assert cfg_z2.unit_scale == 0.001
    assert cfg_z2.yaw_offset_deg == 90.0

    # 2. OptiTrack Y-up (det=+1 proper rotation)
    cfg_opt = MocapCoordConfig(axis_convention="y_up_optitrack", unit_scale=1.0)
    R = cfg_opt.rotation_raw_to_court()
    assert abs(np.linalg.det(R) - 1.0) < 1e-9
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
    # OptiTrack +Y (up) maps to court +Z (up)
    assert np.allclose(cfg_opt.raw_pos_to_court(np.array([0.0, 1.2, 0.0])), [0.0, 0.0, 1.2], atol=1e-6)
    # xyzw identity quaternion maps cleanly
    q_c = cfg_opt.raw_quat_to_court_wxyz([0.0, 0.0, 0.0, 1.0], quat_order="xyzw")
    assert np.allclose(_quat_to_rotmat(q_c), R, atol=1e-6)


def test_velocity_estimator_tracks_ramp_and_rejects_spikes() -> None:
    est = MocapVelocityEstimator(alpha=0.5, max_dt_s=0.05, max_speed_m_s=30.0)
    v_true = np.array([2.5, -1.0, 3.0])
    v_est = np.zeros(3)
    for k in range(30):
        t = k * 0.01
        v_est = est.update(t, v_true * t, valid=True)
    assert np.allclose(v_est, v_true, atol=0.05)

    # Teleport spike (500 m/s) should be ignored without corrupting velocity
    v_after_spike = est.update(0.31, np.array([50.0, 0.0, 0.0]), valid=True)
    assert float(np.linalg.norm(v_after_spike - v_true)) < 0.1


def test_shuttlecock_unlabeled_marker_selector() -> None:
    cfg = MocapCoordConfig(
        shuttle_roi_x_m=(-2.0, 6.0),
        shuttle_roi_y_m=(-3.0, 3.0),
        shuttle_roi_z_m=(0.15, 4.5),
        shuttle_robot_exclusion_m=0.25,
    )
    unlabeled = [
        np.array([0.0, 0.0, 0.02]),     # ground glare (below Z ROI)
        np.array([-0.48, 0.02, 0.34]),  # stray marker near Go2_Base (excluded)
        np.array([2.40, -0.10, 1.85]),  # true shuttlecock
        np.array([9.50, 0.0, 2.00]),    # outside X ROI
    ]
    ok, pos, n_cand = select_shuttlecock_candidate(
        unlabeled,
        coord_cfg=cfg,
        robot_exclude_pts=[np.array([-0.50, 0.0, 0.315])],
        prev_ball_pos=np.array([2.55, -0.10, 1.80]),
    )
    assert ok and n_cand == 1
    assert np.allclose(pos, [2.40, -0.10, 1.85], atol=1e-6)


def test_udp_loopback_publisher_receiver_fk_and_legacy_mirror() -> None:
    q_arm = np.asarray(BADMINTON_READY_ARM_RAD, dtype=np.float64)
    base_pos = np.array([-0.50, 0.02, 0.318])
    yaw_rad = math.radians(12.0)
    base_quat = np.array([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float64)
    p_fk, n_fk = calibrated_piper_racket_fk_world(q_arm, base_pos, base_quat)

    # Build racket quaternion whose +X matches n_fk
    nx = n_fk / np.linalg.norm(n_fk)
    ref = np.array([0.0, 0.0, 1.0]) if abs(nx[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    ny = np.cross(ref, nx)
    ny /= np.linalg.norm(ny)
    nz = np.cross(nx, ny)
    r_quat_wxyz = _rotmat_to_quat_wxyz(np.column_stack([nx, ny, nz]))
    r_quat_xyzw = np.array([r_quat_wxyz[1], r_quat_wxyz[2], r_quat_wxyz[3], r_quat_wxyz[0]])
    b_quat_xyzw = np.array([base_quat[1], base_quat[2], base_quat[3], base_quat[0]])

    with MocapUdpReceiver("127.0.0.1", 0) as rx, InterceptUdpReceiver("127.0.0.1", 0) as legacy_rx:
        mocap_port = rx._sock.getsockname()[1]
        legacy_port = legacy_rx._sock.getsockname()[1]

        with MocapUdpPublisher(
            "127.0.0.1",
            mocap_port,
            mirror_ball_port=legacy_port,
            mocap_fps=120.0,
        ) as pub:
            for k in range(5):
                pub.publish_raw_frame(
                    frame_id=500 + k,
                    t_mocap_s=k * (1.0 / 120.0),
                    quat_order="xyzw",
                    go2_valid=True,
                    go2_pos_raw=base_pos,
                    go2_quat_raw=b_quat_xyzw,
                    go2_residual_mm=0.35,
                    go2_n_markers=5,
                    racket_valid=True,
                    racket_pos_raw=p_fk,
                    racket_quat_raw=r_quat_xyzw,
                    racket_residual_mm=0.45,
                    racket_n_markers=4,
                    shuttle_valid=True,
                    shuttle_pos_raw=np.array([2.20 - 0.05 * k, 0.0, 1.90]),
                    shuttle_vel_raw=np.array([-6.0, 0.0, -1.2]),
                )
                time.sleep(0.004)

        frame = rx.poll_latest()
        assert frame is not None
        assert frame.seq == 5
        assert frame.go2_base.valid and frame.racket_head.valid and frame.shuttlecock.valid
        assert rx.link_stats()["packets_dropped"] == 0

        # Controller mocap_state compatibility check
        mc_state = rx.get_controller_mocap_state(max_age_ms=200.0)
        assert mc_state is not None
        for key in (
            "base_pos_court",
            "base_quat_wxyz",
            "base_lin_vel_w",
            "ee_pos_court",
            "ee_normal_court",
            "ee_vel_court",
            "ball_pos_court",
            "ball_vel_court",
        ):
            assert key in mc_state, f"Missing {key}"

        # Hand-eye FK consistency must be ~0.00 mm / 0.00 deg!
        fk_res = verify_racket_fk_consistency(frame, q_arm, max_pos_err_mm=1.0, max_normal_err_deg=0.5)
        assert fk_res["valid"] and fk_res["passed"], fk_res
        assert fk_res["pos_err_mm"] < 0.2
        assert fk_res["normal_err_deg"] < 0.1

        # Perturb racket by 12 mm -> must cleanly fail 5 mm gate
        frame.racket_head.pos = frame.racket_head.pos + np.array([0.012, 0.0, 0.0])
        fk_bad = verify_racket_fk_consistency(frame, q_arm, max_pos_err_mm=5.0, max_normal_err_deg=1.0)
        assert fk_bad["valid"] and not fk_bad["passed"]
        assert fk_bad["pos_err_mm"] > 11.0

        # Legacy 15555 mirror check
        legacy_msgs = legacy_rx.poll_messages()
        assert len(legacy_msgs) >= 1
        assert legacy_msgs[-1]["type"] == "ball_state"
        assert np.allclose(legacy_msgs[-1]["pos"], [2.00, 0.0, 1.90], atol=1e-4)
        assert MOCAP_SCHEMA_V1 == "quadsmash-mocap-frame-v1"
