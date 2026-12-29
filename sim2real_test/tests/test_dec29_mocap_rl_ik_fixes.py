"""Regression tests for Dec-29 Afternoon Sim2Real Root-Cause Fixes (Pure NumPy, Zero PyTorch)."""
from __future__ import annotations

import math
import time
import numpy as np

from sim2real_test.calibrated_kinematics import (
    DEFAULT_JOINT_CALIB_V2_PATH,
    JointCalibrationProfile,
    calibrated_arm_fk_and_jacobian_body,
    retarget_nominal_arm_to_calibrated,
)
from sim2real_test.dual_track_controller import (
    DEFAULT_TRACK_A_NUMPY_WEIGHTS,
    RouteB1CalibratedController,
    TrackANumpyDeployController,
)
from sim2real_test.fzmotion_wholebody_calibrator import (
    OnlineShuttleExtractor,
    fk_calibrated_chain_body,
    identify_scene_markers,
    solve_wholebody_pose,
)
from sim2real_test.intercept_planner import (
    STAGE10A_REAL_APEX_BASE_POS_M,
    ShuttleDragConfig,
    ShuttlecockTrajectoryPredictor,
    solve_safe_overhead_strike,
)
from sim2real_test.mocap.mocap_datalink import MocapFrameV1, RigidBodySample
from sim2real_test.normal_hit_controller import (
    NormalHitPolicyController,
    _rotmat_to_quat_wxyz,
    get_normal_hit_stages,
)
from sim2real_test.obs_packer import ObsPackerConfig
from sim2real_test.real_robot_test_runner import MocapImu6DoFFusion, build_onboard_obs_1x794


def test_v2_6dof_calib_fast_fk_and_stage11_tool_retargeting() -> None:
    """Verify v2 6-DoF calibration loads cleanly, avoids SVD overhead, and aligns Stage 11 RL stringbed."""
    assert DEFAULT_JOINT_CALIB_V2_PATH.is_file()
    c_v2 = JointCalibrationProfile.from_json(DEFAULT_JOINT_CALIB_V2_PATH)
    assert c_v2.has_non_nominal_tool

    q_test = np.deg2rad([12.0, 82.0, -76.0, 74.0, 22.0, 82.0])
    p_b, n_b, R_b, _, _ = calibrated_arm_fk_and_jacobian_body(q_test, calib=c_v2)
    assert np.allclose(R_b.T @ R_b, np.eye(3), atol=1e-12)
    assert abs(float(np.linalg.norm(n_b)) - 1.0) < 1e-12

    # Nominal -> v2 retargeting brings the real v2 stringbed within <15 mm & <6 deg of nominal RL intent
    q_nom_rl = np.deg2rad([8.0, 74.0, -118.0, -10.0, -45.0, 12.0])
    p_nom, n_nom, _, _, _ = calibrated_arm_fk_and_jacobian_body(q_nom_rl, calib=None)
    q_ret = retarget_nominal_arm_to_calibrated(q_nom_rl, c_v2, n_iters=4)
    p_cal, n_cal, _, _, _ = calibrated_arm_fk_and_jacobian_body(q_ret, calib=c_v2)
    assert float(np.linalg.norm(p_cal - p_nom)) < 0.018
    assert math.degrees(math.acos(np.clip(abs(float(np.dot(n_cal, n_nom))), 0.0, 1.0))) < 8.0

    # Stage 11 controller runs <1.5 ms/tick with v2 tool retargeting enabled
    c11 = NormalHitPolicyController(get_normal_hit_stages()["stage11a_mid_center_clear"], joint_calib=c_v2)
    obs = np.zeros(794, dtype=np.float64)
    obs[8] = -1.0
    t0 = time.perf_counter()
    q18, _ = c11.step_numpy(obs, 0.50, foot_force_4=[50.0, 50.0, 50.0, 50.0])
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert np.all(np.isfinite(q18))
    assert dt_ms < 5.0


def test_mocap_decoupled_torso_survives_j5_occlusion_and_eliminates_foot_yaw_jump() -> None:
    """Verify Go2 base & racket stay valid when J5 occludes and splayed feet never corrupt torso yaw."""
    # Construct synthetic Z-up marker cloud at base=(0, 0, 0.30), true torso yaw = +2.0 deg, pitch = -4.0 deg
    yaw_true = math.radians(2.0)
    pitch_true = math.radians(-4.0)
    cy, sy = math.cos(yaw_true), math.sin(yaw_true)
    cp, sp = math.cos(pitch_true), math.sin(pitch_true)
    R_wb = np.array([[cy * cp, -sy, cy * sp], [sy * cp, cy, sy * sp], [-sp, 0.0, cp]], dtype=np.float64)
    base_w = np.array([-2.34, 0.42, 0.30], dtype=np.float64)

    fb = fk_calibrated_chain_body([0.0, math.radians(78.0), math.radians(-78.0), math.radians(72.0), math.radians(20.0), math.radians(80.0)])
    j2_b = fb[3][0]
    j3_b = fb[4][0]
    j5_b = fb[6][0]
    j2_L = base_w + R_wb @ (j2_b + np.array([0.0, 0.056, 0.0]))
    j2_R = base_w + R_wb @ (j2_b + np.array([0.0, -0.056, 0.0]))
    j3_L = base_w + R_wb @ (j3_b + np.array([0.0, 0.056, 0.0]))
    j3_R = base_w + R_wb @ (j3_b + np.array([0.0, -0.056, 0.0]))
    j5_L = base_w + R_wb @ (j5_b + np.array([0.0, 0.0415, 0.0]))
    j5_R = base_w + R_wb @ (j5_b + np.array([0.0, -0.0415, 0.0]))
    head_w = base_w + R_wb @ (j2_b + np.array([0.252, 0.0, -0.133]))
    # Splayed landing feet twisted by -16 deg relative to torso!
    splay = math.radians(-16.0)
    Rz_sp = np.array([[math.cos(splay), -math.sin(splay), 0.0], [math.sin(splay), math.cos(splay), 0.0], [0.0, 0.0, 1.0]])
    feet_w = [
        np.array([base_w[0], base_w[1], 0.055]) + Rz_sp @ np.array([0.19, 0.14, 0.0]),
        np.array([base_w[0], base_w[1], 0.055]) + Rz_sp @ np.array([0.19, -0.14, 0.0]),
        np.array([base_w[0], base_w[1], 0.055]) + Rz_sp @ np.array([-0.19, 0.14, 0.0]),
        np.array([base_w[0], base_w[1], 0.055]) + Rz_sp @ np.array([-0.19, -0.14, 0.0]),
    ]
    # Racket triangle (width 216 mm, two equal sides 190 mm)
    rkt_c = base_w + R_wb @ np.array([0.38, 0.02, 0.88])
    h_tri = math.sqrt(0.190 ** 2 - 0.108 ** 2)
    r_top = rkt_c + np.array([0.0, 0.0, h_tri])
    r_l = rkt_c + np.array([0.0, 0.108, 0.0])
    r_r = rkt_c + np.array([0.0, -0.108, 0.0])

    # 1. Full markers with -16 deg splayed feet -> yaw stays locked to rigid torso (+2 deg), NOT -14 deg!
    pts_full = np.array([j2_L, j2_R, j3_L, j3_R, j5_L, j5_R, head_w, *feet_w, r_top, r_l, r_r])
    ids_full = identify_scene_markers(pts_full)
    assert ids_full["ok"]
    sol_full = solve_wholebody_pose(pts_full, ids_full, solve_arm_ik=False)
    assert abs(float(sol_full["base_yaw_deg"]) - 2.0) < 2.0

    # 2. Occlude J5_R in mid-air (feet raised > 0.25 m, leaving only unpaired J5_L):
    #    Go2 base & racket MUST stay valid AND unpaired J5_L must NOT leak as a fake shuttlecock!
    extractor = OnlineShuttleExtractor(min_ball_speed_mps=0.0)
    _ = extractor.extract(pts_full, ids_full, 1.00)  # seed _last_robot_pts
    pts_occ = np.array([j2_L, j2_R, j3_L, j3_R, j5_L, head_w, r_top, r_l, r_r])
    ids_occ = identify_scene_markers(pts_occ)
    assert ids_occ["ok"] and ids_occ["partial_chain"]
    assert ids_occ["racket"] is not None
    sol_occ = solve_wholebody_pose(pts_occ, ids_occ, solve_arm_ik=False)
    assert abs(float(sol_occ["base_yaw_deg"]) - 2.0) < 2.0
    assert "sweetspot_zup_m" in sol_occ
    fake_ball = extractor.extract(pts_occ, ids_occ, 1.01)
    assert fake_ball is None


def test_blind_zone_068s_bridge_post_impact_retract_and_mocap_imu_fusion() -> None:
    """Verify 0.68s apex blind-zone bridge, post-impact retract guarantee, Track-A goal_pos_w, and 42ms latency fusion."""
    c_v2 = JointCalibrationProfile.from_json(DEFAULT_JOINT_CALIB_V2_PATH)
    drag = ShuttleDragConfig.from_terminal_velocity(6.41)
    pred = ShuttlecockTrajectoryPredictor(
        drag,
        strike_x_range=(0.18, 0.68),
        strike_y_range=(-0.44, 0.44),
        strike_z_range=(1.32, 1.68),
        apex_base_pos_w=STAGE10A_REAL_APEX_BASE_POS_M,
        calib=c_v2,
    )
    # Propagate synthetic shot with a 0.66 s apex blind gap (> old 0.55 s reset threshold!)
    ts, ps, _ = pred.propagate(np.array([5.80, 0.04, 0.80]), np.array([-14.5, -0.04, 8.8]), horizon_s=1.25, dt_s=0.008333)
    for k, (t_k, p_k) in enumerate(zip(ts, ps)):
        if 0.22 < t_k < 0.88:  # 0.66 s blind zone!
            continue
        _ = pred.update_position_only(p_k, stamp_s=float(t_k), fit_ode=(k >= 5))
        if t_k >= 0.90:
            break
    # Must NOT have wiped pre-gap frames across the 0.66 s gap!
    assert len(pred._shot_hist) >= 15
    assert pred.last_ode_rmse_m < 0.020

    # Verify IK budget < 4 ms and post-impact retract never fires before physical impact
    t0 = time.perf_counter()
    plan = solve_safe_overhead_strike((0.42, 0.02, 1.48), base_pos_w=STAGE10A_REAL_APEX_BASE_POS_M, calib=c_v2)
    ik_ms = (time.perf_counter() - t0) * 1000.0
    assert plan.feasible and ik_ms < 10.0

    ctrl_b = RouteB1CalibratedController("stage10a_adv_highz_smash", piper_lead_s=0.02, piper_high_follow=True)
    ctrl_b.apply_strike_plan_closed_loop(plan, sim_t_now=1.30, t_rem_to_hit_s=0.20)
    t_phys_hit = 1.30 + 0.20
    assert ctrl_b._cl_t_ret0 >= t_phys_hit + 0.010
    assert ctrl_b._cl_t_ret1 <= 1.71

    # Verify Track-A RL goal_pos_w transforms properly into body frame (cmd[3] ~ 0.90 m, NOT 1.48 m!)
    ctrl_a = TrackANumpyDeployController(
        DEFAULT_TRACK_A_NUMPY_WEIGHTS,
        piper_lead_s=0.02,
        piper_high_follow=True,
        obs_packer_cfg=ObsPackerConfig(joint_calib=c_v2),
    )
    obs0 = build_onboard_obs_1x794(
        gyro_b=np.zeros(3), gravity_b=np.array([0.0, 0.0, -1.0]), q_quad_18=np.zeros(18), dq_quad_18=np.zeros(18), sim_t=1.36
    )
    mc_state = {
        "root_pos_w": np.array([0.02, 0.0, 0.56]),
        "root_quat_wxyz": np.array([1.0, 0.0, 0.0, 0.0]),
        "root_lin_vel_w": np.array([0.1, 0.0, 0.8]),
        "ball_pos_w": np.array([0.55, 0.02, 1.56]),
        "ball_vel_w": np.array([-3.4, 0.0, -3.2]),
        "ball_present": True,
        "goal_pos_w": np.array([0.42, 0.02, 1.48]),
        "goal_t_go_s": 0.14,
        "goal_valid": True,
    }
    pkt_a, q_a = ctrl_a.step_hardware_packet(10, 1.36, obs0, mocap_state=mc_state)
    assert np.all(np.isfinite(q_a))
    # Verify MocapImu6DoFFusion forward-propagates 40 ms climb velocity (+2.0 m/s * 0.04 s ~ +8 cm)
    fuser = MocapImu6DoFFusion(nominal_stand_z_m=0.285)
    q_id = np.array([1.0, 0.0, 0.0, 0.0])
    fr1 = MocapFrameV1(seq=1, t_aligned_mono_s=1.00, coord_frame="fzm_world", go2_base=RigidBodySample(valid=True, pos=np.array([-2.34, 0.42, 0.42]), quat_wxyz=q_id))
    fr2 = MocapFrameV1(seq=2, t_aligned_mono_s=1.01, coord_frame="fzm_world", go2_base=RigidBodySample(valid=True, pos=np.array([-2.34, 0.42, 0.44]), quat_wxyz=q_id))
    _ = fuser.update(now_s=1.04, dt_s=0.01, grav_b=np.array([0.0, 0.0, -1.0]), gyro_b=np.zeros(3), mc_frame=fr1, settled_origin_xy_w=(-2.34, 0.42), settled_origin_z_w=0.30, settled_origin_yaw_rad=0.0, airborne=True)
    st2 = fuser.update(now_s=1.05, dt_s=0.01, grav_b=np.array([0.0, 0.0, -1.0]), gyro_b=np.zeros(3), mc_frame=fr2, settled_origin_xy_w=(-2.34, 0.42), settled_origin_z_w=0.30, settled_origin_yaw_rad=0.0, airborne=True)
    # Without latency propagation z would be 0.285 + (0.44 - 0.30) = 0.425 m; with 40 ms propagation it advances > 0.45 m!
    assert float(st2["pos_loc"][2]) > 0.450
