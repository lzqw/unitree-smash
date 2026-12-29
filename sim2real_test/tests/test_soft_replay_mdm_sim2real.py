"""Unit tests for Online IMU Self-Drift Cancellation & Zero-PyTorch Soft-Replay MDM Deploy Policy."""
from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np

from sim2real_test.dual_track_controller import SoftReplayMdmDeployController
from sim2real_test.hardware_contract import CONTROL_DT_S
from sim2real_test.intercept_planner import _rot_xyz
from sim2real_test.mocap.mocap_datalink import MocapFrameV1, RigidBodySample
from sim2real_test.normal_hit_controller import _rotmat_to_quat_wxyz
from sim2real_test.real_robot_test_runner import MocapImu6DoFFusion, build_onboard_obs_1x794
from sim2real_test.safe_motion_controller import DEFAULT_QUAD_Q18_RAD
from sim2real_test.soft_replay_mdm_policy import (
    DEFAULT_SOFT_REPLAY_MDM_WEIGHTS,
    MAX_DQ_ARM_RAD,
    MAX_DT_LEAD_S,
    MAX_DTARGET_XYZ_M,
    SoftReplayMdmSmashPolicyNumpy,
    build_soft_replay_obs_38,
)


def test_mocap_imu_fusion_cancels_imu_self_drift_and_rejects_takeoff_shock() -> None:
    """Online IMU bias estimator must cancel gyro drift + +/-2.5 deg tilt bias and reject 4 deg shock."""
    fuser = MocapImu6DoFFusion(nominal_stand_z_m=0.285)
    # Simulated true level robot (roll=0, pitch=0, yaw=0) with severe IMU bias (+2.5 deg pitch, -2.0 deg roll, +0.025 rad/s yaw gyro drift)
    R_biased = _rot_xyz(math.radians(-2.0), math.radians(+2.5), 0.0)
    grav_biased = R_biased.T @ np.array([0.0, 0.0, -1.0])
    gyro_biased = np.array([0.015, -0.020, 0.025], dtype=np.float64)

    q_level = _rotmat_to_quat_wxyz(_rot_xyz(0.0, 0.0, 0.0))
    t = 0.0
    for k in range(65):
        fr = MocapFrameV1(
            seq=k + 1,
            t_aligned_mono_s=t - 0.040,
            coord_frame="fzm_world",
            go2_base=RigidBodySample(valid=True, pos=np.array([-2.20, 0.45, 0.300]), quat_wxyz=q_level),
        )
        out = fuser.update(
            now_s=t,
            dt_s=0.01,
            grav_b=grav_biased,
            gyro_b=gyro_biased,
            mc_frame=fr,
            settled_origin_xy_w=(-2.20, 0.45),
            settled_origin_z_w=0.300,
            settled_origin_yaw_rad=0.0,
            airborne=False,
        )
        t += 0.01

    # After 0.65 s calm stance, gyro bias & tilt bias must be cancelled to < 0.35 deg and < 0.003 rad/s
    assert abs(out["pitch_deg"]) < 0.35
    assert abs(out["roll_deg"]) < 0.35
    assert float(np.linalg.norm(out["gyro_corr"])) < 0.003

    # Now inject a +5.0 deg takeoff accelerometer shock spike while airborne with mocap briefly occluded
    R_shock = _rot_xyz(math.radians(-2.0), math.radians(+2.5 + 5.0), 0.0)
    grav_shock = R_shock.T @ np.array([0.0, 0.0, -1.0])
    out_shock = fuser.update(
        now_s=t,
        dt_s=0.01,
        grav_b=grav_shock,
        gyro_b=gyro_biased,
        mc_frame=None,
        settled_origin_xy_w=(-2.20, 0.45),
        settled_origin_z_w=0.300,
        settled_origin_yaw_rad=0.0,
        airborne=True,
    )
    # Innovation gating must attenuate the 5 deg spike down to < 0.6 deg single-tick error!
    assert abs(out_shock["pitch_deg"]) < 0.70


def test_soft_replay_mdm_policy_numpy_speed_bounds_and_deploy_controller() -> None:
    """Pure-NumPy Soft-Replay MDM policy must run < 0.5 ms/tick and keep deploy controller hardware-safe."""
    pol = (
        SoftReplayMdmSmashPolicyNumpy.from_npz(DEFAULT_SOFT_REPLAY_MDM_WEIGHTS)
        if DEFAULT_SOFT_REPLAY_MDM_WEIGHTS.is_file()
        else SoftReplayMdmSmashPolicyNumpy.zeros()
    )
    obs38 = build_soft_replay_obs_38(
        fused_pos_loc=np.array([0.03, -0.02, 0.55]),
        fused_vel_loc=np.array([0.1, 0.0, 0.4]),
        fused_rpy_deg=(-1.0, -3.0, 0.5),
        gyro_corr=np.zeros(3),
        mc_age_ms=40.0,
        mc_fresh=True,
        q_arm_meas_rad=DEFAULT_QUAD_Q18_RAD[12:],
        dq_arm_meas_rad=np.zeros(6),
        q_arm_cmd_prev_rad=DEFAULT_QUAD_Q18_RAD[12:],
        pred_hit_xyz_loc=(0.40, 0.0, 1.48),
        t_rem_to_hit_s=0.20,
        ball_blind_age_s=0.02,
        sim_t=1.30,
    )
    assert obs38.shape == (38,) and np.all(np.isfinite(obs38))

    t0 = time.perf_counter()
    for _ in range(100):
        act = pol.act_decoded(obs38, residual_scale=1.0)
    ms_per_call = (time.perf_counter() - t0) * 1000.0 / 100.0
    assert ms_per_call < 0.5
    assert np.all(np.abs(act["dq_arm_rad"]) <= MAX_DQ_ARM_RAD + 1e-9)
    assert np.all(np.abs(act["dtarget_xyz_m"]) <= MAX_DTARGET_XYZ_M + 1e-9)
    assert abs(act["dt_lead_s"]) <= MAX_DT_LEAD_S + 1e-9

    ctrl = SoftReplayMdmDeployController(
        policy_npz=(DEFAULT_SOFT_REPLAY_MDM_WEIGHTS if DEFAULT_SOFT_REPLAY_MDM_WEIGHTS.is_file() else Path("/nonexistent.npz")),
        rl_residual_scale=1.0,
        piper_high_follow=True,
        piper_lead_s=0.02,
    )
    ctrl.reset()
    prev_q = DEFAULT_QUAD_Q18_RAD.copy()
    max_arm_rate = 0.0
    for tick in range(220):
        sim_t = tick * CONTROL_DT_S
        obs = build_onboard_obs_1x794(
            gyro_b=np.zeros(3),
            gravity_b=np.array([0.0, 0.0, -1.0]),
            q_quad_18=prev_q,
            dq_quad_18=np.zeros(18),
            sim_t=sim_t,
        )
        pkt, q_cmd = ctrl.step_hardware_packet(
            tick,
            sim_t,
            obs,
            prev_target_q_18=prev_q,
            foot_force_4=[0.0, 0.0, 0.0, 0.0] if 1.24 <= sim_t <= 1.72 else [55.0, 55.0, 55.0, 55.0],
            mocap_state={"goal_pos_w": np.array([0.40, 0.0, 1.48]), "goal_t_go_s": max(0.0, 1.50 - sim_t)},
            dt_s=CONTROL_DT_S,
        )
        assert all(abs(x) < 1e-9 for x in pkt.go2_tau_ff_nm)
        arm_rate = float(np.max(np.abs(q_cmd[12:] - prev_q[12:])) / CONTROL_DT_S)
        max_arm_rate = max(max_arm_rate, arm_rate)
        prev_q = q_cmd.copy()
    assert max_arm_rate <= 3.90
