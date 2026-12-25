"""End-to-end tests for closed-loop mocap auto-positioning + RL jump-smash integration."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from sim2real_test.auto_position_smash import (
    MocapAutoPosConfig,
    MocapClosedLoopWalkSupervisor,
    load_ball_intercept_target_from_report,
    quat_wxyz_to_yaw_rad,
    world_ball_to_settled_launch_origin,
)
from sim2real_test.calibrated_kinematics import JointCalibrationProfile
from sim2real_test.dual_track_controller import LowDimRealCalibConfig
from sim2real_test.intercept_planner import (
    InterceptTriggerScheduler,
    ShuttleDragConfig,
    ShuttlecockTrajectoryPredictor,
)
from sim2real_test.mocap.launcher_angle_calibrator import simulate_rk4_at_times
from sim2real_test.real_robot_test_runner import _create_stage_controller, run_dry_run

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_real_round2_ball_report_extracts_plan_a_target() -> None:
    rep_path = _REPO_ROOT / "sim2real_test" / "live_logs" / "launcher_calib" / "round2_verify_report.json"
    spec = load_ball_intercept_target_from_report(rep_path)
    # Field notes: (-2.06, +0.13) stepped back 6 cm along -facing -> (-2.12, +0.127)
    assert abs(spec.target_go2_xy_w[0] - (-2.12)) < 0.02
    assert abs(spec.target_go2_xy_w[1] - 0.13) < 0.02
    assert abs(spec.target_go2_yaw_deg - 3.1) < 0.2
    assert abs(spec.drag_vterm_mps - 7.75) < 0.05


def test_mocap_closed_loop_walk_supervisor_converges_and_guards_dropouts() -> None:
    sup = MocapClosedLoopWalkSupervisor(
        target_xy_w=(-2.12, 0.13),
        target_yaw_deg=3.1,
        cfg=MocapAutoPosConfig(max_walk_s=15.0),
    )
    xy = np.array([-1.45, -0.32], dtype=np.float64)
    yaw = math.radians(-18.0)

    # Stale mocap must brake immediately to (0, 0, 0)
    vx0, vy0, wz0, done0 = sup.compute_cmd(now_s=0.0, cur_xy_w=xy, cur_yaw_rad=yaw, mocap_age_s=0.50)
    assert (vx0, vy0, wz0) == (0.0, 0.0, 0.0) and not done0

    # Simulate closed-loop 100 Hz kinematic response until arrival
    dt = 0.01
    t = 0.01
    arrived = False
    for _ in range(1200):
        vx, vy, wz, done = sup.compute_cmd(now_s=t, cur_xy_w=xy, cur_yaw_rad=yaw, mocap_age_s=0.042)
        c, s = math.cos(yaw), math.sin(yaw)
        xy[0] += (c * vx - s * vy) * dt
        xy[1] += (s * vx + c * vy) * dt
        yaw += wz * dt
        t += dt
        if done:
            arrived = sup.arrived
            break

    assert arrived is True
    assert sup.last_xy_err_m <= sup.cfg.xy_tol_m
    assert sup.last_yaw_err_deg <= sup.cfg.yaw_tol_deg

    # Post-jump -0.25 m drift must trigger auto-reposition
    drifted_xy = xy - np.array([0.25, 0.0])
    assert sup.needs_reposition(drifted_xy, yaw) is True
    assert sup.needs_reposition(xy + np.array([0.04, 0.02]), yaw) is False


def test_end_to_end_round2_world_ball_to_settled_origin_and_stage10a_rl_smash() -> None:
    """Full end-to-end replay: load round2 report -> settled Go2 origin -> FOV blind-gap -> Stage 10A RL smash."""
    rep_path = _REPO_ROOT / "sim2real_test" / "live_logs" / "launcher_calib" / "round2_verify_report.json"
    spec = load_ball_intercept_target_from_report(rep_path)
    calib = JointCalibrationProfile.from_json(
        _REPO_ROOT / "sim2real_test" / "weights" / "fzmotion_joint_calib_v1.json"
    )

    # Verify quaternion yaw helper roundtrip
    yaw_rad = math.radians(spec.target_go2_yaw_deg)
    q_wxyz = np.array([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)])
    assert abs(quat_wxyz_to_yaw_rad(q_wxyz) - yaw_rad) < 1e-9

    # Replay exact Round 2 Shot #2 in fzm_world!
    p0_w = np.array([3.92, 0.444, 1.04], dtype=np.float64)
    v0_spd = 12.541
    pitch = math.radians(34.28)
    yaw_shot = math.radians(-176.99)
    v0_w = np.array(
        [
            v0_spd * math.cos(pitch) * math.cos(yaw_shot),
            v0_spd * math.cos(pitch) * math.sin(yaw_shot),
            v0_spd * math.sin(pitch),
        ],
        dtype=np.float64,
    )
    drag = ShuttleDragConfig.from_terminal_velocity(spec.drag_vterm_mps)
    t_rel = np.arange(0.0, 1.25, 1.0 / 120.0)
    pts_w = simulate_rk4_at_times(p0_w, v0_w, t_rel, drag_k=drag.drag_k)

    predictor = ShuttlecockTrajectoryPredictor(
        drag, calib=calib, geometry_mode="measured_calibrated", max_ball_age_ms=90.0
    )
    scheduler = InterceptTriggerScheduler(
        lead_time_s=0.52,
        predictor=predictor,
        max_ball_age_ms=90.0,
        calib=calib,
        geometry_mode="measured_calibrated",
    )

    settled_xy = spec.target_go2_xy_w
    settled_yaw = math.radians(spec.target_go2_yaw_deg)
    t0_mono = 50.0
    cap_lat = 0.04203
    launched = False
    for tr, pw in zip(t_rel, pts_w):
        now_s = t0_mono + float(tr) + cap_lat
        # Simulate real 2026-12-24 FZMotion FOV upper cutoff at z = 2.15 m
        if pw[2] <= 2.15:
            p_local = world_ball_to_settled_launch_origin(pw, settled_xy, settled_yaw)
            scheduler.handle_ball_state(
                now_s,
                pos_xyz=p_local,
                vel_xyz=None,
                stamp_s=now_s,
                capture_latency_s=cap_lat,
            )
        if scheduler.poll_launch(now_s):
            launched = True
            break

    assert launched is True
    assert scheduler.state.arm_plan is not None and scheduler.state.arm_plan.feasible

    # Feed predicted target into Stage 10A RL Jump-Smash + LowDimRealCalibConfig fine-tuning via exact runner factory
    _, rl_ctrl = _create_stage_controller(
        "stage10a_adv_highz_smash",
        start_from_ready_arm=True,
        track="track_b_calib",
        calib_cfg=LowDimRealCalibConfig(dt_swing_s=0.010, dx_hit_m=0.005),
        joint_calib=calib,
        piper_lead_s=0.11,
        piper_high_follow=True,
    )
    res_plan = rl_ctrl.apply_target_3d(scheduler.state.arm_plan.target_xyz_w, update_oblique=True)
    assert res_plan["feasible"] is True

    # Step through dry-run of Stage 10A + track_b_calib to confirm 100 Hz real-time budget & safety
    summary = run_dry_run(
        "stage10a_adv_highz_smash",
        duration_s=3.5,
        track="track_b_calib",
        calib_cfg=LowDimRealCalibConfig(dt_swing_s=0.010, dx_hit_m=0.005),
        joint_calib=calib,
        piper_lead_s=0.11,
        piper_high_follow=True,
    )
    assert summary["safety_guard_tripped"] is False
    assert summary["loop_latency_ms"]["realtime_100hz_ok"] is True
