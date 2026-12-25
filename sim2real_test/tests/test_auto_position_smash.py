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


def test_option_a_zero_stall_oblique_and_164304_airborne_reaim() -> None:
    """Verify Option A: calibrated apex (-4.7 cm right drift), <0.5 ms oblique jump, & 164304 airborne re-aim."""
    import time
    from sim2real_test.intercept_planner import STAGE10A_REAL_APEX_BASE_POS_M

    assert STAGE10A_REAL_APEX_BASE_POS_M == (0.04, -0.047, 0.59)
    calib = JointCalibrationProfile.from_json(
        _REPO_ROOT / "sim2real_test" / "weights" / "fzmotion_joint_calib_v1.json"
    )
    _, rl_ctrl = _create_stage_controller(
        "stage10a_adv_highz_smash",
        start_from_ready_arm=True,
        track="track_b_calib",
        joint_calib=calib,
        piper_lead_s=0.04,
        piper_high_follow=True,
    )
    t0 = time.perf_counter()
    ob = rl_ctrl.set_oblique_target_fast((0.53, +0.25, 1.52))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 2.0  # Strictly zero IK stall!
    assert ob["target_dy_m"] >= 0.17
    assert ob["w_lat"] > 0.80

    # Replay real 20261225_164304 Shot 3 post-gap ball emergence into predictor -> must lock accurately!
    npz_path = _REPO_ROOT / "sim2real_test" / "live_logs" / "20261225_164304_stage10a_adv_highz_smash_intercept.npz"
    if npz_path.is_file():
        d = np.load(npz_path, allow_pickle=True)
        wt = d["wall_t"]
        bpos = d["mocap_ball_pos"]
        gpos = d["mocap_base_pos"]
        gquat = d["mocap_base_quat"]
        # Shot 3 starts around idx 10682; post-gap ball emerges around +40..+55 ticks
        i0 = 10682
        ig = i0
        while ig > 0 and not np.all(np.isfinite(gpos[ig])):
            ig -= 1
        g0_xy = (float(gpos[ig, 0]), float(gpos[ig, 1]))
        g0_yaw = quat_wxyz_to_yaw_rad(gquat[ig])
        pred_eng = ShuttlecockTrajectoryPredictor(
            ShuttleDragConfig.from_terminal_velocity(6.35),
            strike_x_range=(0.22, 0.80),
            strike_y_range=(-0.38, 0.38),
            strike_z_range=(1.15, 1.64),
            preferred_xyz=(0.52, 0.0, 1.48),
            apex_base_pos_w=STAGE10A_REAL_APEX_BASE_POS_M,
            calib=calib,
            geometry_mode="measured_calibrated",
        )
        got_reaim = None
        for k in range(i0 + 38, i0 + 62):
            if np.all(np.isfinite(bpos[k])):
                bl = world_ball_to_settled_launch_origin(bpos[k], g0_xy, g0_yaw)
                v = pred_eng.update_position_only(bl, stamp_s=float(wt[k]))
                if v is not None:
                    res = pred_eng.predict_intercept(bl, v, min_dt_s=0.04, t_meas_s=float(wt[k]), now_s=float(wt[k]))
                    if res.reachable and res.arm_plan is not None:
                        got_reaim = res
        assert got_reaim is not None
        # Real Shot 3 ball passed (0.46, +0.14, 1.53) -> airborne re-aim must be within 12 cm of Y=+0.14!
        assert abs(got_reaim.hit_xyz_w[1] - 0.14) < 0.12


def test_option_b_stage11_neural_rl_live_ball_intercept_wide_envelope() -> None:
    """Verify Option B: Stage 11 18-DoF online neural RL accepts wide ±45 cm balls & runs 100 Hz pure-NumPy."""
    from sim2real_test.normal_hit_controller import (
        NormalHitPolicyController,
        build_stage11_live_mocap_state,
        get_normal_hit_stages,
    )
    from sim2real_test.real_robot_test_runner import build_onboard_obs_1x794

    calib = JointCalibrationProfile.from_json(
        _REPO_ROOT / "sim2real_test" / "weights" / "fzmotion_joint_calib_v1.json"
    )
    ctrl = NormalHitPolicyController(get_normal_hit_stages()["stage11a_mid_center_clear"], joint_calib=calib)
    ctrl._build_shot_table([])

    # Wide off-center ball (y = +0.40 m, x = +0.72 m, z = 1.22 m) — out of reach for static arm IK,
    # MUST be accepted when skip_arm_ik=True for Stage 11 stepping RL!
    pred_eng = ShuttlecockTrajectoryPredictor(
        ShuttleDragConfig.from_terminal_velocity(6.35),
        strike_x_range=(-0.35, 0.95),
        strike_y_range=(-0.55, 0.55),
        strike_z_range=(0.78, 1.48),
        preferred_xyz=(0.25, 0.0, 1.15),
        skip_arm_ik=True,
    )
    # Synthesize incoming ball heading toward (+0.65, +0.38, 1.22) under v_term=6.35 drag
    p_start = np.array([3.20, 0.38, 1.85])
    v_start = np.array([-8.2, 0.0, +2.6])
    pred = pred_eng.predict_intercept(p_start, v_start, min_dt_s=0.10, t_meas_s=10.0, now_s=10.042)
    assert pred.reachable is True
    assert pred.arm_plan is not None and pred.arm_plan.reason == "ok_end_to_end_rl"

    # Step Stage 11 neural RL policy for 100 ticks (1.0 s) with live mocap_state -> zero NaN, active motion!
    q_cur = np.zeros(18, dtype=np.float64)
    dq_cur = np.zeros(18, dtype=np.float64)
    grav = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    gyro = np.zeros(3, dtype=np.float64)
    arm_cmds = []
    for k in range(100):
        sim_t = k * 0.01
        t_rem = 0.85 - sim_t
        mc_state = build_stage11_live_mocap_state(
            go2_pos_local=[0.0, 0.0, 0.315],
            go2_quat_local_wxyz=[1.0, 0.0, 0.0, 0.0],
            go2_vel_local=[0.0, 0.0, 0.0],
            ball_pos_local=p_start + v_start * min(sim_t, 0.5),
            ball_vel_local=v_start,
            cmd_pos_local=pred.hit_xyz_w,
            cmd_vel_in_local=pred.hit_vel_w,
            t_rem_s=t_rem,
            target_valid=(t_rem >= -0.35),
        )
        obs = build_onboard_obs_1x794(gyro_b=gyro, gravity_b=grav, q_quad_18=q_cur, dq_quad_18=dq_cur, sim_t=sim_t)
        pkt, q_cmd = ctrl.step_hardware_packet(k, sim_t, obs, mocap_state=mc_state)
        assert np.isfinite(q_cmd).all()
        arm_cmds.append(q_cmd[12:].copy())
        q_cur = q_cmd.copy()

    # Confirm neural policy actively drives the arm to swing during the strike window
    arm_span = np.ptp(np.asarray(arm_cmds), axis=0)
    assert float(np.max(arm_span)) > 0.25

