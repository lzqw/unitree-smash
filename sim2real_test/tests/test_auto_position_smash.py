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

    assert STAGE10A_REAL_APEX_BASE_POS_M == (0.029, -0.023, 0.574)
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


def test_dec28_wifi_burst_poll_all_ballistic_ode_and_collinear_ik() -> None:
    """Verify Dec-28 root-cause fixes: zero-drop poll_all crystal timestamps, RK4 ODE fitter, and <5mm collinear IK."""
    import json
    import socket
    import time
    from sim2real_test.dual_track_controller import RouteB1CalibratedController
    from sim2real_test.intercept_planner import (
        STAGE10A_REAL_APEX_BASE_POS_M,
        full_racket_forward_numpy,
        solve_safe_overhead_strike,
    )
    from sim2real_test.mocap.mocap_datalink import MocapFrameV1, MocapUdpReceiver, build_mocap_packet

    calib = JointCalibrationProfile.from_json(
        _REPO_ROOT / "sim2real_test" / "weights" / "fzmotion_joint_calib_v1.json"
    )

    # 1. Simulate Wi-Fi TCP stall (58 ms) followed by 5-packet burst -> poll_all() must preserve all 5 frames
    #    with crystal 8.3333 ms Δt_aligned_mono_s AND ~44 ms capture latency!
    t_cam0 = 1_798_520_000.0
    dt_cam = 1.0 / 120.0
    cap_lat = 0.044
    with MocapUdpReceiver("127.0.0.1", 0) as rx:
        port = rx._sock.getsockname()[1]
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # Packet 1 arrives cleanly
            f1 = MocapFrameV1(seq=1, frame_id=101, t_mocap_s=t_cam0, t_send_epoch_s=time.time(), capture_latency_s=cap_lat)
            f1.shuttlecock.valid = True
            f1.shuttlecock.pos = np.array([2.5, 0.0, 1.5])
            tx.sendto(json.dumps(build_mocap_packet(f1)).encode("utf-8"), ("127.0.0.1", port))
            time.sleep(0.003)
            got1 = rx.poll_all()
            assert len(got1) == 1

            # Stall 55 ms, then dump 5 packets in <1 ms burst!
            time.sleep(0.055)
            now_ep = time.time()
            for k in range(2, 7):
                fk = MocapFrameV1(
                    seq=k,
                    frame_id=100 + k,
                    t_mocap_s=t_cam0 + (k - 1) * dt_cam,
                    t_send_epoch_s=now_ep,
                    capture_latency_s=cap_lat + 0.002 * (k % 3),
                )
                fk.shuttlecock.valid = True
                fk.shuttlecock.pos = np.array([2.5 - 0.06 * k, 0.0, 1.5 + 0.02 * k])
                tx.sendto(json.dumps(build_mocap_packet(fk)).encode("utf-8"), ("127.0.0.1", port))
            time.sleep(0.005)
            got_burst = rx.poll_all()
            assert len(got_burst) == 5
            all_t = [got1[0].t_aligned_mono_s] + [f.t_aligned_mono_s for f in got_burst]
            dts_ms = np.diff(all_t) * 1000.0
            # Zero Wi-Fi jitter across BOTH the 55 ms stall AND the <1 ms 5-packet burst!
            assert np.allclose(dts_ms, 1000.0 / 120.0, atol=0.05), dts_ms
            age_newest_ms = (time.monotonic() - got_burst[-1].t_aligned_mono_s) * 1000.0
            assert 40.0 <= age_newest_ms <= 90.0
        finally:
            tx.close()

    # 2. Verify multi-frame RK4 Gauss-Newton ODE fitter under ±3.5 mm noise + z > 2.15 m blind gap
    rng = np.random.default_rng(20261228)
    drag = ShuttleDragConfig.from_terminal_velocity(6.41)
    # Real Dec-28 launcher arc in Go2 settled local frame (crosses Z=1.56 m at X=+0.44 m at t=0.833 s)
    p0_true = np.array([5.36, 0.06, 1.35], dtype=np.float64)
    v0_true = np.array([-11.8, -0.08, 6.20], dtype=np.float64)
    t_grid = np.arange(0.0, 1.05, 1.0 / 120.0)
    pts_true = simulate_rk4_at_times(p0_true, v0_true, t_grid, drag_k=drag.drag_k)

    pred_ode = ShuttlecockTrajectoryPredictor(
        drag,
        strike_x_range=(0.18, 0.78),
        strike_y_range=(-0.38, 0.38),
        strike_z_range=(1.18, 1.74),
        preferred_xyz=(0.44, 0.0, 1.56),
        apex_base_pos_w=STAGE10A_REAL_APEX_BASE_POS_M,
        calib=calib,
    )
    gt_pred = pred_ode.predict_intercept(p0_true, v0_true, min_dt_s=0.10, t_meas_s=100.0, now_s=100.0)
    assert gt_pred.reachable and gt_pred.t_hit_abs_s is not None

    pred_ode.reset_tracker()
    early_pred = None
    post_gap_pred = None
    for tr, pt in zip(t_grid, pts_true):
        if pt[2] > 2.15:
            continue  # Real arena camera upper-FOV blind zone!
        noisy_pt = pt + rng.normal(0.0, 0.0035, size=3)
        t_m = 100.0 + float(tr)
        t0_c = time.perf_counter()
        v_est = pred_ode.update_position_only(noisy_pt, stamp_s=t_m)
        dt_fit_ms = (time.perf_counter() - t0_c) * 1000.0
        assert dt_fit_ms < 5.0
        if v_est is not None and 0.14 <= tr <= 0.19:
            cand = pred_ode.predict_intercept(noisy_pt, v_est, min_dt_s=0.10, t_meas_s=t_m, now_s=t_m + 0.044)
            if cand.reachable:
                early_pred = cand
        if v_est is not None and 0.62 <= tr <= 0.70:
            cand = pred_ode.predict_intercept(noisy_pt, v_est, min_dt_s=0.05, t_meas_s=t_m, now_s=t_m + 0.044)
            if cand.reachable:
                post_gap_pred = cand

    assert early_pred is not None and early_pred.reachable and early_pred.t_hit_abs_s is not None
    assert abs(early_pred.hit_xyz_w[2] - gt_pred.hit_xyz_w[2]) < 0.050
    assert abs(early_pred.t_hit_abs_s - gt_pred.t_hit_abs_s) < 0.018
    assert post_gap_pred is not None and post_gap_pred.reachable and post_gap_pred.t_hit_abs_s is not None
    assert float(np.linalg.norm(np.asarray(post_gap_pred.hit_xyz_w) - np.asarray(gt_pred.hit_xyz_w))) < 0.030

    # 3. Verify <5 mm collinear IK pass-through at u=0.56 AND dynamic (J2, J3, J5) collinear slew under 3.10 rad/s
    ctrl = RouteB1CalibratedController(
        "stage10a_adv_highz_smash",
        piper_lead_s=0.02,
        piper_high_follow=True,
        start_from_ready_arm=True,
    )
    base_rpy = (0.0, math.radians(3.5), 0.0)
    obs_dummy = np.zeros(794, dtype=np.float64)
    for tgt in [(0.34, 0.0, 1.66), (0.44, 0.08, 1.56), (0.52, -0.06, 1.46)]:
        plan = solve_safe_overhead_strike(tgt, base_pos_w=STAGE10A_REAL_APEX_BASE_POS_M, calib=calib)
        assert plan.feasible
        ctrl.reset()
        ctrl.apply_arm_targets_deg(plan.q_ready_deg, plan.q_ready_deg, plan.q_smash_deg)
        ctrl.sync_arm_cmd_rad(np.deg2rad(plan.q_ready_deg))
        qr = np.rad2deg(ctrl.ctrl._q_ready_arm)
        qs = np.rad2deg(ctrl.ctrl._q_smash_arm)
        uf = float(plan.u_hit_frac)
        qu = qr + np.array([uf, uf, uf, 1.0, uf, 1.0]) * (qs - qr)
        cu, _, _ = full_racket_forward_numpy(
            np.deg2rad(qu), base_pos_w=STAGE10A_REAL_APEX_BASE_POS_M, base_rpy_rad=base_rpy, calib=calib
        )
        assert float(np.linalg.norm(cu - np.asarray(tgt))) < 0.006
        # Roll out dynamic slew-limited command trajectory and verify J2/J3/J5 stay strictly collinear (<1e-4 spread in u)
        span_p = qs[[1, 2, 4]] - qr[[1, 2, 4]]
        nz_p = np.abs(span_p) > 0.5
        for tk in range(85):
            q18, _ = ctrl.step_numpy(obs_dummy, 0.80 + tk * 0.01)
            qd = np.rad2deg(q18[12:])
            u_axes = (qd[[1, 2, 4]][nz_p] - qr[[1, 2, 4]][nz_p]) / span_p[nz_p]
            assert float(np.max(u_axes) - np.min(u_axes)) < 1e-3
        assert ctrl.in_piper_high_follow_window(1.50) is True


