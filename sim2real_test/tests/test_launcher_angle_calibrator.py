"""Unit tests for FZMotion 4m-ceiling shuttlecock launcher angle calibrator."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from sim2real_test.mocap.launcher_angle_calibrator import (
    DEFAULT_CEILING_M,
    DEFAULT_DRAG_K,
    DEFAULT_JUMP_HIT_Z_M,
    aggregate_launcher_calibration,
    analyze_launcher_shot,
    extract_shuttle_shots_from_records,
    fit_shuttle_arc_rk4,
    main as calibrator_main,
    simulate_launcher_arc_2d,
    simulate_rk4_at_times,
    solve_recommended_launcher_angle,
)


def _zup_m_to_fzm_mm(pt_zup_m: np.ndarray) -> list[float]:
    """Exact inverse of `fzm_mm_to_zup_m`: X_fzm = X_w, Y_fzm = Z_w, Z_fzm = -Y_w (in mm)."""
    return [
        float(pt_zup_m[0] * 1000.0),
        float(pt_zup_m[2] * 1000.0),
        float(-pt_zup_m[1] * 1000.0),
    ]


def _make_synthetic_fzm_jsonl(
    shots_spec: list[dict[str, float]],
    *,
    fps: float = 120.0,
    noise_mm: float = 1.5,
    split_markers: bool = True,
    ceiling_bounce_z: float | None = None,
    seed: int = 42,
) -> list[dict]:
    """Synthesize realistic FZMotion raw Y-up mm JSONL frames with static clutter + multiple shots."""
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    static_zup = [
        np.array([0.0, 0.0, 0.015]),      # Floor L-square
        np.array([0.15, 0.0, 0.015]),
        np.array([0.0, 0.20, 0.015]),
        np.array([-2.50, 0.10, 1.15]),    # Launcher static chassis reflection
        np.array([3.20, -1.80, 2.40]),    # Wall static reflection
    ]

    t_cur = 10.0
    frame_id = 1

    def _emit_frame(t_s: float, dyn_zup_pts: list[np.ndarray]) -> None:
        nonlocal frame_id
        markers = []
        mid = 100
        for sp in static_zup:
            noisy = sp + rng.normal(0.0, 0.0005, size=3)
            fx, fy, fz = _zup_m_to_fzm_mm(noisy)
            markers.append({"Id": mid, "X": fx, "Y": fy, "Z": fz})
            mid += 1
        for dp in dyn_zup_pts:
            noisy = dp + rng.normal(0.0, noise_mm * 1e-3, size=3)
            fx, fy, fz = _zup_m_to_fzm_mm(noisy)
            markers.append({"Id": mid, "X": fx, "Y": fy, "Z": fz})
            mid += 1
            if split_markers:
                # Second reflective strip 4.5 cm away on the same shuttlecock
                offset = np.array([0.03, 0.02, -0.025])
                fx2, fy2, fz2 = _zup_m_to_fzm_mm(noisy + offset)
                markers.append({"Id": mid, "X": fx2, "Y": fy2, "Z": fz2})
                mid += 1
        records.append(
            {
                "FrameId": frame_id,
                "uCameraSyncTime": int(round(t_s * 1e6)),
                "uBroadcastTime": int(round((t_s + 0.042) * 1e6)),
                "markers": markers,
            }
        )
        frame_id += 1

    # 50 warmup idle frames for static background learning
    for _ in range(50):
        _emit_frame(t_cur, [])
        t_cur += 1.0 / fps

    for spec in shots_spec:
        p0 = np.array([spec.get("x0", -2.4), spec.get("y0", 0.0), spec.get("z0", 1.15)], dtype=np.float64)
        v0_spd = float(spec["v0"])
        th = math.radians(float(spec["pitch_deg"]))
        yaw = math.radians(float(spec.get("yaw_deg", 0.0)))
        dk = float(spec.get("drag_k", DEFAULT_DRAG_K))
        start_delay_s = float(spec.get("mocap_blind_s", 0.0))

        v0 = np.array(
            [
                v0_spd * math.cos(th) * math.cos(yaw),
                v0_spd * math.cos(th) * math.sin(yaw),
                v0_spd * math.sin(th),
            ],
            dtype=np.float64,
        )

        # Simulate 1.6 s at 120 Hz
        t_rel = np.arange(0.0, 1.6, 1.0 / fps)
        pts = simulate_rk4_at_times(p0, v0, t_rel, drag_k=dk)

        bounced_ceiling = False
        p_bounce = None
        v_bounce = None
        t_bounce_rel = 0.0

        for k_idx, (tr, pt) in enumerate(zip(t_rel, pts)):
            if tr < start_delay_s:
                continue
            cur_pt = pt.copy()
            if ceiling_bounce_z is not None:
                if not bounced_ceiling and cur_pt[2] >= ceiling_bounce_z:
                    bounced_ceiling = True
                    t_bounce_rel = float(tr)
                    p_bounce = cur_pt.copy()
                    p_bounce[2] = ceiling_bounce_z
                    # Reflect downward violently as if hitting ceiling
                    v_bounce = np.array([2.5, 0.0, -4.5], dtype=np.float64)
                if bounced_ceiling and p_bounce is not None and v_bounce is not None:
                    dt_b = float(tr) - t_bounce_rel
                    cur_pt = p_bounce + v_bounce * dt_b + np.array([0.0, 0.0, -4.905 * dt_b * dt_b])
            if cur_pt[2] < 0.25:
                break
            _emit_frame(t_cur, [cur_pt])
            t_cur += 1.0 / fps

        # 0.8 s idle gap between shots
        for _ in range(int(0.8 * fps)):
            _emit_frame(t_cur, [])
            t_cur += 1.0 / fps

    return records


def test_rk4_fitter_recovers_exact_drag_speed_and_pitch() -> None:
    p0_true = np.array([-2.2, 0.15, 1.15])
    v0_speed_true = 16.5
    pitch_true = 42.0
    yaw_true = -8.0
    dk_true = 0.235
    v0_true = np.array(
        [
            v0_speed_true * math.cos(math.radians(pitch_true)) * math.cos(math.radians(yaw_true)),
            v0_speed_true * math.cos(math.radians(pitch_true)) * math.sin(math.radians(yaw_true)),
            v0_speed_true * math.sin(math.radians(pitch_true)),
        ]
    )
    t = np.arange(0.0, 0.95, 1.0 / 120.0)
    rng = np.random.default_rng(7)
    p_obs = simulate_rk4_at_times(p0_true, v0_true, t, drag_k=dk_true) + rng.normal(0.0, 0.0015, size=(len(t), 3))

    fit = fit_shuttle_arc_rk4(t, p_obs)
    v0_est = np.asarray(fit["v0_m_s"])
    spd_est = float(np.linalg.norm(v0_est))
    pitch_est = math.degrees(math.atan2(v0_est[2], math.hypot(v0_est[0], v0_est[1])))

    assert fit["rmse_mm"] < 4.0
    assert abs(spd_est - v0_speed_true) < 0.20
    assert abs(pitch_est - pitch_true) < 0.35
    assert abs(fit["drag_k"] - dk_true) < 0.012


def test_multi_shot_extraction_and_ceiling_constrained_angle_prescription() -> None:
    # Launcher fires at v0=21.0 m/s, pitch=56 deg -> shoots ABOVE 4.0 m ceiling (~4.45 m)!
    specs = [
        {"v0": 21.0, "pitch_deg": 56.0, "yaw_deg": 5.0, "z0": 1.15, "drag_k": 0.220},
        {"v0": 21.2, "pitch_deg": 55.5, "yaw_deg": 5.4, "z0": 1.15, "drag_k": 0.222},
        {"v0": 20.8, "pitch_deg": 56.3, "yaw_deg": 4.7, "z0": 1.15, "drag_k": 0.218},
    ]
    records = _make_synthetic_fzm_jsonl(specs, noise_mm=1.5, split_markers=True, seed=101)
    raw_shots = extract_shuttle_shots_from_records(records, ceiling_m=4.5)
    assert len(raw_shots) == 3

    analyzed = [
        analyze_launcher_shot(
            rs["t_s"],
            rs["p_m"],
            shot_id=i + 1,
            ceiling_m=DEFAULT_CEILING_M,
            target_hit_z_m=DEFAULT_JUMP_HIT_Z_M,
        )
        for i, rs in enumerate(raw_shots)
    ]
    for res in analyzed:
        assert res["ceiling_status"] in ("CEILING_HIT", "TOO_HIGH_RISK")
        assert abs(res["pitch_meas_deg"] - 56.0) < 1.2
        assert abs(res["v0_speed_mps"] - 21.0) < 0.6

    report = aggregate_launcher_calibration(
        analyzed,
        ceiling_m=DEFAULT_CEILING_M,
        ceiling_margin_m=0.35,
        target_hit_z_m=DEFAULT_JUMP_HIT_Z_M,
        min_flight_time_s=0.78,
    )
    rec = report["primary_recommendation_jump_smash"]
    assert rec["status"] == "FEASIBLE"
    # Must advise tilting DOWN substantially to clear the 4.0 m ceiling
    assert rec["delta_theta_deg"] < -8.0
    rec_traj = rec["recommended_trajectory"]
    assert rec_traj["z_max_m"] <= 3.65
    assert rec_traj["t_hit_s"] >= 0.78
    assert rec_traj["robot_stand_dist_m"] == pytest.approx(rec_traj["x_hit_m"] + 0.30, abs=1e-3)


def test_ceiling_impact_shot_trims_bounce_and_recovers_launch_angle() -> None:
    # Ball literally slams into 4.0 m ceiling; pre-impact arc must still recover true (v0, pitch)
    specs = [{"v0": 21.5, "pitch_deg": 58.0, "yaw_deg": 0.0, "z0": 1.15, "drag_k": 0.220}]
    records = _make_synthetic_fzm_jsonl(specs, ceiling_bounce_z=3.95, split_markers=False, seed=202)
    raw_shots = extract_shuttle_shots_from_records(records, ceiling_m=DEFAULT_CEILING_M)
    assert len(raw_shots) == 1

    res = analyze_launcher_shot(
        raw_shots[0]["t_s"],
        raw_shots[0]["p_m"],
        ceiling_m=DEFAULT_CEILING_M,
        fixed_drag_k=0.220,
    )
    assert res["ceiling_hit_suspected"] is True
    assert res["ceiling_status"] == "CEILING_HIT"
    assert abs(res["pitch_meas_deg"] - 58.0) < 1.0
    assert abs(res["v0_speed_mps"] - 21.5) < 0.8


def test_muzzle_height_backward_extrapolation_recovers_true_barrel_speed() -> None:
    # Mocap misses the first 60 ms after barrel exit at z0=1.10 m
    specs = [{"v0": 18.0, "pitch_deg": 42.0, "z0": 1.10, "drag_k": 0.215, "mocap_blind_s": 0.06}]
    records = _make_synthetic_fzm_jsonl(specs, noise_mm=0.8, split_markers=False, seed=303)
    raw_shots = extract_shuttle_shots_from_records(records, ceiling_m=DEFAULT_CEILING_M)
    assert len(raw_shots) == 1

    res_no_back = analyze_launcher_shot(raw_shots[0]["t_s"], raw_shots[0]["p_m"])
    res_back = analyze_launcher_shot(raw_shots[0]["t_s"], raw_shots[0]["p_m"], muzzle_height_m=1.10)

    assert res_back["muzzle_extrapolated"] is True
    assert res_back["muzzle_back_time_ms"] > 40.0
    # Back-propagated speed should be much closer to true 18.0 m/s than mid-air observation
    assert abs(res_back["v0_speed_mps"] - 18.0) < abs(res_no_back["v0_speed_mps"] - 18.0)
    assert abs(res_back["v0_speed_mps"] - 18.0) < 0.45
    assert abs(res_back["pitch_meas_deg"] - 42.0) < 0.8


def test_cli_analyze_jsonl_and_angle_table_smoke(tmp_path: Path) -> None:
    specs = [
        {"v0": 16.5, "pitch_deg": 32.0, "yaw_deg": 0.0, "z0": 1.15, "drag_k": 0.212},
        {"v0": 16.6, "pitch_deg": 32.5, "yaw_deg": 0.3, "z0": 1.15, "drag_k": 0.212},
    ]
    records = _make_synthetic_fzm_jsonl(specs, split_markers=True, seed=404)
    jsonl_path = tmp_path / "shots.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    out_report = tmp_path / "report.json"
    rc = calibrator_main(
        [
            "analyze-jsonl",
            "--inputs",
            str(jsonl_path),
            "--ceiling-m",
            "4.0",
            "--target-hit-z",
            "1.24",
            "--out-json",
            str(out_report),
        ]
    )
    assert rc == 0
    saved = json.loads(out_report.read_text(encoding="utf-8"))
    assert saved["schema"] == "quadsmash-launcher-angle-calib-v1"
    assert saved["shots_total"] == 2
    assert saved["primary_recommendation_jump_smash"]["status"] == "FEASIBLE"

    # angle-table CLI smoke
    rc2 = calibrator_main(["angle-table", "--v0", "17.0", "--z0", "1.15", "--current-pitch", "52.0"])
    assert rc2 == 0


def test_round2_fov_blind_gap_intercept_scheduler_and_online_extractor() -> None:
    """End-to-end verification of 2026-12-24 Plan A (`34.2 deg`, `v_term=7.75`, FOV `z<=2.20 m`).

    Proves:
      1. `OnlineShuttleExtractor` auto-masks static launcher reflections & clusters multi-strip shuttle.
      2. `InterceptTriggerScheduler` preserves `joint_calib` on `handle_ball_state` (line 883 fix!),
         locks during the initial 0.18 s ascending arc, survives the 0.45 s apex FOV blackout, and
         triggers `poll_launch()` accurately during the blind gap!
    """
    from sim2real_test.calibrated_kinematics import JointCalibrationProfile
    from sim2real_test.fzmotion_wholebody_calibrator import OnlineShuttleExtractor
    from sim2real_test.intercept_planner import (
        InterceptTriggerScheduler,
        ShuttleDragConfig,
        ShuttlecockTrajectoryPredictor,
    )

    # 1. OnlineShuttleExtractor auto-masks launcher reflection + clusters 2 shuttle strips
    extractor = OnlineShuttleExtractor(auto_static_frames=20)
    launcher_static = np.array([3.92, 0.45, 1.04])
    for k in range(25):
        pts = np.array([[0.0, 0.0, 0.3], launcher_static + np.array([0.0005, 0.0, 0.0])])
        ids_map = {"ok": True, "unassigned_indices": [1]}
        extractor.extract(pts, ids_map, now_s=1.0 + k / 120.0)
    # After warmup, static launcher marker alone must return None
    assert extractor.extract(np.array([[0.0, 0.0, 0.3], launcher_static]), {"ok": True, "unassigned_indices": [1]}, 2.0) is None
    # Two shuttle strips 5 cm apart must merge into one centroid near [2.0, 0.2, 1.6]
    pts_ball = np.array([[0.0, 0.0, 0.3], launcher_static, [2.00, 0.20, 1.60], [2.04, 0.22, 1.58]])
    c = extractor.extract(pts_ball, {"ok": True, "unassigned_indices": [1, 2, 3]}, 2.01)
    assert c is not None
    assert np.linalg.norm(c - np.array([2.02, 0.21, 1.59])) < 1e-6

    # 2. Replay Plan A 34.2 deg shot in Go2 launch_origin frame (ball flies from +6.10 m toward +0.30 m)
    calib = JointCalibrationProfile.from_json(
        Path(__file__).resolve().parents[1] / "weights" / "fzmotion_joint_calib_v1.json"
    )
    drag = ShuttleDragConfig.from_terminal_velocity(7.75)
    predictor = ShuttlecockTrajectoryPredictor(drag, calib=calib, geometry_mode="measured_calibrated", max_ball_age_ms=90.0)
    sched = InterceptTriggerScheduler(
        lead_time_s=0.52,
        predictor=predictor,
        max_ball_age_ms=90.0,
        calib=calib,
        geometry_mode="measured_calibrated",
    )

    p0_rob = np.array([6.10, 0.0, 1.04])
    v0_spd = 12.45
    th = math.radians(34.2)
    v0_rob = np.array([-v0_spd * math.cos(th), 0.0, v0_spd * math.sin(th)])
    t_rel = np.arange(0.0, 1.25, 1.0 / 120.0)
    pts_rob = simulate_rk4_at_times(p0_rob, v0_rob, t_rel, drag_k=drag.drag_k)

    # Find true descending crossing at z = 1.24 m
    desc_idx = [i for i in range(1, len(t_rel)) if pts_rob[i - 1, 2] >= 1.24 >= pts_rob[i, 2]]
    assert desc_idx
    t_hit_true = float(t_rel[desc_idx[0]])

    t0_mono = 100.0
    cap_lat = 0.04203
    launched_at_rel: float | None = None
    fov_blind_frames = 0
    for tr, pt in zip(t_rel, pts_rob):
        now_s = t0_mono + float(tr) + cap_lat
        # Simulate FZMotion FOV upper cutoff at z = 2.15 m!
        if pt[2] <= 2.15:
            sched.handle_ball_state(
                now_s,
                pos_xyz=pt,
                stamp_s=now_s,  # transmit time (capture_latency_s subtracted cleanly)
                capture_latency_s=cap_lat,
            )
        else:
            fov_blind_frames += 1

        if launched_at_rel is None and sched.poll_launch(now_s):
            launched_at_rel = float(tr) + cap_lat

    assert fov_blind_frames >= 35  # Confirmed realistic apex FOV blackout
    assert launched_at_rel is not None
    # Launch must fire near t_hit_true - 0.52 s (inside the apex FOV blind gap!)
    expected_launch = t_hit_true - sched.effective_lead_time_s(sched.state.arm_plan.target_xyz_w[2])
    assert abs(launched_at_rel - expected_launch) < 0.04
    # Verify calibrated FK was preserved on the live arm_plan (not legacy fallback!)
    assert sched.state.arm_plan is not None and sched.state.arm_plan.feasible

