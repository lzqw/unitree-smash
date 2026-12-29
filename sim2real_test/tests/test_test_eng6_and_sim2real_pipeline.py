"""Comprehensive unit & integration tests for Test Engineering 6A-6E and P0/P1/P2 Sim2Real modules."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

_SIM2REAL_ROOT = Path(__file__).resolve().parents[2]
_LZQW_ROOT = _SIM2REAL_ROOT.parent
if str(_SIM2REAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_SIM2REAL_ROOT))

from sim2real_test.analyze_piper_latency_diag import analyze_piper_latency_run, render_markdown_report
from sim2real_test.dual_track_controller import (
    LowDimRealCalibConfig,
    RouteB1CalibratedController,
    Step28OnlineDeployController,
)
from sim2real_test.intercept_planner import (
    ClockSyncTracker,
    InterceptTriggerScheduler,
    ShuttleDragConfig,
    ShuttlecockTrajectoryPredictor,
)
from sim2real_test.obs_packer import (
    CausalJointVelocityFilter,
    OBSERVATION_SIZE,
    PIPER_ARM_ORIGIN_CALIBRATED_2147_M,
    Sim2RealObsPacker794,
    VelocityFilterConfig,
    racket_fk_and_jacobian_body,
)
from sim2real_test.piper_latency_diag_runner import (
    ARM_SAFE_MAX_RAD,
    ARM_SAFE_MIN_RAD,
    clamp_safe_arm_model_rad,
    main as piper_diag_main,
    query_live_piper_firmware_audit,
    run_piper_latency_diagnostics,
)
from sim2real_test.real_calib_and_registration import (
    LowDimPhysicalCalibrator,
    aggregate_fixed128_aba_report,
    check_stage_a0_gate,
    compute_shot_calibration_cost,
    fit_affine_extension_for_zone_bc,
    register_single_shot_to_fixed128,
    run_dry_run_demo,
)
from sim2real_test.real_robot_test_runner import run_dry_run
from sim2real_test.sim2real_field_diag_runner import (
    run_suite_6b_static,
    run_suite_6c_leg_sysid,
    run_suite_6d_ball_flight_sysid,
    run_suite_6d_contact_sysid,
    verify_takeoff_and_apex_log,
)


# =============================================================================
# 1. Test Eng 6A: PiPER Latency Root-Cause Diagnostics
# =============================================================================
def test_6a_safety_clamp_and_live_risk_guard():
    extreme = np.array([10.0, -10.0, 10.0, -10.0, 10.0, -10.0], dtype=np.float64)
    clamped = clamp_safe_arm_model_rad(extreme)
    assert np.all(clamped >= ARM_SAFE_MIN_RAD - 1e-12)
    assert np.all(clamped <= ARM_SAFE_MAX_RAD + 1e-12)
    with pytest.raises(ValueError):
        clamp_safe_arm_model_rad(np.array([0.0, np.nan, 0.0, 0.0, 0.0, 0.0]))
    # Live mode MUST refuse to run without --i-understand-hardware-risk
    rc = piper_diag_main(["--mode", "live", "--subtests", "L1"])
    assert rc == 2


def test_6a_dry_run_and_root_cause_decomposition(tmp_path: Path):
    meta_with = run_piper_latency_diagnostics(
        mode="dry-run",
        subtests="all",
        repeats=1,
        enable_advanced_modes=True,
        include_extra_joints=False,
        racket_state="with_racket",
        l1_duration_s=0.3,
        log_hz=200.0,
        settle_s=0.2,
        output_dir=tmp_path / "with_racket",
    )
    assert meta_with["outcome"] == "COMPLETED"
    assert meta_with["npz_file"] is not None
    assert meta_with["l1_can_probe"]["effective_joint_rx_hz"] >= 150.0

    meta_no = run_piper_latency_diagnostics(
        mode="dry-run",
        subtests="L3",
        repeats=1,
        enable_advanced_modes=False,
        include_extra_joints=False,
        racket_state="no_racket",
        l1_duration_s=0.2,
        log_hz=200.0,
        settle_s=0.2,
        output_dir=tmp_path / "no_racket",
    )
    rep = analyze_piper_latency_run(
        Path(meta_with["npz_file"]),
        compare_no_racket_npz=Path(meta_no["npz_file"]),
    )
    rc = rep["root_cause_breakdown"]
    v = rep["variants"]
    # Amplitude scaling strictly monotonic: 2 deg < 5 deg < 10 deg < 20 deg < 36 deg
    assert v["V3_j2_step_02deg"]["t_65pct_ms"] < v["V3_j2_step_05deg"]["t_65pct_ms"]
    assert v["V3_j2_step_05deg"]["t_65pct_ms"] < v["V3_j2_step_10deg"]["t_65pct_ms"]
    assert v["V3_j2_step_10deg"]["t_65pct_ms"] < v["V3_j2_step_20deg"]["t_65pct_ms"]
    assert v["V3_j2_step_20deg"]["t_65pct_ms"] < v["V3_j2_step_36deg"]["t_65pct_ms"]
    # Injected MotionCtrl_2 resend penalty, smoothstep double-plan penalty, and mode speedup cleanly recovered
    assert rc["motionctrl2_every_tick_penalty_ms"] > 10.0
    assert rc["host_smoothstep_double_plan_penalty_ms"] > 30.0
    assert rc["high_follow_0xAD_savings_ms"] > 50.0
    assert rc["move_cpv_0x05_savings_ms"] > 40.0
    assert rc["racket_inertia_penalty_ms"] > 10.0
    md = render_markdown_report(rep)
    assert "Quantitative 6-Factor Root-Cause Breakdown" in md


# =============================================================================
# 2. Test Eng 6B / 6C / 6D: Static CoM, Go2 Leg SysID, Ball Drag & Contact/Whip
# =============================================================================
def test_6b_static_com_and_clock_sync(tmp_path: Path):
    rep = run_suite_6b_static(
        mode="dry-run",
        go2_iface="lo",
        piper_can=None,
        hold_s_per_posture=2.0,
        udp_port=None,
        output_dir=tmp_path,
    )
    assert rep["gates"]["com_rear_bias_matches_2147kg_model"] is True
    assert rep["gates"]["clock_sync_le_2ms"] is True
    fr = rep["postures"]["STAND_READY"]["weight_split_front_rear_pct"]
    assert 42.0 <= fr[0] <= 48.0 and 52.0 <= fr[1] <= 58.0


def test_6c_leg_sysid_and_real_takeoff_audit(tmp_path: Path):
    rep = run_suite_6c_leg_sysid(
        mode="dry-run",
        leg_setup="grounded",
        go2_iface="lo",
        output_dir=tmp_path,
    )
    assert rep["eth_normal_hit_kp42_gate"]["rear_calf_tau_lt_15nm"] is True
    assert rep["eth_normal_hit_kp42_gate"]["sum12_lt_160nm"] is True
    assert rep["eth_normal_hit_kp42_gate"]["rear_foot_stroke_ge_5cm"] is True
    assert abs(rep["friction_fit_front_calf"]["tau_coulomb_nm"] - 0.90) < 0.30

    # Verify track_b_calib dry-run passes 100 Hz & zero safety trips across 10A/10B/10C
    for st_name, dur_s in (("stage10a_adv_highz_smash", 4.8), ("stage10b_oblique_left_smash", 5.0)):
        dr = run_dry_run(st_name, duration_s=dur_s, track="track_b_calib", piper_lead_s=0.20)
        assert dr["loop_latency_ms"]["realtime_100hz_ok"] is True
        assert dr["safety_guard_tripped"] is False
        assert dr["arm_slew_within_piper_spec"] is True

    # Verify J1 yaw decoupling, fast post-apex retract, foot-force tuck hold, and anti-sweep lock on 10B
    c10b = RouteB1CalibratedController("stage10b_oblique_left_smash", piper_lead_s=0.20, start_from_ready_arm=True)
    obs = np.zeros(OBSERVATION_SIZE, dtype=np.float64)
    obs[8] = -1.0
    for k in range(185):
        sim_t = k * 0.01
        ff_mock = [90.0, 90.0, 20.0, 20.0] if sim_t <= 1.28 else [5.0, 5.0, 8.0, 8.0]
        q18, _ = c10b.step_numpy(obs, sim_t, foot_force_4=ff_mock)
        if 1.08 <= sim_t <= 1.18:
            assert abs(float(q18[12])) < 1e-6  # J1 strictly 0 deg during grounded push!
            assert float(q18[13]) > math.radians(53.0)  # J2 pitch already leading!
        if abs(sim_t - 1.28) < 1e-6:
            assert float(np.mean(q18[8:12])) > math.radians(-85.0)  # Calves held extended while ff=90N!
    # Kinematic anti-sweep lock: compressed front thighs (68 deg) + nose-down gx=+0.35 must NOT kick calves to -53 deg
    obs_buckled = obs.copy()
    obs_buckled[6] = 0.35
    obs_buckled[8] = -math.sqrt(1.0 - 0.35 * 0.35)
    obs_buckled[13:15] = math.radians(68.0) - c10b.ctrl._default_q18[4:6]
    q_land, _ = c10b.step_numpy(obs_buckled, 1.85)
    # VMC analytical 2-link support: compressed front thighs (68 deg) + nose-down gx=+0.35 must NOT kick calves out to -53 deg
    assert float(np.max(q_land[8:10])) <= math.radians(-60.0) + 1e-6
    assert abs(math.degrees(float(q_land[12]))) < 8.0  # Fast post-apex J1 retract already at ~5.1 deg!

    # Verify takeoff audit against archived real 2026-12-03 Stage 10A log if present
    real_logs = sorted((_SIM2REAL_ROOT / "sim2real_test" / "live_logs").glob("20261203*stage10a_adv_highz_smash.npz"))
    if real_logs:
        audit = verify_takeoff_and_apex_log(real_logs[-1])
        assert audit["airborne_duration_s"] >= 0.35
        assert audit["pre_liftoff_min_calf_tau_nm"] < -25.0  # confirms historical -38.7 Nm brake detection
        assert audit["piper_smash_vs_apex_err_ms"] > 100.0


def test_6d_ball_flight_and_racket_contact_sysid(tmp_path: Path):
    rep_ball = run_suite_6d_ball_flight_sysid(
        mode="dry-run",
        target_flights=8,
        shuttle_batch_tag="test_batch",
        output_dir=tmp_path,
    )
    vt_mean = rep_ball["aerodynamics_summary"]["v_terminal_m_s_mean_std"][0]
    rmse_mean = rep_ball["aerodynamics_summary"]["rk4_fit_rmse_mm_mean_p95"][0]
    assert abs(vt_mean - 6.65) < 0.25
    assert rmse_mean < 20.0

    rep_contact = run_suite_6d_contact_sysid(mode="dry-run", target_hits=24, output_dir=tmp_path)
    assert rep_contact["valid_impacts"] >= 20
    assert abs(rep_contact["e_n_median_iqr"][0] - 0.54) < 0.08
    assert abs(rep_contact["mu_t_median"] - 0.14) < 0.10


# =============================================================================
# 3. Test Eng 6E: Stage A0 Gate, BO Calibrator & Post-Hoc FIXED128 Registration
# =============================================================================
def test_6e_bo_calibrator_affine_and_fixed128_registration(tmp_path: Path):
    summary = run_dry_run_demo(tmp_path)
    best = summary["bo_calibration"]["best_xi"]
    assert abs(best["dt_swing_s"]) <= 0.020 + 1e-9
    assert abs(best["dx_hit_m"]) <= 0.008 + 1e-9
    assert abs(best["dz_hit_m"]) <= 0.008 + 1e-9
    assert abs(best["dtheta_pitch_deg"]) <= 1.5 + 1e-9
    assert abs(best["dtheta_yaw_deg"]) <= 1.5 + 1e-9
    # Verify BO converged near true dt_swing = +11 ms
    assert abs(best["dt_swing_s"] - 0.011) < 0.006

    # Verify affine extension
    base_cfg = LowDimRealCalibConfig(dt_swing_s=0.01)
    aff_cfg = fit_affine_extension_for_zone_bc(
        base_cfg,
        [
            {"z_hit_m": 1.10, "t_go_s": 0.45, "err_t_s": -0.004, "err_z_m": -0.002, "err_pitch_deg": -0.3},
            {"z_hit_m": 1.24, "t_go_s": 0.55, "err_t_s": 0.000, "err_z_m": 0.000, "err_pitch_deg": 0.0},
            {"z_hit_m": 1.40, "t_go_s": 0.65, "err_t_s": 0.005, "err_z_m": 0.003, "err_pitch_deg": 0.4},
            {"z_hit_m": 1.55, "t_go_s": 0.72, "err_t_s": 0.009, "err_z_m": 0.005, "err_pitch_deg": 0.7},
        ],
    )
    assert aff_cfg.affine_enabled is True
    assert aff_cfg.k_dt_per_z > 0.0

    # Verify funnel monotonicity on every arm
    for arm, ov in summary["aba_overall"].items():
        assert ov["valid_feeds"] == 17
        assert ov["invalid_feeds"] == 1
        assert ov["reachable_pct"] >= ov["contact_pct"] >= ov["downward_smash_pct"] >= ov["in_court_pct"] >= ov["cssr_pct"]


def test_6e_stage_a0_gate_checker(tmp_path: Path):
    paths: list[Path] = []
    t = np.arange(0, 250, dtype=np.float64) * 0.01
    for i in range(5):
        p = tmp_path / f"stage_a0_{i}.npz"
        fk_p = np.tile(np.array([0.30, 0.0, 0.90]), (len(t), 1))
        fk_p[150] = np.array([0.304, 0.002, 1.243])  # ~5.4 mm error at t=1.50 s (0 ms error)
        ff = np.full((len(t), 4), 42.0)
        ff[130:172] = 6.0  # 0.42 s airborne
        tau = np.full((len(t), 12), 8.0)
        tau[115:117] = 20.0  # 20 ms > 230 Nm (<= 30 ms)
        q_meas = np.zeros((len(t), 18))
        q_meas[148:155, 13] = np.deg2rad(82.0)
        np.savez_compressed(
            p,
            sim_t=t,
            tilt_deg=np.full(len(t), 9.5),
            fk_p_sweet=fk_p,
            foot_force=ff,
            tau_est=tau,
            q_meas=q_meas,
        )
        paths.append(p)
    gate = check_stage_a0_gate(paths)
    assert gate["stage_a0_gate_passed"] is True
    assert gate["mean_sweet_spot_err_mm"] < 15.0
    assert gate["mean_impact_time_err_ms"] <= 8.0


# =============================================================================
# 4. P0/P1/P2 Sim2Real Core Parity & Invariant Tests
# =============================================================================
def test_p0_obs_packer_fk_jacobian_and_torch_filter_parity():
    # Analytical geometric Jacobian vs central finite-difference
    q = np.deg2rad(np.array([12.0, 72.0, -118.0, 5.0, -32.0, -8.0]))
    p0, _n0, _R0, J_v, _J_w = racket_fk_and_jacobian_body(q, arm_origin_m=PIPER_ARM_ORIGIN_CALIBRATED_2147_M)
    eps = 1e-6
    J_fd = np.zeros((3, 6), dtype=np.float64)
    for i in range(6):
        qp, qm = q.copy(), q.copy()
        qp[i] += eps
        qm[i] -= eps
        pp = racket_fk_and_jacobian_body(qp, arm_origin_m=PIPER_ARM_ORIGIN_CALIBRATED_2147_M)[0]
        pm = racket_fk_and_jacobian_body(qm, arm_origin_m=PIPER_ARM_ORIGIN_CALIBRATED_2147_M)[0]
        J_fd[:, i] = (pp - pm) / (2.0 * eps)
    assert float(np.max(np.abs(J_v - J_fd))) < 1e-5

    # NumPy vs PyTorch causal velocity filter parity (both butter2_diff and savgol5_diff)
    torch = pytest.importorskip("torch")
    from sim2real_test.obs_packer import TorchCausalJointVelocityFilter

    t = np.arange(0, 120, dtype=np.float64) * 0.01
    q_traj = np.stack([0.4 * np.sin(2.0 * math.pi * (0.7 + 0.2 * j) * t) for j in range(6)], axis=1)
    for method in ("butter2_diff", "savgol5_diff"):
        cfg = VelocityFilterConfig(method=method, cutoff_hz=22.0, sample_hz=100.0)
        f_np = CausalJointVelocityFilter(num_joints=6, cfg=cfg)
        f_th = TorchCausalJointVelocityFilter(num_envs=1, num_joints=6, cfg=cfg, device="cpu")
        f_np.reset(q_traj[0])
        f_th.reset(q_init=torch.tensor(q_traj[0:1], dtype=torch.float32))
        max_diff = 0.0
        for k in range(1, len(t)):
            v_np = f_np.update(q_traj[k])
            v_th = f_th.update(torch.tensor(q_traj[k : k + 1], dtype=torch.float32)).numpy()[0]
            max_diff = max(max_diff, float(np.max(np.abs(v_np - v_th))))
        assert max_diff < 1e-4

    # 794D packer tick deduplication & zero NaN
    q18 = np.zeros(18, dtype=np.float64)
    dq12 = np.zeros(12, dtype=np.float64)
    packer = Sim2RealObsPacker794(default_q18=q18)
    obs1 = packer.pack(
        tick=0,
        elapsed_s=0.0,
        q_quad_18=q18,
        dq_leg_12=dq12,
        gyro_b=np.zeros(3),
        gravity_b=np.array([0.0, 0.0, -1.0]),
        last_action_override=np.zeros(18),
    )
    assert obs1.shape == (OBSERVATION_SIZE,)
    assert np.all(np.isfinite(obs1))


def test_p0_intercept_monotonic_clock_and_commitment_latch():
    clk = ClockSyncTracker(max_residual_ms=2.0)
    for i in range(10):
        local_rx = 100.0 + i * 0.01
        ext_ts = 1733550000.0 + i * 0.01
        t_m = clk.to_local_monotonic(ext_ts, local_rx)
        assert abs(t_m - local_rx) < 0.002
    assert clk.sync_ok is True

    # Single data-age compensation: t_hit_abs_s stays invariant across different query now_s!
    pred = ShuttlecockTrajectoryPredictor(drag=ShuttleDragConfig.from_terminal_velocity(6.7))
    pos0 = np.array([2.2, 0.0, 1.35])
    vel0 = np.array([-5.5, 0.0, 1.8])
    p1 = pred.predict_intercept(pos0, vel0, t_meas_s=10.00, now_s=10.01)
    p2 = pred.predict_intercept(pos0, vel0, t_meas_s=10.00, now_s=10.03)
    assert p1.reachable and p2.reachable
    assert abs(p1.t_hit_abs_s - p2.t_hit_abs_s) < 1e-6
    assert abs(p1.ball_age_ms - 10.0) < 0.1
    assert abs(p2.ball_age_ms - 30.0) < 0.1
    # Remaining time to hit shrinks by exactly 0.02 s when now_s advances by 0.02 s!
    t_go_1 = p1.t_hit_abs_s - 10.01
    t_go_2 = p2.t_hit_abs_s - 10.03
    assert abs((t_go_1 - t_go_2) - 0.02) < 1e-6


def test_p1_piper_servo_and_noise_dr_invariants():
    exp_dir = _LZQW_ROOT / "experiments" / "E2_clean_move_highjump_c5"
    if not exp_dir.exists():
        pytest.skip("E2_clean_move_highjump_c5 experiment dir not present")
    if str(exp_dir) not in sys.path:
        sys.path.insert(0, str(exp_dir))
    torch = pytest.importorskip("torch")
    from actuator_models.piper_pos_servo import PiperPosServoConfig, PiperPosServoNumpy, PiperPosServoTorch
    from sim2real_noise_dr import MultiTimescaleNoiseConfig, Sim2RealObsNoiseEngine

    cfg = PiperPosServoConfig()
    s_np = PiperPosServoNumpy(cfg)
    s_th = PiperPosServoTorch(num_envs=1, cfg=cfg, device="cpu")
    q0 = np.deg2rad(np.array([0.0, 52.0, -143.0, 0.0, -54.0, 0.0]))
    q1 = np.deg2rad(np.array([0.0, 88.0, -108.0, 0.0, -14.0, 0.0]))
    s_np.reset(q0)
    s_th.reset(q_init=torch.tensor(q0[None, :], dtype=torch.float32))
    max_err = 0.0
    for _ in range(40):
        _q_m_np, _dq_m_np, q_ref_np, _ = s_np.step_open_loop(q1)
        q_ref_th, _ = s_th.advance_control_step(torch.tensor(q1[None, :], dtype=torch.float32), inner_substeps=160)
        max_err = max(max_err, float(np.max(np.abs(q_ref_np - q_ref_th.numpy()[0]))))
    # Fractional tick delay interpolation vs continuous substep delay agrees to < 0.3 deg (< 0.005 rad)
    assert max_err < 5e-3

    # Perception burst dropout must NEVER zero-fill ball coordinates!
    ncfg = MultiTimescaleNoiseConfig(ball_drop_prob=0.5, ball_pos_xy_sigma_m=0.003)
    noise_eng = Sim2RealObsNoiseEngine(num_envs=8, cfg=ncfg, device="cpu")
    noise_eng.reset()
    clean = torch.zeros((8, OBSERVATION_SIZE), dtype=torch.float32)
    # Latest frame ball_pos_b sits at frame slice [45:48], ball_valid at [68]
    clean[:, 45:48] = torch.tensor([1.5, 0.2, 1.3], dtype=torch.float32)
    clean[:, 68] = 1.0
    # Step twice (1st valid seed, 2nd possible dropout -> holds last valid, never zeros!)
    out1 = noise_eng.perturb(clean)
    out2 = noise_eng.perturb(clean)
    assert float(out1[:, 45].min()) > 1.0
    assert float(out2[:, 45].min()) > 1.0


# =============================================================================
# 5. 2026-12-08 Real-Robot Calibration & Bugfix Regression Tests
# =============================================================================
def test_20261208_eeprom_0x473_0x47c_1indexed_parsing_and_unit():
    from types import SimpleNamespace

    class _MockPiper:
        def GetPiperFirmwareVersion(self):
            return "S-V1.9-0"

        def SearchAllMotorMaxAngleSpd(self):
            pass

        def SearchAllMotorMaxAccLimit(self):
            pass

        def GetArmStatus(self):
            return SimpleNamespace(
                Hz=200.0,
                arm_status=SimpleNamespace(
                    ctrl_mode=1, arm_status=0, mode_feed=1, motion_status=0, teach_status=0
                ),
            )

        def GetAllMotorAngleLimitMaxSpd(self):
            # piper_sdk stores 7 elements: index 0 is dummy, index 1..6 are J1..J6
            motors = [SimpleNamespace(max_joint_spd=0, max_angle_limit=0, min_angle_limit=0)]
            for s in (300, 300, 300, 392, 392, 392):
                motors.append(SimpleNamespace(max_joint_spd=s, max_angle_limit=1500, min_angle_limit=-1500))
            return SimpleNamespace(all_motor_angle_limit_max_spd=SimpleNamespace(motor=motors))

        def GetAllMotorMaxAccLimit(self):
            motors = [SimpleNamespace(max_joint_acc=0)] + [SimpleNamespace(max_joint_acc=500) for _ in range(6)]
            return SimpleNamespace(all_motor_max_acc_limit=SimpleNamespace(motor=motors))

    audit = query_live_piper_firmware_audit(_MockPiper())
    assert audit["motor_max_spd_raw"] == [300, 300, 300, 392, 392, 392]
    assert audit["motor_max_spd_rad_s"][0] == pytest.approx(3.0, abs=1e-3)
    assert audit["motor_max_acc_raw"] == [500, 500, 500, 500, 500, 500]
    assert audit["motor_max_acc_rad_s2"] == [5.0, 5.0, 5.0, 5.0, 5.0, 5.0]


def test_20261208_0xAD_windowed_high_follow_downward_smash_and_peak_speed_audit():
    from sim2real_test.advanced_jump_smash_controller import get_adv_jump_smash_stages

    # Stage 10C landing brace upgrade + true downward smash J5=-14 deg
    cfg_10c = get_adv_jump_smash_stages()["stage10c_oblique_back_highz"]
    assert cfg_10c.catch_front_bias <= -0.15
    assert cfg_10c.arm_smash_deg[4] == pytest.approx(-14.0, abs=0.5)

    # RouteB1CalibratedController in 0xAD windowed high-follow mode
    c_ad = RouteB1CalibratedController(
        "stage10a_adv_highz_smash",
        piper_lead_s=0.11,
        piper_high_follow=True,
        start_from_ready_arm=True,
    )
    assert c_ad.in_piper_high_follow_window(0.50) is False  # Standing: safe 0x00!
    assert c_ad.in_piper_high_follow_window(1.35) is True   # Airborne smash window: 0xAD!
    assert c_ad.in_piper_high_follow_window(2.10) is False  # Landing/recovery: back to safe 0x00!
    # Overshoot margin on J2 (<= 86 deg) and downward follow-through on J5 (-14 deg)
    q_sm_eff = c_ad.provenance["arm_smash_deg_eff"]
    assert q_sm_eff[1] <= 86.0 + 1e-6
    assert q_sm_eff[2] >= -108.0 - 1e-6
    assert q_sm_eff[4] == pytest.approx(-14.0, abs=0.2)
    # Also verify margins hold after dynamic apply_target_3d()
    c_ad.apply_target_3d((0.36, 0.05, 1.50), update_oblique=False)
    assert math.degrees(float(c_ad.ctrl._q_smash_arm[1])) <= 86.0 + 1e-6
    assert math.degrees(float(c_ad.ctrl._q_smash_arm[4])) >= -14.0 - 1e-6

    # Dry-run 100 Hz verification with --piper-high-follow enabled
    dr = run_dry_run(
        "stage10a_adv_highz_smash",
        duration_s=4.8,
        track="track_b_calib",
        piper_lead_s=0.11,
        piper_high_follow=True,
    )
    assert dr["loop_latency_ms"]["realtime_100hz_ok"] is True
    assert dr["safety_guard_tripped"] is False

    # Verify peak_sweet_spot_strike extraction on archived 2026-12-08 Stage 10A live log
    log_10a = _SIM2REAL_ROOT / "sim2real_test" / "live_logs" / "20261208_215256_stage10a_adv_highz_smash.npz"
    if log_10a.is_file():
        audit = verify_takeoff_and_apex_log(log_10a)
        pk = audit.get("peak_sweet_spot_strike")
        assert pk is not None
        assert pk["peak_v_sweet_mps"] > 2.5
        assert len(pk["recommended_stage_a0_hang_world_xyz_m"]) == 3
        assert all(math.isfinite(x) for x in pk["recommended_stage_a0_hang_world_xyz_m"])


def test_20261208_go2_leg_actuator_0xAD_v2_json_and_0p6kg_mount_mass():
    import json

    sysid_v2 = _SIM2REAL_ROOT / "sim2real_test" / "reports" / "sysid_calibrated_params_0xAD_v2.json"
    assert sysid_v2.is_file()
    raw = json.loads(sysid_v2.read_text(encoding="utf-8"))
    assert raw["robot_mass_kg"] == pytest.approx(21.485, abs=0.002)
    assert raw["static_sensors"]["mount_plate_weighed_kg"] == pytest.approx(0.600, abs=0.001)
    assert raw["go2_leg_actuator"]["tau_delay_s"] == pytest.approx(0.013, abs=1e-4)
    assert raw["go2_leg_actuator"]["t_lag_s"] == pytest.approx(0.010, abs=1e-4)
    assert raw["go2_leg_actuator"]["coulomb_tau_nm"] == pytest.approx(0.97, abs=0.02)

    weights_json = _LZQW_ROOT / "experiments" / "eth_normal_hit" / "assets" / "measured_weights.json"
    if weights_json.is_file():
        w = json.loads(weights_json.read_text(encoding="utf-8"))
        assert w["components"]["mount_plate_total_override_kg"] == pytest.approx(0.600, abs=1e-6)

    exp_dir = _LZQW_ROOT / "experiments" / "E2_clean_move_highjump_c5"
    if not exp_dir.exists():
        pytest.skip("E2_clean_move_highjump_c5 experiment dir not present")
    if str(exp_dir) not in sys.path:
        sys.path.insert(0, str(exp_dir))
    torch = pytest.importorskip("torch")
    from actuator_models.piper_pos_servo import (
        PIPER_HARD_VEL_LIMIT_RAD_S,
        Go2LegActuatorConfig,
        Go2LegActuatorTorch,
        PiperPosServoConfig,
    )

    s_cfg = PiperPosServoConfig.load_json(sysid_v2)
    l_cfg = Go2LegActuatorConfig.load_json(sysid_v2)
    assert PIPER_HARD_VEL_LIMIT_RAD_S[4] >= 5.10
    assert s_cfg.dq_max_rad_s[4] >= 3.50
    assert s_cfg.ddq_max_rad_s2[1] >= 75.0
    assert l_cfg.tau_delay_s == pytest.approx(0.013, abs=1e-4)

    leg_act = Go2LegActuatorTorch(num_envs=4, device="cpu", cfg=l_cfg, dt_ctrl=0.01)
    q0 = torch.zeros((4, 12), dtype=torch.float32)
    q1 = torch.ones((4, 12), dtype=torch.float32)
    leg_act.reset(q_init_12=q0, dr_scale=0.0)
    # After 1 tick (10 ms < 13 ms delay), output must still be at q0
    r1 = leg_act.advance_control_step(q1)
    assert float(r1.abs().max()) < 1e-6
    # After 3 ticks (30 ms > 13 ms delay), output smoothly rises toward q1
    r2 = leg_act.advance_control_step(q1)
    r3 = leg_act.advance_control_step(q1)
    assert float(r2.min()) > 0.0 and float(r3.min()) > float(r2.max()) and float(r3.max()) < 1.0

    # Friction strictly opposes joint velocity sign and matches Coulomb + viscous formula
    dq_pos = torch.full((4, 12), 5.0, dtype=torch.float32)
    dq_neg = -dq_pos
    tau_p = leg_act.compute_friction_torque(dq_pos)
    tau_n = leg_act.compute_friction_torque(dq_neg)
    expected = -(0.97 + 0.038 * 5.0)
    assert float((tau_p - expected).abs().max()) < 1e-3
    assert float((tau_n + expected).abs().max()) < 1e-3

