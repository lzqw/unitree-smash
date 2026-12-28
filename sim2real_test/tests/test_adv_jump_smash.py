"""Pure-NumPy CPU unit tests for Test Engineering 5 (Stage 10A/10B/10C: Step 22b Advanced Jump-Smash).

Zero PyTorch / zero GPU / zero mocap required — runs identically on workstation and real-robot laptop.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from sim2real_test.advanced_jump_smash_controller import (
    AdvancedJumpSmashController,
    Go2BMS69SoCGuardNumpy,
    benchmark_adv_jump_smash_latency,
    get_adv_jump_smash_stages,
)
from sim2real_test.hardware_contract import CONTROL_DT_S
from sim2real_test.real_robot_test_runner import run_dry_run


def _neutral_obs() -> np.ndarray:
    obs = np.zeros(794, dtype=np.float64)
    obs[8] = -1.0
    return obs


def test_stage10_provenance_zero_training_and_triband_profile():
    stages = get_adv_jump_smash_stages()
    assert set(stages.keys()) == {
        "stage10_standing_arm_smash",
        "stage10a_adv_highz_smash",
        "stage10b_oblique_left_smash",
        "stage10c_oblique_back_highz",
    }
    assert stages["stage10_standing_arm_smash"].enable_jump is False
    assert stages["stage10_standing_arm_smash"].enable_swing is True
    for name, cfg in stages.items():
        ctrl = AdvancedJumpSmashController(cfg)
        assert ctrl.provenance["training_performed"] is False
        assert ctrl.provenance["bms_69soc_guard_enabled"] is True
        assert ctrl.provenance["settle_kd_enabled"] is True
        assert len(ctrl.provenance["step22b_checkpoint_sha256"]) == 64
        assert ctrl._band_nom_12.shape == ctrl._band_hz_12.shape == ctrl._band_ext_12.shape
        assert ctrl.t_crouch0_s < ctrl.t_takeoff_s < ctrl.t_rec_s
        # Spine-centered J1_ready = 0 deg for zero roll perturbation during takeoff!
        assert abs(float(ctrl._q_ready_arm[0])) < 1e-6, f"{name} must launch with J1_ready = 0"


def test_stage10_triband_smooth_blending():
    cfg = get_adv_jump_smash_stages()["stage10a_adv_highz_smash"]
    ctrl = AdvancedJumpSmashController(cfg)
    assert ctrl._triband_weights(0.00) == (0.0, 0.0)
    w_hz_mid, w_ext_mid = ctrl._triband_weights(0.042)
    assert w_hz_mid == pytest.approx(1.0)
    assert w_ext_mid == pytest.approx(0.0)
    assert ctrl._triband_weights(0.080) == (1.0, 1.0)

    t_nom = ctrl._blend_triband_traj(0.00)
    t_hz = ctrl._blend_triband_traj(0.042)
    t_ext = ctrl._blend_triband_traj(0.080)
    assert np.allclose(t_nom, ctrl._band_nom_12)
    assert np.allclose(t_hz, ctrl._band_hz_12)
    assert np.allclose(t_ext, ctrl._band_ext_12)


def test_stage10_ignores_privileged_simulator_velocity():
    cfg = get_adv_jump_smash_stages()["stage10b_oblique_left_smash"]
    c_clean = AdvancedJumpSmashController(cfg)
    c_poison = AdvancedJumpSmashController(cfg)
    obs_clean = _neutral_obs()
    obs_poison = _neutral_obs()
    obs_poison[0:3] = np.array([33.3, -27.4, 15.9], dtype=np.float64)

    for k in range(500):
        sim_t = k * CONTROL_DT_S
        q1, a1 = c_clean.step_numpy(obs_clean, sim_t)
        q2, a2 = c_poison.step_numpy(obs_poison, sim_t)
        assert np.allclose(q1, q2, atol=0.0, rtol=0.0), f"Privileged velocity leaked at tick {k}"
        assert np.allclose(a1, a2, atol=0.0, rtol=0.0)


def test_bms_69soc_guard_tapers_kp_under_sustained_high_torque():
    guard = Go2BMS69SoCGuardNumpy(CONTROL_DT_S)
    assert guard.headroom() == pytest.approx(1.0)

    # 2 ticks of 240 Nm (20 ms) -> still at threshold, headroom == 1.0
    tau_hi = np.full(12, 20.0, dtype=np.float64)  # sum = 240 Nm
    for _ in range(2):
        guard.update(tau_hi)
    assert guard.headroom() == pytest.approx(1.0)

    # 3rd tick (30 ms > 20 ms) -> smoothly tapered below 1.0!
    guard.update(tau_hi)
    h3 = guard.headroom()
    assert 0.0 < h3 < 0.5
    # 4th tick (40 ms > 35 ms) -> fully clamped to 0.0 (protects 69% SoC BMS!)
    guard.update(tau_hi)
    assert guard.headroom() == pytest.approx(0.0)
    assert guard.summary()["bms_69soc_safe"] is True

    # Dropping torque below 225 Nm immediately resets continuous pulse timer
    guard.update(np.full(12, 10.0, dtype=np.float64))
    assert guard.headroom() == pytest.approx(1.0)

    # Verify controller actually tapers push Kp when BMS guard triggers
    cfg = get_adv_jump_smash_stages()["stage10a_adv_highz_smash"]
    c_nom = AdvancedJumpSmashController(cfg)
    c_hi = AdvancedJumpSmashController(cfg)
    obs = _neutral_obs()
    t_push = cfg.t_rl_start_s + 0.30
    for _ in range(4):
        c_nom.step_numpy(obs, t_push, tau_est_12=np.full(12, 10.0))
        c_hi.step_numpy(obs, t_push, tau_est_12=tau_hi)
    kp_nom, _ = c_nom.current_leg_gains_12()
    kp_hi, _ = c_hi.current_leg_gains_12()
    assert float(kp_hi.mean()) < float(kp_nom.mean()) - 5.0


def test_directed_oblique_strictly_grounded_and_exact_signs():
    cfg_l = get_adv_jump_smash_stages()["stage10b_oblique_left_smash"]
    c_lat = AdvancedJumpSmashController(cfg_l)
    cfg_no = cfg_l.__class__(**{**cfg_l.to_dict(), "directed_oblique_enabled": False})
    c_no = AdvancedJumpSmashController(cfg_no)
    obs = _neutral_obs()

    # Outside grounded push window (early crouch & midair): oblique delta must be strictly 0!
    for dt_rel in (0.10, cfg_l.oblique_push_hi_s + 0.02, 0.55):
        sim_t = cfg_l.t_rl_start_s + dt_rel
        q_l, _ = c_lat.step_numpy(obs, sim_t)
        q_n, _ = c_no.step_numpy(obs, sim_t)
        assert np.allclose(q_l[:12], q_n[:12], atol=1e-9), f"Non-zero oblique residual at dt_rel={dt_rel}"

    # Inside grounded push window (dt_rel = 0.30): NEGATIVE 4-hip shear for +Y left leap & right calves boosted!
    sim_t_mid = cfg_l.t_rl_start_s + 0.30
    q_l, _ = c_lat.step_numpy(obs, sim_t_mid)
    q_n, _ = c_no.step_numpy(obs, sim_t_mid)
    dq_hip = q_l[0:4] - q_n[0:4]
    assert np.all(dq_hip < -0.02), f"Expected negative 4-hip delta for +Y left leap, got {dq_hip}"
    kp_l, _ = c_lat.current_leg_gains_12()
    assert kp_l[9] > kp_l[8] + 1.0 and kp_l[11] > kp_l[10] + 1.0  # FR/RR roll-canceling calf Kp > FL/RL

    # Causal post-hit settle_kd ramps to 1.45 when upright, and pauses if tilted > 20 deg!
    t_settle = c_lat.t_rec_s + cfg_l.catch_hold_s + cfg_l.settle_ramp_s + 0.10
    c_lat.step_numpy(obs, t_settle)
    _, kd_upright = c_lat.current_leg_gains_12()
    assert float(kd_upright.mean()) == pytest.approx(cfg_l.settle_leg_kd, abs=1e-3)

    obs_tilted = _neutral_obs()
    obs_tilted[6] = math.sin(math.radians(28.0))
    obs_tilted[8] = -math.cos(math.radians(28.0))
    c_lat.step_numpy(obs_tilted, t_settle)
    _, kd_tilted = c_lat.current_leg_gains_12()
    assert float(kd_tilted.mean()) == pytest.approx(cfg_l.catch_leg_kd, abs=1e-3)


def test_stage10_apply_target_3d_updates_triband_oblique_and_arm():
    cfg = get_adv_jump_smash_stages()["stage10b_oblique_left_smash"]
    ctrl = AdvancedJumpSmashController(cfg)
    plan = ctrl.apply_target_3d((0.28, -0.16, 1.34), update_oblique=True)
    assert plan["feasible"] is True
    assert abs(float(ctrl._q_ready_arm[0])) < 1e-6  # Launch always spine-centered!
    assert math.degrees(float(ctrl._q_smash_arm[0])) < -15.0  # Right-wide midair smash
    _, w_lat = ctrl._oblique_weights()
    assert w_lat < -0.5  # Rightward (-Y) oblique leap activated!


@pytest.mark.parametrize(
    "stage_name,duration_s",
    [
        ("stage10a_adv_highz_smash", 4.8),
        ("stage10b_oblique_left_smash", 5.0),
        ("stage10c_oblique_back_highz", 5.0),
    ],
)
def test_stage10_dry_run_and_zero_tau_ff(stage_name: str, duration_s: float):
    summary = run_dry_run(stage_name, duration_s=duration_s)
    assert summary["safety_guard_tripped"] is False
    assert summary["safety_warnings_total"] == 0
    assert summary["loop_latency_ms"]["realtime_100hz_ok"] is True
    assert summary["arm_slew_within_piper_spec"] is True
    assert summary["provenance"]["training_performed"] is False

    # Verify packet tau_ff is strictly 0.0 Nm across the full rollout
    ctrl = AdvancedJumpSmashController(get_adv_jump_smash_stages()[stage_name])
    obs = _neutral_obs()
    for k in range(int(round(duration_s / CONTROL_DT_S))):
        pkt, _ = ctrl.step_hardware_packet(k, k * CONTROL_DT_S, obs, tau_est_12=np.zeros(12))
        assert max(abs(x) for x in pkt.go2_tau_ff_nm) == 0.0


def test_stage10_cpu_latency_well_under_10ms():
    lat = benchmark_adv_jump_smash_latency("stage10b_oblique_left_smash", warmup_iters=20, measure_iters=150)
    assert lat["realtime_100hz_ready"] is True
    assert lat["p99_ms"] < 5.0
