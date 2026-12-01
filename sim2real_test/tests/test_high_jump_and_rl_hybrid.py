"""Unit tests for Plan A (Stage 5A/5B high-jump ladder) & Plan B (Stage 6A/6B V33d RL hybrid)."""
from __future__ import annotations

import numpy as np
import pytest

from sim2real_test.hardware_contract import (
    CONTROL_DT_S,
    GO2_EDU_REAL_TORQUE_LIMIT_12_NM,
    QUAD_TO_GO2_SDK_IDX,
)
from sim2real_test.real_robot_test_runner import (
    _create_stage_controller,
    _make_go2_lowcmd,
    build_onboard_obs_1x794,
    run_dry_run,
)
from sim2real_test.rl_hybrid_controller import (
    DEFAULT_V33D_PROFILE_PATH,
    RLV33dHybridController,
    get_rl_hybrid_stages,
)
from sim2real_test.safe_motion_controller import (
    DEFAULT_QUAD_LIMITS_18X2,
    DEFAULT_QUAD_Q18_RAD,
    SafeMotionFlowController,
    get_commissioning_stages,
)


def _neutral_obs_np(sim_t: float = 0.0, gx: float = 0.0) -> np.ndarray:
    obs = np.zeros(794, dtype=np.float64)
    obs[6] = gx
    obs[8] = -np.sqrt(max(0.0, 1.0 - gx * gx))
    obs[68] = 1.0
    obs[775] = sim_t
    return obs


def test_stages_0_to_4_unchanged_defaults():
    stages = get_commissioning_stages()
    for name in (
        "stage0_stand_only",
        "stage1_arm_only",
        "stage2_gentle_hop",
        "stage3_full_motion",
        "stage4_triggered_intercept",
    ):
        cfg = stages[name]
        assert cfg.leg_push_kp is None
        assert cfg.push_onset_ramp_s == 0.0
        assert cfg.tuck_thigh_scale == 1.0
        assert cfg.tuck_calf_scale == 1.0
        ctrl = SafeMotionFlowController(cfg, num_envs=1, device="cpu")
        for t in (0.0, 0.85, 1.10, 1.40, 2.50):
            assert ctrl.current_leg_gains(t) == (float(cfg.leg_kp), float(cfg.leg_kd))


@pytest.mark.parametrize("stage_name", ["stage5a_high_jump", "stage5b_max_jump"])
def test_plan_a_dynamic_push_kp_and_smooth_push_ramp(stage_name: str):
    cfg = get_commissioning_stages()[stage_name]
    assert cfg.leg_push_kp is not None and cfg.leg_push_kp > cfg.leg_kp
    assert cfg.push_onset_ramp_s > 0.0
    assert cfg.tuck_calf_scale > 1.0

    ctrl = SafeMotionFlowController(cfg, num_envs=1, device="cpu")
    # Pre-stand holds calm leg_kp
    assert ctrl.current_leg_gains(0.50) == (cfg.leg_kp, cfg.leg_kd)
    # Push phase boosts to leg_push_kp
    kp_push, kd_push = ctrl.current_leg_gains(ctrl.t_push0_s + 0.05)
    assert kp_push == pytest.approx(float(cfg.leg_push_kp))
    assert kd_push == pytest.approx(float(cfg.leg_kd))
    # Landing / settled recovery tapers cleanly back down to leg_kp
    kp_land, _ = ctrl.current_leg_gains(ctrl.t_takeoff_s + 0.25)
    assert kp_land == pytest.approx(float(cfg.leg_kp))

    # Push onset ramp prevents instantaneous full-stroke jump on the very first push tick
    q_before, _ = ctrl.step_numpy(_neutral_obs_np(ctrl.t_push0_s - 0.005), ctrl.t_push0_s - 0.005)
    q_onset, _ = ctrl.step_numpy(_neutral_obs_np(ctrl.t_push0_s + 0.005), ctrl.t_push0_s + 0.005)
    q_mid_push, _ = ctrl.step_numpy(_neutral_obs_np(ctrl.t_push0_s + 0.08), ctrl.t_push0_s + 0.08)
    assert float(np.max(np.abs(q_onset[:12] - q_before[:12]))) < float(
        np.max(np.abs(q_mid_push[:12] - q_before[:12]))
    )


@pytest.mark.parametrize("stage_name", ["stage5a_high_jump", "stage5b_max_jump"])
def test_plan_a_torch_numpy_parity_when_torch_available(stage_name: str):
    torch = pytest.importorskip("torch")
    cfg = get_commissioning_stages()[stage_name]
    c_torch = SafeMotionFlowController(cfg, num_envs=1, device="cpu")
    c_np = SafeMotionFlowController(cfg, num_envs=1, device="cpu")
    for tick in range(250):
        t = tick * CONTROL_DT_S
        obs_np = _neutral_obs_np(t, gx=0.04 * np.sin(t))
        obs_t = torch.from_numpy(obs_np.astype(np.float32))[None, :]
        qt, _ = c_torch.step(obs_t, t)
        qn, _ = c_np.step_numpy(obs_np, t)
        np.testing.assert_allclose(qt[0].numpy(), qn, atol=1e-4)


def test_plan_b_profile_provenance_symmetry_and_margins():
    assert DEFAULT_V33D_PROFILE_PATH.is_file()
    stages = get_rl_hybrid_stages()
    assert set(stages.keys()) == {
        "stage6a_rl_v33d_safe",
        "stage6b_rl_v33d_max",
        "stage7a_unleashed_safe",
        "stage7b_limit_max",
    }

    for name, cfg in stages.items():
        ctrl = RLV33dHybridController(cfg)
        assert ctrl.provenance["training_performed"] is False
        assert len(ctrl.provenance["v33d_checkpoint_sha256"]) == 64
        assert len(ctrl.provenance["g07_base_sha256"]) == 64

        traj = ctrl._rl_leg_traj
        # Strict left/right symmetry across all ticks
        np.testing.assert_allclose(traj[:, 0], -traj[:, 1], atol=1e-12)
        np.testing.assert_allclose(traj[:, 2], -traj[:, 3], atol=1e-12)
        np.testing.assert_allclose(traj[:, 4], traj[:, 5], atol=1e-12)
        np.testing.assert_allclose(traj[:, 6], traj[:, 7], atol=1e-12)
        np.testing.assert_allclose(traj[:, 8], traj[:, 9], atol=1e-12)
        np.testing.assert_allclose(traj[:, 10], traj[:, 11], atol=1e-12)

        # Strict joint limit margin >= 0.055 rad on every leg joint (Stage 7 uses >= 0.095 rad)
        low_margin = traj - DEFAULT_QUAD_LIMITS_18X2[None, :12, 0]
        high_margin = DEFAULT_QUAD_LIMITS_18X2[None, :12, 1] - traj
        min_expected = 0.095 if name.startswith("stage7") else 0.055
        assert float(np.minimum(low_margin, high_margin).min()) >= min_expected

        # Ground crouch guarded, midair tuck deeper than ground crouch
        min_calf_ground = float(traj[: ctrl.idx_takeoff, 8:12].min())
        min_calf_air = float(traj[ctrl.idx_takeoff : cfg.rl_handoff_ticks, 8:12].min())
        assert min_calf_ground >= cfg.crouch_calf_min_rad - 1e-6
        assert min_calf_air < min_calf_ground - 0.15

        # Dynamic gain schedule: stand -> RL launch -> catch -> calm stand
        expected_catch_kd = cfg.stand_leg_kd if cfg.catch_leg_kd is None else float(cfg.catch_leg_kd)
        assert ctrl.current_leg_gains(0.40) == (cfg.stand_leg_kp, cfg.stand_leg_kd)
        assert ctrl.current_leg_gains(ctrl.t_crouch0_s + 0.10) == (cfg.rl_leg_kp, cfg.rl_leg_kd)
        assert ctrl.current_leg_gains(ctrl.t_rec_s + 0.25) == (cfg.catch_leg_kp, expected_catch_kd)
        assert ctrl.current_leg_gains(3.80) == (cfg.stand_leg_kp, cfg.stand_leg_kd)


def test_stage7_unleashed_feedforward_gating_phasing_and_sdk_mapping():
    stages = get_rl_hybrid_stages()
    # Stage 6A/6B must remain strictly zero feedforward
    for s6 in ("stage6a_rl_v33d_safe", "stage6b_rl_v33d_max"):
        c6 = RLV33dHybridController(stages[s6])
        for t in (0.50, 1.12, 1.20, 1.80):
            np.testing.assert_array_equal(c6.compute_leg_feedforward_nm(_neutral_obs_np(t), t), np.zeros(12))

    # Stage 7A/7B front-lead phasing, encoder cutoff, bidirectional IMU trim, and Go2 SDK2 order
    for s7 in ("stage7a_unleashed_safe", "stage7b_limit_max"):
        cfg = stages[s7]
        c7 = RLV33dHybridController(cfg)
        # Strictly zero outside push window
        np.testing.assert_array_equal(c7.compute_leg_feedforward_nm(_neutral_obs_np(0.50), 0.50), np.zeros(12))
        np.testing.assert_array_equal(c7.compute_leg_feedforward_nm(_neutral_obs_np(2.00), 2.00), np.zeros(12))

        # Build deep-crouch encoder observation (calves bent at -2.2 rad, thighs at +1.4 rad)
        obs_crouch = _neutral_obs_np(1.095)
        q_crouch = DEFAULT_QUAD_Q18_RAD.copy()
        q_crouch[4:8] = 1.40
        q_crouch[8:12] = -2.20
        obs_crouch[9:27] = q_crouch - DEFAULT_QUAD_Q18_RAD

        # Front-lead phasing: at ff_start + 15 ms (before rear delay), front fires while rear is still 0
        t_lead = cfg.ff_start_s + 0.015
        tau_lead = c7.compute_leg_feedforward_nm(obs_crouch, t_lead)
        assert tau_lead[8] > 5.0 and tau_lead[9] > 5.0
        assert tau_lead[10] == 0.0 and tau_lead[11] == 0.0
        assert (np.abs(tau_lead) <= GO2_EDU_REAL_TORQUE_LIMIT_12_NM + 1e-9).all()

        # Both front & rear active mid-push; verify Go2 SDK2 motor-order permutation in hardware packet
        t_mid = cfg.ff_start_s + cfg.ff_rear_delay_s + 0.030
        tau_mid = c7.compute_leg_feedforward_nm(obs_crouch, t_mid)
        assert tau_mid[8] > 10.0 and tau_mid[10] > 5.0
        assert tau_mid[4] < -5.0 and tau_mid[6] < -0.5
        pkt, _ = c7.step_hardware_packet(115, t_mid, obs_crouch[None, :])
        np.testing.assert_allclose(pkt.go2_tau_ff_nm, tau_mid[QUAD_TO_GO2_SDK_IDX], atol=1e-9)

        # Encoder-gated hard-stop cutoff: straight calf (-1.15 rad > cutoff -1.24 rad) -> strictly 0 Nm!
        obs_straight = obs_crouch.copy()
        q_str = q_crouch.copy()
        q_str[8:12] = -1.15
        obs_straight[9:27] = q_str - DEFAULT_QUAD_Q18_RAD
        tau_str = c7.compute_leg_feedforward_nm(obs_straight, t_mid)
        np.testing.assert_array_equal(tau_str[8:12], np.zeros(4))

        # Bidirectional IMU trim: nose-down trims rear; nose-up trims front
        obs_nd = obs_crouch.copy()
        obs_nd[4] = 2.0  # wy > 0 nose-down
        tau_nd = c7.compute_leg_feedforward_nm(obs_nd, t_mid)
        assert tau_nd[10] < tau_mid[10] * 0.7

        obs_nu = obs_crouch.copy()
        obs_nu[4] = -2.0  # wy < 0 nose-up
        tau_nu = c7.compute_leg_feedforward_nm(obs_nu, t_mid)
        assert tau_nu[8] < tau_mid[8] * 0.7


def test_make_go2_lowcmd_wires_tau_ff_and_zeroes_on_damping():
    class _Motor:
        def __init__(self):
            self.mode = 0
            self.q = 0.0
            self.dq = 0.0
            self.kp = 0.0
            self.kd = 0.0
            self.tau = 0.0

    class _Cmd:
        def __init__(self):
            self.head = [0, 0]
            self.level_flag = 0
            self.gpio = 0
            self.motor_cmd = [_Motor() for _ in range(20)]
            self.crc = 0

    class _FakeCRC:
        def Crc(self, cmd):
            return 12345

    tau_vec = [0.0, -10.0, 25.0] * 4
    cmd_ff = _make_go2_lowcmd(
        _Cmd,
        _FakeCRC(),
        q_sdk_12=[0.1] * 12,
        kp_12=[55.0] * 12,
        kd_12=[0.4] * 12,
        tau_ff_12=tau_vec,
    )
    assert cmd_ff.crc == 12345
    assert [cmd_ff.motor_cmd[i].tau for i in range(12)] == tau_vec
    assert all(cmd_ff.motor_cmd[i].tau == 0.0 for i in range(12, 20))

    # Damping E-stop (q_sdk_12=None) must force tau == 0.0 even if tau_ff_12 were passed
    cmd_damp = _make_go2_lowcmd(
        _Cmd,
        _FakeCRC(),
        q_sdk_12=None,
        kp_12=None,
        kd_12=None,
        tau_ff_12=tau_vec,
    )
    assert all(cmd_damp.motor_cmd[i].tau == 0.0 for i in range(20))
    assert all(cmd_damp.motor_cmd[i].kp == 0.0 for i in range(20))


def test_stage7_nose_up_rear_kickstand_brace():
    stages = get_rl_hybrid_stages()
    c7_flat = RLV33dHybridController(stages["stage7b_limit_max"])
    c7_up = RLV33dHybridController(stages["stage7b_limit_max"])
    t_land = c7_flat.t_rec_s + 0.20
    q7_flat, _ = c7_flat.step_numpy(_neutral_obs_np(t_land, gx=0.0), t_land)
    q7_up, _ = c7_up.step_numpy(_neutral_obs_np(t_land, gx=-0.35), t_land)
    # Nose-up landing must strongly extend rear calves and keep rear thighs kicked back (>= flat)
    assert float(q7_up[10] - q7_flat[10]) > 0.20
    assert float(q7_up[11] - q7_flat[11]) > 0.20
    assert float(q7_up[6] - q7_flat[6]) > 0.0
    assert float(q7_up[7] - q7_flat[7]) > 0.0

    # Stage 6A stays unchanged (no rear kickstand added)
    c6_flat = RLV33dHybridController(stages["stage6a_rl_v33d_safe"])
    c6_up = RLV33dHybridController(stages["stage6a_rl_v33d_safe"])
    t6_land = c6_flat.t_rec_s + 0.20
    q6_flat, _ = c6_flat.step_numpy(_neutral_obs_np(t6_land, gx=0.0), t6_land)
    q6_up, _ = c6_up.step_numpy(_neutral_obs_np(t6_land, gx=-0.35), t6_land)
    assert float(q6_up[10] - q6_flat[10]) == pytest.approx(0.0, abs=1e-9)
    assert float(q7_up[10] - q7_flat[10]) > float(q6_up[10] - q6_flat[10]) + 0.20


def test_plan_b_nose_down_anti_buckle_guard_only_when_pitched():
    cfg = get_rl_hybrid_stages()["stage6a_rl_v33d_safe"]
    c_flat = RLV33dHybridController(cfg)
    c_nose = RLV33dHybridController(cfg)
    t_land = c_flat.t_rec_s + 0.20
    q_flat, _ = c_flat.step_numpy(_neutral_obs_np(t_land, gx=0.0), t_land)
    q_nose, _ = c_nose.step_numpy(_neutral_obs_np(t_land, gx=0.35), t_land)
    # Nose-down landing must extend front calves straighter (less negative) than flat landing
    assert float(q_nose[8] - q_flat[8]) > 0.15
    assert float(q_nose[9] - q_flat[9]) > 0.15


@pytest.mark.parametrize(
    "stage_name",
    [
        "stage5a_high_jump",
        "stage5b_max_jump",
        "stage6a_rl_v33d_safe",
        "stage6b_rl_v33d_max",
        "stage7a_unleashed_safe",
        "stage7b_limit_max",
    ],
)
def test_plan_a_and_b_full_dry_run_and_runner_duck_typing(stage_name: str):
    stage_cfg, ctrl = _create_stage_controller(stage_name, start_from_ready_arm=True)
    assert stage_cfg.stage_name == stage_name
    assert hasattr(ctrl, "_np_arm_lo") and hasattr(ctrl, "_np_arm_hi")
    ctrl.apply_arm_targets_deg((0, 54, -138, 0, -48, 0), (0, 54, -138, 0, -48, 0), (0, 82, -104, 0, -26, 0))
    ctrl.sync_arm_cmd_rad(DEFAULT_QUAD_Q18_RAD[12:])
    ctrl.reset_integrators()

    obs = build_onboard_obs_1x794(
        gyro_b=np.zeros(3),
        gravity_b=np.array([0.0, 0.0, -1.0]),
        q_quad_18=DEFAULT_QUAD_Q18_RAD,
        dq_quad_18=np.zeros(18),
        sim_t=0.50,
    )
    pkt, q18 = ctrl.step_hardware_packet(50, 0.50, obs)
    assert np.isfinite(q18).all()
    assert len(pkt.go2_kp) == 12 and len(pkt.piper_q_sdk_mdeg) == 6

    summary = run_dry_run(stage_name, duration_s=4.5)
    assert summary["safety_guard_tripped"] is False
    assert summary["safety_warnings_total"] == 0
    assert summary["loop_latency_ms"]["realtime_100hz_ok"] is True
    assert summary["loop_latency_ms"]["p99"] < 2.5
    assert summary["arm_slew_within_piper_spec"] is True
    assert summary["provenance"]["training_performed"] is False
