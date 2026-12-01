"""Unit tests for Plan A (Stage 5A/5B high-jump ladder) & Plan B (Stage 6A/6B V33d RL hybrid)."""
from __future__ import annotations

import numpy as np
import pytest

from sim2real_test.hardware_contract import CONTROL_DT_S
from sim2real_test.real_robot_test_runner import _create_stage_controller, build_onboard_obs_1x794, run_dry_run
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
    assert set(stages.keys()) == {"stage6a_rl_v33d_safe", "stage6b_rl_v33d_max"}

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

        # Strict joint limit margin >= 0.055 rad on every leg joint
        low_margin = traj - DEFAULT_QUAD_LIMITS_18X2[None, :12, 0]
        high_margin = DEFAULT_QUAD_LIMITS_18X2[None, :12, 1] - traj
        assert float(np.minimum(low_margin, high_margin).min()) >= 0.055

        # Ground crouch guarded, midair tuck deeper than ground crouch
        min_calf_ground = float(traj[: ctrl.idx_takeoff, 8:12].min())
        min_calf_air = float(traj[ctrl.idx_takeoff : cfg.rl_handoff_ticks, 8:12].min())
        assert min_calf_ground >= cfg.crouch_calf_min_rad - 1e-6
        assert min_calf_air < min_calf_ground - 0.15

        # Dynamic gain schedule: stand (35) -> RL launch (28) -> catch (36.5) -> calm stand (35)
        assert ctrl.current_leg_gains(0.40) == (cfg.stand_leg_kp, cfg.stand_leg_kd)
        assert ctrl.current_leg_gains(ctrl.t_crouch0_s + 0.10) == (cfg.rl_leg_kp, cfg.rl_leg_kd)
        assert ctrl.current_leg_gains(ctrl.t_rec_s + 0.25) == (cfg.catch_leg_kp, cfg.stand_leg_kd)
        assert ctrl.current_leg_gains(3.50) == (cfg.stand_leg_kp, cfg.stand_leg_kd)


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
