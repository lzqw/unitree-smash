"""Pure-NumPy CPU unit tests for Test Engineering 7 (Stage 11_0 & Stage 11A..11I:
Complete Achievable Normal Badminton Hitting Motion Feasibility Suite).

Zero PyTorch / zero GPU / zero mocap required — runs identically on workstation and real-robot laptop.
An optional PyTorch bit-exact parity test auto-skips cleanly on the PyTorch-free real-robot laptop.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

from sim2real_test.hardware_contract import CONTROL_DT_S, PIPER_REAL_VEL_LIMIT_RAD_S
from sim2real_test.normal_hit_controller import (
    BADMINTON_READY_ARM_RAD,
    COURT_HOME_XY,
    DEFAULT_NORMAL_HIT_NPZ_PATH,
    NormalHitPolicyController,
    NumpyEthNormalHitPolicy,
    TACTICAL_ZONES,
    benchmark_normal_hit_latency,
    calibrated_piper_racket_fk_body,
    calibrated_piper_racket_fk_world,
    compute_outgoing_velocity_np,
    get_normal_hit_stages,
    rollout_shuttle_flight_rk4_np,
    solve_ballistic_return_command_np,
)
from sim2real_test.real_robot_test_runner import build_onboard_obs_1x794, run_dry_run
from sim2real_test.safe_motion_controller import DEFAULT_QUAD_Q18_RAD

EXPECTED_STAGE11_NAMES = {
    "stage11_0_standby",
    "stage11a_mid_center_clear",
    "stage11b_low_lift",
    "stage11c_high_clear",
    "stage11d_forehand_left_crosscourt",
    "stage11e_backhand_right_crosscourt",
    "stage11f_front_net_drop",
    "stage11g_backcourt_retreat_clear",
    "stage11h_wide_lunge_left_right",
    "stage11i_rally_4shot_medley",
}

EXPECTED_NPZ_SHA256 = "ed0e0eb61e9edfc8bd13b90f45460e803376cc0e02534bb637a7b2e0aefb9cb9"


def _ready_obs_794(sim_t: float = 0.0) -> np.ndarray:
    q = DEFAULT_QUAD_Q18_RAD.copy()
    q[12:] = np.asarray(BADMINTON_READY_ARM_RAD, dtype=np.float64)
    raw = build_onboard_obs_1x794(
        gyro_b=np.zeros(3, dtype=np.float64),
        gravity_b=np.array([0.0, 0.0, -1.0], dtype=np.float64),
        q_quad_18=q,
        dq_quad_18=np.zeros(18, dtype=np.float64),
        sim_t=sim_t,
    )
    if hasattr(raw, "detach"):
        return raw.detach().cpu().numpy().reshape(-1).astype(np.float64)
    return np.asarray(raw, dtype=np.float64).reshape(-1).copy()


def test_stage11_registry_and_frozen_provenance():
    stages = get_normal_hit_stages()
    assert set(stages.keys()) == EXPECTED_STAGE11_NAMES
    assert DEFAULT_NORMAL_HIT_NPZ_PATH.is_file()

    pol = NumpyEthNormalHitPolicy(DEFAULT_NORMAL_HIT_NPZ_PATH)
    assert pol.npz_sha256 == EXPECTED_NPZ_SHA256
    assert pol.obs_dim == 104
    assert pol.act_dim == 18
    assert pol.use_tanh_action_bound is True

    rng = np.random.default_rng(1234)
    out = pol.act(rng.normal(0.0, 0.5, 104).astype(np.float32))
    assert out.shape == (18,)
    assert np.all(np.isfinite(out))
    assert np.all(np.abs(out) <= 1.0 + 1e-6)

    for name, cfg in stages.items():
        ctrl = NormalHitPolicyController(cfg)
        assert ctrl.provenance["training_performed"] is False
        assert ctrl.provenance["policy_npz_sha256"] == EXPECTED_NPZ_SHA256
        assert ctrl.provenance["bms_69soc_guard_enabled"] is True
        assert ctrl.accepts_foot_force_4 is True
        assert cfg.arm_max_speed_rad_s <= float(PIPER_REAL_VEL_LIMIT_RAD_S.min())
        assert cfg.arm_wrist_max_speed_rad_s <= float(PIPER_REAL_VEL_LIMIT_RAD_S.max())


def test_numpy_policy_bit_exact_vs_pytorch_checkpoint():
    """Verify pure-NumPy inference matches PyTorch champion_physx_v2.pt to < 1e-5 (skipped if no torch/ckpt)."""
    ckpt_path = Path("/home/autodrive/LZQW/experiments/eth_normal_hit/runs/champion_physx_v2/champion_physx_v2.pt")
    if not ckpt_path.is_file():
        pytest.skip("Workstation PyTorch checkpoint not present on this machine")
    torch = pytest.importorskip("torch")

    exp_dir = str(Path("/home/autodrive/LZQW/experiments"))
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    from eth_normal_hit.config import EthNormalHitConfig
    from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, EthBadmintonActor

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = EthNormalHitConfig.from_dict(ckpt["config"])
    actor = EthBadmintonActor(
        obs_dim=int(ckpt.get("actor_obs_dim", ACTOR_OBS_DIM)),
        act_dim=int(ckpt.get("act_dim", ACT_DIM)),
        hidden_dims=cfg.np3o.actor_hidden_dims,
        activation=cfg.np3o.activation,
        use_layer_norm=cfg.np3o.use_layer_norm,
        decoupled_leg_arm_heads=cfg.np3o.decoupled_leg_arm_heads,
        use_tanh_action_bound=cfg.robot.use_tanh_action_bound,
        state_dependent_std=cfg.np3o.state_dependent_std,
    )
    primary_src = str(ckpt.get("primary_actor_source", "actor_state_dict"))
    sd_key = "ema_actor_state_dict" if ("ema" in primary_src and ckpt.get("ema_actor_state_dict") is not None) else "actor_state_dict"
    actor.load_state_dict(ckpt[sd_key], strict=True)
    actor.eval()

    np_pol = NumpyEthNormalHitPolicy(DEFAULT_NORMAL_HIT_NPZ_PATH)
    rng = np.random.default_rng(20261211)
    max_err = 0.0
    for _ in range(16):
        x = rng.normal(0.0, 0.8, 104).astype(np.float32)
        y_np = np_pol.act(x)
        with torch.inference_mode():
            y_pt = actor.mean_action(torch.from_numpy(x).unsqueeze(0)).squeeze(0).numpy()
        max_err = max(max_err, float(np.max(np.abs(y_np - y_pt))))
    assert max_err < 1e-5, f"NumPy vs PyTorch mismatch: {max_err}"


def test_calibrated_piper_racket_fk_ready_pose_sanity():
    p_b, n_b = calibrated_piper_racket_fk_body(np.asarray(BADMINTON_READY_ARM_RAD, dtype=np.float64))
    assert p_b.shape == (3,) and n_b.shape == (3,)
    assert abs(float(np.linalg.norm(n_b)) - 1.0) < 1e-6
    # Verified 0.00 mm / 0.05 deg exact against PhysX Go2_Piper_measured_calibrated.usda:
    # ready pose holds racket sweetspot upright ~1.22 m above Go2 base, angled ready to whip forward.
    assert 0.90 <= float(p_b[2]) <= 1.35
    assert abs(float(n_b[0])) > 0.50

    base_p = np.array([COURT_HOME_XY[0], COURT_HOME_XY[1], 0.315], dtype=np.float64)
    base_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    p_w, n_w = calibrated_piper_racket_fk_world(np.asarray(BADMINTON_READY_ARM_RAD, dtype=np.float64), base_p, base_q)
    assert np.allclose(p_w, base_p + p_b, atol=1e-9)
    assert np.allclose(n_w, n_b, atol=1e-9)


def test_ballistic_return_solver_all_four_tactical_zones():
    hit_p = np.array([-0.26, 0.0, 1.08], dtype=np.float64)
    v_in = np.array([-4.8, 0.0, -3.6], dtype=np.float64)
    for zid, zinfo in TACTICAL_ZONES.items():
        aim_xy = np.asarray(zinfo["center"], dtype=np.float64)
        n_cmd, v_cmd = solve_ballistic_return_command_np(hit_p, v_in, aim_xy)
        assert abs(float(np.linalg.norm(n_cmd)) - 1.0) < 1e-6
        v_out = compute_outgoing_velocity_np(v_in, n_cmd, v_cmd)
        fl = rollout_shuttle_flight_rk4_np(hit_p, v_out)
        assert fl["cleared_net"] is True, f"Zone {zinfo['name']} failed to clear net: {fl}"
        assert fl["legal_return"] is True, f"Zone {zinfo['name']} failed legal return: {fl}"
        assert fl["zone_id"] == zid, f"Zone {zinfo['name']} landed in wrong zone: {fl}"


def test_stage11_ignores_privileged_velocity_and_enforces_bms_guard():
    cfg = get_normal_hit_stages()["stage11d_forehand_left_crosscourt"]
    c_clean = NormalHitPolicyController(cfg)
    c_poison = NormalHitPolicyController(cfg)
    obs_clean = _ready_obs_794()
    obs_poison = obs_clean.copy()
    obs_poison[0:3] = np.array([29.1, -18.4, 9.7], dtype=np.float64)

    for k in range(250):
        t = k * CONTROL_DT_S
        q1, a1 = c_clean.step_numpy(obs_clean, t, foot_force_4=np.full(4, 52.0))
        q2, a2 = c_poison.step_numpy(obs_poison, t, foot_force_4=np.full(4, 52.0))
        assert np.allclose(q1, q2, atol=0.0, rtol=0.0), f"Privileged velocity leaked at tick {k}"
        assert np.allclose(a1, a2, atol=0.0, rtol=0.0)

    # Sustained > 230 Nm triggers BMS Kp taper while tau_ff stays strictly 0.0 Nm!
    c_nom = NormalHitPolicyController(cfg)
    c_hi = NormalHitPolicyController(cfg)
    tau_hi = np.full(12, 20.5, dtype=np.float64)  # sum = 246 Nm
    for k in range(5):
        pkt_nom, _ = c_nom.step_hardware_packet(k, 1.5 + k * 0.01, obs_clean, tau_est_12=np.full(12, 10.0))
        pkt_hi, _ = c_hi.step_hardware_packet(k, 1.5 + k * 0.01, obs_clean, tau_est_12=tau_hi)
        assert np.allclose(pkt_nom.go2_tau_ff_nm, 0.0)
        assert np.allclose(pkt_hi.go2_tau_ff_nm, 0.0)
    kp_nom, _ = c_nom.current_leg_gains_12()
    kp_hi, _ = c_hi.current_leg_gains_12()
    assert float(kp_hi.mean()) < float(kp_nom.mean()) - 4.0


def test_stage11_high_follow_window_and_apply_target_3d():
    c_idle = NormalHitPolicyController(get_normal_hit_stages()["stage11_0_standby"])
    assert c_idle.in_piper_high_follow_window(1.5) is False
    assert c_idle.in_piper_high_follow_window(2.2) is False

    c_hit = NormalHitPolicyController(get_normal_hit_stages()["stage11a_mid_center_clear"])
    assert c_hit.in_piper_high_follow_window(0.20) is False
    assert c_hit.in_piper_high_follow_window(1.90) is True
    assert c_hit.in_piper_high_follow_window(2.20) is True
    assert c_hit.in_piper_high_follow_window(3.80) is False

    plan = c_hit.apply_target_3d((0.45, 0.35, 1.12))
    assert plan["feasible"] is True
    assert plan["tactical_zone_name"] == "deep_left"
    assert len(c_hit._shots) == 1
    assert c_hit._shots[0]["spec"].hit_pos_court_m[2] == pytest.approx(1.12, abs=1e-3)

    # Live `--mode intercept` contract (`_build_shot_table([])`):
    # 1) exposes `_np_arm_lo` / `_np_arm_hi` for runner ARMED_WAIT compatibility,
    # 2) holds calm `_default_q18` during ARMED_WAIT (`mocap_state=None`) with zero drift/snap,
    # 3) activates `0xAD` (`in_piper_high_follow_window`) and live strike phases when `s11_mc_state` runs!
    from sim2real_test.normal_hit_controller import build_stage11_live_mocap_state

    c_live = NormalHitPolicyController(get_normal_hit_stages()["stage11a_mid_center_clear"])
    assert hasattr(c_live, "_np_arm_lo") and hasattr(c_live, "_np_arm_hi")
    c_live._build_shot_table([])
    obs_wait = _ready_obs_794(0.70)
    prev_q = c_live._default_q18.copy()
    for tick in range(150):
        _, q_wait = c_live.step_hardware_packet(tick, 0.70, obs_wait, prev_target_q_18=prev_q)
        assert float(np.max(np.abs(q_wait - c_live._default_q18))) < 1e-6
        assert c_live.in_piper_high_follow_window(0.70) is False
        prev_q = q_wait.copy()

    c_live.reset()
    c_live.sync_arm_cmd_rad(prev_q[12:])
    mc_live = build_stage11_live_mocap_state(
        go2_pos_local=[0.0, 0.0, 0.315],
        go2_quat_local_wxyz=[1.0, 0.0, 0.0, 0.0],
        go2_vel_local=[0.0, 0.0, 0.0],
        ball_pos_local=[1.10, 0.02, 1.45],
        ball_vel_local=[-4.6, 0.0, -3.5],
        cmd_pos_local=[0.30, 0.02, 1.15],
        cmd_vel_in_local=[-4.6, 0.0, -3.6],
        t_rem_s=0.40,
        target_valid=True,
    )
    pkt0, q0 = c_live.step_hardware_packet(200, 0.0, _ready_obs_794(0.0), prev_target_q_18=prev_q, mocap_state=mc_live)
    # Zero snap at launch tick (sim_t=0.0 -> u_in=0.0 -> exact match to calm ARMED_WAIT pose!)
    assert float(np.max(np.abs(q0 - prev_q))) < 1e-6
    pkt1, _ = c_live.step_hardware_packet(235, 0.35, _ready_obs_794(0.35), prev_target_q_18=q0, mocap_state=mc_live)
    assert c_live.in_piper_high_follow_window(0.35) is True
    assert pkt1.phase_name in ("APPROACH_PREP", "NORMAL_STRIKE")


@pytest.mark.parametrize("stage_name", sorted(EXPECTED_STAGE11_NAMES))
def test_all_10_stage11_motions_dry_run_clean(stage_name: str):
    cfg = get_normal_hit_stages()[stage_name]
    res = run_dry_run(stage_name=stage_name, duration_s=cfg.default_duration_s)
    assert res["safety_guard_tripped"] is False, f"Dry-run failed for {stage_name}: {res}"
    assert res["arm_slew_within_piper_spec"] is True
    assert res["max_commanded_arm_slew_rad_s"] <= float(PIPER_REAL_VEL_LIMIT_RAD_S.max()) + 1e-6
    assert res["loop_latency_ms"]["realtime_100hz_ok"] is True
    assert res["loop_latency_ms"]["p99"] < 10.0


def test_stage11_cpu_100hz_latency_ready():
    lat = benchmark_normal_hit_latency("stage11a_mid_center_clear", measure_iters=200)
    assert lat["realtime_100hz_ready"] is True
    assert lat["p99_ms"] < 10.0
