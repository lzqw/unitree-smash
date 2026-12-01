"""Unit tests for Test Engineering 3: Pure-NumPy Onboard-Sensor Small-Area Locomotion."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim2real_test.hardware_contract import CONTROL_DT_S
from sim2real_test.real_robot_test_runner import _create_stage_controller, run_dry_run
from sim2real_test.safe_motion_controller import DEFAULT_QUAD_LIMITS_18X2, DEFAULT_QUAD_Q18_RAD
from sim2real_test.small_area_walk_controller import (
    DEFAULT_WALK_MLP_PATH,
    Go2FlatWalkMLP,
    RobustOnboardLegOdometry,
    SmallAreaWalkController,
    benchmark_small_walk_latency,
    get_small_walk_stages,
    go2_leg_fk_and_jac,
    go2_leg_ik_exact,
)


def test_walk_mlp_provenance_and_weights():
    assert DEFAULT_WALK_MLP_PATH.is_file(), f"Missing bundled MLP weights: {DEFAULT_WALK_MLP_PATH}"
    mlp = Go2FlatWalkMLP()
    assert mlp.provenance["training_performed"] is False
    assert mlp.provenance["input_dim"] == 48
    assert mlp.provenance["output_dim"] == 12
    assert len(mlp.provenance["source_policy_sha256"]) == 64
    assert mlp.action_scale == pytest.approx(0.25, abs=1e-9)

    rng = np.random.default_rng(123)
    out = mlp.forward(rng.standard_normal(48))
    assert out.shape == (12,)
    assert np.isfinite(out).all()


def test_walk_mlp_torchscript_parity_when_available():
    src = Path("/home/autodrive/LZQW/unitree_smash/assets/vendor/go2_flat_baryn20251217/policy.pt")
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch not installed (expected on pure-NumPy laptop)")
    if not src.is_file():
        pytest.skip("Workstation vendor policy.pt not present")

    mlp = Go2FlatWalkMLP()
    assert hashlib.sha256(src.read_bytes()).hexdigest() == mlp.provenance["source_policy_sha256"]
    actor = torch.jit.load(str(src), map_location="cpu").eval()
    rng = np.random.default_rng(7)
    x = rng.standard_normal((8, 48)).astype(np.float32)
    with torch.no_grad():
        y_pt = actor(torch.from_numpy(x)).numpy()
    y_np = np.stack([mlp.forward(x[i]) for i in range(len(x))], axis=0)
    assert float(np.max(np.abs(y_pt - y_np))) < 5e-6


def test_go2_leg_fk_symmetry_and_analytical_jacobian():
    q = DEFAULT_QUAD_Q18_RAD[:12].copy()
    pos, jac = go2_leg_fk_and_jac(q)
    assert pos.shape == (4, 3)
    assert jac.shape == (4, 3, 3)

    # Exact L/R symmetry at default pose (FL vs FR, RL vs RR)
    assert pos[0, 0] == pytest.approx(pos[1, 0], abs=1e-9)
    assert pos[0, 1] == pytest.approx(-pos[1, 1], abs=1e-9)
    assert pos[0, 2] == pytest.approx(pos[1, 2], abs=1e-9)
    assert pos[2, 0] == pytest.approx(pos[3, 0], abs=1e-9)
    assert pos[2, 1] == pytest.approx(-pos[3, 1], abs=1e-9)
    assert pos[2, 2] == pytest.approx(pos[3, 2], abs=1e-9)

    # Finite-difference Jacobian verification
    eps = 1e-6
    for leg in range(4):
        for k, jidx in enumerate([leg, 4 + leg, 8 + leg]):
            qp = q.copy()
            qm = q.copy()
            qp[jidx] += eps
            qm[jidx] -= eps
            pp, _ = go2_leg_fk_and_jac(qp)
            pm, _ = go2_leg_fk_and_jac(qm)
            fd = (pp[leg] - pm[leg]) / (2.0 * eps)
            assert np.max(np.abs(fd - jac[leg, :, k])) < 1e-8


def test_robust_onboard_odometry_rejects_swing_outlier():
    odo = RobustOnboardLegOdometry(CONTROL_DT_S)
    q = DEFAULT_QUAD_Q18_RAD[:12].copy()
    _, jac = go2_leg_fk_and_jac(q)
    grav = np.array([0.0, 0.0, -1.0])
    gyro = np.zeros(3)

    # Construct dq where FL, FR, RL are stance feet seeing v_body = (+0.35, 0, 0) m/s,
    # while RR is whipping forward (swing outlier giving v_est_x = -1.60 m/s).
    dq = np.zeros(12, dtype=np.float64)
    for leg in range(4):
        v_foot_des = np.array([-0.35, 0.0, 0.0]) if leg < 3 else np.array([+1.60, 0.0, 0.0])
        dq_i, *_ = np.linalg.lstsq(jac[leg], v_foot_des, rcond=None)
        dq[leg], dq[4 + leg], dq[8 + leg] = dq_i

    for _ in range(40):
        v_est, xy_est, yaw = odo.update(q, dq, gyro, grav)

    assert abs(v_est[0] - 0.35) < 0.05, f"Swing outlier corrupted vx estimate: {v_est}"
    assert abs(v_est[1]) < 0.04
    assert xy_est[0] > 0.08
    assert abs(yaw) < 1e-6


def test_zero_privileged_velocity_leakage():
    stages = get_small_walk_stages()
    c1 = SmallAreaWalkController(stages["stage8b_walk_omni_maneuver"])
    c2 = SmallAreaWalkController(stages["stage8b_walk_omni_maneuver"])
    c1.reset()
    c2.reset()

    obs1 = np.zeros(794, dtype=np.float64)
    obs1[8] = -1.0
    obs2 = obs1.copy()
    # Inject extreme bogus simulator root_lin_vel into obs[0:3]; must be completely ignored!
    obs1[0:3] = [99.0, -77.0, 55.0]
    obs2[0:3] = [-42.0, 88.0, -13.0]

    for tick in range(150):
        sim_t = tick * CONTROL_DT_S
        q1, a1 = c1.step_numpy(obs1, sim_t)
        q2, a2 = c2.step_numpy(obs2, sim_t)
        assert np.array_equal(q1, q2), f"Privileged velocity leaked at tick={tick}"
        assert np.array_equal(a1, a2)


def test_external_velocity_override_is_safely_bounded():
    stages = get_small_walk_stages()
    cfg = stages["stage8a_walk_approach_safe"]
    ctrl = SmallAreaWalkController(cfg)
    ctrl.set_external_velocity_cmd(5.0, -5.0, 9.0)
    assert ctrl.phase_at_time(0.5)[0] == "TELEOP_WALK"
    assert ctrl._external_vel_cmd[0] == pytest.approx(cfg.vx_max_mps)
    assert ctrl._external_vel_cmd[1] == pytest.approx(cfg.vy_min_mps)
    assert ctrl._external_vel_cmd[2] == pytest.approx(cfg.wz_max_rad_s)
    ctrl.set_external_velocity_cmd(None)
    assert ctrl.phase_at_time(0.5)[0] == "STAND_READY"


@pytest.mark.parametrize(
    "stage_name,duration_s",
    [
        ("stage8_trot_inplace", 3.8),
        ("stage8a_walk_approach_safe", 6.8),
        ("stage8b_walk_omni_maneuver", 11.0),
    ],
)
def test_stage8_dry_run_passes_cleanly(stage_name: str, duration_s: float):
    cfg, ctrl = _create_stage_controller(stage_name)
    assert cfg.enable_jump is False
    assert cfg.enable_swing is True
    assert isinstance(ctrl, SmallAreaWalkController)

    summary = run_dry_run(stage_name, duration_s=duration_s)
    assert summary["safety_guard_tripped"] is False
    assert summary["safety_warnings_total"] == 0
    assert summary["arm_slew_within_piper_spec"] is True
    assert summary["loop_latency_ms"]["realtime_100hz_ok"] is True
    assert summary["provenance"]["training_performed"] is False


def test_go2_leg_ik_exact_roundtrip_and_limits():
    q_def = DEFAULT_QUAD_Q18_RAD[:12].copy()
    pos_def, _ = go2_leg_fk_and_jac(q_def)
    q_rec = go2_leg_ik_exact(pos_def)
    assert float(np.max(np.abs(q_rec - q_def))) < 1e-11

    rng = np.random.default_rng(42)
    for _ in range(30):
        q_rand = np.concatenate(
            [
                rng.uniform(-0.35, 0.35, 4),
                rng.uniform(0.35, 1.25, 4),
                rng.uniform(-2.15, -1.05, 4),
            ]
        )
        pos, _ = go2_leg_fk_and_jac(q_rand)
        q_ik = go2_leg_ik_exact(pos)
        pos_check, _ = go2_leg_fk_and_jac(q_ik)
        assert float(np.max(np.abs(pos_check - pos))) < 1e-11
        assert float(np.max(np.abs(q_ik - q_rand))) < 1e-11


def test_cpg_ik_symmetric_gait_and_guaranteed_rear_lift():
    stages = get_small_walk_stages()
    ctrl = SmallAreaWalkController(stages["stage8_trot_inplace"])
    ctrl.reset()

    obs = np.zeros(794, dtype=np.float64)
    obs[8] = -1.0

    # Run through STAND_READY (0..0.80s) + INPLACE_TROT (0.80..2.90s)
    z_hist = []
    q_hist = []
    for tick in range(280):
        sim_t = tick * CONTROL_DT_S
        q18, _ = ctrl.step_numpy(obs, sim_t)
        pos, _ = go2_leg_fk_and_jac(q18[:12])
        z_hist.append(pos[:, 2].copy())
        q_hist.append(q18[:12].copy())
    z_arr = np.asarray(z_hist)  # (280, 4)

    # Active trot window (t=1.20..2.70s): every leg (especially RL & RR rear legs!) must lift >= 5.0 cm
    trot_z = z_arr[120:270]
    lifts_m = trot_z.max(axis=0) - trot_z.min(axis=0)
    assert float(lifts_m[0]) >= 0.050 and float(lifts_m[1]) >= 0.050, f"Front lift too low: {lifts_m}"
    assert float(lifts_m[2]) >= 0.060 and float(lifts_m[3]) >= 0.060, f"Rear lift too low: {lifts_m}"
    # Exact L/R mirror symmetry across full trot cycles
    assert abs(float(lifts_m[0]) - float(lifts_m[1])) < 1e-3
    assert abs(float(lifts_m[2]) - float(lifts_m[3])) < 1e-3


def test_stage8_mlp_fallback_dry_run_still_passes():
    summary = run_dry_run("stage8a_walk_approach_safe", duration_s=4.5, walk_gait_mode="mlp")
    assert summary["safety_guard_tripped"] is False
    assert summary["safety_warnings_total"] == 0
    assert summary["provenance"]["gait_mode"] == "mlp"
    assert summary["provenance"]["training_performed"] is False


def test_small_walk_cpu_latency_budget():
    lat = benchmark_small_walk_latency("stage8b_walk_omni_maneuver", warmup_iters=15, measure_iters=120)
    assert lat["realtime_100hz_ready"] is True
    assert lat["p99_ms"] < 10.0
