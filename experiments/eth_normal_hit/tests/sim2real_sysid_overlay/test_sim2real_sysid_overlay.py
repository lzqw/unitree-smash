"""CPU-only unit tests for default-OFF, revertible `sim2real_sysid_overlay`."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

E_ROOT = Path(__file__).resolve().parents[2]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

from eth_normal_hit.config import build_preset_config
from eth_normal_hit.sim2real_sysid_overlay.overlay_runtime import (
    CorrelatedOUGyroNoise,
    apply_sysid_overlay_to_config,
    load_overlay_spec,
    revert_sysid_overlay_on_config,
    validate_overlay_spec,
)


def test_default_overlay_is_off_and_bit_exact_noop() -> None:
    spec = load_overlay_spec()
    assert spec["enabled"] is False
    assert spec["promote_to_default_allowed"] is False

    base_cfg = build_preset_config("go2_mocap_ppo_wm")
    base_before = base_cfg.to_dict()
    out_cfg, receipt = apply_sysid_overlay_to_config(base_cfg, spec)

    assert receipt.enabled is False
    assert receipt.active_components == ()
    assert out_cfg.to_dict() == base_before
    assert base_cfg.to_dict() == base_before


def test_enable_replaces_without_double_stacking_and_reverts_cleanly() -> None:
    spec = load_overlay_spec()
    base_cfg = build_preset_config("go2_mocap_ppo_wm")
    base_before = base_cfg.to_dict()

    over_cfg, receipt = apply_sysid_overlay_to_config(base_cfg, spec, force_enable=True)
    assert receipt.enabled is True
    assert over_cfg.domain_rand.added_mass_kg_range == (0.0, 0.0)
    assert over_cfg.domain_rand.action_delay_prob == 0.0
    assert over_cfg.domain_rand.leg_coulomb_nm_range == (0.97, 0.97)
    assert over_cfg.domain_rand.leg_viscous_nms_range == (0.038, 0.038)
    assert over_cfg.domain_rand.arm_coulomb_nm_range == (0.0, 0.0)
    assert over_cfg.domain_rand.arm_viscous_nms_range == (0.0, 0.0)
    assert over_cfg.obs_noise.base_ang_vel_std == pytest.approx(0.0072)
    assert over_cfg.obs_noise.joint_pos_std == pytest.approx(0.00032)

    # Original config untouched & revert restores all snapshot fields exactly
    assert base_cfg.to_dict() == base_before
    reverted = revert_sysid_overlay_on_config(over_cfg, receipt)
    assert reverted.domain_rand.action_delay_prob == base_cfg.domain_rand.action_delay_prob
    assert reverted.domain_rand.leg_coulomb_nm_range == base_cfg.domain_rand.leg_coulomb_nm_range
    assert reverted.obs_noise.base_ang_vel_std == base_cfg.obs_noise.base_ang_vel_std


def test_validator_rejects_limit_relaxation_or_mass_addition() -> None:
    spec = load_overlay_spec()

    bad_arm = copy.deepcopy(spec)
    bad_arm["safety_ceilings_immutable"]["arm_bus_plan_a"]["value"] = 9.0
    with pytest.raises(ValueError, match="8.0 A"):
        validate_overlay_spec(bad_arm)

    bad_vel = copy.deepcopy(spec)
    bad_vel["safety_ceilings_immutable"]["piper_vel_ref_envelope_rad_s"]["value"][4] = 5.0
    with pytest.raises(ValueError, match="piper_vel_ref_envelope_rad_s"):
        validate_overlay_spec(bad_vel)

    bad_mass = copy.deepcopy(spec)
    bad_mass["mass_verification_no_double_add"]["enforced_added_mass_kg_range"] = [-0.5, 0.5]
    with pytest.raises(ValueError, match="enforced_added_mass_kg_range"):
        validate_overlay_spec(bad_mass)


def test_ou_gyro_noise_preserves_variance_and_correlation() -> None:
    ou = CorrelatedOUGyroNoise(sigma_rad_s=0.0072, t_corr_s=0.006, dt_s=0.01, seed=42)
    s = ou.sample(20000)
    assert abs(float(s.std()) - 0.0072) / 0.0072 < 0.05
    rho_emp = float((s[:-1] * s[1:]).mean() / (s * s).mean())
    assert abs(rho_emp - np.exp(-0.01 / 0.006)) < 0.03


def test_6c_replay_zero_based_segments_kd_and_clamp_regression() -> None:
    """Guard against off-by-one seg_id, friction-segment leakage, wrong Kd, and >35 Nm clamp."""
    from eth_normal_hit.sim2real_sysid_overlay.cpu_replay_verify import (
        verify_go2_suspended_replay,
        verify_piper_0xad_replay,
    )

    spec = load_overlay_spec()
    g6c = verify_go2_suspended_replay(spec)
    assert g6c["num_active_freq_segments"] == 12
    assert g6c["excluded_friction_seg_ids"] == [12]
    assert g6c["tau_clamp_nm"] == 35.0
    assert [s["seg_id"] for s in g6c["segments"]] == list(range(12))
    for s in g6c["segments"]:
        assert s["n_samples"] == 300
        expected_kd = 1.2 if s["kp"] <= 30.0 else 1.5
        assert s["kd_from_runner_line601"] == expected_kd
    assert g6c["mean_fl_calf_rmse_deg"] < 1.0

    p0 = verify_piper_0xad_replay(spec)
    assert p0["selected_trial_idxs"] == [5, 6, 7, 8, 14, 15, 16, 17]
    assert p0["j4_max_measured_span_deg"] == pytest.approx(2.071, abs=0.01)
    assert p0["unverified_joints_insufficiently_excited"] == ["joint4", "joint6"]
    assert spec["mass_verification_no_double_add"]["usd_header_calculated_model_mass_kg"] == 21.485
    assert spec["mass_verification_no_double_add"]["whole_robot_scale_weighed_mass_kg"] == "UNKNOWN"
