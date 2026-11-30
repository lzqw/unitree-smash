"""Unit tests for Unitree Go2 SDK2 + AgileX PiPER S-V1.9-0 hardware contracts."""
from __future__ import annotations

import math

import numpy as np
import pytest

from sim2real_test.hardware_contract import (
    GO2_SDK_JOINTS,
    PIPER_SV190_ZERO_OFFSET_RAD,
    QUADSMASH_LEG_JOINTS,
    audit_hardware_feasibility,
    build_hardware_packet,
    check_go2_wireless_remote_estop,
    go2_sdk_to_quad_legs,
    parse_go2_wireless_remote,
    piper_sdk_to_quad_arm,
    quad_arm_to_piper_sdk,
    quad_legs_to_go2_sdk,
)


def test_go2_sdk_joint_mapping_roundtrip_and_exact_indices():
    # Encode each joint's QuadSmash index as a distinct value and verify exact SDK2 placement.
    quad_vals = np.arange(12, dtype=np.float64)
    sdk_vals = quad_legs_to_go2_sdk(quad_vals)

    # SDK2 motor 0..2 must be FR hip/thigh/calf (Quad indices 1, 5, 9)
    assert sdk_vals[0] == QUADSMASH_LEG_JOINTS.index("FR_hip_joint")
    assert sdk_vals[1] == QUADSMASH_LEG_JOINTS.index("FR_thigh_joint")
    assert sdk_vals[2] == QUADSMASH_LEG_JOINTS.index("FR_calf_joint")
    # SDK2 motor 3..5 must be FL hip/thigh/calf (Quad indices 0, 4, 8)
    assert sdk_vals[3] == QUADSMASH_LEG_JOINTS.index("FL_hip_joint")
    assert sdk_vals[4] == QUADSMASH_LEG_JOINTS.index("FL_thigh_joint")
    assert sdk_vals[5] == QUADSMASH_LEG_JOINTS.index("FL_calf_joint")
    # Exact roundtrip
    recovered = go2_sdk_to_quad_legs(sdk_vals)
    assert np.array_equal(recovered, quad_vals)
    assert len(GO2_SDK_JOINTS) == 12


def test_piper_sv190_zero_offset_roundtrip():
    q_model = np.array([0.1, 1.2, -2.5, -0.15, -1.0, 0.13], dtype=np.float64)
    q_sdk = quad_arm_to_piper_sdk(q_model)
    # q_model = q_sdk + [0, +2 deg, -2 deg, 0, 0, 0]
    assert np.isclose(q_sdk[1], q_model[1] - math.radians(2.0), atol=1e-12)
    assert np.isclose(q_sdk[2], q_model[2] + math.radians(2.0), atol=1e-12)
    assert np.allclose(piper_sdk_to_quad_arm(q_sdk), q_model, atol=1e-12)
    assert PIPER_SV190_ZERO_OFFSET_RAD.shape == (6,)


def test_build_hardware_packet_clamping_and_nan_rejection():
    limits = np.column_stack((-np.ones(18), np.ones(18)))
    q_ok = np.zeros(18)
    pkt = build_hardware_packet(0, 0.0, q_ok, joint_limits_18x2=limits)
    assert not pkt.safety_clamped
    assert len(pkt.go2_q_sdk_rad) == 12
    assert len(pkt.piper_q_sdk_mdeg) == 6
    # Joint2 is shifted by -2 deg = -2000 mdeg; Joint3 by +2 deg = +2000 mdeg
    assert pkt.piper_q_sdk_mdeg[1] == -2000
    assert pkt.piper_q_sdk_mdeg[2] == 2000

    # Out-of-bounds joint target must be clamped and flagged.
    q_over = np.zeros(18)
    q_over[0] = 5.0
    pkt_clamped = build_hardware_packet(1, 0.01, q_over, joint_limits_18x2=limits)
    assert pkt_clamped.safety_clamped
    assert "joint_position_limit_clamped" in pkt_clamped.safety_warnings

    # Slew rate clamp on arm joints
    q_jump = np.zeros(18)
    q_jump[12] = 0.8
    pkt_slew = build_hardware_packet(
        2, 0.02, q_jump, joint_limits_18x2=limits, prev_target_q_18=np.zeros(18), arm_max_slew_rad_s=5.0
    )
    assert pkt_slew.safety_clamped
    assert "arm_slew_rate_clamped" in pkt_slew.safety_warnings

    # NaN must raise immediately
    q_bad = np.zeros(18)
    q_bad[3] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        build_hardware_packet(3, 0.03, q_bad, joint_limits_18x2=limits)


def test_hardware_feasibility_audit_flags_piper_excess():
    T = 50
    limits = np.column_stack((-2.0 * np.ones(18), 2.0 * np.ones(18)))
    q = np.zeros((T, 18))
    qd = np.zeros((T, 18))
    tau = np.zeros((T, 18))
    tau[:, :12] = 15.0  # well inside Go2 23.5 Nm
    tau[:, 12:] = 5.0  # well inside PiPER envelope

    clean = audit_hardware_feasibility(q, qd, tau, q, limits)
    assert clean["hardware_envelope_clean"]
    assert clean["sim2real_risk_flags"] == []

    # Inject excessive PiPER wrist torque (50 Nm > 8 Nm wrist envelope)
    tau_high = tau.copy()
    tau_high[:, 17] = 50.0
    flagged = audit_hardware_feasibility(q, qd, tau_high, q, limits)
    assert not flagged["hardware_envelope_clean"]
    assert "piper_peak_torque_exceeds_real_envelope" in flagged["sim2real_risk_flags"]


def test_go2_wireless_remote_estop_decoding():
    assert check_go2_wireless_remote_estop(None) is None
    assert check_go2_wireless_remote_estop([0, 0]) is None
    raw_zero = bytearray(40)
    assert check_go2_wireless_remote_estop(raw_zero) is None
    assert all(not v for v in parse_go2_wireless_remote(raw_zero).values())

    raw_l2_only = bytearray(40)
    raw_l2_only[2] = 1 << 5
    assert parse_go2_wireless_remote(raw_l2_only)["L2"] is True
    assert check_go2_wireless_remote_estop(raw_l2_only) is None

    raw_b_only = bytearray(40)
    raw_b_only[3] = 1 << 1
    assert parse_go2_wireless_remote(raw_b_only)["B"] is True
    assert check_go2_wireless_remote_estop(raw_b_only) is None

    raw_l2_b = bytearray(40)
    raw_l2_b[2] = 1 << 5
    raw_l2_b[3] = 1 << 1
    assert check_go2_wireless_remote_estop(raw_l2_b) == "L2+B"

    raw_l1_l2 = bytearray(40)
    raw_l1_l2[2] = (1 << 1) | (1 << 5)
    assert check_go2_wireless_remote_estop(raw_l1_l2) == "L1+L2"

    raw_start = bytearray(40)
    raw_start[2] = 1 << 2
    assert check_go2_wireless_remote_estop(raw_start) == "Start"
