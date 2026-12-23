"""Hardware deployment contract for Unitree Go2 (12-DoF) + AgileX PiPER (6-DoF) + Racket.

Encodes the exact joint index mappings, firmware zero-point conversions, actuator
limits, safety guardrails, and command packet serializers aligned with:
- Unitree Go2 SDK2 (`unitree_sdk2py`, motor order FR 0-2, FL 3-5, RR 6-8, RL 9-11)
- AgileX PiPER firmware S-V1.9-0 (`q_model = q_sdk + [0, +2 deg, -2 deg, 0, 0, 0]`)
- QuadSmash simulation contract (`quadsmash/tasks/stand/coupled_env.py`)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

# Exact 18-joint ordering used by QuadSmash policies and Isaac Lab articulation.
QUADSMASH_LEG_JOINTS: tuple[str, ...] = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
)

QUADSMASH_ARM_JOINTS: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)

QUADSMASH_ALL_JOINTS: tuple[str, ...] = QUADSMASH_LEG_JOINTS + QUADSMASH_ARM_JOINTS

# Official Unitree Go2 SDK2 LowCmd / LowState motor order:
# FR (0,1,2), FL (3,4,5), RR (6,7,8), RL (9,10,11) -> each leg [hip, thigh, calf].
GO2_SDK_JOINTS: tuple[str, ...] = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
)

# Precomputed permutation indices:
#   sdk_vec = quad_legs[QUAD_TO_GO2_SDK_IDX]
#   quad_legs = sdk_vec[GO2_SDK_TO_QUAD_IDX]
QUAD_TO_GO2_SDK_IDX: np.ndarray = np.array(
    [QUADSMASH_LEG_JOINTS.index(name) for name in GO2_SDK_JOINTS], dtype=np.int64
)
GO2_SDK_TO_QUAD_IDX: np.ndarray = np.array(
    [GO2_SDK_JOINTS.index(name) for name in QUADSMASH_LEG_JOINTS], dtype=np.int64
)

# AgileX PiPER firmware S-V1.9-0 zero offset (from agilex_control_task/ANGLE_AND_POSITION_START.md):
#   q_model = q_sdk + [0, +2 deg, -2 deg, 0, 0, 0]
PIPER_SV190_ZERO_OFFSET_RAD: np.ndarray = np.deg2rad(
    np.array([0.0, 2.0, -2.0, 0.0, 0.0, 0.0], dtype=np.float64)
)

# Real hardware reference envelopes vs simulation assumptions:
# - Go2 EDU: 23.7 Nm peak (23.5 Nm in sim), 30 rad/s max motor speed, Kp=25, Kd=0.5 in sim.
# - Standard PiPER: physical rated/peak joint torques are much lower than the 100 Nm URDF
#   placeholder (joints 1-3 ~20-35 Nm peak, joints 4-6 ~8-12 Nm peak), max joint vel ~3-5 rad/s.
GO2_REAL_TORQUE_LIMIT_NM: np.ndarray = np.full(12, 23.5, dtype=np.float64)
GO2_REAL_VEL_LIMIT_RAD_S: np.ndarray = np.full(12, 30.0, dtype=np.float64)
# Hardware-faithful Unitree Go2 EDU per-joint limits in QuadSmash leg order:
#   hip (0..3) = 23.7 Nm @ 30.0 rad/s, thigh (4..7) = 23.7 Nm @ 30.0 rad/s,
#   calf (8..11) = 45.4 Nm @ 15.7 rad/s (belt/linkage reduction, verified on real Go2 v2 tau_est logs).
GO2_EDU_REAL_TORQUE_LIMIT_12_NM: np.ndarray = np.array(
    [23.7, 23.7, 23.7, 23.7, 23.7, 23.7, 23.7, 23.7, 45.4, 45.4, 45.4, 45.4], dtype=np.float64
)
GO2_EDU_REAL_VEL_LIMIT_12_RAD_S: np.ndarray = np.array(
    [30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 15.7, 15.7, 15.7, 15.7], dtype=np.float64
)
GO2_SIM_KP: np.ndarray = np.full(12, 25.0, dtype=np.float64)
GO2_SIM_KD: np.ndarray = np.full(12, 0.5, dtype=np.float64)

PIPER_SIM_TORQUE_LIMIT_NM: np.ndarray = np.full(6, 100.0, dtype=np.float64)
PIPER_REAL_TORQUE_ENVELOPE_NM: np.ndarray = np.array(
    [30.0, 32.0, 25.0, 12.0, 12.0, 8.0], dtype=np.float64
)
PIPER_REAL_VEL_LIMIT_RAD_S: np.ndarray = np.array(
    [3.14, 3.14, 3.14, 3.92, 3.92, 3.92], dtype=np.float64
)
PIPER_SIM_VEL_LIMIT_RAD_S: np.ndarray = np.full(6, 5.0, dtype=np.float64)
PIPER_SIM_KP: np.ndarray = np.full(6, 80.0, dtype=np.float64)
PIPER_SIM_KD: np.ndarray = np.full(6, 4.0, dtype=np.float64)

CONTROL_DT_S: float = 0.01  # 100 Hz policy loop


def parse_go2_wireless_remote(wireless_remote: Any) -> dict[str, bool]:
    """Decode Unitree Go2 `LowState_.wireless_remote` (40-byte payload) button states.

    Matches `unitree_sdk2py` (`example/wireless_controller/wireless_controller.py` and
    `unitree_sdk2py/utils/joystick.py`):
      - byte[2] (data1): bit0=R1, bit1=L1, bit2=Start, bit3=Select, bit4=R2, bit5=L2, bit6=F1, bit7=F3
      - byte[3] (data2): bit0=A,  bit1=B,  bit2=X,     bit3=Y,      bit4=Up, bit5=Right, bit6=Down, bit7=Left
    """
    if wireless_remote is None or len(wireless_remote) < 4:
        return {
            "R1": False, "L1": False, "Start": False, "Select": False,
            "R2": False, "L2": False, "F1": False, "F3": False,
            "A": False, "B": False, "X": False, "Y": False,
            "Up": False, "Right": False, "Down": False, "Left": False,
        }
    d1 = int(wireless_remote[2]) & 0xFF
    d2 = int(wireless_remote[3]) & 0xFF
    return {
        "R1": bool((d1 >> 0) & 1),
        "L1": bool((d1 >> 1) & 1),
        "Start": bool((d1 >> 2) & 1),
        "Select": bool((d1 >> 3) & 1),
        "R2": bool((d1 >> 4) & 1),
        "L2": bool((d1 >> 5) & 1),
        "F1": bool((d1 >> 6) & 1),
        "F3": bool((d1 >> 7) & 1),
        "A": bool((d2 >> 0) & 1),
        "B": bool((d2 >> 1) & 1),
        "X": bool((d2 >> 2) & 1),
        "Y": bool((d2 >> 3) & 1),
        "Up": bool((d2 >> 4) & 1),
        "Right": bool((d2 >> 5) & 1),
        "Down": bool((d2 >> 6) & 1),
        "Left": bool((d2 >> 7) & 1),
    }


def check_go2_wireless_remote_estop(wireless_remote: Any) -> str | None:
    """Return the triggered Go2 handheld remote E-stop combo name, or None if not pressed.

    Supported emergency-stop triggers:
      - `L2+B`: Standard Unitree Go2 damping combo
      - `L1+L2`: Left shoulder dual-trigger grip
      - `Start`: Single-button emergency stop
    """
    btn = parse_go2_wireless_remote(wireless_remote)
    if btn["L2"] and btn["B"]:
        return "L2+B"
    if btn["L1"] and btn["L2"]:
        return "L1+L2"
    if btn["Start"]:
        return "Start"
    return None


def quad_legs_to_go2_sdk(leg_vec: np.ndarray) -> np.ndarray:
    """Reorder a 12-D leg vector from QuadSmash order to Unitree Go2 SDK2 motor order."""
    arr = np.asarray(leg_vec, dtype=np.float64)
    if arr.shape[-1] != 12:
        raise ValueError(f"Expected 12 leg joints, got shape {arr.shape}")
    return arr[..., QUAD_TO_GO2_SDK_IDX].copy()


def go2_sdk_to_quad_legs(sdk_vec: np.ndarray) -> np.ndarray:
    """Reorder a 12-D leg vector from Unitree Go2 SDK2 motor order to QuadSmash order."""
    arr = np.asarray(sdk_vec, dtype=np.float64)
    if arr.shape[-1] != 12:
        raise ValueError(f"Expected 12 Go2 SDK joints, got shape {arr.shape}")
    return arr[..., GO2_SDK_TO_QUAD_IDX].copy()


def quad_arm_to_piper_sdk(
    arm_q_model_rad: np.ndarray,
    *,
    zero_offset_rad: np.ndarray | None = None,
) -> np.ndarray:
    """Convert 6-D PiPER model joint positions to SDK angles (rad).

    Defaults to firmware S-V1.9-0 nominal offset `[0, +2°, -2°, 0, 0, 0]`; pass
    `zero_offset_rad=calib.piper_zero_offset_rad` when a joint calibration profile is active.
    """
    arr = np.asarray(arm_q_model_rad, dtype=np.float64)
    if arr.shape[-1] != 6:
        raise ValueError(f"Expected 6 arm joints, got shape {arr.shape}")
    off = PIPER_SV190_ZERO_OFFSET_RAD if zero_offset_rad is None else np.asarray(zero_offset_rad, dtype=np.float64).reshape(6)
    return arr - off


def piper_sdk_to_quad_arm(
    arm_q_sdk_rad: np.ndarray,
    *,
    zero_offset_rad: np.ndarray | None = None,
) -> np.ndarray:
    """Convert 6-D PiPER SDK angles (rad) to QuadSmash model angles (rad).

    Defaults to firmware S-V1.9-0 nominal offset `[0, +2°, -2°, 0, 0, 0]`; pass
    `zero_offset_rad=calib.piper_zero_offset_rad` when a joint calibration profile is active.
    """
    arr = np.asarray(arm_q_sdk_rad, dtype=np.float64)
    if arr.shape[-1] != 6:
        raise ValueError(f"Expected 6 PiPER SDK joints, got shape {arr.shape}")
    off = PIPER_SV190_ZERO_OFFSET_RAD if zero_offset_rad is None else np.asarray(zero_offset_rad, dtype=np.float64).reshape(6)
    return arr + off


@dataclass
class RealRobotCommandPacket:
    """Hardware-ready command packet for simultaneous Go2 (DDS) + PiPER (CAN) dispatch."""

    tick: int
    time_s: float
    phase_name: str
    recovery_gate_active: bool
    go2_q_sdk_rad: list[float]  # 12 motors in SDK2 order (FR, FL, RR, RL)
    go2_dq_sdk_rad_s: list[float]
    go2_kp: list[float]
    go2_kd: list[float]
    go2_tau_ff_nm: list[float]
    piper_q_sdk_rad: list[float]  # 6 joints in S-V1.9-0 SDK frame
    piper_q_sdk_mdeg: list[int]  # 0.001 deg integer CAN payload for piper_sdk JointCtrl
    piper_dq_rad_s: list[float]
    piper_kp: list[float]
    piper_kd: list[float]
    safety_clamped: bool
    safety_warnings: list[str]


def build_hardware_packet(
    tick: int,
    time_s: float,
    target_q_18: np.ndarray,
    *,
    joint_limits_18x2: np.ndarray,
    prev_target_q_18: np.ndarray | None = None,
    phase_name: str = "PREPARE",
    recovery_gate_active: bool = False,
    dt_s: float = CONTROL_DT_S,
    arm_max_slew_rad_s: float = 10.0,
    piper_zero_offset_rad: np.ndarray | None = None,
) -> RealRobotCommandPacket:
    """Validate, safety-clamp, and encode an 18-DoF joint target into Go2 + PiPER packets."""
    q = np.asarray(target_q_18, dtype=np.float64).reshape(18)
    limits = np.asarray(joint_limits_18x2, dtype=np.float64).reshape(18, 2)
    if not np.isfinite(q).all():
        raise ValueError("Non-finite joint target rejected by hardware safety guard")

    warnings: list[str] = []
    clamped = False

    q_clamped = np.clip(q, limits[:, 0], limits[:, 1])
    if not np.allclose(q, q_clamped, atol=1e-9):
        clamped = True
        warnings.append("joint_position_limit_clamped")

    if prev_target_q_18 is not None:
        prev = np.asarray(prev_target_q_18, dtype=np.float64).reshape(18)
        max_arm_step = arm_max_slew_rad_s * dt_s
        arm_delta = q_clamped[12:] - prev[12:]
        arm_delta_clipped = np.clip(arm_delta, -max_arm_step, max_arm_step)
        if not np.allclose(arm_delta, arm_delta_clipped, atol=1e-9):
            clamped = True
            warnings.append("arm_slew_rate_clamped")
            q_clamped[12:] = prev[12:] + arm_delta_clipped

    go2_q = quad_legs_to_go2_sdk(q_clamped[:12])
    piper_q = quad_arm_to_piper_sdk(q_clamped[12:], zero_offset_rad=piper_zero_offset_rad)
    piper_mdeg = [int(round(math.degrees(val) * 1000.0)) for val in piper_q]

    return RealRobotCommandPacket(
        tick=int(tick),
        time_s=float(time_s),
        phase_name=phase_name,
        recovery_gate_active=bool(recovery_gate_active),
        go2_q_sdk_rad=go2_q.tolist(),
        go2_dq_sdk_rad_s=[0.0] * 12,
        go2_kp=GO2_SIM_KP.tolist(),
        go2_kd=GO2_SIM_KD.tolist(),
        go2_tau_ff_nm=[0.0] * 12,
        piper_q_sdk_rad=piper_q.tolist(),
        piper_q_sdk_mdeg=piper_mdeg,
        piper_dq_rad_s=[0.0] * 6,
        piper_kp=PIPER_SIM_KP.tolist(),
        piper_kd=PIPER_SIM_KD.tolist(),
        safety_clamped=clamped,
        safety_warnings=warnings,
    )


def audit_hardware_feasibility(
    joint_pos_seq: np.ndarray,
    joint_vel_seq: np.ndarray,
    joint_torque_seq: np.ndarray,
    joint_target_seq: np.ndarray,
    joint_limits_18x2: np.ndarray,
    dt_s: float = CONTROL_DT_S,
    *,
    go2_torque_limits_12: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit a recorded 18-DoF episode against real Unitree Go2 + AgileX PiPER limits.

    Inputs have shape ``(T, 18)`` in QuadSmash joint order.
    """
    q = np.asarray(joint_pos_seq, dtype=np.float64)
    qd = np.asarray(joint_vel_seq, dtype=np.float64)
    tau = np.asarray(joint_torque_seq, dtype=np.float64)
    q_ref = np.asarray(joint_target_seq, dtype=np.float64)
    limits = np.asarray(joint_limits_18x2, dtype=np.float64).reshape(18, 2)
    leg_tau_lim = (
        GO2_REAL_TORQUE_LIMIT_NM
        if go2_torque_limits_12 is None
        else np.asarray(go2_torque_limits_12, dtype=np.float64).reshape(12)
    )

    if q.ndim != 2 or q.shape[1] != 18:
        raise ValueError(f"Expected (T, 18) joint sequence, got {q.shape}")

    leg_tau_abs = np.abs(tau[:, :12])
    arm_tau_abs = np.abs(tau[:, 12:])
    leg_vel_abs = np.abs(qd[:, :12])
    arm_vel_abs = np.abs(qd[:, 12:])

    leg_peak_tau = leg_tau_abs.max(axis=0)
    arm_peak_tau = arm_tau_abs.max(axis=0)
    leg_sat_frac = float((leg_tau_abs >= 0.98 * leg_tau_lim[None, :]).mean())
    arm_real_excess_mask = arm_tau_abs > PIPER_REAL_TORQUE_ENVELOPE_NM[None, :]
    arm_real_excess_frac = float(arm_real_excess_mask.mean())

    arm_real_vel_excess_frac = float((arm_vel_abs > PIPER_REAL_VEL_LIMIT_RAD_S[None, :]).mean())

    # Joint position safety margin to hard limits (rad).
    margin_low = q - limits[None, :, 0]
    margin_high = limits[None, :, 1] - q
    min_limit_margin = np.minimum(margin_low, margin_high).min(axis=0)

    # Command smoothness (RMS target rate and second difference jerk proxy).
    dq_ref = np.diff(q_ref, axis=0) / dt_s if len(q_ref) > 1 else np.zeros((1, 18))
    ddq_ref = np.diff(q_ref, n=2, axis=0) / (dt_s * dt_s) if len(q_ref) > 2 else np.zeros((1, 18))

    flags: list[str] = []
    if float(arm_peak_tau.max()) > float(PIPER_REAL_TORQUE_ENVELOPE_NM.max()):
        flags.append("piper_peak_torque_exceeds_real_envelope")
    if arm_real_excess_frac > 0.02:
        flags.append("piper_sustained_torque_above_real_envelope")
    if leg_sat_frac > 0.15:
        flags.append("go2_leg_torque_saturation_high")
    if float(min_limit_margin.min()) < 0.01:
        flags.append("joint_near_hard_position_limit")
    if arm_real_vel_excess_frac > 0.05:
        flags.append("piper_velocity_above_real_spec")

    return {
        "schema": "quadsmash-sim2real-hardware-audit-v1",
        "steps": int(len(q)),
        "control_hz": round(1.0 / dt_s, 2),
        "go2_legs": {
            "max_torque_nm": float(leg_peak_tau.max()),
            "torque_limit_nm": float(GO2_REAL_TORQUE_LIMIT_NM[0]),
            "saturation_fraction_ge98pct": leg_sat_frac,
            "max_joint_vel_rad_s": float(leg_vel_abs.max()),
            "vel_limit_rad_s": float(GO2_REAL_VEL_LIMIT_RAD_S[0]),
            "rms_target_rate_rad_s": float(np.sqrt(np.mean(dq_ref[:, :12] ** 2))),
            "rms_target_accel_rad_s2": float(np.sqrt(np.mean(ddq_ref[:, :12] ** 2))),
            "per_joint_peak_torque_nm": {
                name: round(float(val), 3) for name, val in zip(QUADSMASH_LEG_JOINTS, leg_peak_tau)
            },
        },
        "piper_arm": {
            "max_torque_nm": float(arm_peak_tau.max()),
            "sim_torque_limit_nm": float(PIPER_SIM_TORQUE_LIMIT_NM[0]),
            "real_torque_envelope_nm": PIPER_REAL_TORQUE_ENVELOPE_NM.tolist(),
            "real_torque_excess_fraction": arm_real_excess_frac,
            "max_joint_vel_rad_s": float(arm_vel_abs.max()),
            "real_vel_limit_rad_s": PIPER_REAL_VEL_LIMIT_RAD_S.tolist(),
            "real_vel_excess_fraction": arm_real_vel_excess_frac,
            "rms_target_rate_rad_s": float(np.sqrt(np.mean(dq_ref[:, 12:] ** 2))),
            "rms_target_accel_rad_s2": float(np.sqrt(np.mean(ddq_ref[:, 12:] ** 2))),
            "per_joint_peak_torque_nm": {
                name: round(float(val), 3) for name, val in zip(QUADSMASH_ARM_JOINTS, arm_peak_tau)
            },
            "per_joint_real_torque_ratio": {
                name: round(float(val / lim), 3)
                for name, val, lim in zip(QUADSMASH_ARM_JOINTS, arm_peak_tau, PIPER_REAL_TORQUE_ENVELOPE_NM)
            },
        },
        "min_joint_limit_margin_rad": float(min_limit_margin.min()),
        "sim2real_risk_flags": flags,
        "hardware_envelope_clean": len(flags) == 0,
    }
