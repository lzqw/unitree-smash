"""Route B1: Real-time Triggered & Target-Adaptive Overhead Interception (Pure NumPy).

Builds directly on the real-robot-verified zero-fall Stage 3 Go2+PiPER controller to add:
  1. Exact standalone pure-NumPy forward kinematics matching `FullRacketGeometryV4`
     (`quadsmash_full_racket_v4_r3.usd`, zero SciPy / PyTorch / URDF file dependency).
  2. Safe, collision-free, bounded 3D target-adaptive overhead strike IK (`J1/J2/J3/J5`,
     with `J4=J6=0` and pre-takeoff lateral `J1` pre-aiming to eliminate airborne yaw/roll torque).
  3. RK4 quadratic-drag badminton shuttlecock trajectory predictor & strike-window finder.
  4. Lead-time countdown scheduler (`ARMED_WAIT` -> `COUNTDOWN_PRE_AIM` -> `EXECUTING` -> `RECOVERED`)
     that fires our verified Stage 3 jump+swing at the exact lead time before predicted impact.
  5. Non-blocking UDP JSON receiver supporting external triggers, pre-aim targets, and live ball states.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import socket
import time
from typing import Any

import numpy as np

from .calibrated_kinematics import (
    JointCalibrationProfile,
    _orthonormalize_3x3,
    calibrated_arm_fk_and_jacobian_body,
)


# Exact pinned geometry constants from `quadsmash/control/full_racket_geometry_v4.py`
# and `configs/assembly_v2.json` for `quadsmash_full_racket_v4_r3.usd`.
PIPER_ARM_ORIGIN_M: np.ndarray = np.array([0.05, 0.0, 0.07], dtype=np.float64)
PIPER_JOINT_OFFSETS_M: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.123],
        [0.0, 0.0, 0.0],
        [0.28503, 0.0, 0.0],
        [-0.021984, -0.25075, 0.0],
        [0.0, 0.0, 0.0],
        [8.8e-05, -0.091, 0.0],
    ],
    dtype=np.float64,
)
PIPER_JOINT_ROTATIONS: np.ndarray = np.array(
    [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[-0.99078, 0.135482, 7.0e-06], [7.0e-06, 3.0e-06, 1.0], [0.135482, 0.99078, -4.0e-06]],
        [[-0.221257, 0.975215, 0.0], [-0.975215, -0.221257, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, -4.0e-06, -1.0], [0.0, 1.0, -4.0e-06]],
        [[1.0, 0.0, 0.0], [0.0, -4.0e-06, 1.0], [0.0, -1.0, -4.0e-06]],
        [[1.0, 0.0, 0.0], [0.0, -4.0e-06, -1.0], [0.0, 1.0, -4.0e-06]],
    ],
    dtype=np.float64,
)
RACKET_TOOL_OFFSET_M: np.ndarray = np.array([0.45, 0.0, 0.04], dtype=np.float64)
RACKET_TOOL_ROTATION: np.ndarray = np.array(
    [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]],
    dtype=np.float64,
)
RACKET_STRING_HALF_EXTENTS_M: np.ndarray = np.array([0.0006, 0.0915, 0.1165], dtype=np.float64)

# Safe legacy 4-DoF overhead strike joint box (deg) for `legacy_v4_r3` Stage 4 compatibility:
SAFE_STRIKE_BOUNDS_DEG: np.ndarray = np.array(
    [
        [-28.0, 28.0],    # J1 lateral aim at impact (swept cleanly from J1_ready=0° during airborne swing!)
        [44.0, 94.0],     # J2 shoulder pitch
        [-145.0, -76.0],  # J3 elbow pitch
        [0.0, 0.0],       # J4 locked zero (legacy planar mode only)
        [-58.0, 4.0],     # J5 wrist pitch
        [0.0, 0.0],       # J6 locked zero (legacy planar mode only)
    ],
    dtype=np.float64,
)

# Real-robot calibrated 6-DoF forearm-pronated smash joint bounds (deg):
# Unlocks J4 forearm pronation & J5/J6 wrist whip so stringbed stands upright/downward (60-85 deg from
# horizontal instead of 5.4 deg flat tray!) while keeping J6 >= +32 deg away from the -67.4 deg hard stop!
SAFE_6DOF_SMASH_BOUNDS_DEG: np.ndarray = np.array(
    [
        [-115.0, 115.0],  # J1 base yaw (strictly inside ctrl._arm_lo..hi [-145.4, +119.6])
        [12.0, 168.0],    # J2 shoulder pitch (strictly inside ctrl._arm_lo..hi [4.6, 175.3])
        [-164.0, -12.0],  # J3 elbow pitch (strictly inside ctrl._arm_lo..hi [-165.4, -4.6])
        [15.0, 95.0],     # J4 single forehand-pronated manifold (strictly inside ctrl._arm_hi 95.4 deg!)
        [-64.5, 64.5],    # J5 wrist pitch (strictly inside ctrl._arm_lo..hi [-65.3, +65.3])
        [10.0, 115.0],    # J6 wrist flange (strictly inside +115.4 & >77 deg from -67.4 hard stop!)
    ],
    dtype=np.float64,
)
PIPER_0XAD_WHIP_MAX_RAD_S: np.ndarray = np.array([3.10, 3.10, 3.10, 3.85, 3.85, 3.85], dtype=np.float64)
# Dec-29 55-jump real hardware cross-validated `0xAD` per-joint speed limits (with safety headroom below
# measured physical ceilings [5.37, 4.11, 3.53, 4.38, 11.20, 7.76] rad/s): unleashes J5 wrist snap for
# 9-12 m/s sweetspot speed while NEVER saturating J2/J3 into 40 deg lag!
PIPER_0XAD_HIGHSPD_SYSID_RAD_S: np.ndarray = np.array([4.40, 3.85, 3.40, 4.10, 7.80, 6.20], dtype=np.float64)

# Measured PhysX + real-robot Stage 3/4 apex base pose at impact (t_launch + 0.55s)
# relative to standing launch origin (Go2 translates ~-0.29 m in X during front-biased takeoff push).
DEFAULT_APEX_BASE_POS_M: tuple[float, float, float] = (-0.29, 0.0, 0.40)
DEFAULT_APEX_BASE_PITCH_DEG: float = 3.5

# 2026-12-25/28 120 Hz FZMotion ground-truth measured Stage 10A high-Z apex pose (preserved for v1/v2 tests):
STAGE10A_REAL_APEX_BASE_POS_M: tuple[float, float, float] = (0.029, -0.023, 0.574)
STAGE10A_REAL_APEX_BASE_PITCH_DEG: float = -3.0
STAGE10A_REAL_TARGET_XYZ: tuple[float, float, float] = (0.42, 0.0, 1.48)
STAGE10A_REAL_STRIKE_X_RANGE: tuple[float, float] = (0.14, 0.68)
STAGE10A_REAL_STRIKE_Y_RANGE: tuple[float, float] = (-0.44, 0.44)
STAGE10A_REAL_STRIKE_Z_RANGE: tuple[float, float] = (1.30, 1.66)

# 2026-12-29 55-jump 120 Hz FZMotion V3 post-remount ground-truth SysID apex & golden sweetspot:
# Automatically activated in `real_robot_test_runner.py` when `v3_dec29_postremount.json` is loaded!
STAGE10A_V3_SYSID_APEX_BASE_POS_M: tuple[float, float, float] = (0.060, -0.016, 0.596)
STAGE10A_V3_SYSID_APEX_BASE_PITCH_DEG: float = 1.5
STAGE10A_V3_SYSID_TARGET_XYZ: tuple[float, float, float] = (0.36, 0.04, 1.44)
STAGE10A_V3_SYSID_STRIKE_X_RANGE: tuple[float, float] = (0.12, 0.58)
STAGE10A_V3_SYSID_STRIKE_Y_RANGE: tuple[float, float] = (-0.34, 0.42)
STAGE10A_V3_SYSID_STRIKE_Z_RANGE: tuple[float, float] = (1.28, 1.66)

# Fixed-standing Go2 arm-only real-ball validation profile (Stage 1 of progressive field verification):
STAGE10_STANDING_BASE_POS_M: tuple[float, float, float] = (0.0, 0.0, 0.285)
STAGE10_STANDING_TARGET_XYZ: tuple[float, float, float] = (0.38, 0.0, 1.20)
STAGE10_STANDING_STRIKE_X_RANGE: tuple[float, float] = (0.14, 0.62)
STAGE10_STANDING_STRIKE_Y_RANGE: tuple[float, float] = (-0.40, 0.40)
STAGE10_STANDING_STRIKE_Z_RANGE: tuple[float, float] = (0.96, 1.42)

# Default overhead sweet spot in robot launch-origin world frame (directly on apex strike arc).
DEFAULT_INTERCEPT_TARGET_XYZ: tuple[float, float, float] = (0.30, 0.0, 1.24)
DEFAULT_LEAD_TIME_S: float = 0.55


def estimate_stage10a_base_pose_at_dt(
    dt_from_launch_s: float,
    *,
    apex_base_pos_w: tuple[float, float, float] = STAGE10A_REAL_APEX_BASE_POS_M,
    stand_z_m: float = 0.285,
) -> tuple[float, float, float]:
    """Return nominal Go2 URDF base `(x, y, z)` in launch-origin frame at `dt_from_launch_s` after jump launch.

    Prevents a 10-16 cm vertical IK mismatch when a fast scattered shot triggers `LAUNCH_NOW` with
    `0.54-0.63 s` remaining (hitting during mid-climb before the `0.725 s` jump apex!).
    """
    dt = float(dt_from_launch_s)
    ax, ay, az = (float(v) for v in apex_base_pos_w)
    if dt <= 0.44:
        u_sq = math.sin(math.pi * float(np.clip(dt / 0.44, 0.0, 1.0)))
        return (0.0, 0.0, stand_z_m - 0.050 * u_sq)
    if dt <= 0.98:
        dt_air = dt - 0.44
        s_a = float(np.clip(dt_air / 0.54, 0.0, 1.0))
        u_xy = float(np.clip(dt_air / 0.285, 0.0, 1.0))
        z_arc = max(0.0, az - stand_z_m) * (4.0 * s_a * (1.0 - s_a))
        return (ax * u_xy, ay * u_xy, stand_z_m + z_arc)
    return (ax, ay, stand_z_m)

# Nominal calibrated Stage 3/4 strike seed (deg) passing near (0.32, 0.0, 1.24) m at apex.
NOMINAL_STRIKE_SEED_DEG: np.ndarray = np.array([0.0, 70.0, -118.0, 0.0, -34.0, 0.0], dtype=np.float64)


def _rot_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def full_racket_forward_numpy(
    q_arm_rad: np.ndarray,
    *,
    base_pos_w: tuple[float, float, float] | np.ndarray = DEFAULT_APEX_BASE_POS_M,
    base_rpy_rad: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    calib: JointCalibrationProfile | None = None,
    geometry_mode: str = "legacy_v4_r3",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy forward kinematics returning `(string_center_w, face_normal_w, tool_R_w)`.

    Unified kinematics routing:
      - When `calib` is provided OR `geometry_mode == "measured_calibrated"`: delegates directly
        to `calibrated_arm_fk_and_jacobian_body()` (0.00 mm parity with `normal_hit_controller.py`,
        `obs_packer.py`, and `fzmotion_joint_calib_v1.json`).
      - When `calib is None` and `geometry_mode == "legacy_v4_r3"`: matches historical
        `FullRacketGeometryV4` (`PIPER_ARM_ORIGIN_M = [0.05, 0, 0.07]`) to `< 1e-5 m`.
    """
    q = np.asarray(q_arm_rad, dtype=np.float64).reshape(6)
    if not np.isfinite(q).all():
        raise ValueError("q_arm_rad must contain 6 finite values")
    rpy = np.asarray(base_rpy_rad, dtype=np.float64).reshape(3)
    R_wb = _rot_xyz(float(rpy[0]), float(rpy[1]), float(rpy[2]))
    bp = np.asarray(base_pos_w, dtype=np.float64).reshape(3)

    if calib is not None or geometry_mode == "measured_calibrated":
        p_b, _n_b, R_b, _jv, _jw = calibrated_arm_fk_and_jacobian_body(q, calib=calib)
        center_w = bp + R_wb @ p_b
        tool_rot_w = R_wb @ R_b
        normal_w = tool_rot_w[:, 0].copy()
        normal_w = normal_w / max(1e-12, float(np.linalg.norm(normal_w)))
        return center_w, normal_w, tool_rot_w

    rot = R_wb
    pos = bp + rot @ PIPER_ARM_ORIGIN_M
    for i in range(6):
        pos = pos + rot @ PIPER_JOINT_OFFSETS_M[i]
        rot = rot @ PIPER_JOINT_ROTATIONS[i] @ _rot_z(float(q[i]))
    center_w = pos + rot @ RACKET_TOOL_OFFSET_M
    tool_rot_w = _orthonormalize_3x3(rot @ RACKET_TOOL_ROTATION)
    normal_w = tool_rot_w[:, 0].copy()
    return center_w, normal_w, tool_rot_w


@dataclass(frozen=True)
class InterceptArmPlan:
    """Safe, orientation-enforced PiPER strike plan for a 3D intercept target."""

    feasible: bool
    target_xyz_w: tuple[float, float, float]
    achieved_xyz_w: tuple[float, float, float]
    position_error_m: float
    racket_normal_w: tuple[float, float, float]
    q_ready_deg: tuple[float, ...]
    q_hit_deg: tuple[float, ...]
    q_smash_deg: tuple[float, ...]
    clearance_ok: bool
    solve_ms: float
    reason: str = "ok"
    face_tilt_deg: float = 90.0
    normal_error_deg: float = 0.0
    desired_normal_w: tuple[float, float, float] = (1.0, 0.0, 0.0)
    whip_normal_speed_mps: float = 0.0
    u_hit_frac: float = 0.56

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_over_net_smash_normal(
    target_xyz_w: np.ndarray | tuple[float, float, float],
    v_in_w: np.ndarray | tuple[float, float, float] | None = None,
    *,
    dist_to_net_m: float = 1.10,
    net_z_m: float = 1.20,
    drag_k: float = 0.2388,
) -> np.ndarray:
    """Compute desired front striking stringbed normal (+X forward) for an over-net smash / flat drive.

    Accounts for incoming shuttlecock downward velocity (`v_in_z ~ -3.4 m/s`), tangential retention
    (`a_t ~ 0.22`), restitution (`e ~ 0.58`), and quadratic aerodynamic drag (`k ~ 0.239 m^-1`) so:
      - High balls (`z >= 1.48 m`) smash steeply downward (`face_elev ~ -6..-20 deg`, `tilt ~ 70..84 deg`),
      - Lower / fixed-standing balls (`z ~ 1.05..1.35 m`) drive crisply over the `1.20 m` net (`tilt ~ 58..82 deg`),
      - Stringbed NEVER lies flat like a `< 45 deg` horizontal tray!
    """
    hx, hy, hz = (float(v) for v in np.asarray(target_xyz_w, dtype=np.float64).reshape(3))
    vin = (
        np.array([-3.3, 0.0, -3.3], dtype=np.float64)
        if v_in_w is None
        else np.asarray(v_in_w, dtype=np.float64).reshape(3)
    )
    d_net = max(0.30, float(dist_to_net_m) - hx)
    is_high_jump_smash = hz >= 1.38
    a_t, e_rest = 0.22, 0.58
    v_whip_est = 2.15 if is_high_jump_smash else 1.85
    j_n = (1.0 + e_rest) * v_whip_est + (a_t + e_rest) * max(2.2, -float(vin[0]))
    v_out_x_est = max(4.2, a_t * float(vin[0]) + 0.88 * j_n)
    k_d = max(0.02, float(drag_k))
    t_net = (math.exp(k_d * d_net) - 1.0) / (k_d * v_out_x_est)
    net_clear_margin_m = 0.14 if is_high_jump_smash else 0.16
    z_target_net = float(net_z_m) + net_clear_margin_m
    v_out_z_req = float(np.clip((z_target_net - hz + 0.5 * 9.81 * (t_net * t_net) * 1.12) / max(t_net, 0.04), -2.4, 2.8))
    nz_hi = 0.16 if hz >= 1.40 else 0.34
    nz = float(np.clip((v_out_z_req - a_t * float(vin[2])) / max(j_n, 3.5), -0.32, nz_hi))
    psi = float(np.clip(math.atan2(-0.35 * hy, d_net + 1.80), -0.36, 0.36))
    nx_h = math.sqrt(max(0.10, 1.0 - nz * nz))
    n_des = np.array([nx_h * math.cos(psi), nx_h * math.sin(psi), nz], dtype=np.float64)
    return n_des / max(1e-9, float(np.linalg.norm(n_des)))


def _check_6dof_arm_clearance(
    q_arm_rad: np.ndarray,
    base_pos_w: np.ndarray,
    R_wb: np.ndarray,
    calib: JointCalibrationProfile | None,
) -> bool:
    """Verify elbow (J3), wrist (J5), flange (J6), and racket clear Go2 torso/head and ground."""
    from .calibrated_kinematics import CAD_J2_PIVOT_IN_BASE_M, _nominal_chain_frames_body

    prof = JointCalibrationProfile.nominal() if calib is None else calib
    frames, _, _ = _nominal_chain_frames_body(q_arm_rad)
    Rm = prof.mount_rotmat
    piv = CAD_J2_PIVOT_IN_BASE_M
    for link_idx in (4, 6, 7):  # elbow, wrist, flange (shoulder link_idx=3 sits fixed at z=0.193m)
        pb = piv + Rm @ (frames[link_idx][0] - piv)
        if -0.26 <= pb[0] <= 0.35 and abs(pb[1]) <= 0.16 and pb[2] < 0.13:
            return False
        if 0.16 <= pb[0] <= 0.36 and abs(pb[1]) <= 0.14 and pb[2] < 0.18:
            return False
    p6_nom, R6_nom = frames[7]
    tp_b = piv + Rm @ (p6_nom - piv) + (Rm @ R6_nom) @ prof.racket_tool_offset_m
    if -0.30 <= tp_b[0] <= 0.38 and abs(tp_b[1]) <= 0.19 and tp_b[2] < 0.22:
        return False
    tp_w = base_pos_w + R_wb @ tp_b
    if float(tp_w[2]) < 0.48:
        return False
    return True


def solve_safe_overhead_strike(
    target_xyz_w: tuple[float, float, float] | np.ndarray,
    *,
    base_pos_w: tuple[float, float, float] | None = None,
    base_pitch_deg: float = DEFAULT_APEX_BASE_PITCH_DEG,
    base_roll_deg: float = 0.0,
    base_yaw_deg: float = 0.0,
    v_in_w: tuple[float, float, float] | np.ndarray | None = None,
    dist_to_net_m: float = 1.10,
    q_ref_deg: tuple[float, ...] | np.ndarray | None = None,
    unlock_6dof: bool | None = None,
    min_face_tilt_deg: float = 48.0,
    max_normal_err_deg: float = 26.0,
    max_iters: int = 18,
    max_acceptable_err_m: float = 0.09,
    calib: JointCalibrationProfile | None = None,
    geometry_mode: str = "legacy_v4_r3",
) -> InterceptArmPlan:
    """Solve collision-free IK for `target_xyz_w` with strict smash stringbed orientation enforcement.

    - Real-robot calibrated mode (`calib is not None` or `geometry_mode == "measured_calibrated"`,
      or explicit `unlock_6dof=True`):
        Unlocks 6-DoF forearm-pronated smash kinematics `[J1..J6]` (`J6` safely away from `-67.4°` stop),
        jointly optimizes 3D sweet-spot position AND over-net smash stringbed normal (`nrm_w = 0.24`),
        constructs a 100% collinear Jacobian task-space whip (`q_ready -> q_hit -> q_smash`), and
        strictly rejects `< 48°` horizontal-tray postures!
    - Legacy simulation mode (`calib is None`, `geometry_mode == "legacy_v4_r3"`, `unlock_6dof=False`):
        Preserves historical 4-DoF `[J1, J2, J3, J5]` (`J4=J6=0, J1_ready=0`) Stage 4 behavior.
    """
    t0 = time.perf_counter()
    tgt = np.asarray(target_xyz_w, dtype=np.float64).reshape(3)
    if not np.isfinite(tgt).all():
        raise ValueError("target_xyz_w must be finite")

    eff_mode = "measured_calibrated" if calib is not None else geometry_mode
    use_6dof = bool((calib is not None or eff_mode == "measured_calibrated") if unlock_6dof is None else unlock_6dof)
    eff_base_pos_w = (
        (STAGE10A_REAL_APEX_BASE_POS_M if use_6dof else DEFAULT_APEX_BASE_POS_M)
        if base_pos_w is None
        else base_pos_w
    )

    if use_6dof:
        lo_rad = np.deg2rad(SAFE_6DOF_SMASH_BOUNDS_DEG[:, 0])
        hi_rad = np.deg2rad(SAFE_6DOF_SMASH_BOUNDS_DEG[:, 1])
        bp_arr = np.asarray(eff_base_pos_w, dtype=np.float64).reshape(3)
        R_wb = _rot_xyz(
            math.radians(float(base_roll_deg)),
            math.radians(float(base_pitch_deg)),
            math.radians(float(base_yaw_deg)),
        )
        R_bw = R_wb.T
        tgt_b = R_bw @ (tgt - bp_arr)
        n_des_w = compute_over_net_smash_normal(tgt, v_in_w, dist_to_net_m=float(dist_to_net_m))
        n_des_b = R_bw @ n_des_w

        az_deg = math.degrees(math.atan2(float(tgt_b[1]), max(0.14, float(tgt_b[0]))))
        q_ref_rad = None if q_ref_deg is None else np.clip(np.deg2rad(np.asarray(q_ref_deg, dtype=np.float64).reshape(6)), lo_rad, hi_rad)
        r_sh_tgt = float(np.linalg.norm(tgt_b - np.array([-0.017, 0.0, 0.075], dtype=np.float64)))
        if r_sh_tgt < 0.56:
            base_seeds: list[list[float]] = [
                [az_deg - 16.0, 82.0, -82.0, 68.0, 26.0, 84.0],      # primary v2 low-slew forehand smash
                [az_deg - 28.0, 96.0, -98.0, 74.0, 34.0, 74.0],      # mid-high pronated smash
                [az_deg - 46.0, 128.0, -142.0, 84.0, 42.0, 52.0],    # close-in compact fallback (r_sh ~ 0.48 m)
            ]
        elif r_sh_tgt > 0.72:
            base_seeds = [
                [az_deg - 12.0, 80.0, -68.0, 74.0, 18.0, 82.0],      # balanced v2 elbow-up overhead smash
                [az_deg - 22.0, 94.0, -86.0, 80.0, 26.0, 72.0],      # mid-J2 uncoiled forehand smash
                [az_deg - 16.0, 144.0, -158.0, 88.0, -52.0, 30.0],   # v2 long forward-reach smash (X=0.52..0.70 m)
                [az_deg - 36.0, 130.0, -140.0, 84.0, 36.0, 54.0],    # deep overhead fallback
            ]
        else:
            base_seeds = [
                [az_deg - 12.0, 80.0, -74.0, 74.0, 20.0, 82.0],      # primary v2 uncoiled forehand smash
                [az_deg - 24.0, 96.0, -92.0, 80.0, 28.0, 70.0],      # extended forehand smash
                [az_deg - 34.0, 114.0, -114.0, 82.0, 36.0, 62.0],    # mid-compact forehand smash
                [az_deg - 48.0, 134.0, -148.0, 86.0, 42.0, 48.0],    # compact close-in fallback
            ]
        if q_ref_rad is not None:
            base_seeds.insert(0, np.rad2deg(q_ref_rad).tolist())
        seeds_deg = tuple(base_seeds)
        eye6 = (0.020 * 0.020) * np.eye(6, dtype=np.float64)
        w_null = np.array([3.5e-4, 9.0e-4, 3.5e-4, 0.0, 0.0, 0.0], dtype=np.float64)
        q_bal_nom = np.array([0.0, math.radians(74.0), math.radians(-68.0), 0.0, 0.0, 0.0], dtype=np.float64)
        eff_iters = 13 if q_ref_rad is not None else min(max(18, int(max_iters)), 20)

        best_plan: InterceptArmPlan | None = None
        best_cost = float("inf")
        t_budget_s = 0.004 if q_ref_rad is not None else 0.025
        for idx_s, sd_deg in enumerate(seeds_deg):
            # Hard real-time budget guard: never stall 100 Hz LowCmd control thread!
            elapsed_s = time.perf_counter() - t0
            hard_cap = 0.012 if q_ref_rad is not None else 0.045
            if idx_s >= 1 and best_plan is not None and (
                (best_plan.feasible and elapsed_s > t_budget_s) or elapsed_s > hard_cap
            ):
                break
            qt = np.clip(np.deg2rad(sd_deg), lo_rad, hi_rad)
            _, nb0, _, _, _ = calibrated_arm_fk_and_jacobian_body(qt, calib=calib)
            des_nb = n_des_b if float(np.dot(nb0, n_des_b)) >= 0.0 else -n_des_b
            for it in range(eff_iters):
                pb, nb, _, jv_b, jw_b = calibrated_arm_fk_and_jacobian_body(qt, calib=calib)
                w_ori = 0.22 if it < 9 else (0.06 if it < 14 else 0.015)
                ep = tgt_b - pb
                en = (des_nb - nb) * w_ori
                # Require BOTH <1.2 mm position AND <2.5 deg orientation error before early exit!
                if float(ep @ ep) < 1.5e-6 and float(en @ en) < 1.2e-5:
                    break
                jac = np.empty((6, 6), dtype=np.float64)
                jac[:3, :] = jv_b
                jac[3:, :] = np.cross(jw_b, nb[:, None], axis=0) * w_ori
                dq = np.linalg.solve(jac.T @ jac + eye6, jac.T @ np.concatenate((ep, en)))
                dq = np.clip(dq, -0.40, 0.40)
                qt_new = np.clip(qt + dq, lo_rad, hi_rad)
                if it >= 9 and float(np.max(np.abs(qt_new - qt))) < 2.5e-4:
                    qt = qt_new
                    break
                qt = qt_new

            pb, nb, _, jv_b, _ = calibrated_arm_fk_and_jacobian_body(qt, calib=calib)
            c_hit = bp_arr + R_wb @ pb
            nw_raw = R_wb @ nb
            nw_raw = nw_raw / max(1e-12, float(np.linalg.norm(nw_raw)))
            nf_w = nw_raw if float(np.dot(nw_raw, n_des_w)) >= 0.0 else -nw_raw
            err_m = float(np.linalg.norm(tgt - c_hit))
            norm_err_deg = math.degrees(math.acos(np.clip(float(np.dot(nf_w, n_des_w)), -1.0, 1.0)))
            face_tilt_deg = math.degrees(math.acos(np.clip(abs(float(nf_w[2])), 0.0, 1.0)))

            # Task-space damped-pseudoinverse whip along nf_w with pre-pronated J4/J6 held steady.
            # Backswing (`t_back`) and follow-through (`t_fwd`) are decoupled so one joint near a backswing
            # bound (e.g. J3 near -164 deg at low Z) never chokes the forward smash follow-through!
            nf_b_strike = R_bw @ nf_w
            j_whip4 = jv_b[:, [0, 1, 2, 4]]
            dq4_raw = j_whip4.T @ np.linalg.solve(j_whip4 @ j_whip4.T + (0.24 * 0.24) * np.eye(3), nf_b_strike)
            p_span = max(0.10, float(np.max(np.abs(dq4_raw[1:]))))
            dq4_raw[0] = float(np.clip(dq4_raw[0], -0.45 * p_span, 0.45 * p_span))
            dq_dir = np.zeros(6, dtype=np.float64)
            dq_dir[[0, 1, 2, 4]] = dq4_raw
            for pj in (1, 2, 4):
                if abs(float(dq_dir[pj])) < 0.05:
                    dq_dir[pj] = 0.08 if float(dq_dir[pj]) >= 0.0 else -0.08
            v_ratio = float(np.max(np.abs(dq_dir) / PIPER_0XAD_WHIP_MAX_RAD_S))
            dq_whip = dq_dir / max(v_ratio, 1e-5)
            # Attenuate any whip axis sitting within 14 deg of a joint limit so backswing & follow-through
            # stay 100% unclipped and strictly collinear (`qr + u_hit_frac*(qs - qr) == qt` to <0.1 mm!)
            for j in (0, 1, 2, 4):
                vj = float(dq_whip[j])
                if abs(vj) > 1e-6:
                    room_b = (float(qt[j]) - float(lo_rad[j])) if vj > 0.0 else (float(hi_rad[j]) - float(qt[j]))
                    room_f = (float(hi_rad[j]) - float(qt[j])) if vj > 0.0 else (float(qt[j]) - float(lo_rad[j]))
                    min_room = max(0.0, min(room_b, room_f) - 1e-4)
                    need_room = 0.115 * abs(vj)
                    if min_room < need_room:
                        dq_whip[j] *= min_room / max(need_room, 1e-6)
            v_ratio2 = float(np.max(np.abs(dq_whip) / PIPER_0XAD_WHIP_MAX_RAD_S))
            if v_ratio2 > 1e-5:
                dq_whip = dq_whip / v_ratio2
            is_jump_apex_plan = float(bp_arr[2]) >= 0.42
            t_back = 0.135
            t_fwd = 0.095 if is_jump_apex_plan else 0.145
            for j in (0, 1, 2, 4):
                vj = float(dq_whip[j])
                if vj > 1e-6:
                    t_back = min(t_back, max(0.0, (float(qt[j]) - float(lo_rad[j]) - 1e-4) / vj))
                    t_fwd = min(t_fwd, max(0.0, (float(hi_rad[j]) - float(qt[j]) - 1e-4) / vj))
                elif vj < -1e-6:
                    t_back = min(t_back, max(0.0, (float(hi_rad[j]) - float(qt[j]) - 1e-4) / (-vj)))
                    t_fwd = min(t_fwd, max(0.0, (float(qt[j]) - float(lo_rad[j]) - 1e-4) / (-vj)))
            u_hit_frac = t_back / max(1e-6, t_back + t_fwd)
            q_ready_rad = np.clip(qt - t_back * dq_whip, lo_rad, hi_rad)
            q_smash_rad = np.clip(qt + t_fwd * dq_whip, lo_rad, hi_rad)
            if _check_6dof_arm_clearance(qt, bp_arr, R_wb, calib):
                for _ in range(3):
                    ok_r = _check_6dof_arm_clearance(q_ready_rad, bp_arr, R_wb, calib)
                    ok_s = _check_6dof_arm_clearance(q_smash_rad, bp_arr, R_wb, calib)
                    if ok_r and ok_s:
                        break
                    if not ok_r:
                        t_back *= 0.55
                    if not ok_s:
                        t_fwd *= 0.55
                    u_hit_frac = t_back / max(1e-6, t_back + t_fwd)
                    q_ready_rad = np.clip(qt - t_back * dq_whip, lo_rad, hi_rad)
                    q_smash_rad = np.clip(qt + t_fwd * dq_whip, lo_rad, hi_rad)
            v_whip_n = float(np.dot(R_wb @ (jv_b @ dq_whip), nf_w))

            clearance_ok = (
                _check_6dof_arm_clearance(q_ready_rad, bp_arr, R_wb, calib)
                and _check_6dof_arm_clearance(qt, bp_arr, R_wb, calib)
                and _check_6dof_arm_clearance(q_smash_rad, bp_arr, R_wb, calib)
                and float(c_hit[2]) >= float(bp_arr[2]) + 0.34
                and float(c_hit[0] - bp_arr[0]) >= 0.10
            )
            ori_ok = (face_tilt_deg >= float(min_face_tilt_deg)) and (norm_err_deg <= float(max_normal_err_deg))
            feasible = bool(clearance_ok and err_m <= float(max_acceptable_err_m) and ori_ok)

            reason = "ok"
            if not clearance_ok:
                reason = f"clearance_violation:hit_z={c_hit[2]:.2f}m"
            elif err_m > float(max_acceptable_err_m):
                reason = f"out_of_reach:err={err_m:.3f}m>{max_acceptable_err_m:.2f}m"
            elif face_tilt_deg < float(min_face_tilt_deg):
                reason = f"flat_racket_face:tilt={face_tilt_deg:.1f}deg<{min_face_tilt_deg:.1f}deg"
            elif norm_err_deg > float(max_normal_err_deg):
                reason = f"normal_misaligned:err={norm_err_deg:.1f}deg>{max_normal_err_deg:.1f}deg"

            # Strong branch-continuity & low-J1 preference so mid-air re-aiming NEVER flips 40-60 deg
            # between competing 6-DoF wrist branches (impossible to track at 177 deg/s in 120 ms!).
            cont_pen = 0.065 * float(np.linalg.norm(qt - q_ref_rad)) if q_ref_rad is not None else 0.0
            j1_deg_cur = math.degrees(float(qt[0]))
            j2_deg_cur = math.degrees(float(qt[1]))
            j3_deg_cur = math.degrees(float(qt[2]))
            cg_pen = (
                0.00005 * max(0.0, j2_deg_cur - 92.0)
                + 0.00004 * max(0.0, -j3_deg_cur - 115.0)
                + 0.0012 * max(0.0, abs(j1_deg_cur) - 22.0)
            )
            cost = err_m + 0.0012 * norm_err_deg + cont_pen + cg_pen + (0.0 if feasible else 5.0)
            if cost < best_cost:
                best_cost = cost
                solve_ms = (time.perf_counter() - t0) * 1000.0
                best_plan = InterceptArmPlan(
                    feasible=feasible,
                    target_xyz_w=(round(float(tgt[0]), 4), round(float(tgt[1]), 4), round(float(tgt[2]), 4)),
                    achieved_xyz_w=(round(float(c_hit[0]), 4), round(float(c_hit[1]), 4), round(float(c_hit[2]), 4)),
                    position_error_m=round(err_m, 4),
                    racket_normal_w=(round(float(nw_raw[0]), 4), round(float(nw_raw[1]), 4), round(float(nw_raw[2]), 4)),
                    q_ready_deg=tuple(round(float(v), 2) for v in np.rad2deg(q_ready_rad)),
                    q_hit_deg=tuple(round(float(v), 2) for v in np.rad2deg(qt)),
                    q_smash_deg=tuple(round(float(v), 2) for v in np.rad2deg(q_smash_rad)),
                    clearance_ok=clearance_ok,
                    solve_ms=round(solve_ms, 3),
                    reason=reason,
                    face_tilt_deg=round(face_tilt_deg, 2),
                    normal_error_deg=round(norm_err_deg, 2),
                    desired_normal_w=(round(float(n_des_w[0]), 4), round(float(n_des_w[1]), 4), round(float(n_des_w[2]), 4)),
                    whip_normal_speed_mps=round(v_whip_n, 3),
                    u_hit_frac=round(u_hit_frac, 4),
                )
            # When warm-started mid-shot (`q_ref_rad` seed idx 0) already achieves <8 mm & <14 deg on the
            # same branch, exit immediately in <0.45 ms (zero multi-seed branch flips & zero control stalls!)
            if (
                q_ref_rad is not None
                and idx_s == 0
                and feasible
                and err_m <= 0.0080
                and norm_err_deg <= 14.0
            ):
                break
            if (
                feasible
                and err_m <= 0.0040
                and norm_err_deg <= 6.5
                and j2_deg_cur <= 116.0
                and j3_deg_cur >= -118.0
                and abs(j1_deg_cur) <= 32.0
            ):
                break
        assert best_plan is not None
        return best_plan

    lo_rad = np.deg2rad(SAFE_STRIKE_BOUNDS_DEG[:, 0])
    hi_rad = np.deg2rad(SAFE_STRIKE_BOUNDS_DEG[:, 1])
    base_pos_w = eff_base_pos_w
    base_rpy = (0.0, math.radians(float(base_pitch_deg)), 0.0)
    active = (0, 1, 2, 4)  # J1, J2, J3, J5
    arm_orig_x = -0.017 if eff_mode == "measured_calibrated" else float(PIPER_ARM_ORIGIN_M[0])

    # Warm-start J1 toward target azimuth + two overhead seeds (mid-forward & high-overhead)
    dx = max(0.15, float(tgt[0]) - float(base_pos_w[0]) - arm_orig_x)
    dy = float(tgt[1]) - float(base_pos_w[1])
    j1_init = float(np.clip(math.atan2(dy, dx), lo_rad[0], hi_rad[0]))

    # Mild null-space orientation preference for forward-downward smash:
    # `nrm` is the back-side normal (`-nrm` is the front striking stringbed moving +X forward!),
    # so `des_normal = [-0.82*cos(j1), -0.82*sin(j1), +0.57]` prefers a -35 deg downward front smash face
    # while position dominates by >50x (<3 mm IK accuracy!).
    des_normal = np.array([-math.cos(j1_init) * 0.82, -math.sin(j1_init) * 0.82, 0.57], dtype=np.float64)
    des_normal /= np.linalg.norm(des_normal)
    nrm_w = 0.018
    eps = 1e-4
    lam = 0.03

    seeds_deg = (
        NOMINAL_STRIKE_SEED_DEG,
        np.array([0.0, 58.0, -130.0, 0.0, -45.0, 0.0], dtype=np.float64),
    )
    bp_arr = np.asarray(base_pos_w, dtype=np.float64).reshape(3)
    R_wb_base = _rot_xyz(float(base_rpy[0]), float(base_rpy[1]), float(base_rpy[2]))
    use_analytical_jac = bool(calib is not None or eff_mode == "measured_calibrated")
    best_q = None
    best_err = float("inf")
    for seed_idx, seed_deg in enumerate(seeds_deg):
        q_try = np.deg2rad(seed_deg).copy()
        q_try[0] = j1_init
        eff_iters = min(int(max_iters), 8 if use_analytical_jac else 16)
        for _ in range(eff_iters):
            if use_analytical_jac:
                p_b, _n_b, R_b, jv_b, jw_b = calibrated_arm_fk_and_jacobian_body(q_try, calib=calib)
                c = bp_arr + R_wb_base @ p_b
                nrm = (R_wb_base @ R_b)[:, 0]
                nrm = nrm / max(1e-12, float(np.linalg.norm(nrm)))
            else:
                c, nrm, _ = full_racket_forward_numpy(
                    q_try, base_pos_w=base_pos_w, base_rpy_rad=base_rpy, calib=calib, geometry_mode=eff_mode
                )
            pos_err = tgt - c
            if float(np.linalg.norm(pos_err)) < 0.003:
                break
            nrm_err = (des_normal - nrm) * nrm_w

            jac = np.zeros((6, len(active)), dtype=np.float64)
            if use_analytical_jac:
                jv_w = R_wb_base @ jv_b
                jw_w = R_wb_base @ jw_b
                for col, j_idx in enumerate(active):
                    jac[:3, col] = jv_w[:, j_idx]
                    jac[3:, col] = np.cross(jw_w[:, j_idx], nrm) * nrm_w
            else:
                for col, j_idx in enumerate(active):
                    qp = q_try.copy()
                    qp[j_idx] += eps
                    cp, np_, _ = full_racket_forward_numpy(
                        qp, base_pos_w=base_pos_w, base_rpy_rad=base_rpy, calib=calib, geometry_mode=eff_mode
                    )
                    jac[:3, col] = (cp - c) / eps
                    jac[3:, col] = ((np_ - nrm) * nrm_w) / eps

            rhs = np.concatenate((pos_err, nrm_err))
            jt = jac.T
            dq_act = np.linalg.solve(jt @ jac + (lam * lam) * np.eye(len(active)), jt @ rhs)
            dq_act = np.clip(dq_act, -0.35, 0.35)
            max_delta = 0.0
            for col, j_idx in enumerate(active):
                old_v = float(q_try[j_idx])
                new_v = float(np.clip(old_v + dq_act[col], lo_rad[j_idx], hi_rad[j_idx]))
                q_try[j_idx] = new_v
                max_delta = max(max_delta, abs(new_v - old_v))
            # Stop immediately once clamped on joint bounds (100% deterministic iteration count!)
            if max_delta < 5e-4:
                break
        c_try, _, _ = full_racket_forward_numpy(
            q_try, base_pos_w=base_pos_w, base_rpy_rad=base_rpy, calib=calib, geometry_mode=eff_mode
        )
        e_try = float(np.linalg.norm(tgt - c_try))
        if e_try < best_err:
            best_err = e_try
            best_q = q_try.copy()
            if best_err < 0.004:
                break

    assert best_q is not None
    q = best_q
    c_hit, n_hit, _ = full_racket_forward_numpy(
        q, base_pos_w=base_pos_w, base_rpy_rad=base_rpy, calib=calib, geometry_mode=eff_mode
    )
    err_m = float(np.linalg.norm(tgt - c_hit))
    q_hit_deg = np.rad2deg(q)

    # Construct symmetric, upright, spine-centered ready pose:
    # - On High-Z jump-smash apex (`base_pos_w[2] >= 0.52 m`), deeper back-cock (J2≈44°, J3≈-143°, J5≈-56°)
    #   gives a full 32..45 deg overhead whip stroke EVEN on Z=1.58..1.72 m balls with <3 mm collinear pass-through!
    # - On legacy mid-Z apex (`base_pos_w[2] < 0.52 m`), keep J2_ready≈52° for Stage 3/4/10B lead timing parity.
    is_highz_apex = float(base_pos_w[2]) >= 0.52
    if is_highz_apex:
        q_ready_deg = np.array(
            [
                0.0,
                float(np.clip(min(44.0, q_hit_deg[1] - 16.0), 38.0, 50.0)),
                float(np.clip(min(-143.0, q_hit_deg[2] - 12.0), -150.0, -134.0)),
                0.0,
                float(np.clip(min(-56.0, q_hit_deg[4] - 12.0), -64.0, -46.0)),
                0.0,
            ],
            dtype=np.float64,
        )
        u_hit_vec = np.array([0.55, 0.56, 0.56, 1.0, 0.56, 1.0], dtype=np.float64)
        raw_smash = q_ready_deg + (q_hit_deg - q_ready_deg) / u_hit_vec
        q_smash_deg = np.array(
            [
                float(np.clip(raw_smash[0], -38.0, 38.0)),
                float(np.clip(raw_smash[1], 68.0, 86.0)),
                float(np.clip(raw_smash[2], -128.0, -92.0)),
                0.0,
                float(np.clip(raw_smash[4], -46.0, -12.0)),
                0.0,
            ],
            dtype=np.float64,
        )
    else:
        q_ready_deg = np.array(
            [
                0.0,
                float(np.clip(min(52.0, q_hit_deg[1] - 10.0), 48.0, 56.0)),
                float(np.clip(min(-138.0, q_hit_deg[2] - 8.0), -144.0, -132.0)),
                0.0,
                float(np.clip(min(-48.0, q_hit_deg[4] - 6.0), -54.0, -44.0)),
                0.0,
            ],
            dtype=np.float64,
        )
        u_hit_vec = np.array([0.55, 0.65, 0.65, 1.0, 0.65, 1.0], dtype=np.float64)
        raw_smash = q_ready_deg + (q_hit_deg - q_ready_deg) / u_hit_vec
        q_smash_deg = np.array(
            [
                float(np.clip(raw_smash[0], -38.0, 38.0)),
                float(np.clip(max(raw_smash[1], q_hit_deg[1] + 10.0), 74.0, 86.0)),
                float(np.clip(max(raw_smash[2], q_hit_deg[2] + 10.0), -118.0, -94.0)),
                0.0,
                float(np.clip(max(raw_smash[4], q_hit_deg[4] + 8.0), -38.0, -18.0)),
                0.0,
            ],
            dtype=np.float64,
        )

    # Safety clearance verification along ready -> hit -> smash (strictly above Go2 torso/head!)
    clearance_ok = True
    for frac in (0.0, 0.5, 1.0):
        q_chk = np.deg2rad(q_ready_deg + frac * (q_smash_deg - q_ready_deg))
        c_chk, _, _ = full_racket_forward_numpy(q_chk, base_pos_w=(0.0, 0.0, 0.30), base_rpy_rad=(0.0, 0.0, 0.0))
        if c_chk[2] < 0.58:
            clearance_ok = False
            break
    if c_hit[2] < float(base_pos_w[2]) + 0.34 or (c_hit[0] - float(base_pos_w[0])) < 0.15:
        clearance_ok = False

    feasible = bool(clearance_ok and err_m <= max_acceptable_err_m)
    reason = "ok"
    if not clearance_ok:
        reason = f"clearance_violation:hit_z={c_hit[2]:.2f}m"
    elif err_m > max_acceptable_err_m:
        reason = f"out_of_reach:err={err_m:.3f}m>{max_acceptable_err_m:.2f}m"

    solve_ms = (time.perf_counter() - t0) * 1000.0
    return InterceptArmPlan(
        feasible=feasible,
        target_xyz_w=(round(float(tgt[0]), 4), round(float(tgt[1]), 4), round(float(tgt[2]), 4)),
        achieved_xyz_w=(round(float(c_hit[0]), 4), round(float(c_hit[1]), 4), round(float(c_hit[2]), 4)),
        position_error_m=round(err_m, 4),
        racket_normal_w=(round(float(n_hit[0]), 4), round(float(n_hit[1]), 4), round(float(n_hit[2]), 4)),
        q_ready_deg=tuple(round(float(v), 2) for v in q_ready_deg),
        q_hit_deg=tuple(round(float(v), 2) for v in q_hit_deg),
        q_smash_deg=tuple(round(float(v), 2) for v in q_smash_deg),
        clearance_ok=clearance_ok,
        solve_ms=round(solve_ms, 3),
        reason=reason,
    )


@dataclass(frozen=True)
class ShuttleDragConfig:
    """Quadratic aerodynamic drag model for badminton shuttlecock prediction.

    Default `drag_k = 0.5 * rho * Cd * A / m` defaults to real feathered shuttlecock
    (`v_terminal = sqrt(g / drag_k) ≈ 6.8 m/s` -> `drag_k ≈ 0.212 m^-1`), and can also be
    instantiated directly from QuadSmash sim `ShuttlecockParams` (`drag_k ≈ 0.0254 m^-1`).
    """

    drag_k: float = 0.212
    gravity_z: float = -9.81

    @classmethod
    def from_terminal_velocity(cls, v_terminal_mps: float = 6.8, gravity_z: float = -9.81) -> "ShuttleDragConfig":
        if v_terminal_mps <= 0.5:
            raise ValueError("v_terminal_mps must be > 0.5")
        return cls(drag_k=abs(gravity_z) / (v_terminal_mps * v_terminal_mps), gravity_z=gravity_z)

    @classmethod
    def from_quadsmash_sim(cls) -> "ShuttleDragConfig":
        # Matches quadsmash/physics/shuttlecock.py: m=0.0052, Cd=0.12, rho=1.225, A=0.0018
        drag_k = 0.5 * 1.225 * 0.12 * 0.0018 / 0.0052
        return cls(drag_k=drag_k, gravity_z=-9.81)


@dataclass(frozen=True)
class PredictedIntercept:
    """Predicted shuttlecock intercept inside the robot's reachable overhead strike box."""

    reachable: bool
    dt_to_hit_s: float
    hit_xyz_w: tuple[float, float, float]
    hit_vel_w: tuple[float, float, float]
    arm_plan: InterceptArmPlan | None
    reason: str = "ok"
    t_meas_s: float | None = None
    t_hit_abs_s: float | None = None
    ball_age_ms: float = 0.0
    ball_valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "reachable": self.reachable,
            "dt_to_hit_s": round(self.dt_to_hit_s, 4),
            "hit_xyz_w": self.hit_xyz_w,
            "hit_vel_w": self.hit_vel_w,
            "arm_plan": self.arm_plan.to_dict() if self.arm_plan is not None else None,
            "reason": self.reason,
            "t_meas_s": None if self.t_meas_s is None else round(float(self.t_meas_s), 6),
            "t_hit_abs_s": None if self.t_hit_abs_s is None else round(float(self.t_hit_abs_s), 6),
            "ball_age_ms": round(float(self.ball_age_ms), 2),
            "ball_valid": bool(self.ball_valid),
        }


class ClockSyncTracker:
    """Aligns external wall/mocap timestamps to local `time.monotonic()` without absorbing sensor latency.

    CRITICAL P0 DESIGN:
      - `ext_stamp_s` MUST be the sender's transmit timestamp (`t_send_epoch_s`, right before `sendto()`).
      - `self.offset_s = t_local_mono - t_send_epoch_s` tracks ONLY pure PC-to-PC clock skew (+ wire delay).
      - `capture_latency_s` (e.g. FZMotion `(uBroadcastTime - uCameraSyncTime) * 1e-6 ≈ 0.04203 s`)
        is subtracted AFTER clock-offset alignment so the true physical camera exposure age
        (`age_ms = (rx_mono - t_meas_mono) * 1000 ≈ 42 ms`) is NEVER swallowed into `offset_s`!
    """

    def __init__(self, max_residual_ms: float = 2.0):
        self.max_residual_ms = float(max_residual_ms)
        self.offset_s: float | None = None
        self.residual_ms: float = 0.0
        self.last_capture_latency_ms: float = 0.0
        self.samples: int = 0

    def reset(self) -> None:
        self.offset_s = None
        self.residual_ms = 0.0
        self.last_capture_latency_ms = 0.0
        self.samples = 0

    def to_local_monotonic(
        self,
        ext_stamp_s: float,
        rx_mono_s: float,
        *,
        assumed_transport_s: float = 0.0,
        capture_latency_s: float = 0.0,
    ) -> float:
        ext = float(ext_stamp_s)
        rx = float(rx_mono_s)
        cap_lat = max(0.0, float(capture_latency_s))
        self.last_capture_latency_ms = cap_lat * 1000.0
        # If ext_stamp is already near rx_mono_s (within +/-60 s), treat as already on local monotonic clock
        if abs(ext - rx) <= 60.0 and self.offset_s is None:
            self.offset_s = 0.0
            self.residual_ms = 0.0
            self.samples += 1
            return ext - cap_lat
        est_offset = (rx - float(assumed_transport_s)) - ext
        if self.offset_s is None:
            self.offset_s = est_offset
            self.residual_ms = 0.0
        else:
            err_s = est_offset - self.offset_s
            self.residual_ms = float(err_s * 1000.0)
            if err_s < 0.0:
                # Lower-envelope (minimum-delay) clock-offset tracking: a packet cannot be
                # received before it was sent, so a smaller `rx - ext` reveals less OS/network
                # queuing delay and immediately corrects stale startup buffer bias!
                self.offset_s = est_offset
            elif err_s < 0.003:
                # Ultra-gentle upward PLL only on <3 ms crystal clock drift (rejects Wi-Fi burst delay spikes!)
                self.offset_s += 0.005 * err_s
        self.samples += 1
        return (ext + self.offset_s) - cap_lat

    @property
    def sync_ok(self) -> bool:
        return abs(self.residual_ms) <= self.max_residual_ms


class ShuttlecockTrajectoryPredictor:
    """Fast pure-NumPy RK4 shuttlecock propagator + overhead intercept window finder."""

    def __init__(
        self,
        drag: ShuttleDragConfig | None = None,
        *,
        strike_x_range: tuple[float, float] = (0.12, 0.54),
        strike_y_range: tuple[float, float] = (-0.24, 0.24),
        strike_z_range: tuple[float, float] = (1.00, 1.44),
        preferred_xyz: tuple[float, float, float] = DEFAULT_INTERCEPT_TARGET_XYZ,
        apex_base_pos_w: tuple[float, float, float] | None = None,
        apex_base_pitch_deg: float = DEFAULT_APEX_BASE_PITCH_DEG,
        dist_to_net_m: float = 1.10,
        calib: JointCalibrationProfile | None = None,
        geometry_mode: str = "legacy_v4_r3",
        max_ball_age_ms: float = 90.0,
        skip_arm_ik: bool = False,
    ):
        self.drag = drag or ShuttleDragConfig()
        self.strike_x_range = strike_x_range
        self.strike_y_range = strike_y_range
        self.strike_z_range = strike_z_range
        self.preferred_xyz = np.asarray(preferred_xyz, dtype=np.float64)
        self.calib = calib
        self.geometry_mode = "measured_calibrated" if calib is not None else geometry_mode
        eff_ap = (
            (STAGE10A_REAL_APEX_BASE_POS_M if self.geometry_mode == "measured_calibrated" else DEFAULT_APEX_BASE_POS_M)
            if apex_base_pos_w is None
            else apex_base_pos_w
        )
        self.apex_base_pos_w = tuple(float(v) for v in eff_ap)
        self.apex_base_pitch_deg = float(apex_base_pitch_deg)
        self.dist_to_net_m = float(dist_to_net_m)
        self.max_ball_age_ms = float(max_ball_age_ms)
        self.skip_arm_ik = bool(skip_arm_ik)
        self._last_pos: np.ndarray | None = None
        self._last_stamp: float | None = None
        self._vel_est: np.ndarray | None = None
        self._pos_hist: list[tuple[float, np.ndarray]] = []
        self._shot_hist: list[tuple[float, np.ndarray]] = []
        self._ode_p0: np.ndarray | None = None
        self._ode_v0: np.ndarray | None = None
        self._fit_pos_now: np.ndarray | None = None
        self.last_ode_rmse_m: float = float("nan")
        self._filt_hit_xyz: np.ndarray | None = None
        self._filt_hit_wall_t: float | None = None
        self._last_ik_xyz: np.ndarray | None = None
        self._last_ik_base_pos: np.ndarray | None = None
        self._last_ik_plan: InterceptArmPlan | None = None
        self._last_ik_wall_t: float = 0.0

    def reset_tracker(self) -> None:
        self._last_pos = None
        self._last_stamp = None
        self._vel_est = None
        self._pos_hist.clear()
        self._shot_hist.clear()
        self._ode_p0 = None
        self._ode_v0 = None
        self._fit_pos_now = None
        self.last_ode_rmse_m = float("nan")
        self._filt_hit_xyz = None
        self._filt_hit_wall_t = None
        self._last_ik_xyz = None
        self._last_ik_base_pos = None
        self._last_ik_plan = None
        self._last_ik_wall_t = 0.0

    def _solve_ik_cached(
        self,
        target_xyz: np.ndarray,
        *,
        tol_m: float = 0.005,
        min_period_s: float = 0.015,
        v_in_w: np.ndarray | tuple[float, float, float] | None = None,
        base_pos_w: tuple[float, float, float] | None = None,
        base_pitch_deg: float | None = None,
        base_roll_deg: float = 0.0,
        base_yaw_deg: float = 0.0,
    ) -> InterceptArmPlan:
        """Cache IK strictly when BOTH `||tgt - last_xyz|| <= tol_m` AND age `< min_period_s`.

        NEVER reuses stale joint angles when target moves `> tol_m` (fixes the `or min_period_s`
        10 cm stale-cache bug!), and always reports true `||tgt - achieved_xyz_w||` error!
        """
        tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        eff_base = self.apex_base_pos_w if base_pos_w is None else tuple(float(v) for v in base_pos_w)
        eff_pitch = self.apex_base_pitch_deg if base_pitch_deg is None else float(base_pitch_deg)
        if self.skip_arm_ik:
            ready_deg = (0.0, 75.0, -105.0, 0.0, -20.0, 0.0)
            return InterceptArmPlan(
                feasible=True,
                target_xyz_w=(round(float(tgt[0]), 4), round(float(tgt[1]), 4), round(float(tgt[2]), 4)),
                achieved_xyz_w=(round(float(tgt[0]), 4), round(float(tgt[1]), 4), round(float(tgt[2]), 4)),
                position_error_m=0.0,
                racket_normal_w=(1.0, 0.0, 0.0),
                q_ready_deg=ready_deg,
                q_hit_deg=ready_deg,
                q_smash_deg=ready_deg,
                clearance_ok=True,
                solve_ms=0.0,
                reason="ok_end_to_end_rl",
            )
        now_t = time.perf_counter()
        eff_tol = min(float(tol_m), 0.008)  # hard-cap cache radius to <=8 mm even if caller passes 0.03!
        base_arr = np.asarray(eff_base, dtype=np.float64)
        base_same = (
            self._last_ik_base_pos is not None
            and float(np.linalg.norm(base_arr - self._last_ik_base_pos)) <= 0.008
            and abs(float(base_roll_deg)) <= 1.0
            and abs(float(base_yaw_deg)) <= 1.0
        )
        if (
            self._last_ik_xyz is not None
            and self._last_ik_plan is not None
            and base_same
            and float(np.linalg.norm(tgt - self._last_ik_xyz)) <= eff_tol
            and (min_period_s <= 0.0 or (now_t - self._last_ik_wall_t) < min_period_s)
        ):
            p = self._last_ik_plan
            true_err = float(np.linalg.norm(tgt - np.asarray(p.achieved_xyz_w, dtype=np.float64)))
            return InterceptArmPlan(
                feasible=bool(p.feasible and true_err <= 0.09),
                target_xyz_w=(round(float(tgt[0]), 4), round(float(tgt[1]), 4), round(float(tgt[2]), 4)),
                achieved_xyz_w=p.achieved_xyz_w,
                position_error_m=round(true_err, 4),
                racket_normal_w=p.racket_normal_w,
                q_ready_deg=p.q_ready_deg,
                q_hit_deg=p.q_hit_deg,
                q_smash_deg=p.q_smash_deg,
                clearance_ok=p.clearance_ok,
                solve_ms=0.0,
                reason=p.reason,
                face_tilt_deg=p.face_tilt_deg,
                normal_error_deg=p.normal_error_deg,
                desired_normal_w=p.desired_normal_w,
                whip_normal_speed_mps=p.whip_normal_speed_mps,
                u_hit_frac=p.u_hit_frac,
            )
        plan = solve_safe_overhead_strike(
            tgt,
            base_pos_w=eff_base,
            base_pitch_deg=eff_pitch,
            base_roll_deg=float(base_roll_deg),
            base_yaw_deg=float(base_yaw_deg),
            v_in_w=v_in_w,
            dist_to_net_m=self.dist_to_net_m,
            q_ref_deg=(self._last_ik_plan.q_hit_deg if self._last_ik_plan is not None else None),
            calib=self.calib,
            geometry_mode=self.geometry_mode,
        )
        self._last_ik_xyz = tgt.copy()
        self._last_ik_base_pos = base_arr.copy()
        self._last_ik_plan = plan
        self._last_ik_wall_t = now_t
        return plan

    def _fit_ballistic_ode(self) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Fit exact quadratic-drag ODE `a = g - k*|v|*v` to `_shot_hist` via <0.4 ms vectorized (7,3) RK4 Gauss-Newton.

        Bridges pre-blind-zone ascent and post-blind-zone descent seamlessly on one physical arc,
        suppressing single-frame marker noise & eliminating derivative lag/amplification.
        """
        n_pts = len(self._shot_hist)
        if n_pts < 5:
            return None
        t0_s = float(self._shot_hist[0][0])
        taus = np.asarray([ts - t0_s for ts, _ in self._shot_hist], dtype=np.float64)
        span = float(taus[-1])
        if span < 0.030 or span > 1.35:
            return None
        pts = np.asarray([pt for _, pt in self._shot_hist], dtype=np.float64)
        k_drag = float(self.drag.drag_k)
        g_z = float(self.drag.gravity_z)

        if self._ode_p0 is not None and self._ode_v0 is not None and np.all(np.isfinite(self._ode_v0)):
            p0 = self._ode_p0.copy()
            v0 = self._ode_v0.copy()
            n_iters = 1
        else:
            p0 = pts[0].copy()
            # Secant + gravity/drag warm-start over initial sub-window
            k_init = min(n_pts - 1, 6)
            dt_i = max(float(taus[k_init]), 1e-3)
            v0 = (pts[k_init] - pts[0]) / dt_i - np.array([0.0, 0.0, 0.5 * g_z * dt_i], dtype=np.float64)
            v0 *= 1.0 + 0.35 * k_drag * float(np.linalg.norm(v0)) * dt_i
            n_iters = 2

        n_steps = max(3, int(math.ceil(span / 0.065)) + 1)
        grid_dt = span / (n_steps - 1)
        half_dt = 0.5 * grid_dt
        sixth_dt = grid_dt / 6.0
        idx_f = taus / max(grid_dt, 1e-9)
        idx0 = np.clip(np.floor(idx_f).astype(int), 0, n_steps - 2)
        frac = (idx_f - idx0)[:, None, None]
        eps = 1e-3
        inv_eps = 1.0 / eps
        g_vec = np.array([[0.0, 0.0, g_z]], dtype=np.float64)
        eye6 = 1e-4 * np.eye(6, dtype=np.float64)

        P_end = p0
        V_end = v0
        nom_f = pts
        for _ in range(n_iters):
            P = np.repeat(p0[None, :], 7, axis=0)
            V = np.repeat(v0[None, :], 7, axis=0)
            P[1, 0] += eps
            P[2, 1] += eps
            P[3, 2] += eps
            V[4, 0] += eps
            V[5, 1] += eps
            V[6, 2] += eps
            traj = np.empty((n_steps, 7, 3), dtype=np.float64)
            traj[0] = P
            for s in range(1, n_steps):
                s1 = np.sqrt(np.sum(V * V, axis=1, keepdims=True))
                k1_p, k1_v = V, g_vec - (k_drag * s1) * V
                V2 = V + half_dt * k1_v
                s2 = np.sqrt(np.sum(V2 * V2, axis=1, keepdims=True))
                k2_p, k2_v = V2, g_vec - (k_drag * s2) * V2
                V3 = V + half_dt * k2_v
                s3 = np.sqrt(np.sum(V3 * V3, axis=1, keepdims=True))
                k3_p, k3_v = V3, g_vec - (k_drag * s3) * V3
                V4 = V + grid_dt * k3_v
                s4 = np.sqrt(np.sum(V4 * V4, axis=1, keepdims=True))
                k4_p, k4_v = V4, g_vec - (k_drag * s4) * V4
                P = P + sixth_dt * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
                V = V + sixth_dt * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
                traj[s] = P
            sim_pts = (1.0 - frac) * traj[idx0] + frac * traj[idx0 + 1]
            nom = sim_pts[:, 0, :]
            diff = pts - nom
            pt_err = np.sqrt(np.sum(diff * diff, axis=1))
            w = np.repeat(1.0 / np.maximum(1.0, pt_err / 0.045), 3)
            J = ((sim_pts[:, 1:, :] - nom[:, None, :]) * inv_eps).transpose(0, 2, 1).reshape(n_pts * 3, 6)
            Jw = J * w[:, None]
            rw = diff.reshape(-1) * w
            try:
                delta = np.linalg.solve(Jw.T @ Jw + eye6, Jw.T @ rw)
            except np.linalg.LinAlgError:
                return None
            if not np.all(np.isfinite(delta)):
                return None
            step_6 = np.concatenate((np.clip(delta[:3], -0.25, 0.25), np.clip(delta[3:], -8.0, 8.0)))
            p0 += step_6[:3]
            v0 += step_6[3:]
            # Exact tangent update at tau_end & sample grid without an extra RK4 rollout!
            J_p_end = ((P[1:] - P[0]) * inv_eps).T  # (3, 6)
            J_v_end = ((V[1:] - V[0]) * inv_eps).T  # (3, 6)
            P_end = P[0] + J_p_end @ step_6
            V_end = V[0] + J_v_end @ step_6
            nom_f = nom + (J @ step_6).reshape(n_pts, 3)

        rmse = float(np.sqrt(np.mean(np.sum((pts - nom_f) ** 2, axis=1))))
        spd_end = float(np.linalg.norm(V_end))
        if not (np.all(np.isfinite(P_end)) and np.all(np.isfinite(V_end)) and 0.5 <= spd_end <= 35.0):
            return None
        self.last_ode_rmse_m = rmse
        if rmse <= 0.090:
            self._ode_p0 = p0.copy()
            self._ode_v0 = v0.copy()
            return P_end, V_end, rmse
        return None

    def update_position_only(
        self,
        pos_xyz: np.ndarray,
        stamp_s: float,
        alpha: float = 0.65,
        *,
        fit_ode: bool = True,
    ) -> np.ndarray | None:
        """Estimate zero-lag instantaneous velocity from consecutive position-only measurements.

        Combines:
          1. Multi-frame physics-informed quadratic-drag RK4 Gauss-Newton fitter (`_fit_ballistic_ode`)
             over the entire current shot (`_shot_hist`, bridging pre- and post-blind-zone frames up to
             `0.55 s` gap) whenever >= 5 frames fit ballistic physics (`rmse <= 90 mm`), eliminating
             Wi-Fi derivative noise & 6.7g early-ascent polynomial bias!
          2. Rolling local quadratic Savitzky-Golay fallback (`< 5` frames or non-ballistic test inputs).
        """
        p = np.asarray(pos_xyz, dtype=np.float64).reshape(3)
        t_now = float(stamp_s)
        self._fit_pos_now = None
        if self._last_pos is None or self._last_stamp is None:
            self._last_pos = p.copy()
            self._last_stamp = t_now
            self._pos_hist = [(t_now, p.copy())]
            self._shot_hist = [(t_now, p.copy())]
            self._ode_p0 = None
            self._ode_v0 = None
            return None
        dt = t_now - self._last_stamp
        if dt <= 1e-4 or dt > 0.85:
            self._last_pos = p.copy()
            self._last_stamp = t_now
            self._vel_est = None
            self._pos_hist = [(t_now, p.copy())]
            self._shot_hist = [(t_now, p.copy())]
            self._ode_p0 = None
            self._ode_v0 = None
            self._filt_hit_xyz = None
            self._filt_hit_wall_t = None
            return None

        # Reset shot history if trajectory jumped backward/reversed (new shot at barrel or racket rebound!)
        if len(self._shot_hist) >= 3:
            shot_vec = self._shot_hist[-1][1][:2] - self._shot_hist[0][1][:2]
            shot_dist = float(np.linalg.norm(shot_vec))
            step_xy = p[:2] - self._shot_hist[-1][1][:2]
            if (shot_dist > 0.20 and float(np.dot(step_xy, shot_vec)) < -0.12 * shot_dist) or (
                dt < 0.12 and float(np.linalg.norm(p - self._shot_hist[-1][1])) > max(0.45, 28.0 * dt)
            ):
                self._pos_hist = [(t_now, p.copy())]
                self._shot_hist = [(t_now, p.copy())]
                self._ode_p0 = None
                self._ode_v0 = None
                self._filt_hit_xyz = None
                self._filt_hit_wall_t = None
                self._vel_est = None
                self._last_pos = p.copy()
                self._last_stamp = t_now
                return None

        # If shuttlecock just fired out of stationary barrel/hand (instantaneous speed >= 5.0 m/s
        # while prior estimated speed was < 3.0 m/s), flush pre-launch barrel frames!
        v_inst = (p - self._last_pos) / dt
        inst_spd = float(np.linalg.norm(v_inst))
        prev_spd = float(np.linalg.norm(self._vel_est)) if self._vel_est is not None else 0.0
        if dt <= 0.30 and inst_spd >= 5.0 and prev_spd < 3.0 and len(self._pos_hist) >= 2:
            self._pos_hist = [(self._last_stamp, self._last_pos.copy()), (t_now, p.copy())]
            self._shot_hist = [(self._last_stamp, self._last_pos.copy()), (t_now, p.copy())]
            self._ode_p0 = None
            self._ode_v0 = None
            self._filt_hit_xyz = None
            self._filt_hit_wall_t = None
            self._vel_est = v_inst
            self._last_pos = p.copy()
            self._last_stamp = t_now
            return self._vel_est.copy()

        # Keep full current-shot buffer across up to 0.85 s apex FOV blind zone (cap at 56 frames / 1.45 s)
        self._shot_hist.append((t_now, p.copy()))
        while len(self._shot_hist) > 56 or (len(self._shot_hist) > 6 and (t_now - self._shot_hist[0][0]) > 1.45):
            self._shot_hist.pop(0)
            self._ode_p0 = None
            self._ode_v0 = None

        if dt > 0.30:
            # Post-blind-zone re-emergence: reset short polynomial window while keeping full _shot_hist!
            self._pos_hist = [(t_now, p.copy())]
        else:
            self._pos_hist.append((t_now, p.copy()))
            while len(self._pos_hist) > 12 or (len(self._pos_hist) > 4 and (t_now - self._pos_hist[0][0]) > 0.090):
                self._pos_hist.pop(0)

        # Primary: multi-frame quadratic-drag ODE fit across all accumulated frames of this shot
        if fit_ode:
            ode_res = self._fit_ballistic_ode()
            if ode_res is not None:
                p_fit, v_fit, _ = ode_res
                self._fit_pos_now = p_fit
                self._vel_est = v_fit
                self._last_pos = p.copy()
                self._last_stamp = t_now
                return self._vel_est.copy()

        # Fallback (< 5 frames or non-ballistic synthetic motion): local quadratic Savitzky-Golay
        span = t_now - self._pos_hist[0][0]
        if len(self._pos_hist) >= 4 and span >= 0.020:
            taus = np.asarray([ts - t_now for ts, _ in self._pos_hist], dtype=np.float64)
            pts = np.asarray([pt for _, pt in self._pos_hist], dtype=np.float64)
            X = np.column_stack([np.ones_like(taus), taus, 0.5 * taus * taus])
            coef, *_ = np.linalg.lstsq(X, pts, rcond=None)
            self._vel_est = coef[1].copy()
        elif dt <= 0.30:
            v_raw = (p - self._last_pos) / dt
            if self._vel_est is None:
                self._vel_est = v_raw
            else:
                self._vel_est = alpha * v_raw + (1.0 - alpha) * self._vel_est
        else:
            self._last_pos = p.copy()
            self._last_stamp = t_now
            return None

        self._last_pos = p.copy()
        self._last_stamp = t_now
        return self._vel_est.copy()

    def _accel(self, vel: np.ndarray) -> np.ndarray:
        spd = float(np.linalg.norm(vel))
        return np.array(
            [
                -self.drag.drag_k * spd * vel[0],
                -self.drag.drag_k * spd * vel[1],
                self.drag.gravity_z - self.drag.drag_k * spd * vel[2],
            ],
            dtype=np.float64,
        )

    def propagate(
        self,
        pos_w: np.ndarray,
        vel_w: np.ndarray,
        *,
        horizon_s: float = 2.0,
        dt_s: float = 0.005,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Integrate shuttlecock trajectory forward via RK4; stops if ball hits ground (z <= 0)."""
        p = np.asarray(pos_w, dtype=np.float64).reshape(3).copy()
        v = np.asarray(vel_w, dtype=np.float64).reshape(3).copy()
        n = max(2, int(round(horizon_s / dt_s)) + 1)
        ts = np.zeros(n, dtype=np.float64)
        ps = np.zeros((n, 3), dtype=np.float64)
        vs = np.zeros((n, 3), dtype=np.float64)
        ps[0] = p
        vs[0] = v
        count = 1
        for k in range(1, n):
            k1_p, k1_v = v, self._accel(v)
            v2 = v + 0.5 * dt_s * k1_v
            k2_p, k2_v = v2, self._accel(v2)
            v3 = v + 0.5 * dt_s * k2_v
            k3_p, k3_v = v3, self._accel(v3)
            v4 = v + dt_s * k3_v
            k4_p, k4_v = v4, self._accel(v4)
            p = p + (dt_s / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
            v = v + (dt_s / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
            ts[k] = k * dt_s
            ps[k] = p
            vs[k] = v
            count = k + 1
            if p[2] <= 0.05:
                break
        return ts[:count], ps[:count], vs[:count]

    def predict_intercept(
        self,
        pos_w: np.ndarray,
        vel_w: np.ndarray,
        *,
        min_dt_s: float = 0.10,
        horizon_s: float = 2.0,
        t_meas_s: float | None = None,
        now_s: float | None = None,
        base_pos_override: tuple[float, float, float] | np.ndarray | None = None,
        base_pitch_deg_override: float | None = None,
        base_roll_deg_override: float = 0.0,
        base_yaw_deg_override: float = 0.0,
        target_z_lock_m: float | None = None,
    ) -> PredictedIntercept:
        """Find best future intercept inside the robot's overhead strike box and solve safe IK.

        When `t_meas_s` (sensor exposure/sample timestamp in monotonic domain) is provided,
        integrates RK4 strictly from `t_meas_s` and computes the absolute impact timestamp:
            `t_hit_abs_s = t_meas_s + dt_RK4(p(t_meas), v(t_meas))`
        so downstream controllers read `t_go = t_hit_abs_s - t_now` with single age compensation.
        """
        age_ms = 0.0
        if t_meas_s is not None and now_s is not None:
            age_ms = max(0.0, (float(now_s) - float(t_meas_s)) * 1000.0)
        p_start = np.asarray(pos_w, dtype=np.float64).reshape(3)
        if (
            self._fit_pos_now is not None
            and self._last_pos is not None
            and float(np.linalg.norm(p_start - self._last_pos)) < 1e-6
        ):
            p_start = self._fit_pos_now
        ts, ps, vs = self.propagate(p_start, vel_w, horizon_s=min(horizon_s, 1.65), dt_s=0.010)
        eff_base = self.apex_base_pos_w if base_pos_override is None else tuple(float(v) for v in base_pos_override)
        eff_pitch = self.apex_base_pitch_deg if base_pitch_deg_override is None else float(base_pitch_deg_override)

        in_box = (
            (ts >= min_dt_s)
            & (ps[:, 0] >= self.strike_x_range[0])
            & (ps[:, 0] <= self.strike_x_range[1])
            & (ps[:, 1] >= self.strike_y_range[0])
            & (ps[:, 1] <= self.strike_y_range[1])
            & (ps[:, 2] >= self.strike_z_range[0])
            & (ps[:, 2] <= self.strike_z_range[1])
        )
        # Always select the intercept point on the ball arc relative to nominal `self.apex_base_pos_w`
        # (and optional post-launch `target_z_lock_m`) so mid-jump `base_pos_override` updates NEVER slide
        # `hit_p` down the arc in a positive-feedback loop; `eff_base` is used strictly for 6-DoF arm IK!
        is_cal = bool(self.calib is not None or self.geometry_mode == "measured_calibrated")
        nom_b = self.apex_base_pos_w
        if is_cal and not self.skip_arm_ik:
            sh_reach = np.array([eff_base[0] + 0.012, eff_base[1] - 0.023, eff_base[2] + 0.193], dtype=np.float64)
            r_sh = np.linalg.norm(ps - sh_reach[None, :], axis=1)
            in_box_reach = in_box & (r_sh >= 0.34) & (r_sh <= 0.845)
            if np.any(in_box_reach):
                in_box = in_box_reach
        idxs = np.where(in_box)[0]
        if len(idxs) == 0:
            return PredictedIntercept(
                reachable=False,
                dt_to_hit_s=-1.0,
                hit_xyz_w=(0.0, 0.0, 0.0),
                hit_vel_w=(0.0, 0.0, 0.0),
                arm_plan=None,
                reason="trajectory_misses_strike_box",
                t_meas_s=t_meas_s,
                t_hit_abs_s=None,
                ball_age_ms=age_ms,
                ball_valid=(age_ms <= self.max_ball_age_ms),
            )
        cand_p = ps[idxs]
        if is_cal and not self.skip_arm_ik:
            if target_z_lock_m is not None:
                ref_xyz = np.array([float(self.preferred_xyz[0]), float(self.preferred_xyz[1]), float(target_z_lock_m)], dtype=np.float64)
                weights = np.array([0.5, 0.6, 5.0], dtype=np.float64)
                dists = np.linalg.norm((cand_p - ref_xyz[None, :]) * weights[None, :], axis=1)
            else:
                sh_nom = np.array([nom_b[0] + 0.012, nom_b[1] - 0.023, nom_b[2] + 0.193], dtype=np.float64)
                r_cand = np.linalg.norm(cand_p - sh_nom[None, :], axis=1)
                if float(nom_b[2]) >= 0.42:
                    # High-Z jump-smash: favor overhead strike near Z=1.48m (r_sh ~ 0.79m), NEVER pull down to Z=1.31m!
                    weights = np.array([0.85, 1.0, 1.65], dtype=np.float64)
                    dists = np.abs(r_cand - 0.79) * 0.6 + np.linalg.norm((cand_p - self.preferred_xyz[None, :]) * weights[None, :], axis=1)
                else:
                    weights = np.array([0.8, 1.0, 1.1], dtype=np.float64)
                    dists = np.abs(r_cand - 0.68) * 1.6 + np.linalg.norm((cand_p - self.preferred_xyz[None, :]) * weights[None, :], axis=1)
        else:
            weights = np.array([1.2, 1.5, 1.0], dtype=np.float64)
            dists = np.linalg.norm((cand_p - self.preferred_xyz[None, :]) * weights[None, :], axis=1)
        best_i = int(idxs[int(np.argmin(dists))])
        hit_p = ps[best_i]
        hit_v = vs[best_i]
        dt_rk4 = float(ts[best_i])
        t_hit_abs = (float(t_meas_s) + dt_rk4) if t_meas_s is not None else None
        plan = self._solve_ik_cached(
            hit_p,
            tol_m=0.005,
            v_in_w=hit_v,
            base_pos_w=eff_base,
            base_pitch_deg=eff_pitch,
            base_roll_deg=float(base_roll_deg_override),
            base_yaw_deg=float(base_yaw_deg_override),
        )
        return PredictedIntercept(
            reachable=plan.feasible,
            dt_to_hit_s=dt_rk4,
            hit_xyz_w=(round(float(hit_p[0]), 4), round(float(hit_p[1]), 4), round(float(hit_p[2]), 4)),
            hit_vel_w=(round(float(hit_v[0]), 4), round(float(hit_v[1]), 4), round(float(hit_v[2]), 4)),
            arm_plan=plan,
            reason=plan.reason,
            t_meas_s=t_meas_s,
            t_hit_abs_s=t_hit_abs,
            ball_age_ms=age_ms,
            ball_valid=(age_ms <= self.max_ball_age_ms),
        )


@dataclass
class TriggerScheduleState:
    """State of the Route B1 external-trigger / lead-time countdown scheduler."""

    mode: str = "ARMED_WAIT"  # ARMED_WAIT | COUNTDOWN | LAUNCH_NOW | EXECUTING | RECOVERED
    shot_index: int = 0
    trigger_source: str = ""
    scheduled_hit_wall_t: float | None = None
    launch_wall_t: float | None = None
    arm_plan: InterceptArmPlan | None = None
    # Monotonic clock & commitment latch telemetry (Section 1.2)
    t_meas_last_s: float | None = None
    t_rx_last_s: float | None = None
    t_hit_abs_s: float | None = None
    ball_seq: int = 0
    ball_age_ms: float = 0.0
    ball_valid: bool = False
    commitment_latched: bool = False
    out_of_order_dropped: int = 0
    stale_packets_seen: int = 0
    last_ball_pos_w: tuple[float, float, float] | None = None
    last_ball_vel_w: tuple[float, float, float] | None = None


class InterceptTriggerScheduler:
    """Coordinates pre-aiming, lead-time countdown, and synchronized jump+swing firing.

    In our calibrated real-robot Stage 3 controller (`t_crouch0=0.80s`, `crouch=0.248s`,
    `push=0.158s`, unidirectional swing passing through `q_hit` near `t_takeoff + 0.10s`):
      - Total lead time from firing jump (`sim_t = 0.80s`) to airborne strike is `lead_time_s ≈ 0.50s`.

    Enforces monotonic absolute impact timestamps (`t_hit_abs = t_meas + dt_RK4`, `t_go = t_hit_abs - t_now`),
    out-of-order rejection, stale-ball extrapolation (`> 50 ms`), and swing commitment latching
    (`t_go <= 180 ms` or executing -> ±15 mm target trust region only).
    """

    def __init__(
        self,
        *,
        lead_time_s: float = DEFAULT_LEAD_TIME_S,
        default_target_xyz: tuple[float, float, float] = DEFAULT_INTERCEPT_TARGET_XYZ,
        apex_base_pos_w: tuple[float, float, float] | None = None,
        predictor: ShuttlecockTrajectoryPredictor | None = None,
        max_ball_age_ms: float = 90.0,
        commitment_window_s: float = 0.180,
        commitment_trust_radius_m: float = 0.015,
        calib: JointCalibrationProfile | None = None,
        geometry_mode: str = "legacy_v4_r3",
    ):
        self.lead_time_s = float(lead_time_s)
        self.default_target_xyz = tuple(float(v) for v in default_target_xyz)
        self.calib = calib
        self.geometry_mode = "measured_calibrated" if calib is not None else geometry_mode
        self.max_ball_age_ms = float(max_ball_age_ms)
        if apex_base_pos_w is not None:
            self.apex_base_pos_w = tuple(float(v) for v in apex_base_pos_w)
        elif predictor is not None:
            self.apex_base_pos_w = tuple(float(v) for v in predictor.apex_base_pos_w)
        elif self.geometry_mode == "measured_calibrated":
            self.apex_base_pos_w = STAGE10A_REAL_APEX_BASE_POS_M
        else:
            self.apex_base_pos_w = DEFAULT_APEX_BASE_POS_M
        self.predictor = predictor or ShuttlecockTrajectoryPredictor(
            apex_base_pos_w=self.apex_base_pos_w,
            calib=self.calib,
            geometry_mode=self.geometry_mode,
            max_ball_age_ms=self.max_ball_age_ms,
        )
        self.commitment_window_s = float(commitment_window_s)
        self.commitment_trust_radius_m = float(commitment_trust_radius_m)
        self.clock_sync = ClockSyncTracker(max_residual_ms=2.0)
        self.state = TriggerScheduleState(
            mode="ARMED_WAIT",
            arm_plan=solve_safe_overhead_strike(
                self.default_target_xyz,
                base_pos_w=self.apex_base_pos_w,
                calib=self.calib,
                geometry_mode=self.geometry_mode,
            ),
        )

    def reset_for_next_shot(self) -> None:
        self.predictor.reset_tracker()
        self.state = TriggerScheduleState(
            mode="ARMED_WAIT",
            shot_index=self.state.shot_index + 1,
            arm_plan=self.state.arm_plan
            or solve_safe_overhead_strike(
                self.default_target_xyz,
                base_pos_w=self.apex_base_pos_w,
                calib=self.calib,
                geometry_mode=self.geometry_mode,
            ),
        )

    def effective_lead_time_s(self, target_z_m: float) -> float:
        """Height-aware lead time: top-down overhead swing crosses high z earlier & low z later."""
        z_ref = float(self.default_target_xyz[2])
        if z_ref >= 1.45:
            # Stage 10A high-Z calibrated whip: avoid launching >20ms early on lower-arc balls!
            dz_offset = float(np.clip(0.25 * (z_ref - float(target_z_m)), -0.04, 0.02))
        else:
            dz_offset = float(np.clip(0.85 * (z_ref - float(target_z_m)), -0.15, 0.10))
        return max(0.36, self.lead_time_s + dz_offset)

    def time_to_go(self, now_s: float) -> float | None:
        """Exact remaining time `t_go = t_hit_abs - now_s` (single-compensation monotonic subtraction)."""
        t_hit = self.state.t_hit_abs_s if self.state.t_hit_abs_s is not None else self.state.scheduled_hit_wall_t
        if t_hit is None:
            return None
        return float(t_hit) - float(now_s)

    def refresh_ball_freshness(self, now_s: float) -> tuple[bool, float]:
        """Update `ball_age_ms` and `ball_valid` at `now_s`; never zeroes out extrapolated state."""
        if self.state.t_meas_last_s is None:
            self.state.ball_valid = False
            self.state.ball_age_ms = float("inf")
            return False, self.state.ball_age_ms
        age_ms = max(0.0, (float(now_s) - float(self.state.t_meas_last_s)) * 1000.0)
        self.state.ball_age_ms = age_ms
        self.state.ball_valid = bool(age_ms <= self.max_ball_age_ms)
        t_go = self.time_to_go(now_s)
        if t_go is not None and t_go <= self.commitment_window_s and self.state.mode in ("COUNTDOWN", "LAUNCH_NOW", "EXECUTING"):
            self.state.commitment_latched = True
        return self.state.ball_valid, age_ms

    def extrapolate_ball_at(self, now_s: float) -> tuple[np.ndarray, np.ndarray] | None:
        """Propagate last valid `(p, v)` forward via RK4 from `t_meas_last_s` to `now_s` (stale-packet fallback)."""
        if (
            self.state.t_meas_last_s is None
            or self.state.last_ball_pos_w is None
            or self.state.last_ball_vel_w is None
        ):
            return None
        dt_extrap = max(0.0, float(now_s) - float(self.state.t_meas_last_s))
        p0 = np.asarray(self.state.last_ball_pos_w, dtype=np.float64)
        v0 = np.asarray(self.state.last_ball_vel_w, dtype=np.float64)
        if dt_extrap <= 1e-5:
            return p0, v0
        dt_step = min(0.005, dt_extrap)
        ts, ps, vs = self.predictor.propagate(p0, v0, horizon_s=dt_extrap, dt_s=dt_step)
        return ps[-1].copy(), vs[-1].copy()

    def handle_manual_trigger(
        self,
        now_s: float,
        *,
        source: str = "manual",
        lead_s: float = 0.0,
        target_xyz: tuple[float, float, float] | None = None,
    ) -> TriggerScheduleState:
        """Schedule or immediately fire a strike from keyboard, Go2 remote, timer, or UDP trigger."""
        if self.state.mode in ("EXECUTING",):
            return self.state
        tgt = self.default_target_xyz if target_xyz is None else tuple(float(v) for v in target_xyz)
        plan = solve_safe_overhead_strike(
            tgt, base_pos_w=self.apex_base_pos_w, calib=self.calib, geometry_mode=self.geometry_mode
        )
        if not plan.feasible:
            # Fall back cleanly to safe default strike rather than risking a bad arm pose!
            plan = solve_safe_overhead_strike(
                self.default_target_xyz,
                base_pos_w=self.apex_base_pos_w,
                calib=self.calib,
                geometry_mode=self.geometry_mode,
            )
        self.state.arm_plan = plan
        self.state.trigger_source = source
        hit_t = float(now_s) + max(0.0, float(lead_s))
        self.state.scheduled_hit_wall_t = hit_t
        self.state.t_hit_abs_s = hit_t
        eff_lead = self.effective_lead_time_s(plan.target_xyz_w[2])
        self.state.launch_wall_t = hit_t - eff_lead
        if self.state.launch_wall_t <= float(now_s) + 1e-4:
            self.state.mode = "LAUNCH_NOW"
            self.state.commitment_latched = True
        else:
            self.state.mode = "COUNTDOWN"
            if (hit_t - float(now_s)) <= self.commitment_window_s:
                self.state.commitment_latched = True
        return self.state

    def handle_pre_aim(self, target_xyz: tuple[float, float, float]) -> InterceptArmPlan:
        """Update pre-takeoff arm aim (`q_ready_deg`) while staying in calm `ARMED_WAIT`."""
        plan = solve_safe_overhead_strike(
            target_xyz, base_pos_w=self.apex_base_pos_w, calib=self.calib, geometry_mode=self.geometry_mode
        )
        if plan.feasible and self.state.mode in ("ARMED_WAIT", "COUNTDOWN") and not self.state.commitment_latched:
            self.state.arm_plan = plan
        return plan

    def handle_ball_state(
        self,
        now_s: float,
        *,
        pos_xyz: np.ndarray | list[float],
        vel_xyz: np.ndarray | list[float] | None = None,
        stamp_s: float | None = None,
        t_meas_mono_s: float | None = None,
        capture_latency_s: float = 0.0,
        seq: int | None = None,
        source: str = "udp_ball",
    ) -> PredictedIntercept | None:
        """Ingest a 3D shuttlecock measurement using monotonic `t_meas` -> `t_hit_abs = t_meas + dt_RK4`.

        Enforces:
          1. Single data-age compensation via `t_meas_mono` with explicit `capture_latency_s`
             subtracted AFTER `ClockSyncTracker` skew alignment so fixed ~42 ms FZMotion broadcast
             latency is NEVER swallowed into clock offset!
          2. Out-of-order rejection (`t_meas_mono < t_meas_last_s`).
          3. Stale-data protection (`age > max_ball_age_ms` sets `ball_valid = False` and keeps last RK4 trajectory).
          4. Swing commitment latch (`mode == EXECUTING` or `t_go <= 180 ms`): never resets launch phase;
             allows only bounded `±15 mm` target refinement inside trust region.
        """
        now_f = float(now_s)
        cap_lat = max(0.0, float(capture_latency_s))
        if t_meas_mono_s is not None:
            t_meas_mono = float(t_meas_mono_s)
        elif stamp_s is None:
            t_meas_mono = now_f - cap_lat
        else:
            t_meas_mono = self.clock_sync.to_local_monotonic(
                float(stamp_s), now_f, capture_latency_s=cap_lat
            )

        # 1. Reject strictly out-of-order (backward timestamp) packets
        if self.state.t_meas_last_s is not None and t_meas_mono < self.state.t_meas_last_s - 1e-6:
            self.state.out_of_order_dropped += 1
            self.refresh_ball_freshness(now_f)
            return None

        # 2. Check data age against stale threshold (default 50 ms)
        age_ms = max(0.0, (now_f - t_meas_mono) * 1000.0)
        self.state.ball_age_ms = age_ms
        self.state.t_rx_last_s = now_f
        self.state.ball_seq = int(seq) if seq is not None else (self.state.ball_seq + 1)
        if age_ms > self.max_ball_age_ms:
            self.state.ball_valid = False
            self.state.stale_packets_seen += 1
            return None

        self.state.t_meas_last_s = t_meas_mono
        self.state.ball_valid = True

        p = np.asarray(pos_xyz, dtype=np.float64).reshape(3)
        if vel_xyz is None:
            v = self.predictor.update_position_only(p, t_meas_mono)
            if v is None:
                self.state.last_ball_pos_w = (float(p[0]), float(p[1]), float(p[2]))
                return None
        else:
            v = np.asarray(vel_xyz, dtype=np.float64).reshape(3)

        self.state.last_ball_pos_w = (float(p[0]), float(p[1]), float(p[2]))
        self.state.last_ball_vel_w = (float(v[0]), float(v[1]), float(v[2]))

        # Compute RK4 prediction strictly from sensor sampling instant `t_meas_mono`!
        pred = self.predictor.predict_intercept(p, v, min_dt_s=0.12, t_meas_s=t_meas_mono, now_s=now_f)

        # Check commitment window (`EXECUTING` or `t_go <= 180 ms`)
        cur_t_go = self.time_to_go(now_f)
        committed = (
            self.state.commitment_latched
            or self.state.mode == "EXECUTING"
            or (cur_t_go is not None and cur_t_go <= self.commitment_window_s and self.state.mode in ("COUNTDOWN", "LAUNCH_NOW"))
        )
        if committed:
            self.state.commitment_latched = True
            # Inside commitment window: NEVER reset launch/swing phase; allow ONLY ±15 mm target trim!
            if pred.reachable and self.state.arm_plan is not None:
                prev_xyz = np.asarray(self.state.arm_plan.target_xyz_w, dtype=np.float64)
                cand_xyz = np.asarray(pred.hit_xyz_w, dtype=np.float64)
                delta = cand_xyz - prev_xyz
                norm_d = float(np.linalg.norm(delta))
                if norm_d > self.commitment_trust_radius_m:
                    delta = delta * (self.commitment_trust_radius_m / norm_d)
                refined_xyz = prev_xyz + delta
                refined_plan = solve_safe_overhead_strike(
                    refined_xyz, base_pos_w=self.apex_base_pos_w, calib=self.calib, geometry_mode=self.geometry_mode
                )
                if refined_plan.feasible:
                    self.state.arm_plan = refined_plan
            return pred

        if pred.reachable and pred.arm_plan is not None:
            raw_hit_xyz = np.asarray(pred.hit_xyz_w, dtype=np.float64)
            # Exact absolute impact timestamp from t_meas (NO double age bias!)
            # Guard against blending with a stale _filt_hit_wall_t from an earlier unlaunched/stray ball (> 0.40 s apart)!
            raw_hit_t = float(t_meas_mono) + float(pred.dt_to_hit_s)
            if (
                self.predictor._filt_hit_xyz is None
                or self.predictor._filt_hit_wall_t is None
                or abs(raw_hit_t - float(self.predictor._filt_hit_wall_t)) > 0.40
            ):
                filt_xyz = raw_hit_xyz
                filt_t = raw_hit_t
            else:
                alpha_hit = 0.45
                filt_xyz = (1.0 - alpha_hit) * self.predictor._filt_hit_xyz + alpha_hit * raw_hit_xyz
                filt_t = (1.0 - alpha_hit) * self.predictor._filt_hit_wall_t + alpha_hit * raw_hit_t
            self.predictor._filt_hit_xyz = filt_xyz
            self.predictor._filt_hit_wall_t = filt_t

            plan = self.predictor._solve_ik_cached(filt_xyz, tol_m=0.025)
            if not plan.feasible:
                plan = pred.arm_plan
            self.state.arm_plan = plan
            self.state.trigger_source = source
            self.state.scheduled_hit_wall_t = filt_t
            self.state.t_hit_abs_s = filt_t
            self.state.launch_wall_t = filt_t - self.effective_lead_time_s(float(filt_xyz[2]))
            t_go_new = filt_t - now_f
            if t_go_new <= self.commitment_window_s:
                self.state.commitment_latched = True
            if self.state.launch_wall_t <= now_f + 0.005:
                self.state.mode = "LAUNCH_NOW"
                self.state.commitment_latched = True
            else:
                self.state.mode = "COUNTDOWN"
        return pred

    def cancel_pending(self) -> None:
        if self.state.mode == "COUNTDOWN" and not self.state.commitment_latched:
            self.state.mode = "ARMED_WAIT"
            self.state.scheduled_hit_wall_t = None
            self.state.t_hit_abs_s = None
            self.state.launch_wall_t = None

    def poll_launch(self, now_s: float) -> bool:
        """Return True on the exact 100 Hz tick when jump+swing execution must start."""
        if self.state.mode == "LAUNCH_NOW":
            self.state.mode = "EXECUTING"
            self.state.commitment_latched = True
            return True
        if self.state.mode == "COUNTDOWN" and self.state.launch_wall_t is not None:
            if float(now_s) >= self.state.launch_wall_t - 0.002:
                self.state.mode = "EXECUTING"
                self.state.commitment_latched = True
                return True
        return False


class InterceptUdpReceiver:
    """Non-blocking UDP JSON listener for external triggers, pre-aim, ball states, or remote E-stop."""

    def __init__(self, host: str = "0.0.0.0", port: int = 15555):
        self.host = host
        self.port = int(port)
        self._sock: socket.socket | None = None

    def open(self) -> int:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.setblocking(False)
        self._sock = sock
        return int(sock.getsockname()[1])

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def __enter__(self) -> "InterceptUdpReceiver":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def poll_messages(self, max_packets: int = 32) -> list[dict[str, Any]]:
        if self._sock is None:
            return []
        msgs: list[dict[str, Any]] = []
        for _ in range(max_packets):
            try:
                raw, _addr = self._sock.recvfrom(4096)
            except BlockingIOError:
                break
            except OSError:
                break
            try:
                obj = json.loads(raw.decode("utf-8"))
                if isinstance(obj, dict):
                    msgs.append(obj)
            except Exception:
                continue
        return msgs


def _orthonormalize_rot_batch(rot_batch: np.ndarray) -> np.ndarray:
    """Fast vectorized Gram-Schmidt orthonormalization for `(N, 3, 3)` right-handed rotation matrices."""
    c0 = rot_batch[:, :, 0]
    c0 = c0 / np.maximum(1e-12, np.linalg.norm(c0, axis=1, keepdims=True))
    c1 = rot_batch[:, :, 1] - np.sum(rot_batch[:, :, 1] * c0, axis=1, keepdims=True) * c0
    c1 = c1 / np.maximum(1e-12, np.linalg.norm(c1, axis=1, keepdims=True))
    c2 = np.cross(c0, c1)
    return np.stack((c0, c1, c2), axis=2)


def evaluate_racket_shuttle_impact(
    ball_times_s: np.ndarray | list[float],
    ball_pos_w: np.ndarray | list[list[float]],
    racket_times_s: np.ndarray | list[float],
    racket_pos_w: np.ndarray | list[list[float]],
    racket_rot_w: np.ndarray | list[np.ndarray],
    *,
    racket_vel_w: np.ndarray | None = None,
    ball_vel_w: np.ndarray | None = None,
    string_ry_m: float = float(RACKET_STRING_HALF_EXTENTS_M[1]),
    string_rz_m: float = float(RACKET_STRING_HALF_EXTENTS_M[2]),
    contact_half_thick_m: float = 0.024,
    min_smash_tilt_deg: float = 48.0,
    min_closing_speed_mps: float = 1.2,
    restitution: float = 0.58,
    tangential_retention: float = 0.22,
    net_x_m: float = 1.10,
    net_height_m: float = 1.20,
    drag_cfg: ShuttleDragConfig | None = None,
) -> dict[str, Any]:
    """Rigorous simultaneous 3D stringbed plane-crossing, face-orientation & velocity-jump impact evaluator.

    Replaces center-to-center minimum-distance approximations with simultaneous physical checks:
      1. Synchronized 1 ms sub-stepped evaluation where raw ball & racket samples are both fresh (`<= 45 ms`).
      2. Stringbed plane contact (`|dn| <= contact_half_thick_m`, covering both live rebound & offline pass-through).
      3. Elliptical stringbed inclusion (`sqrt((dy / 0.0915)^2 + (dz / 0.1165)^2) <= 1.0`, or `<= 1.20` frame graze).
      4. Effective forward/downward smash face (`face_tilt_deg >= min_smash_tilt_deg`, `n_x >= 0.45`, rejecting flat trays!).
      5. Positive approaching normal closing velocity (`(v_racket - v_ball) · n_face >= min_closing_speed_mps`).
      6. Post-impact shuttlecock velocity jump (`dv_x >= +2.0 m/s` or `vx_post > +0.5 m/s`) when post-hit mocap exists.
    """
    empty: dict[str, Any] = {
        "valid_overlap": False,
        "plane_contact": False,
        "in_stringbed": False,
        "rim_graze": False,
        "geometric_stringbed_hit": False,
        "effective_smash_face": False,
        "effective_smash_hit": False,
        "mocap_rebound_confirmed": False,
        "t_impact_s": float("nan"),
        "min_3d_cm": float("inf"),
        "normal_dist_cm": float("inf"),
        "inplane_dy_cm": float("inf"),
        "inplane_dz_cm": float("inf"),
        "ellip_ratio": float("inf"),
        "face_tilt_deg": 0.0,
        "downward_angle_deg": 0.0,
        "closing_normal_mps": 0.0,
        "dvx_meas_mps": 0.0,
        "pred_over_net": False,
        "pred_net_z_m": float("nan"),
        "pred_land_xy": (float("nan"), float("nan")),
    }
    tb = np.asarray(ball_times_s, dtype=np.float64).reshape(-1)
    pb = np.asarray(ball_pos_w, dtype=np.float64).reshape(-1, 3)
    tr = np.asarray(racket_times_s, dtype=np.float64).reshape(-1)
    pr = np.asarray(racket_pos_w, dtype=np.float64).reshape(-1, 3)
    rr = np.asarray(racket_rot_w, dtype=np.float64).reshape(-1, 3, 3)
    if tb.size != pb.shape[0] or tr.size != pr.shape[0] or tr.size != rr.shape[0]:
        return empty

    mb = np.isfinite(tb) & np.all(np.isfinite(pb), axis=1)
    mr = np.isfinite(tr) & np.all(np.isfinite(pr), axis=1) & np.all(np.isfinite(rr.reshape(-1, 9)), axis=1)
    tb, pb = tb[mb], pb[mb]
    tr, pr, rr = tr[mr], pr[mr], rr[mr]
    if tb.size < 2 or tr.size < 2:
        return empty

    ob = np.argsort(tb)
    tb, pb = tb[ob], pb[ob]
    if ball_vel_w is not None:
        vb_raw = np.asarray(ball_vel_w, dtype=np.float64).reshape(-1, 3)[mb][ob]
    else:
        vb_raw = np.zeros_like(pb)
        dt_b = np.maximum(1e-4, np.diff(tb))[:, None]
        seg_vb = np.diff(pb, axis=0) / dt_b
        vb_raw[:-1] = seg_vb
        vb_raw[-1] = seg_vb[-1]

    or_idx = np.argsort(tr)
    tr, pr, rr = tr[or_idx], pr[or_idx], rr[or_idx]
    if racket_vel_w is not None:
        vr_raw = np.asarray(racket_vel_w, dtype=np.float64).reshape(-1, 3)[mr][or_idx]
    else:
        vr_raw = np.zeros_like(pr)
        dt_r = np.maximum(1e-4, np.diff(tr))[:, None]
        seg_vr = np.diff(pr, axis=0) / dt_r
        vr_raw[:-1] = seg_vr
        vr_raw[-1] = seg_vr[-1]

    t_lo = max(float(tb[0]), float(tr[0]))
    t_hi = min(float(tb[-1]), float(tr[-1]))
    if t_hi - t_lo < 1e-3:
        return empty

    t_grid = np.arange(t_lo, t_hi + 0.5e-3, 0.001, dtype=np.float64)
    ib = np.clip(np.searchsorted(tb, t_grid, side="right") - 1, 0, tb.size - 2)
    ir = np.clip(np.searchsorted(tr, t_grid, side="right") - 1, 0, tr.size - 2)
    gap_b = tb[ib + 1] - tb[ib]
    gap_r = tr[ir + 1] - tr[ir]
    valid_seg = (gap_b > 1e-6) & (gap_b <= 0.055) & (gap_r > 1e-6) & (gap_r <= 0.055)
    if not np.any(valid_seg):
        return empty

    t_grid = t_grid[valid_seg]
    ib = ib[valid_seg]
    ir = ir[valid_seg]
    wb = np.clip((t_grid - tb[ib]) / (tb[ib + 1] - tb[ib]), 0.0, 1.0)[:, None]
    wr = np.clip((t_grid - tr[ir]) / (tr[ir + 1] - tr[ir]), 0.0, 1.0)[:, None]

    pb_g = (1.0 - wb) * pb[ib] + wb * pb[ib + 1]
    vb_g = (1.0 - wb) * vb_raw[ib] + wb * vb_raw[ib + 1]
    pr_g = (1.0 - wr) * pr[ir] + wr * pr[ir + 1]
    vr_g = (1.0 - wr) * vr_raw[ir] + wr * vr_raw[ir + 1]
    rr_g = _orthonormalize_rot_batch((1.0 - wr[:, :, None]) * rr[ir] + wr[:, :, None] * rr[ir + 1])

    dp_w = pb_g - pr_g
    dist_3d = np.linalg.norm(dp_w, axis=1)
    # Transform into racket local tool frame: col 0 = normal, col 1 = string width (Ry), col 2 = shaft length (Rz)
    dp_loc = np.einsum("nij,ni->nj", rr_g, dp_w)
    dn = dp_loc[:, 0]
    dy = dp_loc[:, 1]
    dz = dp_loc[:, 2]
    ellip = np.sqrt((dy / max(1e-4, float(string_ry_m))) ** 2 + (dz / max(1e-4, float(string_rz_m))) ** 2)

    # Identify candidate plane crossings / contacts (|dn| <= contact_half_thick_m or zero-crossing between 1ms samples)
    sign_cross = np.zeros(dn.size, dtype=bool)
    if dn.size >= 2:
        sc = (dn[:-1] * dn[1:] <= 0.0) & (np.abs(dn[:-1] - dn[1:]) <= 0.08)
        sign_cross[:-1] |= sc
        sign_cross[1:] |= sc
    cand_mask = (np.abs(dn) <= float(contact_half_thick_m)) | sign_cross
    if np.any(cand_mask):
        cand_idx = np.where(cand_mask)[0]
        # Prefer candidates inside the stringbed oval (ellip <= 1.0) at closest plane crossing |dn|
        cand_score = np.abs(dn[cand_idx]) + 0.15 * np.maximum(0.0, ellip[cand_idx] - 0.85)
        i_imp = int(cand_idx[int(np.argmin(cand_score))])
    else:
        i_imp = int(np.argmin(dist_3d))

    t_imp = float(t_grid[i_imp])
    p_imp = pb_g[i_imp]
    vb_imp = vb_g[i_imp].copy()
    vr_imp = vr_g[i_imp]
    r_imp = rr_g[i_imp]

    # Check pre-impact incoming velocity & post-impact mocap rebound velocity jump BEFORE computing
    # closing speed / outgoing flight so a real physical rebound kink at t_imp never flips `vb_imp`!
    pre_m = (tb >= t_imp - 0.085) & (tb <= t_imp - 0.003)
    post_m = (tb >= t_imp + 0.006) & (tb <= t_imp + 0.115)
    dvx_meas_mps = 0.0
    mocap_rebound_confirmed = False
    if int(np.sum(pre_m)) >= 2:
        t_pre, p_pre = tb[pre_m], pb[pre_m]
        if (t_pre[-1] - t_pre[0]) >= 0.005:
            v_pre_fit = (p_pre[-1] - p_pre[0]) / (t_pre[-1] - t_pre[0])
            if ball_vel_w is None:
                vb_imp = v_pre_fit
            if int(np.sum(post_m)) >= 2:
                t_post, p_post = tb[post_m], pb[post_m]
                if (t_post[-1] - t_post[0]) >= 0.005:
                    v_post_fit = (p_post[-1] - p_post[0]) / (t_post[-1] - t_post[0])
                    dvx_meas_mps = float(v_post_fit[0] - v_pre_fit[0])
                    mocap_rebound_confirmed = bool(
                        dvx_meas_mps >= 2.0 or (float(v_pre_fit[0]) < -1.0 and float(v_post_fit[0]) > 0.5)
                    )

    n_front = r_imp[:, 0]
    v_close_front = float(np.dot(vr_imp - vb_imp, n_front))
    n_eff = n_front if v_close_front >= 0.0 else (-n_front)
    closing_normal_mps = float(np.dot(vr_imp - vb_imp, n_eff))

    nz_abs = min(1.0, abs(float(n_eff[2])))
    face_tilt_deg = math.degrees(math.acos(nz_abs))
    downward_angle_deg = math.degrees(math.asin(float(np.clip(-n_eff[2], -1.0, 1.0))))

    dn_imp = float(dn[i_imp])
    ellip_imp = float(ellip[i_imp])
    plane_contact = bool(abs(dn_imp) <= float(contact_half_thick_m) or bool(sign_cross[i_imp]))
    in_stringbed = bool(ellip_imp <= 1.0)
    rim_graze = bool(plane_contact and (1.0 < ellip_imp <= 1.20) and closing_normal_mps >= 0.8)
    geometric_stringbed_hit = bool(plane_contact and in_stringbed and closing_normal_mps >= float(min_closing_speed_mps))
    effective_smash_face = bool(face_tilt_deg >= float(min_smash_tilt_deg) and float(n_eff[0]) >= 0.45)
    effective_smash_hit = bool(geometric_stringbed_hit and effective_smash_face)

    # Predict post-impact over-net clearance & opponent-court landing when contact occurs
    pred_over_net = False
    pred_net_z_m = float("nan")
    pred_land_xy = (float("nan"), float("nan"))
    v_rel_in = vb_imp - vr_imp
    vn_in = float(np.dot(v_rel_in, n_eff))
    if (geometric_stringbed_hit or rim_graze) and vn_in < -0.2:
        vt_in = v_rel_in - vn_in * n_eff
        v_out = vr_imp - float(restitution) * vn_in * n_eff + float(tangential_retention) * vt_in
        sim_pred = ShuttlecockTrajectoryPredictor(drag_cfg or ShuttleDragConfig.from_terminal_velocity(6.41))
        _, ps_out, _ = sim_pred.propagate(p_imp, v_out, horizon_s=1.6, dt_s=0.004)
        # Net plane crossing at x == net_x_m
        if float(p_imp[0]) < float(net_x_m) and np.any(ps_out[:, 0] >= float(net_x_m)):
            k_net = int(np.argmax(ps_out[:, 0] >= float(net_x_m)))
            if k_net > 0:
                dx_seg = max(1e-6, float(ps_out[k_net, 0] - ps_out[k_net - 1, 0]))
                u_net = float(np.clip((float(net_x_m) - float(ps_out[k_net - 1, 0])) / dx_seg, 0.0, 1.0))
                pred_net_z_m = float((1.0 - u_net) * ps_out[k_net - 1, 2] + u_net * ps_out[k_net, 2])
            else:
                pred_net_z_m = float(ps_out[0, 2])
            pred_over_net = bool(pred_net_z_m >= float(net_height_m))
        if np.any(ps_out[:, 2] <= 0.0):
            k_g = int(np.argmax(ps_out[:, 2] <= 0.0))
            if k_g > 0:
                dz_seg = max(1e-6, float(ps_out[k_g - 1, 2] - ps_out[k_g, 2]))
                u_g = float(np.clip(float(ps_out[k_g - 1, 2]) / dz_seg, 0.0, 1.0))
                lx = float((1.0 - u_g) * ps_out[k_g - 1, 0] + u_g * ps_out[k_g, 0])
                ly = float((1.0 - u_g) * ps_out[k_g - 1, 1] + u_g * ps_out[k_g, 1])
                pred_land_xy = (round(lx, 3), round(ly, 3))

    return {
        "valid_overlap": True,
        "plane_contact": plane_contact,
        "in_stringbed": in_stringbed,
        "rim_graze": rim_graze,
        "geometric_stringbed_hit": geometric_stringbed_hit,
        "effective_smash_face": effective_smash_face,
        "effective_smash_hit": effective_smash_hit,
        "mocap_rebound_confirmed": mocap_rebound_confirmed,
        "t_impact_s": round(t_imp, 4),
        "min_3d_cm": round(float(np.min(dist_3d)) * 100.0, 2),
        "impact_3d_cm": round(float(dist_3d[i_imp]) * 100.0, 2),
        "normal_dist_cm": round(dn_imp * 100.0, 2),
        "inplane_dy_cm": round(float(dy[i_imp]) * 100.0, 2),
        "inplane_dz_cm": round(float(dz[i_imp]) * 100.0, 2),
        "ellip_ratio": round(ellip_imp, 3),
        "face_tilt_deg": round(face_tilt_deg, 1),
        "downward_angle_deg": round(downward_angle_deg, 1),
        "closing_normal_mps": round(closing_normal_mps, 2),
        "dvx_meas_mps": round(dvx_meas_mps, 2),
        "pred_over_net": pred_over_net,
        "pred_net_z_m": round(pred_net_z_m, 3) if math.isfinite(pred_net_z_m) else float("nan"),
        "pred_land_xy": pred_land_xy,
    }
