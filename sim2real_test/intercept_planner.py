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

# Safe overhead strike joint box (deg): keeps racket cleanly above Go2 head/torso and limits roll kick.
SAFE_STRIKE_BOUNDS_DEG: np.ndarray = np.array(
    [
        [-28.0, 28.0],    # J1 lateral aim at impact (swept cleanly from J1_ready=0° during airborne swing!)
        [44.0, 94.0],     # J2 shoulder pitch
        [-145.0, -76.0],  # J3 elbow pitch
        [0.0, 0.0],       # J4 locked zero (clean racket face alignment)
        [-58.0, 4.0],     # J5 wrist pitch
        [0.0, 0.0],       # J6 locked zero
    ],
    dtype=np.float64,
)

# Measured PhysX + real-robot Stage 3/4 apex base pose at impact (t_launch + 0.55s)
# relative to standing launch origin (Go2 translates ~-0.29 m in X during front-biased takeoff push).
DEFAULT_APEX_BASE_POS_M: tuple[float, float, float] = (-0.29, 0.0, 0.40)
DEFAULT_APEX_BASE_PITCH_DEG: float = 3.5

# 2026-12-25/28 120 Hz FZMotion ground-truth measured Stage 10A high-Z apex pose (6-jump standalone-24V mean):
# Go2 jumps +28..+31 cm vertically (`base_z = 0.574 m` at `+726 ms`), `+2.9 cm` forward, `-2.3 cm` right-drift.
# Strike box expanded up to Z=1.74 m so high-point smashes strike cleanly inside the sweet spot!
STAGE10A_REAL_APEX_BASE_POS_M: tuple[float, float, float] = (0.029, -0.023, 0.574)
STAGE10A_REAL_TARGET_XYZ: tuple[float, float, float] = (0.48, 0.0, 1.50)
STAGE10A_REAL_STRIKE_X_RANGE: tuple[float, float] = (0.18, 0.78)
STAGE10A_REAL_STRIKE_Y_RANGE: tuple[float, float] = (-0.38, 0.38)
STAGE10A_REAL_STRIKE_Z_RANGE: tuple[float, float] = (1.18, 1.74)

# Default overhead sweet spot in robot launch-origin world frame (directly on apex strike arc).
DEFAULT_INTERCEPT_TARGET_XYZ: tuple[float, float, float] = (0.30, 0.0, 1.24)
DEFAULT_LEAD_TIME_S: float = 0.55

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
    tool_rot_w = rot @ RACKET_TOOL_ROTATION
    # Re-orthogonalize mildly rounded URDF rotation product so |normal_w| == 1 to machine precision
    u_svd, _, vt_svd = np.linalg.svd(tool_rot_w)
    tool_rot_w = u_svd @ vt_svd
    normal_w = tool_rot_w[:, 0].copy()
    return center_w, normal_w, tool_rot_w


@dataclass(frozen=True)
class InterceptArmPlan:
    """Safe, pre-cocked unidirectional PiPER strike plan for a 3D intercept target."""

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def solve_safe_overhead_strike(
    target_xyz_w: tuple[float, float, float] | np.ndarray,
    *,
    base_pos_w: tuple[float, float, float] = DEFAULT_APEX_BASE_POS_M,
    base_pitch_deg: float = DEFAULT_APEX_BASE_PITCH_DEG,
    max_iters: int = 18,
    max_acceptable_err_m: float = 0.12,
    calib: JointCalibrationProfile | None = None,
    geometry_mode: str = "legacy_v4_r3",
) -> InterceptArmPlan:
    """Solve collision-free bounded IK for `[J1, J2, J3, J5]` (`J4=J6=0`) to strike `target_xyz_w`.

    Pre-aims `J1` in `q_ready_deg` so lateral aiming finishes while Go2 stands on 4 feet,
    eliminating airborne yaw/roll reaction disturbance during the jump & overhead swing.
    """
    t0 = time.perf_counter()
    tgt = np.asarray(target_xyz_w, dtype=np.float64).reshape(3)
    if not np.isfinite(tgt).all():
        raise ValueError("target_xyz_w must be finite")

    lo_rad = np.deg2rad(SAFE_STRIKE_BOUNDS_DEG[:, 0])
    hi_rad = np.deg2rad(SAFE_STRIKE_BOUNDS_DEG[:, 1])
    base_rpy = (0.0, math.radians(float(base_pitch_deg)), 0.0)
    active = (0, 1, 2, 4)  # J1, J2, J3, J5
    eff_mode = "measured_calibrated" if calib is not None else geometry_mode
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
            elif err_s < 0.020:
                # Slow upward PLL only on tiny smooth positive drift (rejects network delay spikes)
                self.offset_s += 0.05 * err_s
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
        apex_base_pos_w: tuple[float, float, float] = DEFAULT_APEX_BASE_POS_M,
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
        self.apex_base_pos_w = tuple(float(v) for v in apex_base_pos_w)
        self.calib = calib
        self.geometry_mode = "measured_calibrated" if calib is not None else geometry_mode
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
        self._last_ik_plan = None
        self._last_ik_wall_t = 0.0

    def _solve_ik_cached(self, target_xyz: np.ndarray, *, tol_m: float = 0.120, min_period_s: float = 0.080) -> InterceptArmPlan:
        """Throttle 30 ms numeric IK during 120 Hz UDP ball bursts so socket drain NEVER stalls!

        Updates `target_xyz_w` immediately on cached plan so `scheduler.state.arm_plan.target_xyz_w`
        always carries the latest filtered 3D intercept coordinate; full IK is re-solved cleanly
        at most every `min_period_s` (or once right at launch!).
        """
        tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        if self.skip_arm_ik:
            # End-to-end 18-DoF neural RL policies (Stage 11 / Track-A) step + swing directly in joint space!
            ready_deg = (4.5, 68.8, -148.1, -9.0, -60.6, 7.8)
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
        if (
            self._last_ik_xyz is not None
            and self._last_ik_plan is not None
            and (
                float(np.linalg.norm(tgt - self._last_ik_xyz)) <= tol_m
                or (now_t - self._last_ik_wall_t) < min_period_s
            )
        ):
            p = self._last_ik_plan
            return InterceptArmPlan(
                feasible=p.feasible,
                target_xyz_w=(round(float(tgt[0]), 4), round(float(tgt[1]), 4), round(float(tgt[2]), 4)),
                achieved_xyz_w=p.achieved_xyz_w,
                position_error_m=p.position_error_m,
                racket_normal_w=p.racket_normal_w,
                q_ready_deg=p.q_ready_deg,
                q_hit_deg=p.q_hit_deg,
                q_smash_deg=p.q_smash_deg,
                clearance_ok=p.clearance_ok,
                solve_ms=0.0,
                reason=p.reason,
            )
        plan = solve_safe_overhead_strike(
            tgt, base_pos_w=self.apex_base_pos_w, calib=self.calib, geometry_mode=self.geometry_mode
        )
        self._last_ik_xyz = tgt.copy()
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
        if dt <= 1e-4 or dt > 0.55:
            self._last_pos = p.copy()
            self._last_stamp = t_now
            self._vel_est = None
            self._pos_hist = [(t_now, p.copy())]
            self._shot_hist = [(t_now, p.copy())]
            self._ode_p0 = None
            self._ode_v0 = None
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
            self._vel_est = v_inst
            self._last_pos = p.copy()
            self._last_stamp = t_now
            return self._vel_est.copy()

        # Keep full current-shot buffer across up to 0.55 s apex FOV blind zone (cap at 48 frames / 1.15 s)
        self._shot_hist.append((t_now, p.copy()))
        while len(self._shot_hist) > 48 or (len(self._shot_hist) > 6 and (t_now - self._shot_hist[0][0]) > 1.15):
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
        ts, ps, vs = self.propagate(p_start, vel_w, horizon_s=min(horizon_s, 1.65), dt_s=0.012)
        in_box = (
            (ts >= min_dt_s)
            & (ps[:, 0] >= self.strike_x_range[0])
            & (ps[:, 0] <= self.strike_x_range[1])
            & (ps[:, 1] >= self.strike_y_range[0])
            & (ps[:, 1] <= self.strike_y_range[1])
            & (ps[:, 2] >= self.strike_z_range[0])
            & (ps[:, 2] <= self.strike_z_range[1])
        )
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
        # Prefer points close to the robot's highest-margin strike sweet spot (0.58, 0, 1.24)
        cand_p = ps[idxs]
        weights = np.array([1.2, 1.5, 1.0], dtype=np.float64)
        dists = np.linalg.norm((cand_p - self.preferred_xyz[None, :]) * weights[None, :], axis=1)
        best_i = int(idxs[int(np.argmin(dists))])
        hit_p = ps[best_i]
        hit_v = vs[best_i]
        dt_rk4 = float(ts[best_i])
        t_hit_abs = (float(t_meas_s) + dt_rk4) if t_meas_s is not None else None
        plan = self._solve_ik_cached(hit_p, tol_m=0.030)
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
            raw_hit_t = float(t_meas_mono) + float(pred.dt_to_hit_s)
            if self.predictor._filt_hit_xyz is None or self.predictor._filt_hit_wall_t is None:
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
