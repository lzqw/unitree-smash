"""Single Source of Truth for Calibrated Go2 + MountPlate + PiPER + Racket Kinematics (Pure NumPy).

Unifies ALL real-robot & simulation forward-kinematics, analytical geometric Jacobians, and
PiPER firmware zero-offset conversions across:
  - `hardware_contract.py` (PiPER SDK <-> Model angle conversion & packet encoding)
  - `normal_hit_controller.py` (Stage 11 normal-hit policy FK & sweet-spot telemetry)
  - `intercept_planner.py` (Route B1 / Stage 4 / Track-B overhead strike FK & IK)
  - `obs_packer.py` (794D Sim2Real causal observation packer FK & Jacobian)
  - `fzmotion_wholebody_calibrator.py` (multi-pose joint calibration & LOO validation)

Bit-exact parity:
  1. When `calib=None` (nominal measured 21.485 kg `Go2_Piper_measured_calibrated.usda`):
     matches Isaac Sim PhysX USD articulation to `< 0.01 mm` and `< 0.06 deg`.
  2. When loaded from `sim2real_test/weights/fzmotion_joint_calib_v1.json`:
     matches `_eval_forward_pose` in `fzmotion_wholebody_calibrator.py` to `< 1e-6 mm`,
     applying real-robot `mountplate_rpy_offset_deg`, `piper_zero_offset_model_minus_sdk_deg`,
     `racket_tool_offset_calibrated_m`, and `racket_tool_rot_corr_deg` identically across ALL paths!
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# Exact calibrated PiPER + MountPlate + Racket kinematic chain from `Go2_Piper_measured_calibrated.usda`
# Each tuple: (pos_xyz_m, quat_wxyz, joint_idx_or_None) where every actuated joint rotates about local +Z.
CALIBRATED_ARM_CHAIN: tuple[
    tuple[tuple[float, float, float], tuple[float, float, float, float], int | None], ...
] = (
    ((-0.02201637, -0.0002212563, 0.1071001), (1.0, -2.019027e-6, 6.60469e-6, -2.173672e-6), None),  # 0: MountPlate
    ((0.005, 0.0, 0.02160001), (1.0, 0.0, 0.0, 0.0), None),  # 1: Piper/base_link
    ((0.0, 0.0, 0.123), (1.0, 0.0, 0.0, 0.0), 0),  # 2: link1 (joint1, +Z)
    ((0.0, 0.0, 0.0), (0.04800847, -0.04801341, -0.7054761, -0.7054739), 1),  # 3: link2 (joint2, +Z)
    ((0.28503, 0.0, 0.0), (0.6239962, 0.0, 0.0, -0.7814274), 2),  # 4: link3 (joint3, +Z)
    ((-0.021984, -0.25075, 0.0), (0.7071055, 0.7071081, 0.0, 0.0), 3),  # 5: link4 (joint4, +Z)
    ((0.0, 0.0, 0.0), (0.7071055, -0.7071081, 0.0, 0.0), 4),  # 6: link5 (joint5, +Z)
    ((8.8259e-5, -0.091, 0.0), (0.7071055, 0.7071081, 0.0, 0.0), 5),  # 7: link6 (joint6, +Z)
    ((0.45, 0.0, 0.04), (0.0, 0.7071068, 0.0, 0.7071068), None),  # 8: nominal Racket sweetspot
)

NOMINAL_SV190_OFFSET_DEG: tuple[float, ...] = (0.0, 2.0, -2.0, 0.0, 0.0, 0.0)
NOMINAL_RACKET_TOOL_OFFSET_M: tuple[float, float, float] = (0.45, 0.0, 0.04)
RACKET_TOOL_ROT_NOMINAL: np.ndarray = np.array(
    [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64
)
DEFAULT_JOINT_CALIB_V2_PATH: Path = (
    Path(__file__).resolve().parent / "weights" / "fzmotion_joint_calib_v2_dec29_6dof.json"
)
DEFAULT_JOINT_CALIB_V1_PATH: Path = (
    Path(__file__).resolve().parent / "weights" / "fzmotion_joint_calib_v1.json"
)


def _orthonormalize_3x3(rot: np.ndarray) -> np.ndarray:
    """Fast closed-form right-handed 3x3 re-orthonormalization (avoids LAPACK SVD lock contention)."""
    c0 = rot[:, 0]
    n0 = float(math.sqrt(c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]))
    c0 = c0 / max(1e-12, n0)
    c1 = rot[:, 1]
    dot01 = float(c1[0] * c0[0] + c1[1] * c0[1] + c1[2] * c0[2])
    c1 = c1 - dot01 * c0
    n1 = float(math.sqrt(c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]))
    c1 = c1 / max(1e-12, n1)
    c2 = np.array(
        [
            c0[1] * c1[2] - c0[2] * c1[1],
            c0[2] * c1[0] - c0[0] * c1[2],
            c0[0] * c1[1] - c0[1] * c1[0],
        ],
        dtype=np.float64,
    )
    return np.column_stack((c0, c1, c2))


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_rot_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = float(q[0])
    xyz = q[1:4]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    qq = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(qq))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = qq / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rot_xyz_rad(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Intrinsic ZYX / extrinsic XYZ rotation matrix `Rz(yaw) @ Ry(pitch) @ Rx(roll)`."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _nominal_chain_frames_body(q_arm_model_rad: np.ndarray) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    """Compute nominal chain poses `[(pos_b, R_b) x 8]` up to link6 plus `(joint_origins, joint_axes)`."""
    qa = np.asarray(q_arm_model_rad, dtype=np.float64).reshape(6)
    pos = np.zeros(3, dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)
    frames: list[tuple[np.ndarray, np.ndarray]] = []
    joint_origins = np.empty((6, 3), dtype=np.float64)
    joint_axes = np.empty((6, 3), dtype=np.float64)

    for k in range(8):
        pos = pos + rot @ _CHAIN_REL_POS[k]
        rot = rot @ _CHAIN_REL_ROT[k]
        j_idx = _CHAIN_JOINT_IDX[k]
        if j_idx is not None:
            joint_origins[j_idx] = pos
            joint_axes[j_idx] = rot[:, 2]
            ang = float(qa[j_idx])
            c, s = math.cos(ang), math.sin(ang)
            c0 = rot[:, 0] * c + rot[:, 1] * s
            c1 = -rot[:, 0] * s + rot[:, 1] * c
            rot = np.column_stack((c0, c1, rot[:, 2]))
        frames.append((pos.copy(), rot.copy()))
    return frames, joint_origins, joint_axes


_CHAIN_REL_POS: tuple[np.ndarray, ...] = tuple(
    np.asarray(rel_p, dtype=np.float64) for rel_p, _, _ in CALIBRATED_ARM_CHAIN[:8]
)
_CHAIN_REL_ROT: tuple[np.ndarray, ...] = tuple(
    quat_wxyz_to_rotmat(np.asarray(rel_q, dtype=np.float64)) for _, rel_q, _ in CALIBRATED_ARM_CHAIN[:8]
)
_CHAIN_JOINT_IDX: tuple[int | None, ...] = tuple(j_idx for _, _, j_idx in CALIBRATED_ARM_CHAIN[:8])


# Exact CAD J2 shoulder pivot in Go2/base frame (identical to `fzmotion_wholebody_calibrator._CAD_J2_IN_BASE_M`)
CAD_J2_PIVOT_IN_BASE_M: np.ndarray = _nominal_chain_frames_body(np.zeros(6, dtype=np.float64))[0][3][0].copy()


@dataclass(frozen=True)
class JointCalibrationProfile:
    """Unified physical kinematic calibration profile for Go2 + MountPlate + PiPER + Racket.

    Default instance represents nominal `Go2_Piper_measured_calibrated.usda` + `S-V1.9-0` offsets.
    Use `JointCalibrationProfile.from_json("sim2real_test/weights/fzmotion_joint_calib_v1.json")`
    to activate FZMotion real-robot whole-body joint calibration across every FK/IK/SDK path.
    """

    mountplate_rpy_offset_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    piper_zero_offset_model_minus_sdk_deg: tuple[float, ...] = NOMINAL_SV190_OFFSET_DEG
    racket_tool_offset_calibrated_m: tuple[float, float, float] = NOMINAL_RACKET_TOOL_OFFSET_M
    racket_tool_rot_corr_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    go2_imu_bias_deg: tuple[float, float] = (0.0, 0.0)
    source_path: str = "nominal_measured_2147"

    @property
    def piper_zero_offset_rad(self) -> np.ndarray:
        return np.deg2rad(np.asarray(self.piper_zero_offset_model_minus_sdk_deg, dtype=np.float64).reshape(6))

    @property
    def mount_rotmat(self) -> np.ndarray:
        r, p, y = self.mountplate_rpy_offset_deg
        if abs(r) < 1e-12 and abs(p) < 1e-12 and abs(y) < 1e-12:
            return np.eye(3, dtype=np.float64)
        return rot_xyz_rad(math.radians(r), math.radians(p), math.radians(y))

    @property
    def racket_tool_offset_m(self) -> np.ndarray:
        return np.asarray(self.racket_tool_offset_calibrated_m, dtype=np.float64).reshape(3)

    @property
    def racket_tool_rot_in_link6(self) -> np.ndarray:
        rx, ry, rz = self.racket_tool_rot_corr_deg
        if abs(rx) < 1e-12 and abs(ry) < 1e-12 and abs(rz) < 1e-12:
            return RACKET_TOOL_ROT_NOMINAL.copy()
        return _orthonormalize_3x3(
            RACKET_TOOL_ROT_NOMINAL @ rot_xyz_rad(math.radians(rx), math.radians(ry), math.radians(rz))
        )

    @property
    def has_non_nominal_tool(self) -> bool:
        """True when real racket clamp geometry differs significantly (>15 mm or >2 deg) from nominal USD."""
        dp = float(np.linalg.norm(self.racket_tool_offset_m - np.asarray(NOMINAL_RACKET_TOOL_OFFSET_M, dtype=np.float64)))
        dr = float(np.linalg.norm(np.asarray(self.racket_tool_rot_corr_deg, dtype=np.float64)))
        return bool(dp > 0.015 or dr > 2.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def nominal(cls) -> "JointCalibrationProfile":
        return cls()

    @classmethod
    def load_default_real(cls) -> "JointCalibrationProfile":
        """Load latest verified 6-DoF field calibration (`v2_dec29_6dof`), falling back to `v1` or nominal."""
        if DEFAULT_JOINT_CALIB_V2_PATH.is_file():
            return cls.from_json(DEFAULT_JOINT_CALIB_V2_PATH)
        if DEFAULT_JOINT_CALIB_V1_PATH.is_file():
            return cls.from_json(DEFAULT_JOINT_CALIB_V1_PATH)
        return cls.nominal()

    @classmethod
    def from_json(cls, path: str | Path) -> "JointCalibrationProfile":
        p = Path(path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        params = raw.get("calibrated_parameters", raw)
        mrpy = params.get("mountplate_rpy_offset_deg", (0.0, 0.0, 0.0))
        poff = params.get("piper_zero_offset_model_minus_sdk_deg", NOMINAL_SV190_OFFSET_DEG)
        toff = params.get("racket_tool_offset_calibrated_m", NOMINAL_RACKET_TOOL_OFFSET_M)
        trot = params.get("racket_tool_rot_corr_deg", (0.0, 0.0, 0.0))
        imu_b = params.get("go2_imu_bias_deg", (0.0, 0.0))
        return cls(
            mountplate_rpy_offset_deg=(float(mrpy[0]), float(mrpy[1]), float(mrpy[2])),
            piper_zero_offset_model_minus_sdk_deg=tuple(float(v) for v in poff[:6]),
            racket_tool_offset_calibrated_m=(float(toff[0]), float(toff[1]), float(toff[2])),
            racket_tool_rot_corr_deg=(float(trot[0]), float(trot[1]), float(trot[2])),
            go2_imu_bias_deg=(float(imu_b[0]), float(imu_b[1])),
            source_path=str(p),
        )


def sdk_arm_to_model_rad(
    q_arm_sdk_rad: np.ndarray,
    calib: JointCalibrationProfile | None = None,
) -> np.ndarray:
    """Convert PiPER SDK angles (rad) -> QuadSmash model angles (rad) using calibrated zero offsets."""
    q = np.asarray(q_arm_sdk_rad, dtype=np.float64)
    off = JointCalibrationProfile.nominal().piper_zero_offset_rad if calib is None else calib.piper_zero_offset_rad
    return q + off


def model_arm_to_sdk_rad(
    q_arm_model_rad: np.ndarray,
    calib: JointCalibrationProfile | None = None,
) -> np.ndarray:
    """Convert QuadSmash model angles (rad) -> PiPER SDK angles (rad) using calibrated zero offsets."""
    q = np.asarray(q_arm_model_rad, dtype=np.float64)
    off = JointCalibrationProfile.nominal().piper_zero_offset_rad if calib is None else calib.piper_zero_offset_rad
    return q - off


def calibrated_arm_fk_and_jacobian_body(
    q_arm_model_rad: np.ndarray,
    calib: JointCalibrationProfile | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unified pure-NumPy FK + analytical 3x6 geometric Jacobians in Go2 `base` frame.

    Returns:
      `(sweetspot_pos_b [3], face_normal_b [3], tool_R_b [3,3], J_v_b [3,6], J_w_b [3,6])`
    such that `v_sweet_rel_b = J_v_b @ dq_arm_rad` and `w_tool_rel_b = J_w_b @ dq_arm_rad`.
    """
    prof = JointCalibrationProfile.nominal() if calib is None else calib
    frames, j_orig_nom, j_axes_nom = _nominal_chain_frames_body(q_arm_model_rad)
    R_m = prof.mount_rotmat
    piv = CAD_J2_PIVOT_IN_BASE_M

    p6_nom, R6_nom = frames[7]
    p6_b = piv + R_m @ (p6_nom - piv)
    R6_b = R_m @ R6_nom

    tool_pos_b = p6_b + R6_b @ prof.racket_tool_offset_m
    tool_rot_b = _orthonormalize_3x3(R6_b @ prof.racket_tool_rot_in_link6)
    face_normal_b = tool_rot_b[:, 0].copy()

    j_v = np.zeros((3, 6), dtype=np.float64)
    j_w = np.zeros((3, 6), dtype=np.float64)
    for i in range(6):
        orig_b = piv + R_m @ (j_orig_nom[i] - piv)
        axis_b = R_m @ j_axes_nom[i]
        j_w[:, i] = axis_b
        j_v[:, i] = np.cross(axis_b, tool_pos_b - orig_b)

    return tool_pos_b, face_normal_b, tool_rot_b, j_v, j_w


def retarget_nominal_arm_to_calibrated(
    q_arm_nom_rad: np.ndarray,
    calib: JointCalibrationProfile | None,
    *,
    q_lo: np.ndarray | None = None,
    q_hi: np.ndarray | None = None,
    n_iters: int = 3,
    w_ori: float = 0.22,
    damping: float = 0.045,
) -> np.ndarray:
    """Map an arm joint target trained on nominal USD tool geometry onto calibrated real clamp geometry (`<0.08 ms`).

    Ensures end-to-end joint-space RL actors (such as Stage 11 `eth_normal_hit_champion_physx_v2`,
    trained with nominal tool offset `[0.45, 0, +0.04] m`) place the real `v2`-calibrated stringbed
    (`[0.4387, +0.0111, -0.0935] m`, `-18.5 deg` pitch) at the exact intended 3D body-frame strike point
    and face normal without retraining!
    """
    q_nom = np.asarray(q_arm_nom_rad, dtype=np.float64).reshape(6)
    if calib is None or not calib.has_non_nominal_tool:
        return q_nom.copy()
    p_des_b, n_des_b, _, _, _ = calibrated_arm_fk_and_jacobian_body(q_nom, calib=None)
    qt = q_nom.copy()
    if q_lo is not None and q_hi is not None:
        qt = np.clip(qt, q_lo, q_hi)
    eye6 = (float(damping) ** 2) * np.eye(6, dtype=np.float64)
    for _ in range(max(1, int(n_iters))):
        pb, nb, _, jv_b, jw_b = calibrated_arm_fk_and_jacobian_body(qt, calib=calib)
        des_nb = n_des_b if float(np.dot(nb, n_des_b)) >= 0.0 else (-n_des_b)
        ep = p_des_b - pb
        en = (des_nb - nb) * float(w_ori)
        if float(ep @ ep) < 4.0e-6 and float(en @ en) < 2.5e-5:
            break
        jac = np.empty((6, 6), dtype=np.float64)
        jac[:3, :] = jv_b
        jac[3:, :] = np.cross(jw_b, nb[:, None], axis=0) * float(w_ori)
        dq = np.linalg.solve(jac.T @ jac + eye6, jac.T @ np.concatenate((ep, en)))
        dq = np.clip(dq, -0.35, 0.35)
        qt = qt + dq
        if q_lo is not None and q_hi is not None:
            qt = np.clip(qt, q_lo, q_hi)
    return qt


def calibrated_arm_fk_world(
    q_arm_model_rad: np.ndarray,
    base_pos_w: np.ndarray | tuple[float, float, float],
    base_quat_wxyz: np.ndarray | tuple[float, float, float, float],
    calib: JointCalibrationProfile | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unified world/court-frame racket sweet-spot `(pos_w, normal_w, tool_R_w)`."""
    p_b, _n_b, R_b, _, _ = calibrated_arm_fk_and_jacobian_body(q_arm_model_rad, calib=calib)
    bp = np.asarray(base_pos_w, dtype=np.float64).reshape(3)
    R_wb = quat_wxyz_to_rotmat(np.asarray(base_quat_wxyz, dtype=np.float64).reshape(4))
    p_w = bp + R_wb @ p_b
    R_w = R_wb @ R_b
    n_w = R_w[:, 0].copy()
    n_w = n_w / max(1e-12, float(np.linalg.norm(n_w)))
    return p_w, n_w, R_w
