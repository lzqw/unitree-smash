#!/usr/bin/env python3
"""Real-time Optical Motion Capture (Mocap) UDP Data-Link for Go2 + PiPER + Shuttlecock.

Pure-Python + NumPy (zero PyTorch/SciPy dependency) standardized bridge between any lab
mocap PC (OptiTrack Motive NatNet, Nokov Seeker, Vicon DataStream, FZMotion, etc.) and the
Go2 + PiPER real-robot control laptop/Orin.

Protocol (`quadsmash-mocap-frame-v1`, UDP port 15556 by default):
  Carries synchronized 120-240 Hz measurements of:
    1. `go2_base`     (Rigid Body 1, G1-G5): 6-DoF base pose + linear/angular velocity
    2. `racket_head`  (Rigid Body 2, R1-R4): sweet-spot 3D pos + quat + face normal + vel
    3. `shuttlecock`  (Single/Unlabeled Marker): cork centroid 3D pos + vel
    4. `clamp_marker` (Optional single marker C1 on R2.1 clamp for shaft-whip audit)

Also supports optional mirroring of legacy `ball_state` UDP packets to port 15555 for direct
compatibility with `real_robot_test_runner.py --mode intercept`.

CLI quickstart:
  # 1. On Go2 control laptop (live monitor + optional .npz recording):
  python3 sim2real_test/mocap/mocap_datalink.py --mode monitor --port 15556

  # 2. On mocap lab PC (30-second LAN/UDP link test before connecting SDK):
  python3 sim2real_test/mocap/mocap_datalink.py --mode mock-pub --host <CTRL_IP> --port 15556 --hz 120

  # 3. On Go2 control laptop (static 3-pose hand-eye FK audit: Racket_Head vs PiPER FK):
  python3 sim2real_test/mocap/mocap_datalink.py --mode verify-fk --port 15556 \
      --q-arm-deg 4.51,68.81,-148.13,-8.97,-60.56,7.75
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import socket
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sim2real_test.calibrated_kinematics import JointCalibrationProfile
from sim2real_test.intercept_planner import (
    ClockSyncTracker,
    ShuttleDragConfig,
    ShuttlecockTrajectoryPredictor,
)
from sim2real_test.normal_hit_controller import (
    BADMINTON_READY_ARM_RAD,
    calibrated_piper_racket_fk_world,
)

MOCAP_SCHEMA_V1 = "quadsmash-mocap-frame-v1"
DEFAULT_MOCAP_UDP_PORT = 15556
LEGACY_INTERCEPT_UDP_PORT = 15555


# =============================================================================
# 1. Pure-NumPy Quaternion & Rotation Helpers (`wxyz` convention)
# =============================================================================
def _quat_normalize(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q = q / n
    if q[0] < 0.0:
        q = -q
    return q


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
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


def _quat_rot(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = _quat_normalize(q_wxyz)
    vv = np.asarray(v, dtype=np.float64).reshape(3)
    xyz = q[1:4]
    t = 2.0 * np.cross(xyz, vv)
    return vv + q[0] * t + np.cross(xyz, t)


def _quat_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = _quat_normalize(q_wxyz)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return _quat_normalize(q)


def _quat_to_rpy_deg(q_wxyz: np.ndarray) -> tuple[float, float, float]:
    R = _quat_to_rotmat(q_wxyz)
    roll = math.atan2(R[2, 1], R[2, 2])
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    yaw = math.atan2(R[1, 0], R[0, 0])
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def _to_quat_wxyz(q: Any, quat_order: str = "wxyz") -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    if quat_order == "xyzw":
        arr = np.array([arr[3], arr[0], arr[1], arr[2]], dtype=np.float64)
    elif quat_order != "wxyz":
        raise ValueError(f"Unsupported quat_order={quat_order!r}; expected 'wxyz' or 'xyzw'.")
    return _quat_normalize(arr)


# =============================================================================
# 2. Coordinate Frame Conversion (`raw mocap` -> right-handed Z-up `court` m)
# =============================================================================
@dataclass
class MocapCoordConfig:
    """Rigid transform from raw lab mocap coordinates into standard Z-up `court` frame (m).

    Presets for `axis_convention`:
      - `"z_up"` (default: Nokov Seeker, Vicon Nexus, Motive Z-up): identity axis mapping.
      - `"y_up_optitrack"` (OptiTrack Motive default right-handed Y-up: +Y up, +X right, +Z back):
        maps `[x_m, y_m, z_m]` -> `[x_c, y_c, z_c] = [-z_m, -x_m, +y_m]` (proper det=+1 rotation!).
        Fine-tune heading with `yaw_offset_deg` so `+X_court` points straight toward the net.

    Transform order:
      1. Scale raw positions by `unit_scale` (`1.0` for meters, `0.001` for millimeters).
      2. Rotate raw axes into Z-up via `R_axis`.
      3. Subtract `origin_in_mocap_zup_m` (location of `court` origin `(0,0,0)` in Z-up mocap meters).
      4. Rotate around `+Z` by `yaw_offset_deg` (`p_court = R_yaw @ (p_zup - origin)`).
    """

    axis_convention: str = "z_up"
    unit_scale: float = 1.0  # 1.0 for meters, 0.001 for millimeters
    origin_in_mocap_zup_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_offset_deg: float = 0.0
    # Optional per-body local rotation trims (deg) if software pivot wasn't zeroed perfectly
    go2_yaw_trim_deg: float = 0.0
    racket_local_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Optional court arena metadata & shuttlecock noise-rejection ROI in court frame (m)
    net_x_m: float = 1.50
    shuttle_roi_x_m: tuple[float, float] = (-2.5, 6.8)
    shuttle_roi_y_m: tuple[float, float] = (-3.2, 3.2)
    shuttle_roi_z_m: tuple[float, float] = (0.12, 4.8)
    shuttle_robot_exclusion_m: float = 0.22

    def rotation_raw_to_court(self) -> np.ndarray:
        if self.axis_convention == "z_up":
            R_ax = np.eye(3, dtype=np.float64)
        elif self.axis_convention == "y_up_optitrack":
            # Right-handed det=+1 rotation: X_zup = -Z_m, Y_zup = -X_m, Z_zup = +Y_m
            R_ax = np.array(
                [
                    [0.0, 0.0, -1.0],
                    [-1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=np.float64,
            )
        else:
            raise ValueError(f"Unsupported axis_convention={self.axis_convention!r}")
        rad = math.radians(float(self.yaw_offset_deg))
        c, s = math.cos(rad), math.sin(rad)
        R_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return R_yaw @ R_ax

    def raw_pos_to_court(self, pos_raw: np.ndarray) -> np.ndarray:
        p = np.asarray(pos_raw, dtype=np.float64).reshape(3) * float(self.unit_scale)
        if self.axis_convention == "z_up":
            p_zup = p
        elif self.axis_convention == "y_up_optitrack":
            p_zup = np.array([-p[2], -p[0], p[1]], dtype=np.float64)
        else:
            raise ValueError(f"Unsupported axis_convention={self.axis_convention!r}")
        p_shift = p_zup - np.asarray(self.origin_in_mocap_zup_m, dtype=np.float64).reshape(3)
        rad = math.radians(float(self.yaw_offset_deg))
        c, s = math.cos(rad), math.sin(rad)
        R_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return R_yaw @ p_shift

    def raw_vec_to_court(self, vec_raw: np.ndarray, *, apply_unit_scale: bool = True) -> np.ndarray:
        v = np.asarray(vec_raw, dtype=np.float64).reshape(3)
        if apply_unit_scale:
            v = v * float(self.unit_scale)
        return self.rotation_raw_to_court() @ v

    def raw_quat_to_court_wxyz(self, q_raw: Any, *, quat_order: str = "wxyz") -> np.ndarray:
        q_wxyz = _to_quat_wxyz(q_raw, quat_order=quat_order)
        R_raw = _quat_to_rotmat(q_wxyz)
        R_c2r = self.rotation_raw_to_court()
        # Similarity transform maps body orientation expressed in raw frame -> court frame
        # assuming body local axes were aligned with world axes when created; for Z-up->Z-up
        # with yaw_offset, left-multiply by R_c2r rotates body frame into court frame cleanly.
        R_court = R_c2r @ R_raw
        return _rotmat_to_quat_wxyz(R_court)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "MocapCoordConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        for k in ("origin_in_mocap_zup_m", "racket_local_offset_m"):
            if k in valid:
                valid[k] = tuple(float(x) for x in valid[k])
        for k in ("shuttle_roi_x_m", "shuttle_roi_y_m", "shuttle_roi_z_m"):
            if k in valid:
                valid[k] = (float(valid[k][0]), float(valid[k][1]))
        return cls(**valid)


# =============================================================================
# 3. Causal Low-Latency Velocity Estimator (for position-only SDK streams)
# =============================================================================
class MocapVelocityEstimator:
    """Causal 1st-order EMA finite-difference velocity estimator with dropout & spike guards."""

    def __init__(self, *, alpha: float = 0.45, max_dt_s: float = 0.08, max_speed_m_s: float = 45.0):
        self.alpha = float(np.clip(alpha, 0.05, 1.0))
        self.max_dt_s = float(max_dt_s)
        self.max_speed_m_s = float(max_speed_m_s)
        self._last_t: float | None = None
        self._last_pos: np.ndarray | None = None
        self._vel = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self._last_t = None
        self._last_pos = None
        self._vel[:] = 0.0

    def update(self, t_s: float, pos_xyz: np.ndarray, valid: bool = True) -> np.ndarray:
        if not valid:
            return self._vel.copy()
        p = np.asarray(pos_xyz, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(p)):
            return self._vel.copy()
        if self._last_t is None or self._last_pos is None:
            self._last_t = float(t_s)
            self._last_pos = p.copy()
            self._vel[:] = 0.0
            return self._vel.copy()
        dt = float(t_s) - self._last_t
        if dt <= 1e-5:
            return self._vel.copy()
        if dt > self.max_dt_s:
            self._last_t = float(t_s)
            self._last_pos = p.copy()
            self._vel[:] = 0.0
            return self._vel.copy()
        v_raw = (p - self._last_pos) / dt
        spd = float(np.linalg.norm(v_raw))
        if spd <= self.max_speed_m_s:
            self._vel = (1.0 - self.alpha) * self._vel + self.alpha * v_raw
        self._last_t = float(t_s)
        self._last_pos = p.copy()
        return self._vel.copy()


# =============================================================================
# 4. Standardized Data Schema (`quadsmash-mocap-frame-v1`)
# =============================================================================
@dataclass
class RigidBodySample:
    valid: bool = False
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    quat_wxyz: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    ang_vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    normal: np.ndarray | None = None
    residual_mm: float = 0.0
    n_markers: int = 0

    def face_normal(self) -> np.ndarray:
        if self.normal is not None and np.all(np.isfinite(self.normal)):
            n = np.asarray(self.normal, dtype=np.float64).reshape(3)
            norm = float(np.linalg.norm(n))
            if norm > 1e-9:
                return n / norm
        return _quat_rot(self.quat_wxyz, np.array([1.0, 0.0, 0.0], dtype=np.float64))

    def to_wire_dict(self, *, include_normal: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "valid": bool(self.valid),
            "pos": [round(float(x), 5) for x in self.pos],
            "quat_wxyz": [round(float(x), 6) for x in _quat_normalize(self.quat_wxyz)],
            "vel": [round(float(x), 4) for x in self.vel],
            "ang_vel": [round(float(x), 4) for x in self.ang_vel],
            "residual_mm": round(float(self.residual_mm), 3),
            "n_markers": int(self.n_markers),
        }
        if include_normal:
            d["normal"] = [round(float(x), 5) for x in self.face_normal()]
        return d


@dataclass
class BallSample:
    valid: bool = False
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    n_candidates: int = 0

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "pos": [round(float(x), 5) for x in self.pos],
            "vel": [round(float(x), 4) for x in self.vel],
            "n_candidates": int(self.n_candidates),
        }


@dataclass
class MocapFrameV1:
    seq: int = 0
    frame_id: int = 0
    mocap_fps: float = 120.0
    t_mocap_s: float = 0.0
    t_send_epoch_s: float = 0.0
    capture_latency_s: float = 0.0
    t_recv_mono_s: float = 0.0
    t_aligned_mono_s: float = 0.0
    coord_frame: str = "court"
    go2_base: RigidBodySample = field(default_factory=RigidBodySample)
    racket_head: RigidBodySample = field(default_factory=RigidBodySample)
    shuttlecock: BallSample = field(default_factory=BallSample)
    clamp_valid: bool = False
    clamp_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    def to_controller_mocap_state(self, now_mono_s: float | None = None) -> dict[str, Any]:
        """Convert to the exact `mocap_state` dict consumed by `normal_hit_controller.py`.

        `frame_age_ms` measures true physical age since camera exposure (`now - t_aligned_mono_s`),
        explicitly preserving sensor capture-to-broadcast latency (e.g. 42.03 ms for FZMotion).
        """
        if now_mono_s is None:
            age_ms = max(0.0, float(self.capture_latency_s) * 1000.0)
        else:
            age_ms = max(0.0, (float(now_mono_s) - self.t_aligned_mono_s) * 1000.0)
        out: dict[str, Any] = {
            "seq": int(self.seq),
            "frame_id": int(self.frame_id),
            "frame_age_ms": float(age_ms),
            "capture_latency_ms": float(self.capture_latency_s * 1000.0),
            "t_aligned_mono_s": float(self.t_aligned_mono_s),
            "coord_frame": str(self.coord_frame),
            "base_valid": bool(self.go2_base.valid),
            "ee_valid": bool(self.racket_head.valid),
            "ball_valid": bool(self.shuttlecock.valid),
        }
        if self.go2_base.valid:
            out["base_pos_court"] = self.go2_base.pos.copy()
            out["base_quat_wxyz"] = _quat_normalize(self.go2_base.quat_wxyz)
            out["base_lin_vel_w"] = self.go2_base.vel.copy()
        if self.racket_head.valid:
            out["ee_pos_court"] = self.racket_head.pos.copy()
            out["ee_normal_court"] = self.racket_head.face_normal()
            out["ee_vel_court"] = self.racket_head.vel.copy()
            out["ee_quat_wxyz"] = _quat_normalize(self.racket_head.quat_wxyz)
        if self.shuttlecock.valid:
            out["ball_pos_court"] = self.shuttlecock.pos.copy()
            out["ball_vel_court"] = self.shuttlecock.vel.copy()
        if self.clamp_valid:
            out["clamp_pos_court"] = self.clamp_pos.copy()
        return out


def build_mocap_packet(frame: MocapFrameV1) -> dict[str, Any]:
    return {
        "schema": MOCAP_SCHEMA_V1,
        "type": "mocap_frame",
        "seq": int(frame.seq),
        "frame_id": int(frame.frame_id),
        "mocap_fps": round(float(frame.mocap_fps), 2),
        "t_mocap_s": round(float(frame.t_mocap_s), 6),
        "t_send_epoch_s": round(float(frame.t_send_epoch_s), 6),
        "capture_latency_s": round(max(0.0, float(frame.capture_latency_s)), 6),
        "coord_frame": str(frame.coord_frame),
        "go2_base": frame.go2_base.to_wire_dict(include_normal=False),
        "racket_head": frame.racket_head.to_wire_dict(include_normal=True),
        "shuttlecock": frame.shuttlecock.to_wire_dict(),
        "clamp_marker": {
            "valid": bool(frame.clamp_valid),
            "pos": [round(float(x), 5) for x in frame.clamp_pos],
        },
    }


def _parse_vec3(val: Any) -> np.ndarray:
    if val is None:
        return np.zeros(3, dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(arr)):
        return np.zeros(3, dtype=np.float64)
    return arr


def _parse_rb(obj: dict[str, Any] | None) -> RigidBodySample:
    if not isinstance(obj, dict):
        return RigidBodySample(valid=False)
    valid = bool(obj.get("valid", False))
    pos = _parse_vec3(obj.get("pos"))
    if "quat_wxyz" in obj and obj["quat_wxyz"] is not None:
        quat = _to_quat_wxyz(obj["quat_wxyz"], "wxyz")
    elif "quat_xyzw" in obj and obj["quat_xyzw"] is not None:
        quat = _to_quat_wxyz(obj["quat_xyzw"], "xyzw")
    else:
        quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    vel = _parse_vec3(obj.get("vel"))
    ang_vel = _parse_vec3(obj.get("ang_vel"))
    normal_raw = obj.get("normal")
    normal = None if normal_raw is None else _parse_vec3(normal_raw)
    if valid and not np.all(np.isfinite(np.asarray(obj.get("pos", [0, 0, 0]), dtype=np.float64))):
        valid = False
    return RigidBodySample(
        valid=valid,
        pos=pos,
        quat_wxyz=quat,
        vel=vel,
        ang_vel=ang_vel,
        normal=normal,
        residual_mm=float(obj.get("residual_mm", 0.0)),
        n_markers=int(obj.get("n_markers", 0)),
    )


def parse_mocap_packet(raw_obj: dict[str, Any], *, recv_mono_s: float | None = None) -> MocapFrameV1 | None:
    if not isinstance(raw_obj, dict) or raw_obj.get("type") != "mocap_frame":
        return None
    t_recv = time.monotonic() if recv_mono_s is None else float(recv_mono_s)
    sh = raw_obj.get("shuttlecock") if isinstance(raw_obj.get("shuttlecock"), dict) else {}
    cl = raw_obj.get("clamp_marker") if isinstance(raw_obj.get("clamp_marker"), dict) else {}
    ball_valid = bool(sh.get("valid", False))
    ball_pos = _parse_vec3(sh.get("pos"))
    ball_vel = _parse_vec3(sh.get("vel"))
    cap_lat = float(raw_obj.get("capture_latency_s", 0.0))
    if cap_lat <= 0.0 and "capture_latency_ms" in raw_obj:
        cap_lat = float(raw_obj["capture_latency_ms"]) * 1e-3
    cap_lat = max(0.0, cap_lat)
    return MocapFrameV1(
        seq=int(raw_obj.get("seq", 0)),
        frame_id=int(raw_obj.get("frame_id", 0)),
        mocap_fps=float(raw_obj.get("mocap_fps", 120.0)),
        t_mocap_s=float(raw_obj.get("t_mocap_s", 0.0)),
        t_send_epoch_s=float(raw_obj.get("t_send_epoch_s", 0.0)),
        capture_latency_s=cap_lat,
        t_recv_mono_s=t_recv,
        t_aligned_mono_s=t_recv - cap_lat,
        coord_frame=str(raw_obj.get("coord_frame", "court")),
        go2_base=_parse_rb(raw_obj.get("go2_base")),
        racket_head=_parse_rb(raw_obj.get("racket_head")),
        shuttlecock=BallSample(
            valid=ball_valid,
            pos=ball_pos,
            vel=ball_vel,
            n_candidates=int(sh.get("n_candidates", 1 if ball_valid else 0)),
        ),
        clamp_valid=bool(cl.get("valid", False)),
        clamp_pos=_parse_vec3(cl.get("pos")),
    )


# =============================================================================
# 5. Shuttlecock Unlabeled-Marker Selector & Publisher (for Lab Codex PC)
# =============================================================================
def select_shuttlecock_candidate(
    unlabeled_court_pts: list[np.ndarray],
    *,
    coord_cfg: MocapCoordConfig,
    robot_exclude_pts: list[np.ndarray] | None = None,
    prev_ball_pos: np.ndarray | None = None,
    max_step_m: float = 0.65,
) -> tuple[bool, np.ndarray, int]:
    """Filter unlabeled mocap markers to isolate the shuttlecock cork centroid in court frame."""
    rx0, rx1 = coord_cfg.shuttle_roi_x_m
    ry0, ry1 = coord_cfg.shuttle_roi_y_m
    rz0, rz1 = coord_cfg.shuttle_roi_z_m
    excl_r = float(coord_cfg.shuttle_robot_exclusion_m)
    excl = robot_exclude_pts or []

    cands: list[np.ndarray] = []
    for p in unlabeled_court_pts:
        pt = np.asarray(p, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(pt)):
            continue
        if not (rx0 <= pt[0] <= rx1 and ry0 <= pt[1] <= ry1 and rz0 <= pt[2] <= rz1):
            continue
        if any(float(np.linalg.norm(pt - ep)) < excl_r for ep in excl):
            continue
        cands.append(pt)

    if not cands:
        return False, np.zeros(3, dtype=np.float64), 0

    if prev_ball_pos is not None and np.all(np.isfinite(prev_ball_pos)):
        dists = [float(np.linalg.norm(c - prev_ball_pos)) for c in cands]
        best_i = int(np.argmin(dists))
        if dists[best_i] <= max_step_m:
            return True, cands[best_i], len(cands)
        # If previous track jumped far away (new throw!), prefer highest airborne marker
    best_i = int(np.argmax([float(c[2]) for c in cands]))
    return True, cands[best_i], len(cands)


class MocapUdpPublisher:
    """Drop-in UDP publisher for the mocap lab PC (wrap OptiTrack / Nokov / Vicon SDK callbacks)."""

    def __init__(
        self,
        target_host: str,
        port: int = DEFAULT_MOCAP_UDP_PORT,
        *,
        coord_cfg: MocapCoordConfig | None = None,
        mirror_ball_port: int | None = None,
        mocap_fps: float = 120.0,
    ):
        self.target_addr = (str(target_host), int(port))
        self.mirror_ball_addr = (
            (str(target_host), int(mirror_ball_port)) if mirror_ball_port is not None else None
        )
        self.coord_cfg = coord_cfg or MocapCoordConfig()
        self.mocap_fps = float(mocap_fps)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._seq = 0
        self._vel_go2 = MocapVelocityEstimator(alpha=0.45, max_speed_m_s=12.0)
        self._vel_racket = MocapVelocityEstimator(alpha=0.55, max_speed_m_s=35.0)
        self._vel_ball = MocapVelocityEstimator(alpha=0.60, max_speed_m_s=85.0)
        self._prev_ball_pos: np.ndarray | None = None

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass

    def __enter__(self) -> "MocapUdpPublisher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def publish_raw_frame(
        self,
        *,
        frame_id: int,
        t_mocap_s: float,
        quat_order: str = "wxyz",
        go2_valid: bool = False,
        go2_pos_raw: Any = None,
        go2_quat_raw: Any = None,
        go2_vel_raw: Any = None,
        go2_residual_mm: float = 0.0,
        go2_n_markers: int = 0,
        racket_valid: bool = False,
        racket_pos_raw: Any = None,
        racket_quat_raw: Any = None,
        racket_vel_raw: Any = None,
        racket_residual_mm: float = 0.0,
        racket_n_markers: int = 0,
        shuttle_valid: bool = False,
        shuttle_pos_raw: Any = None,
        shuttle_vel_raw: Any = None,
        unlabeled_markers_raw: list[Any] | None = None,
        clamp_valid: bool = False,
        clamp_pos_raw: Any = None,
        capture_latency_s: float = 0.0,
        coord_frame: str = "court",
    ) -> MocapFrameV1:
        """Transform raw SDK data into standard Z-up `court` frame and broadcast via UDP."""
        self._seq += 1
        cfg = self.coord_cfg

        # 1. Go2_Base
        if go2_valid and go2_pos_raw is not None and go2_quat_raw is not None:
            g_pos = cfg.raw_pos_to_court(go2_pos_raw)
            g_quat = cfg.raw_quat_to_court_wxyz(go2_quat_raw, quat_order=quat_order)
            if abs(cfg.go2_yaw_trim_deg) > 1e-6:
                half = 0.5 * math.radians(cfg.go2_yaw_trim_deg)
                g_quat = _quat_normalize(_quat_mul(g_quat, np.array([math.cos(half), 0.0, 0.0, math.sin(half)])))
            g_vel = (
                cfg.raw_vec_to_court(go2_vel_raw)
                if go2_vel_raw is not None
                else self._vel_go2.update(t_mocap_s, g_pos, True)
            )
            go2_s = RigidBodySample(
                valid=True,
                pos=g_pos,
                quat_wxyz=g_quat,
                vel=g_vel,
                residual_mm=float(go2_residual_mm),
                n_markers=int(go2_n_markers),
            )
        else:
            go2_s = RigidBodySample(valid=False)

        # 2. Racket_Head
        if racket_valid and racket_pos_raw is not None and racket_quat_raw is not None:
            r_quat = cfg.raw_quat_to_court_wxyz(racket_quat_raw, quat_order=quat_order)
            r_pos = cfg.raw_pos_to_court(racket_pos_raw)
            loc_off = np.asarray(cfg.racket_local_offset_m, dtype=np.float64)
            if float(np.linalg.norm(loc_off)) > 1e-9:
                r_pos = r_pos + _quat_rot(r_quat, loc_off)
            r_vel = (
                cfg.raw_vec_to_court(racket_vel_raw)
                if racket_vel_raw is not None
                else self._vel_racket.update(t_mocap_s, r_pos, True)
            )
            racket_s = RigidBodySample(
                valid=True,
                pos=r_pos,
                quat_wxyz=r_quat,
                vel=r_vel,
                normal=_quat_rot(r_quat, np.array([1.0, 0.0, 0.0], dtype=np.float64)),
                residual_mm=float(racket_residual_mm),
                n_markers=int(racket_n_markers),
            )
        else:
            racket_s = RigidBodySample(valid=False)

        # 3. Shuttlecock (either direct tracked marker or filtered from unlabeled marker list)
        if shuttle_valid and shuttle_pos_raw is not None:
            b_pos = cfg.raw_pos_to_court(shuttle_pos_raw)
            b_vel = (
                cfg.raw_vec_to_court(shuttle_vel_raw)
                if shuttle_vel_raw is not None
                else self._vel_ball.update(t_mocap_s, b_pos, True)
            )
            self._prev_ball_pos = b_pos.copy()
            ball_s = BallSample(valid=True, pos=b_pos, vel=b_vel, n_candidates=1)
        elif unlabeled_markers_raw:
            pts_c = [cfg.raw_pos_to_court(p) for p in unlabeled_markers_raw]
            excl = []
            if go2_s.valid:
                excl.append(go2_s.pos)
            if racket_s.valid:
                excl.append(racket_s.pos)
            ok, b_pos, n_cand = select_shuttlecock_candidate(
                pts_c,
                coord_cfg=cfg,
                robot_exclude_pts=excl,
                prev_ball_pos=self._prev_ball_pos,
            )
            if ok:
                b_vel = self._vel_ball.update(t_mocap_s, b_pos, True)
                self._prev_ball_pos = b_pos.copy()
                ball_s = BallSample(valid=True, pos=b_pos, vel=b_vel, n_candidates=n_cand)
            else:
                ball_s = BallSample(valid=False, n_candidates=0)
        else:
            ball_s = BallSample(valid=False, n_candidates=0)

        # 4. Optional clamp single marker C1
        c_pos = cfg.raw_pos_to_court(clamp_pos_raw) if (clamp_valid and clamp_pos_raw is not None) else np.zeros(3)

        now_epoch = time.time()
        cap_lat = max(0.0, float(capture_latency_s))
        now_mono = time.monotonic()
        frame = MocapFrameV1(
            seq=self._seq,
            frame_id=int(frame_id),
            mocap_fps=self.mocap_fps,
            t_mocap_s=float(t_mocap_s),
            t_send_epoch_s=now_epoch,
            capture_latency_s=cap_lat,
            t_recv_mono_s=now_mono,
            t_aligned_mono_s=now_mono - cap_lat,
            coord_frame=str(coord_frame),
            go2_base=go2_s,
            racket_head=racket_s,
            shuttlecock=ball_s,
            clamp_valid=bool(clamp_valid and clamp_pos_raw is not None),
            clamp_pos=c_pos,
        )

        pkt_bytes = json.dumps(build_mocap_packet(frame), separators=(",", ":")).encode("utf-8")
        self._sock.sendto(pkt_bytes, self.target_addr)

        if self.mirror_ball_addr is not None and ball_s.valid:
            legacy = {
                "type": "ball_state",
                "seq": self._seq,
                "pos": [round(float(x), 5) for x in ball_s.pos],
                "vel": [round(float(x), 4) for x in ball_s.vel],
                "stamp": round(now_epoch, 6),
                "t_send_epoch_s": round(now_epoch, 6),
                "capture_latency_s": round(cap_lat, 6),
                "coord_frame": str(coord_frame),
            }
            self._sock.sendto(json.dumps(legacy, separators=(",", ":")).encode("utf-8"), self.mirror_ball_addr)

        return frame


# =============================================================================
# 6. Non-Blocking UDP Receiver (for Go2 Control Laptop / Orin)
# =============================================================================
class MocapUdpReceiver:
    """Non-blocking latest-frame UDP receiver with clock-sync, packet-loss, and rate stats."""

    def __init__(self, host: str = "0.0.0.0", port: int = DEFAULT_MOCAP_UDP_PORT, *, max_residual_ms: float = 2.0):
        self.host = str(host)
        self.port = int(port)
        self._sock: socket.socket | None = None
        self.clock_sync = ClockSyncTracker(max_residual_ms=max_residual_ms)
        self.latest_frame: MocapFrameV1 | None = None
        self.packets_received: int = 0
        self.packets_dropped: int = 0
        self.bad_packets: int = 0
        self._last_seq: int | None = None
        self._fps_t0: float | None = None
        self._fps_count: int = 0
        self.measured_hz: float = 0.0
        self._max_abs_clock_residual_ms: float = 0.0
        self._vel_go2 = MocapVelocityEstimator(alpha=0.45, max_speed_m_s=12.0)
        self._vel_racket = MocapVelocityEstimator(alpha=0.55, max_speed_m_s=35.0)
        self._vel_ball = MocapVelocityEstimator(alpha=0.60, max_speed_m_s=85.0)

    def open(self) -> int:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)
        except OSError:
            pass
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

    def __enter__(self) -> "MocapUdpReceiver":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def poll_all(self, max_packets: int = 64) -> list[MocapFrameV1]:
        """Drain socket buffer non-blockingly and return ALL newly arrived valid frames in chronological order.

        Eliminates 70% frame loss during Wi-Fi TCP bursts while aligning timestamps directly to
        crystal hardware camera exposure `t_mocap_s` (`uCameraSyncTime * 1e-6`) when available,
        preserving true ~42-48 ms capture latency with zero Wi-Fi inter-frame Δt jitter.
        """
        if self._sock is None:
            return []
        drained: list[MocapFrameV1] = []
        for _ in range(max_packets):
            try:
                raw, _addr = self._sock.recvfrom(8192)
            except BlockingIOError:
                break
            except OSError:
                break
            t_now = time.monotonic()
            try:
                obj = json.loads(raw.decode("utf-8"))
            except Exception:
                self.bad_packets += 1
                continue
            frame = parse_mocap_packet(obj, recv_mono_s=t_now)
            if frame is None:
                continue
            # Out-of-order rejection
            if self._last_seq is not None:
                if frame.seq <= self._last_seq and (self._last_seq - frame.seq) < 1000:
                    continue
                if frame.seq > self._last_seq + 1:
                    self.packets_dropped += frame.seq - self._last_seq - 1
            self._last_seq = frame.seq
            self.packets_received += 1
            drained.append(frame)

        if not drained:
            return []

        newest = drained[-1]
        use_hw_cam_clock = bool(newest.t_mocap_s > 1e6)
        if use_hw_cam_clock:
            # Align hardware camera sync clock directly to local monotonic exposure instant:
            # (t_recv_mono - capture_latency_s) - t_mocap_s = offset_cam_to_mono + net_delay_s.
            # Lower-envelope tracking rejects Wi-Fi TCP stall spikes AND uBroadcastTime jitter,
            # giving crystal 8.3333 ms Δt across every frame while preserving full capture_latency_s!
            newest.t_aligned_mono_s = self.clock_sync.to_local_monotonic(
                newest.t_mocap_s,
                newest.t_recv_mono_s - newest.capture_latency_s,
                capture_latency_s=0.0,
            )
            self._max_abs_clock_residual_ms = max(
                self._max_abs_clock_residual_ms, abs(float(self.clock_sync.residual_ms))
            )
            clk_off = self.clock_sync.offset_s or 0.0
            for frame in drained:
                if frame is not newest:
                    if frame.t_mocap_s > 1e6:
                        frame.t_aligned_mono_s = frame.t_mocap_s + clk_off
                    else:
                        frame.t_aligned_mono_s = frame.t_recv_mono_s - frame.capture_latency_s
        else:
            # Run clock_sync ONLY on the newest drained packet (avoids OS-buffer startup queue bias!),
            # then propagate relative crystal t_mocap_s spacing across earlier packets in the burst.
            ext_newest = newest.t_send_epoch_s if newest.t_send_epoch_s > 1e6 else newest.t_mocap_s
            if ext_newest > 0.0:
                newest.t_aligned_mono_s = self.clock_sync.to_local_monotonic(
                    ext_newest, newest.t_recv_mono_s, capture_latency_s=newest.capture_latency_s
                )
                self._max_abs_clock_residual_ms = max(
                    self._max_abs_clock_residual_ms, abs(float(self.clock_sync.residual_ms))
                )
            else:
                newest.t_aligned_mono_s = newest.t_recv_mono_s - newest.capture_latency_s

            clk_off = self.clock_sync.offset_s or 0.0
            for frame in drained:
                if frame is not newest:
                    dt_cam = newest.t_mocap_s - frame.t_mocap_s
                    if newest.t_mocap_s > 0.0 and frame.t_mocap_s >= 0.0 and 0.0 <= dt_cam <= 2.0:
                        frame.t_aligned_mono_s = newest.t_aligned_mono_s - dt_cam
                    else:
                        ext_f = frame.t_send_epoch_s if frame.t_send_epoch_s > 1e6 else frame.t_mocap_s
                        if ext_f > 0.0:
                            frame.t_aligned_mono_s = (ext_f + clk_off) - frame.capture_latency_s
                        else:
                            frame.t_aligned_mono_s = frame.t_recv_mono_s - frame.capture_latency_s

        for frame in drained:
            # Fill velocities automatically if sender omitted them (zeros)
            if frame.go2_base.valid and float(np.linalg.norm(frame.go2_base.vel)) < 1e-9:
                frame.go2_base.vel = self._vel_go2.update(frame.t_aligned_mono_s, frame.go2_base.pos, True)
            if frame.racket_head.valid and float(np.linalg.norm(frame.racket_head.vel)) < 1e-9:
                frame.racket_head.vel = self._vel_racket.update(frame.t_aligned_mono_s, frame.racket_head.pos, True)
            if frame.shuttlecock.valid and float(np.linalg.norm(frame.shuttlecock.vel)) < 1e-9:
                frame.shuttlecock.vel = self._vel_ball.update(frame.t_aligned_mono_s, frame.shuttlecock.pos, True)

            t_now = frame.t_recv_mono_s
            if self._fps_t0 is None:
                self._fps_t0 = t_now
                self._fps_count = 0
            else:
                self._fps_count += 1
                dt_win = t_now - self._fps_t0
                if dt_win >= 0.5:
                    self.measured_hz = self._fps_count / dt_win
                    self._fps_t0 = t_now
                    self._fps_count = 0

        self.latest_frame = newest
        return drained

    def poll_latest(self, max_packets: int = 64) -> MocapFrameV1 | None:
        """Drain socket buffer non-blockingly and return the newest valid `MocapFrameV1`."""
        self.poll_all(max_packets=max_packets)
        return self.latest_frame

    def get_controller_mocap_state(self, *, max_age_ms: float = 90.0) -> dict[str, Any] | None:
        self.poll_latest()
        if self.latest_frame is None:
            return None
        now_s = time.monotonic()
        age_ms = max(0.0, (now_s - self.latest_frame.t_aligned_mono_s) * 1000.0)
        if age_ms > float(max_age_ms):
            return None
        return self.latest_frame.to_controller_mocap_state(now_mono_s=now_s)

    def link_stats(self) -> dict[str, Any]:
        total = max(1, self.packets_received + self.packets_dropped)
        return {
            "packets_received": self.packets_received,
            "packets_dropped": self.packets_dropped,
            "drop_rate_pct": round(100.0 * self.packets_dropped / total, 3),
            "measured_hz": round(self.measured_hz, 1),
            "clock_residual_ms": round(float(self.clock_sync.residual_ms), 3),
            "clock_max_residual_ms": round(float(self._max_abs_clock_residual_ms), 3),
            "clock_ok": bool(self.clock_sync.sync_ok),
        }


# =============================================================================
# 7. Hand-Eye FK Verification (`Racket_Head` mocap vs PiPER Calibrated FK)
# =============================================================================
def verify_racket_fk_consistency(
    frame: MocapFrameV1,
    q_arm_6_rad: np.ndarray,
    *,
    calib: JointCalibrationProfile | None = None,
    max_pos_err_mm: float = 5.0,
    max_normal_err_deg: float = 1.0,
) -> dict[str, Any]:
    """Compare measured `Racket_Head` mocap pose against unified calibrated FK."""
    if not frame.go2_base.valid or not frame.racket_head.valid:
        return {
            "valid": False,
            "reason": "go2_base or racket_head invalid",
            "passed": False,
        }
    p_fk, n_fk = calibrated_piper_racket_fk_world(
        np.asarray(q_arm_6_rad, dtype=np.float64).reshape(6),
        frame.go2_base.pos,
        frame.go2_base.quat_wxyz,
        calib=calib,
    )
    p_mc = frame.racket_head.pos
    n_mc = frame.racket_head.face_normal()
    dp_mm = (p_mc - p_fk) * 1000.0
    pos_err_mm = float(np.linalg.norm(dp_mm))
    cos_ang = float(np.clip(np.dot(n_mc, n_fk), -1.0, 1.0))
    normal_err_deg = math.degrees(math.acos(cos_ang))
    passed = (pos_err_mm <= max_pos_err_mm) and (normal_err_deg <= max_normal_err_deg)
    return {
        "valid": True,
        "p_mocap_m": [round(float(x), 5) for x in p_mc],
        "p_fk_m": [round(float(x), 5) for x in p_fk],
        "dp_mm": [round(float(x), 2) for x in dp_mm],
        "pos_err_mm": round(pos_err_mm, 2),
        "normal_err_deg": round(normal_err_deg, 2),
        "passed": bool(passed),
    }


# =============================================================================
# 8. CLI Modes: `mock-pub`, `monitor`, `verify-fk`
# =============================================================================
def _run_mock_pub(args: argparse.Namespace) -> None:
    coord_cfg = MocapCoordConfig.load_json(Path(args.coord_config)) if args.coord_config else MocapCoordConfig()
    drag = ShuttleDragConfig()
    pred = ShuttlecockTrajectoryPredictor(drag)
    # Generate looping realistic lob trajectory from x=3.2m -> x=-0.35m
    p0 = np.array([3.2, 0.05, 1.15], dtype=np.float64)
    v0 = np.array([-5.8, -0.05, 5.4], dtype=np.float64)
    ts_b, ps_b, vs_b = pred.propagate(p0, v0, horizon_s=1.05, dt_s=1.0 / float(args.hz))

    q_arm = np.asarray(BADMINTON_READY_ARM_RAD, dtype=np.float64)
    dt = 1.0 / float(args.hz)
    n_frames = int(round(float(args.duration) * float(args.hz)))
    print(
        f"[mock-pub] Streaming {n_frames} frames @ {args.hz:.0f} Hz -> {args.host}:{args.port}"
        + (f" (mirror ball -> :{args.mirror_ball_port})" if args.mirror_ball_port else "")
    )
    t_start = time.monotonic()
    with MocapUdpPublisher(
        args.host,
        args.port,
        coord_cfg=coord_cfg,
        mirror_ball_port=args.mirror_ball_port,
        mocap_fps=float(args.hz),
    ) as pub:
        for i in range(n_frames):
            t_sim = i * dt
            # Subtle breathing sway on Go2_Base at COURT_HOME_XY=(-0.50, 0.0, 0.315)
            base_pos = np.array([-0.50 + 0.004 * math.sin(2.0 * t_sim), 0.003 * math.cos(1.5 * t_sim), 0.315])
            base_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            p_sw, n_sw = calibrated_piper_racket_fk_world(q_arm, base_pos, base_quat)
            # Construct quaternion whose +X aligns with n_sw
            nx = n_sw / np.linalg.norm(n_sw)
            ref = np.array([0.0, 0.0, 1.0]) if abs(nx[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
            ny = np.cross(ref, nx)
            ny /= np.linalg.norm(ny)
            nz = np.cross(nx, ny)
            r_quat = _rotmat_to_quat_wxyz(np.column_stack([nx, ny, nz]))

            bi = i % len(ts_b)
            pub.publish_raw_frame(
                frame_id=1000 + i,
                t_mocap_s=t_sim,
                go2_valid=True,
                go2_pos_raw=base_pos,
                go2_quat_raw=base_quat,
                go2_residual_mm=0.35,
                go2_n_markers=5,
                racket_valid=True,
                racket_pos_raw=p_sw,
                racket_quat_raw=r_quat,
                racket_residual_mm=0.45,
                racket_n_markers=4,
                shuttle_valid=True,
                shuttle_pos_raw=ps_b[bi],
                shuttle_vel_raw=vs_b[bi],
            )
            rem = (t_start + (i + 1) * dt) - time.monotonic()
            if rem > 0.0:
                time.sleep(rem)
    print("[mock-pub] Done.")


def _run_monitor(args: argparse.Namespace) -> None:
    log_rows: list[dict[str, Any]] = []
    print(f"[monitor] Listening for `{MOCAP_SCHEMA_V1}` on 0.0.0.0:{args.port} (Ctrl+C to stop)...")
    t_last_print = 0.0
    t_end = (time.monotonic() + float(args.duration)) if args.duration > 0 else float("inf")
    with MocapUdpReceiver("0.0.0.0", args.port) as rx:
        try:
            while time.monotonic() < t_end:
                prev_seq = rx.latest_frame.seq if rx.latest_frame else -1
                fr = rx.poll_latest()
                if fr is not None and fr.seq != prev_seq:
                    if args.log_npz:
                        log_rows.append(
                            {
                                "seq": fr.seq,
                                "t_mocap_s": fr.t_mocap_s,
                                "t_aligned_mono_s": fr.t_aligned_mono_s,
                                "go2_valid": float(fr.go2_base.valid),
                                "go2_pos": fr.go2_base.pos.copy(),
                                "go2_quat_wxyz": fr.go2_base.quat_wxyz.copy(),
                                "go2_vel": fr.go2_base.vel.copy(),
                                "racket_valid": float(fr.racket_head.valid),
                                "racket_pos": fr.racket_head.pos.copy(),
                                "racket_normal": fr.racket_head.face_normal().copy(),
                                "racket_vel": fr.racket_head.vel.copy(),
                                "ball_valid": float(fr.shuttlecock.valid),
                                "ball_pos": fr.shuttlecock.pos.copy(),
                                "ball_vel": fr.shuttlecock.vel.copy(),
                            }
                        )
                now = time.monotonic()
                if now - t_last_print >= 0.2:
                    t_last_print = now
                    st = rx.link_stats()
                    if fr is None:
                        print(f"[monitor] waiting for UDP packets on :{args.port} ...")
                    else:
                        age_ms = (now - fr.t_recv_mono_s) * 1000.0
                        r, p, y = _quat_to_rpy_deg(fr.go2_base.quat_wxyz)
                        g_str = (
                            f"({fr.go2_base.pos[0]:+.3f},{fr.go2_base.pos[1]:+.3f},{fr.go2_base.pos[2]:+.3f})m "
                            f"RPY=({r:+.1f},{p:+.1f},{y:+.1f})°"
                            if fr.go2_base.valid
                            else "LOST"
                        )
                        rk_str = (
                            f"({fr.racket_head.pos[0]:+.3f},{fr.racket_head.pos[1]:+.3f},{fr.racket_head.pos[2]:+.3f})m"
                            if fr.racket_head.valid
                            else "LOST"
                        )
                        b_spd = float(np.linalg.norm(fr.shuttlecock.vel))
                        b_str = (
                            f"({fr.shuttlecock.pos[0]:+.3f},{fr.shuttlecock.pos[1]:+.3f},{fr.shuttlecock.pos[2]:+.3f})m "
                            f"|v|={b_spd:.2f}m/s"
                            if fr.shuttlecock.valid
                            else "NONE"
                        )
                        print(
                            f"[seq={fr.seq:6d} | {st['measured_hz']:5.1f}Hz | drop={st['drop_rate_pct']:.2f}% | "
                            f"age={age_ms:4.1f}ms | clk={st['clock_residual_ms']:+.2f}ms] "
                            f"Go2={g_str} | Racket={rk_str} | Ball={b_str}"
                        )
                time.sleep(0.002)
        except KeyboardInterrupt:
            pass
    if args.log_npz and log_rows:
        out = Path(args.log_npz)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            **{k: np.asarray([row[k] for row in log_rows]) for k in log_rows[0].keys()},
        )
        print(f"[monitor] Saved {len(log_rows)} synchronized mocap frames -> {out}")


def _run_verify_fk(args: argparse.Namespace) -> None:
    q_deg = [float(s.strip()) for s in args.q_arm_deg.split(",")]
    if len(q_deg) != 6:
        raise ValueError(f"Expected 6 comma-separated joint angles (deg), got {args.q_arm_deg!r}")
    q_rad = np.radians(np.asarray(q_deg, dtype=np.float64))
    print(
        f"[verify-fk] Waiting on :{args.port} for Go2_Base + Racket_Head "
        f"(q_arm_deg={np.round(q_deg, 2).tolist()}, gate <= {args.max_pos_err_mm:.1f} mm & <= {args.max_normal_err_deg:.1f} deg)"
    )
    errs_mm: list[float] = []
    angs_deg: list[float] = []
    t_end = time.monotonic() + float(args.duration)
    with MocapUdpReceiver("0.0.0.0", args.port) as rx:
        while time.monotonic() < t_end and len(errs_mm) < int(args.samples):
            prev_seq = rx.latest_frame.seq if rx.latest_frame else -1
            fr = rx.poll_latest()
            if fr is not None and fr.seq != prev_seq:
                res = verify_racket_fk_consistency(
                    fr,
                    q_rad,
                    max_pos_err_mm=float(args.max_pos_err_mm),
                    max_normal_err_deg=float(args.max_normal_err_deg),
                )
                if res["valid"]:
                    errs_mm.append(res["pos_err_mm"])
                    angs_deg.append(res["normal_err_deg"])
                    if len(errs_mm) % 10 == 1:
                        status = "PASS" if res["passed"] else "ADJUST_PIVOT"
                        print(
                            f"  [{len(errs_mm):3d}/{args.samples}] err={res['pos_err_mm']:5.2f} mm "
                            f"(dXYZ={res['dp_mm']} mm) | normal_err={res['normal_err_deg']:4.2f} deg -> {status}"
                        )
            time.sleep(0.002)
    if not errs_mm:
        print("[verify-fk] FAIL: No valid Go2_Base + Racket_Head frames received.")
        sys.exit(1)
    m_mm = float(np.mean(errs_mm))
    m_deg = float(np.mean(angs_deg))
    ok = (m_mm <= float(args.max_pos_err_mm)) and (m_deg <= float(args.max_normal_err_deg))
    print(
        f"[verify-fk] Summary ({len(errs_mm)} frames): mean_pos_err={m_mm:.2f} mm (max={max(errs_mm):.2f} mm), "
        f"mean_normal_err={m_deg:.2f} deg (max={max(angs_deg):.2f} deg) -> {'PASS' if ok else 'FAIL'}"
    )
    if not ok:
        sys.exit(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("monitor", "mock-pub", "verify-fk"), default="monitor")
    parser.add_argument("--host", default="127.0.0.1", help="Target control laptop IP (for mock-pub).")
    parser.add_argument("--port", type=int, default=DEFAULT_MOCAP_UDP_PORT, help="Mocap UDP port (default 15556).")
    parser.add_argument(
        "--mirror-ball-port",
        type=int,
        default=None,
        help="Optional legacy ball_state UDP port (e.g. 15555) to mirror shuttlecock packets.",
    )
    parser.add_argument("--coord-config", default=None, help="Optional JSON path for MocapCoordConfig.")
    parser.add_argument("--hz", type=float, default=120.0, help="Publish rate for mock-pub.")
    parser.add_argument("--duration", type=float, default=15.0, help="Run duration in seconds (0 = infinite for monitor).")
    parser.add_argument("--log-npz", default=None, help="Optional .npz file path to save received frames in monitor mode.")
    parser.add_argument(
        "--q-arm-deg",
        default="4.51,68.81,-148.13,-8.97,-60.56,7.75",
        help="6 static PiPER joint angles (deg) for verify-fk (default: BADMINTON_READY_ARM_DEG).",
    )
    parser.add_argument("--samples", type=int, default=60, help="Number of frames to average in verify-fk.")
    parser.add_argument("--max-pos-err-mm", type=float, default=5.0)
    parser.add_argument("--max-normal-err-deg", type=float, default=1.0)
    args = parser.parse_args()

    if args.mode == "mock-pub":
        _run_mock_pub(args)
    elif args.mode == "monitor":
        _run_monitor(args)
    else:
        _run_verify_fk(args)


if __name__ == "__main__":
    main()
