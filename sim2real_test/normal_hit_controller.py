"""Test Engineering 7 (Stage 11_0 & Stage 11A..11I): Complete Achievable Normal Badminton Hitting
Motion Feasibility Suite (`eth_normal_hit` `champion_physx_v2`, `21.470 kg` calibrated platform).

Zero training (`training_performed = False`), 100% pure-NumPy 100 Hz execution (ZERO PyTorch on laptop,
`< 0.5 ms/tick`), enabling safe real-robot AND PhysX Sim-to-Real feasibility testing of EVERY hitting
motion achievable by our latest PhysX v2 normal-hit champion (`policy_numpy_champion_physx_v2.npz`,
16 kHz `96.88%` legal return, 1 kHz `82.01%` S1 / `82.10%` 6-shot rally, `0.0%` BMS violations):

  - `stage11_0_standby`                : 站立待机与 21.47 kg 静站力矩/BMS 体检基准
  - `stage11a_mid_center_clear`        : 中位正手高远回中 (`z = 1.08 m -> deep_center`)
  - `stage11b_low_lift`                : 低球屈膝挑后场 (`z = 0.82 m -> deep_center`)
  - `stage11c_high_clear`              : 高球重叠带伸腿仰拍高击 (`z = 1.40 m -> deep_center`)
  - `stage11d_forehand_left_crosscourt`: 左侧移正手斜线回左后场 (`Δy = +0.42 m -> deep_left`)
  - `stage11e_backhand_right_crosscourt`:右侧移反手斜线回右后场 (`Δy = -0.42 m -> deep_right`)
  - `stage11f_front_net_drop`          : 上网前移缓冲搓放网前小球 (`Δx = +0.55 m -> front_drop`)
  - `stage11g_backcourt_retreat_clear` : 后撤步底线深球回击 (`Δx = -0.38 m -> deep_center`)
  - `stage11h_wide_lunge_left_right`   : 宽幅左右双侧跨步大变线救球（2 拍连击）
  - `stage11i_rally_4shot_medley`      : 全场 4 拍连续拉锯综合检验（中位→网前→左斜→高球）

Supports BOTH:
  1. Pure Onboard Mode (ZERO mocap required: Go2 IMU + 12 leg encoders + foot force + `RobustOnboardLegOdometry`
     + exact pure-NumPy calibrated `Go2_Piper_measured_calibrated` FK + deterministic RK4 virtual shuttle feeder);
  2. Live Mocap / External UDP Target Mode (`mocap_state` or `--mode intercept`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .advanced_jump_smash_controller import Go2BMS69SoCGuardNumpy
from .hardware_contract import (
    CONTROL_DT_S,
    PIPER_REAL_VEL_LIMIT_RAD_S,
    RealRobotCommandPacket,
    build_hardware_packet,
    quad_legs_to_go2_sdk,
)
from .safe_motion_controller import DEFAULT_QUAD_LIMITS_18X2, DEFAULT_QUAD_Q18_RAD
from .small_area_walk_controller import (
    RobustOnboardLegOdometry,
    go2_leg_fk_and_jac,
    rotmat_from_gravity_and_yaw,
)

DEFAULT_NORMAL_HIT_NPZ_PATH = (
    Path(__file__).resolve().parent / "weights" / "eth_normal_hit_champion_physx_v2.npz"
)
DEFAULT_CALIBRATED_USD_PATH = Path(
    "/home/autodrive/LZQW/experiments/eth_normal_hit/assets/Go2_Piper_measured_calibrated.usda"
)

GRAVITY_Z = -9.81
QUADSMASH_DRAG_K = 0.025442307692307694
SHUTTLE_RESTITUTION = 0.584
SHUTTLE_TANGENTIAL_RETENTION = 0.730
COURT_HOME_XY = (-0.50, 0.00)
NOMINAL_BASE_Z_M = 0.315

# Exact `badminton_ready_arm_rad` embedded in `eth_normal_hit_champion_physx_v2.npz`
BADMINTON_READY_ARM_RAD = (0.078686, 1.201023, -2.585356, -0.15647, -1.056915, 0.13533)
BADMINTON_READY_ARM_DEG = tuple(round(math.degrees(x), 4) for x in BADMINTON_READY_ARM_RAD)

# Opponent tactical landing zones (aligned strictly with `eth_normal_hit/shuttle_perception.py`)
TACTICAL_ZONES: dict[int, dict[str, Any]] = {
    0: {"name": "deep_left", "center": (5.20, 1.22), "x_range": (4.10, 6.30), "y_range": (0.65, 1.80)},
    1: {"name": "deep_center", "center": (5.30, 0.00), "x_range": (4.20, 6.40), "y_range": (-0.65, 0.65)},
    2: {"name": "deep_right", "center": (5.20, -1.22), "x_range": (4.10, 6.30), "y_range": (-1.80, -0.65)},
    3: {"name": "front_drop", "center": (2.88, 0.00), "x_range": (2.40, 3.35), "y_range": (-1.35, 1.35)},
}

from .calibrated_kinematics import (
    CALIBRATED_ARM_CHAIN as _CALIBRATED_ARM_CHAIN,
    JointCalibrationProfile,
    calibrated_arm_fk_and_jacobian_body,
    calibrated_arm_fk_world,
    retarget_nominal_arm_to_calibrated,
)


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


def _quat_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = float(q[0])
    xyz = q[1:4]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def _quat_inv_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qi = np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)
    return _quat_rot(qi, v)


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
    return q / max(1e-12, float(np.linalg.norm(q)))


def calibrated_piper_racket_fk_body(
    q_arm_6: np.ndarray,
    *,
    calib: JointCalibrationProfile | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy FK of `Go2_Piper_measured_calibrated.usda` (with optional joint calibration).

    Delegates directly to `sim2real_test.calibrated_kinematics.calibrated_arm_fk_and_jacobian_body`
    so normal-hit, intercept-planner, and obs-packer share ONE single kinematics source of truth.
    """
    p_b, n_b, _R_b, _jv, _jw = calibrated_arm_fk_and_jacobian_body(q_arm_6, calib=calib)
    return p_b, n_b


def calibrated_piper_racket_fk_world(
    q_arm_6: np.ndarray,
    base_pos_w: np.ndarray,
    base_quat_wxyz: np.ndarray,
    *,
    calib: JointCalibrationProfile | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world/court-frame racket sweet-spot position and unit face normal."""
    p_w, n_w, _R_w = calibrated_arm_fk_world(q_arm_6, base_pos_w, base_quat_wxyz, calib=calib)
    return p_w, n_w


def shuttle_rk4_step_np(p: np.ndarray, v: np.ndarray, dt: float, drag_k: float = QUADSMASH_DRAG_K) -> tuple[np.ndarray, np.ndarray]:
    """Single RK4 integration step for shuttlecock quadratic drag dynamics (supports +/- dt)."""
    g = np.array([0.0, 0.0, GRAVITY_Z], dtype=np.float64)

    def _acc(vel: np.ndarray) -> np.ndarray:
        return g - float(drag_k) * float(np.linalg.norm(vel)) * vel

    a1 = _acc(v)
    v2 = v + 0.5 * dt * a1
    a2 = _acc(v2)
    v3 = v + 0.5 * dt * a2
    a3 = _acc(v3)
    v4 = v + dt * a3
    a4 = _acc(v4)
    p_next = p + (dt / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
    v_next = v + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
    return p_next, v_next


def compute_outgoing_velocity_np(
    v_in: np.ndarray,
    racket_normal: np.ndarray,
    racket_vel: np.ndarray,
    *,
    restitution: float = SHUTTLE_RESTITUTION,
    tangential_retention: float = SHUTTLE_TANGENTIAL_RETENTION,
) -> np.ndarray:
    n = np.asarray(racket_normal, dtype=np.float64).reshape(3)
    n = n / max(1e-8, float(np.linalg.norm(n)))
    v_rel = np.asarray(v_in, dtype=np.float64).reshape(3) - np.asarray(racket_vel, dtype=np.float64).reshape(3)
    v_rel_n = float(np.dot(v_rel, n)) * n
    a_t = float(tangential_retention)
    return np.asarray(racket_vel, dtype=np.float64).reshape(3) + a_t * v_rel - (a_t + float(restitution)) * v_rel_n


def rollout_shuttle_flight_rk4_np(
    p0: np.ndarray,
    v0: np.ndarray,
    *,
    drag_k: float = QUADSMASH_DRAG_K,
    net_x_m: float = 1.50,
    net_top_z_m: float = 1.524,
    opp_x_max_m: float = 8.20,
    opp_y_half_m: float = 2.59,
    dt: float = 0.015,
    n_steps: int = 200,
) -> dict[str, Any]:
    """Pure-NumPy RK4 ballistic flight audit checking net clearance and opponent singles bounds."""
    p = np.asarray(p0, dtype=np.float64).reshape(3).copy()
    v = np.asarray(v0, dtype=np.float64).reshape(3).copy()
    crossed = False
    net_z = -10.0
    landed = False
    land_xy = p[:2].copy()

    for _ in range(int(n_steps)):
        p_prev = p.copy()
        p, v = shuttle_rk4_step_np(p, v, dt, drag_k=drag_k)
        if (not crossed) and (not landed) and p_prev[0] <= net_x_m < p[0]:
            frac = max(0.0, min(1.0, (net_x_m - p_prev[0]) / max(1e-6, p[0] - p_prev[0])))
            net_z = float(p_prev[2] + frac * (p[2] - p_prev[2]))
            crossed = True
        if p[2] <= 0.0:
            frac = max(0.0, min(1.0, p_prev[2] / max(1e-6, p_prev[2] - p[2])))
            land_xy = p_prev[:2] + frac * (p[:2] - p_prev[:2])
            landed = True
            break

    cleared = bool(crossed and (net_z > float(net_top_z_m)))
    in_bounds = bool(
        landed
        and (float(net_x_m) < float(land_xy[0]) <= float(opp_x_max_m))
        and (abs(float(land_xy[1])) <= float(opp_y_half_m))
    )
    legal = bool(cleared and in_bounds)
    zone_id = -1
    if legal:
        if float(land_xy[0]) < 3.45:
            zone_id = 3  # front_drop
        elif float(land_xy[1]) > 0.65:
            zone_id = 0  # deep_left
        elif float(land_xy[1]) < -0.65:
            zone_id = 2  # deep_right
        else:
            zone_id = 1  # deep_center
    return {
        "land_xy": [round(float(land_xy[0]), 3), round(float(land_xy[1]), 3)],
        "net_z_m": round(float(net_z), 3),
        "cleared_net": cleared,
        "in_bounds": in_bounds,
        "legal_return": legal,
        "zone_id": int(zone_id),
        "zone_name": TACTICAL_ZONES[zone_id]["name"] if zone_id in TACTICAL_ZONES else "fault",
    }


def solve_ballistic_return_command_np(
    p_hit: np.ndarray,
    v_in: np.ndarray,
    aim_xy: tuple[float, float],
    *,
    net_x_m: float = 1.50,
    net_clearance_z_m: float = 1.824,
    drag_k: float = QUADSMASH_DRAG_K,
    restitution: float = SHUTTLE_RESTITUTION,
    tangential_retention: float = SHUTTLE_TANGENTIAL_RETENTION,
    speed_bounds: tuple[float, float] = (-1.2, 6.2),
    elev_deg_bounds: tuple[float, float] = (6.0, 62.0),
    yaw_deg_bounds: tuple[float, float] = (-42.0, 42.0),
    shooting_iters: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy port of `eth_normal_hit.shuttle_perception.solve_ballistic_return_command`."""
    ph = np.asarray(p_hit, dtype=np.float64).reshape(3)
    vi = np.asarray(v_in, dtype=np.float64).reshape(3)
    ax, ay = float(aim_xy[0]), float(aim_xy[1])

    dx = max(1.0, ax - ph[0])
    dy = ay - ph[1]
    z0 = float(ph[2])
    is_drop = ax < 3.45

    net_clear = max(2.10, net_clearance_z_m + 0.28) if is_drop else max(2.55, net_clearance_z_m + 0.73)
    z_apex = max(z0 + (0.35 if is_drop else 0.50), net_clear + (0.18 if is_drop else 0.35))
    t_flight = max(
        0.45,
        min(2.00, math.sqrt(2.0 * max(0.12, z_apex - z0) / 9.81) + math.sqrt(2.0 * max(0.50, z_apex) / 9.81)),
    )
    v_des = np.array([dx / t_flight, dy / t_flight, (-z0 + 0.5 * 9.81 * t_flight * t_flight) / t_flight], dtype=np.float64)

    for _ in range(max(1, int(shooting_iters))):
        fl = rollout_shuttle_flight_rk4_np(ph, v_des, drag_k=drag_k, net_x_m=net_x_m, dt=0.035, n_steps=80)
        nz = float(fl["net_z_m"])
        lxy = fl["land_xy"]
        crossed = nz > -5.0
        act_dx = max(0.5, float(lxy[0]) - ph[0])
        sx = max(0.65, min(1.45, dx / act_dx))
        v_des[0] *= 0.15 + 0.85 * sx
        act_dy = float(lxy[1]) - ph[1]
        v_des[1] += 0.80 * (dy - act_dy) / max(0.45, t_flight)
        if (not crossed) or (nz < net_clear):
            v_des[2] += max(0.05, min(1.5, net_clear - max(0.0, nz))) * 1.4
        elif crossed and nz > net_clear + 0.35:
            v_des[2] = max(1.8, v_des[2] - 0.30)

    a_t = float(tangential_retention)
    delta_v = v_des - a_t * vi
    n_raw = delta_v / max(1e-6, float(np.linalg.norm(delta_v)))

    yaw = max(math.radians(min(yaw_deg_bounds[0], -42.0)), min(math.radians(max(yaw_deg_bounds[1], 42.0)), math.atan2(n_raw[1], max(1e-4, n_raw[0]))))
    horiz = math.hypot(max(1e-4, n_raw[0]), n_raw[1])
    elev = max(math.radians(min(elev_deg_bounds[0], 6.0)), min(math.radians(max(elev_deg_bounds[1], 62.0)), math.atan2(n_raw[2], horiz)))

    n_cmd = np.array([math.cos(elev) * math.cos(yaw), math.cos(elev) * math.sin(yaw), math.sin(elev)], dtype=np.float64)
    n_cmd = n_cmd / max(1e-8, float(np.linalg.norm(n_cmd)))

    dv_n = float(np.dot(v_des - a_t * vi, n_cmd))
    vin_n = float(np.dot(vi, n_cmd))
    spd_lo = min(float(speed_bounds[0]), -1.2) if is_drop else min(float(speed_bounds[0]), 0.2)
    spd_hi = float(speed_bounds[1])
    raw_spd = (dv_n + (a_t + float(restitution)) * vin_n) / (1.0 + float(restitution))
    v_rkt_spd = max(spd_lo, min(spd_hi, raw_spd))
    v_cmd = v_rkt_spd * n_cmd
    return n_cmd, v_cmd


def build_incoming_virtual_shuttle_np(
    p_hit: np.ndarray,
    v_in: np.ndarray,
    *,
    flight_dur_s: float = 1.15,
    dt_s: float = CONTROL_DT_S,
    drag_k: float = QUADSMASH_DRAG_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate backward in RK4 from `(p_hit, v_in)` so index `N` arrives at exact `(p_hit, v_in)`."""
    n_steps = max(10, int(round(flight_dur_s / dt_s)))
    p_rev = np.zeros((n_steps + 1, 3), dtype=np.float64)
    v_rev = np.zeros((n_steps + 1, 3), dtype=np.float64)
    p = np.asarray(p_hit, dtype=np.float64).reshape(3).copy()
    v = np.asarray(v_in, dtype=np.float64).reshape(3).copy()
    p_rev[0] = p
    v_rev[0] = v
    for k in range(1, n_steps + 1):
        # Clamp backward velocity magnitude to avoid aerodynamic blowup on very long flights
        if float(np.linalg.norm(v)) > 26.0:
            v = v * (26.0 / float(np.linalg.norm(v)))
        p, v = shuttle_rk4_step_np(p, v, -dt_s, drag_k=drag_k)
        p_rev[k] = p
        v_rev[k] = v
    return p_rev[::-1].copy(), v_rev[::-1].copy()


class NumpyEthNormalHitPolicy:
    """Self-contained pure-NumPy 100 Hz inference engine for `eth-normal-hit-mocap-numpy-v2`."""

    def __init__(self, npz_path: Path):
        self.path = Path(npz_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Frozen eth_normal_hit champion npz not found: {self.path}")
        d = np.load(self.path, allow_pickle=False)
        self.schema = str(d["schema"])
        self.obs_dim = int(d["obs_dim"])
        self.act_dim = int(d["act_dim"])
        self.activation = str(d["activation"]).lower()
        self.decoupled_leg_arm_heads = bool(int(d["decoupled_leg_arm_heads"]))
        self.use_tanh_action_bound = bool(int(d["use_tanh_action_bound"]))
        self.leg_action_scale_rad = float(d["leg_action_scale_rad"])
        self.arm_action_scale_rad = float(d["arm_action_scale_rad"])
        self.action_clip = float(d["action_clip"])
        self.control_dt_s = float(d["control_dt_s"])
        self.default_q18 = d["default_q18"].astype(np.float32)
        self.obs_mean = d["obs_mean"].astype(np.float32)
        self.obs_inv_std = (1.0 / (np.sqrt(d["obs_var"].astype(np.float32)) + 1e-3)).astype(np.float32)
        self.obs_clip = float(d["obs_clip"])
        self.source_sha256 = str(d["source_sha256"]) if "source_sha256" in d else ""
        self.npz_sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()

        self.trunk_blocks = self._load_blocks(d, "trunk")
        if self.decoupled_leg_arm_heads:
            self.leg_blocks = self._load_blocks(d, "leg")
            self.arm_blocks = self._load_blocks(d, "arm")
            self.mean_w = None
            self.mean_b = None
        else:
            self.leg_blocks = None
            self.arm_blocks = None
            self.mean_w = d["mean_w0"].astype(np.float32)
            self.mean_b = d["mean_b0"].astype(np.float32)

    @staticmethod
    def _load_blocks(d: Any, prefix: str) -> list[dict[str, Any]]:
        n = int(d[f"{prefix}_num_layers"])
        blocks = []
        for i in range(n):
            b: dict[str, Any] = {
                "w": d[f"{prefix}_w{i}"].astype(np.float32),
                "b": d[f"{prefix}_b{i}"].astype(np.float32),
                "has_ln": bool(int(d[f"{prefix}_has_ln{i}"])),
            }
            if b["has_ln"]:
                b["ln_w"] = d[f"{prefix}_ln_w{i}"].astype(np.float32)
                b["ln_b"] = d[f"{prefix}_ln_b{i}"].astype(np.float32)
                b["ln_eps"] = float(d[f"{prefix}_ln_eps{i}"])
            blocks.append(b)
        return blocks

    def _act_fn(self, x: np.ndarray) -> np.ndarray:
        if self.activation == "elu":
            return np.where(x > 0.0, x, np.expm1(np.clip(x, -40.0, 0.0)))
        if self.activation == "relu":
            return np.maximum(x, 0.0)
        if self.activation == "tanh":
            return np.tanh(x)
        if self.activation == "silu":
            return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
        raise ValueError(f"Unsupported activation {self.activation!r}")

    def _run_blocks(self, x: np.ndarray, blocks: list[dict[str, Any]], activate_last: bool) -> np.ndarray:
        h = x
        for i, blk in enumerate(blocks):
            h = h @ blk["w"].T + blk["b"]
            if blk["has_ln"]:
                mu = h.mean(axis=-1, keepdims=True)
                var = ((h - mu) ** 2).mean(axis=-1, keepdims=True)
                h = (h - mu) / np.sqrt(var + blk["ln_eps"]) * blk["ln_w"] + blk["ln_b"]
            if activate_last or i < len(blocks) - 1:
                h = self._act_fn(h)
        return h

    def act(self, actor_obs_104: np.ndarray) -> np.ndarray:
        arr = np.asarray(actor_obs_104, dtype=np.float32)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[None, :]
        h = np.clip((arr - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)
        h = self._run_blocks(h, self.trunk_blocks, activate_last=True)
        if self.decoupled_leg_arm_heads:
            assert self.leg_blocks is not None and self.arm_blocks is not None
            raw = np.concatenate(
                (self._run_blocks(h, self.leg_blocks, False), self._run_blocks(h, self.arm_blocks, False)),
                axis=-1,
            )
        else:
            assert self.mean_w is not None and self.mean_b is not None
            raw = h @ self.mean_w.T + self.mean_b
        out = np.tanh(raw) if self.use_tanh_action_bound else raw
        return out[0] if squeeze else out


@dataclass(frozen=True)
class NormalHitShotSpec:
    """One virtual/scheduled incoming badminton shot for motion feasibility testing."""

    shot_label: str
    t_hit_s: float
    hit_pos_court_m: tuple[float, float, float]
    v_incoming_court_mps: tuple[float, float, float]
    tactical_zone_id: int  # 0=deep_left, 1=deep_center, 2=deep_right, 3=front_drop
    flight_dur_s: float = 1.15
    lock_delay_s: float = 0.08
    followthrough_s: float = 0.45


@dataclass(frozen=True)
class NormalHitStageConfig:
    """Configuration for a Test Engineering 7 (`Stage 11`) normal badminton hitting motion stage."""

    stage_name: str
    label_zh: str
    motion_category: str
    description: str
    shots: tuple[NormalHitShotSpec, ...]
    default_duration_s: float = 4.5
    home_xy_m: tuple[float, float] = COURT_HOME_XY
    # Runner compatibility flags (strictly non-jumping standing/footwork hitting!)
    enable_jump: bool = False
    enable_swing: bool = True
    leg_kp: float = 38.0
    leg_kd: float = 1.45  # Champion `settle_kp38_kd145` PD regime (84.89% legal / 0.0% fall!)
    walk_leg_kp: float = 38.0  # Signals dynamic stepping to runner safety guard (75 deg step tolerance, 35 deg strict tilt)
    stand_leg_kp: float = 38.0
    stand_leg_kd: float = 1.45
    bms_taper_floor_kp: float = 28.0
    entry_blend_s: float = 0.25
    joint_limit_margin_rad: float = 0.06
    # Strictly inside real PiPER S-V1.9-0 datasheet velocity limits: J1-J3 <= 3.14 rad/s, J4-J6 <= 3.92 rad/s!
    arm_ready_deg: tuple[float, ...] = BADMINTON_READY_ARM_DEG
    arm_max_speed_rad_s: float = 3.10
    arm_wrist_max_speed_rad_s: float = 3.85
    piper_swing_speed_pct: int = 100
    arm_lead_s: float = 0.0  # Optional countdown advance for real-robot PiPER servo lag testing
    stand_hold_only: bool = False  # True for Rung-0 calm stance + gentle wrist check (zero mat drift)
    # Compatibility timing fields (unused since enable_jump=False)
    airborne_guard_window_s: float = 0.0
    dynamic_jump_window_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_normal_hit_stages() -> dict[str, NormalHitStageConfig]:
    """Return ALL 10 achievable normal badminton hitting motions of `champion_physx_v2`."""
    hx, hy = COURT_HOME_XY  # (-0.50, 0.00)
    return {
        "stage11_0_standby": NormalHitStageConfig(
            stage_name="stage11_0_standby",
            label_zh="阶段11-0：普通击球站立待机体检 (21.47kg 静站力矩/倾角/BMS基准)",
            motion_category="standby",
            description=(
                "Test Engineering 7 Rung 0 (mandatory first real-robot check): calm standing hold at "
                "Kp=38, Kd=1.45, tau_ff=0 with badminton_ready_arm_rad + gentle ±6 deg wrist check "
                "(zero mat drift) to verify 21.47 kg static torque, BMS headroom, and PiPER 0xAD link."
            ),
            shots=(),
            default_duration_s=4.0,
            stand_hold_only=True,
            arm_max_speed_rad_s=1.5,
            arm_wrist_max_speed_rad_s=1.5,
        ),
        "stage11a_mid_center_clear": NormalHitStageConfig(
            stage_name="stage11a_mid_center_clear",
            label_zh="阶段11A：中位正手高远回中 (z=1.08m → deep_center)",
            motion_category="core_mid_center",
            description=(
                "Core standing sweet-spot forehand clear/drive at z=1.08 m directly ahead of home stance, "
                "aiming deep_center (5.30, 0.00). Minimal footwork; highest confidence first live swing."
            ),
            shots=(
                NormalHitShotSpec(
                    shot_label="mid_center_clear",
                    t_hit_s=2.00,
                    hit_pos_court_m=(hx + 0.26, hy + 0.00, 1.08),
                    v_incoming_court_mps=(-6.2, 0.0, -5.5),
                    tactical_zone_id=1,
                ),
            ),
            default_duration_s=4.2,
        ),
        "stage11b_low_lift": NormalHitStageConfig(
            stage_name="stage11b_low_lift",
            label_zh="阶段11B：低球屈膝挑后场 (z=0.82m → deep_center)",
            motion_category="low_lift",
            description=(
                "Low-ball defensive underhand lift at z=0.82 m (bottom of [0.78, 1.30] m core band): "
                "tests coordinated 4-leg squat drop + upward steep-normal scoop without knee/body contact."
            ),
            shots=(
                NormalHitShotSpec(
                    shot_label="low_defensive_lift",
                    t_hit_s=2.00,
                    hit_pos_court_m=(hx + 0.28, hy + 0.05, 0.82),
                    v_incoming_court_mps=(-6.0, -0.2, -5.8),
                    tactical_zone_id=1,
                ),
            ),
            default_duration_s=4.2,
        ),
        "stage11c_high_clear": NormalHitStageConfig(
            stage_name="stage11c_high_clear",
            label_zh="阶段11C：高球重叠带原地伸腿高击 (z=1.40m → deep_center)",
            motion_category="high_overlap",
            description=(
                "High-overlap band non-jumping overhead clear at z=1.40 m (inside [1.30, 1.48] m jump-smash "
                "handover band): tests full-leg standing boost + high overhead arm extension with 0% jump."
            ),
            shots=(
                NormalHitShotSpec(
                    shot_label="high_standing_clear",
                    t_hit_s=2.00,
                    hit_pos_court_m=(hx + 0.22, hy + 0.00, 1.40),
                    v_incoming_court_mps=(-6.1, 0.0, -5.2),
                    tactical_zone_id=1,
                ),
            ),
            default_duration_s=4.2,
        ),
        "stage11d_forehand_left_crosscourt": NormalHitStageConfig(
            stage_name="stage11d_forehand_left_crosscourt",
            label_zh="阶段11D：左侧移正手大斜线回左后场 (Δy=+0.42m → deep_left)",
            motion_category="lateral_left_deep_left",
            description=(
                "Left lateral approach (+0.42 m in +Y) with positive-yaw forehand return aiming deep_left "
                "(5.20, +1.22). Tests lateral footwork stability, roll balance, and left-wing reach."
            ),
            shots=(
                NormalHitShotSpec(
                    shot_label="left_wing_deep_left",
                    t_hit_s=2.20,
                    hit_pos_court_m=(hx + 0.22, hy + 0.42, 1.08),
                    v_incoming_court_mps=(-6.2, 0.4, -5.5),
                    tactical_zone_id=0,
                ),
            ),
            default_duration_s=4.5,
        ),
        "stage11e_backhand_right_crosscourt": NormalHitStageConfig(
            stage_name="stage11e_backhand_right_crosscourt",
            label_zh="阶段11E：右侧移反手大斜线回右后场 (Δy=-0.42m → deep_right)",
            motion_category="lateral_right_deep_right",
            description=(
                "Right lateral approach (-0.42 m in -Y) with negative-yaw backhand/right-wing return aiming "
                "deep_right (5.20, -1.22). Tests right sidestep, wrist articulation, and roll damping."
            ),
            shots=(
                NormalHitShotSpec(
                    shot_label="right_wing_deep_right",
                    t_hit_s=2.20,
                    hit_pos_court_m=(hx + 0.22, hy - 0.42, 1.08),
                    v_incoming_court_mps=(-6.2, -0.4, -5.5),
                    tactical_zone_id=2,
                ),
            ),
            default_duration_s=4.5,
        ),
        "stage11f_front_net_drop": NormalHitStageConfig(
            stage_name="stage11f_front_net_drop",
            label_zh="阶段11F：上网前移缓冲搓放网前小球 (Δx=+0.55m → front_drop)",
            motion_category="front_net_drop",
            description=(
                "Forward net approach (+0.55 m toward net while staying strictly behind x<=1.08 m net line) "
                "with soft-cushioning net drop aiming front_drop (2.88, 0.00). Tests braking & touch control."
            ),
            shots=(
                NormalHitShotSpec(
                    shot_label="front_net_drop",
                    t_hit_s=2.20,
                    hit_pos_court_m=(hx + 0.55, hy + 0.00, 1.15),
                    v_incoming_court_mps=(-5.8, 0.0, -5.6),
                    tactical_zone_id=3,
                ),
            ),
            default_duration_s=4.5,
        ),
        "stage11g_backcourt_retreat_clear": NormalHitStageConfig(
            stage_name="stage11g_backcourt_retreat_clear",
            label_zh="阶段11G：后撤步底线深球回击 (Δx=-0.38m → deep_center)",
            motion_category="backcourt_retreat",
            description=(
                "Backward retreat step (-0.38 m in -X) to handle deep baseline shuttle at z=1.12 m, aiming "
                "deep_center (5.30, 0.00). Tests backward gait stability under rear-weighted 21.47 kg load."
            ),
            shots=(
                NormalHitShotSpec(
                    shot_label="backcourt_retreat_clear",
                    t_hit_s=2.20,
                    hit_pos_court_m=(hx - 0.38, hy + 0.08, 1.12),
                    v_incoming_court_mps=(-6.4, 0.1, -5.4),
                    tactical_zone_id=1,
                ),
            ),
            default_duration_s=4.5,
        ),
        "stage11h_wide_lunge_left_right": NormalHitStageConfig(
            stage_name="stage11h_wide_lunge_left_right",
            label_zh="阶段11H：宽幅双侧跨步大变线救球 (左+0.65m斜右 → 右-0.55m斜左)",
            motion_category="wide_lateral_2shot",
            description=(
                "Two-shot wide lateral agility & cross-court direction reversal inside a 2.2 m lab mat: "
                "Shot 1 lunges left (+0.65 m) returning cross-court deep_right; Shot 2 recovers right (-0.55 m) "
                "returning cross-court deep_left."
            ),
            shots=(
                NormalHitShotSpec(
                    shot_label="wide_left_to_deep_right",
                    t_hit_s=2.20,
                    hit_pos_court_m=(hx + 0.20, hy + 0.65, 1.02),
                    v_incoming_court_mps=(-6.1, 0.5, -5.6),
                    tactical_zone_id=2,
                ),
                NormalHitShotSpec(
                    shot_label="wide_right_to_deep_left",
                    t_hit_s=4.80,
                    hit_pos_court_m=(hx + 0.18, hy - 0.55, 1.06),
                    v_incoming_court_mps=(-6.1, -0.5, -5.5),
                    tactical_zone_id=0,
                ),
            ),
            default_duration_s=7.0,
        ),
        "stage11i_rally_4shot_medley": NormalHitStageConfig(
            stage_name="stage11i_rally_4shot_medley",
            label_zh="阶段11I：全场 4 拍连续拉锯综合检验 (中位→网前→左斜→高球)",
            motion_category="multi_shot_rally",
            description=(
                "Complete 4-shot continuous rally medley spanning all 4 tactical zones & height bands inside "
                "a 1.8 m x 1.8 m lab mat: (1) mid_center -> (2) front_drop -> (3) left_wing deep_left -> "
                "(4) high overlap clear deep_center."
            ),
            shots=(
                NormalHitShotSpec(
                    shot_label="rally1_mid_center",
                    t_hit_s=2.00,
                    hit_pos_court_m=(hx + 0.24, hy + 0.00, 1.08),
                    v_incoming_court_mps=(-6.2, 0.0, -5.5),
                    tactical_zone_id=1,
                ),
                NormalHitShotSpec(
                    shot_label="rally2_front_drop",
                    t_hit_s=4.30,
                    hit_pos_court_m=(hx + 0.52, hy - 0.15, 1.14),
                    v_incoming_court_mps=(-5.8, -0.2, -5.6),
                    tactical_zone_id=3,
                ),
                NormalHitShotSpec(
                    shot_label="rally3_left_deep",
                    t_hit_s=6.60,
                    hit_pos_court_m=(hx + 0.12, hy + 0.42, 1.04),
                    v_incoming_court_mps=(-6.2, 0.3, -5.5),
                    tactical_zone_id=0,
                ),
                NormalHitShotSpec(
                    shot_label="rally4_high_clear",
                    t_hit_s=8.90,
                    hit_pos_court_m=(hx + 0.18, hy - 0.05, 1.38),
                    v_incoming_court_mps=(-6.1, 0.0, -5.2),
                    tactical_zone_id=1,
                ),
            ),
            default_duration_s=10.8,
        ),
    }


def _smoothstep(x: float) -> float:
    u = max(0.0, min(1.0, float(x)))
    return u * u * (3.0 - 2.0 * u)


class NormalHitPolicyController:
    """Pure-NumPy 100 Hz real-robot controller executing frozen `champion_physx_v2` on Stage 11 motions."""

    accepts_foot_force_4: bool = True

    def __init__(
        self,
        cfg: NormalHitStageConfig | None = None,
        *,
        weights_path: Path | None = None,
        limits_18x2: np.ndarray | None = None,
        start_from_ready_arm: bool = True,
        arm_lead_s: float | None = None,
        joint_calib: JointCalibrationProfile | None = None,
    ):
        self.cfg = cfg or get_normal_hit_stages()["stage11a_mid_center_clear"]
        self.stage = self.cfg
        self.start_from_ready_arm = bool(start_from_ready_arm)
        self.arm_lead_s = float(self.cfg.arm_lead_s if arm_lead_s is None else arm_lead_s)
        self.joint_calib: JointCalibrationProfile | None = joint_calib

        w_path = DEFAULT_NORMAL_HIT_NPZ_PATH if weights_path is None else Path(weights_path)
        self.policy = NumpyEthNormalHitPolicy(w_path)
        self._default_q18 = self.policy.default_q18.astype(np.float64).copy()
        self._limits_18 = (
            DEFAULT_QUAD_LIMITS_18X2.copy()
            if limits_18x2 is None
            else np.asarray(limits_18x2, dtype=np.float64).reshape(18, 2).copy()
        )
        m = float(self.cfg.joint_limit_margin_rad)
        self._leg_lo = self._limits_18[:12, 0] + m
        self._leg_hi = self._limits_18[:12, 1] - m
        self._arm_lo = self._limits_18[12:, 0] + 0.04
        self._arm_hi = self._limits_18[12:, 1] - 0.04
        self._np_arm_lo = self._arm_lo
        self._np_arm_hi = self._arm_hi
        self._arm_max_step = np.array(
            [float(self.cfg.arm_max_speed_rad_s)] * 3 + [float(self.cfg.arm_wrist_max_speed_rad_s)] * 3,
            dtype=np.float64,
        ) * CONTROL_DT_S

        self.odom = RobustOnboardLegOdometry(dt_s=CONTROL_DT_S)
        self.bms_guard = Go2BMS69SoCGuardNumpy(CONTROL_DT_S)
        self._shots: list[dict[str, Any]] = []
        self._build_shot_table(self.cfg.shots)

        # Compatibility landmarks for runner safety guard (non-jumping!)
        self.t_crouch0_s: float = 1e9
        self.t_takeoff_s: float = 1e9
        self.t_rec_s: float = 0.0

        self.provenance: dict[str, Any] = {
            "schema": "quadsmash-test-eng7-eth-normal-hit-v1",
            "training_performed": False,
            "policy_schema": self.policy.schema,
            "policy_npz_file": str(w_path),
            "policy_npz_sha256": self.policy.npz_sha256,
            "source_pt_sha256": self.policy.source_sha256,
            "stage_name": self.cfg.stage_name,
            "motion_category": self.cfg.motion_category,
            "num_shots": len(self._shots),
            "leg_kp_kd": [float(self.cfg.leg_kp), float(self.cfg.leg_kd)],
            "bms_69soc_guard_enabled": True,
            "arm_lead_s": self.arm_lead_s,
        }
        self._last_kp_12 = np.full(12, float(self.cfg.leg_kp), dtype=np.float64)
        self._last_kd_12 = np.full(12, float(self.cfg.leg_kd), dtype=np.float64)
        self._last_ball_pos = np.zeros(3, dtype=np.float64)
        self._last_ball_vel = np.zeros(3, dtype=np.float64)
        self._last_ball_present = False
        self._last_cmd_pos = np.zeros(3, dtype=np.float64)
        self._last_cmd_normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self._last_cmd_vel = np.zeros(3, dtype=np.float64)
        self._last_t_rem = 0.0
        self._last_target_valid = False
        self.reset()

    def _build_shot_table(self, specs: tuple[NormalHitShotSpec, ...] | list[NormalHitShotSpec]) -> None:
        self._shots = []
        for s in specs:
            p_hit = np.asarray(s.hit_pos_court_m, dtype=np.float64)
            v_in = np.asarray(s.v_incoming_court_mps, dtype=np.float64)
            aim_xy = TACTICAL_ZONES[int(s.tactical_zone_id)]["center"]
            n_cmd, v_cmd = solve_ballistic_return_command_np(p_hit, v_in, aim_xy)
            p_traj, v_traj = build_incoming_virtual_shuttle_np(
                p_hit, v_in, flight_dur_s=float(s.flight_dur_s), dt_s=CONTROL_DT_S
            )
            self._shots.append(
                {
                    "spec": s,
                    "p_hit": p_hit,
                    "v_in": v_in,
                    "aim_xy": aim_xy,
                    "n_cmd": n_cmd,
                    "v_cmd": v_cmd,
                    "p_traj": p_traj,
                    "v_traj": v_traj,
                    "t_launch": float(s.t_hit_s) - float(s.flight_dur_s),
                    "t_lock": float(s.t_hit_s) - float(s.flight_dur_s) + float(s.lock_delay_s),
                    "t_end": float(s.t_hit_s) + float(s.followthrough_s),
                    "eval": None,
                }
            )

    def apply_target_3d(
        self,
        target_xyz: tuple[float, float, float],
        *,
        update_oblique: bool = True,
        tactical_zone_id: int | None = None,
        t_hit_s: float = 2.00,
    ) -> dict[str, Any]:
        """Dynamically configure a single 3D normal-hit strike target (for `--mode intercept`).

        `target_xyz` is interpreted relative to robot start origin `(0, 0, 0)` and mapped into
        court coordinates by adding `home_xy_m = (-0.50, 0.00)`.
        """
        _ = update_oblique
        rx, ry, rz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
        cx = float(np.clip(self.cfg.home_xy_m[0] + rx, -2.05, 0.95))
        cy = float(np.clip(self.cfg.home_xy_m[1] + ry, -1.80, 1.80))
        cz = float(np.clip(rz, 0.78, 1.48))
        if tactical_zone_id is None:
            if cx >= 0.05:
                gid = 3  # front_drop
            elif cy > 0.25:
                gid = 0  # deep_left
            elif cy < -0.25:
                gid = 2  # deep_right
            else:
                gid = 1  # deep_center
        else:
            gid = int(tactical_zone_id)
        spec = NormalHitShotSpec(
            shot_label="intercept_custom",
            t_hit_s=float(t_hit_s),
            hit_pos_court_m=(cx, cy, cz),
            v_incoming_court_mps=(-4.6, 0.0, -3.6),
            tactical_zone_id=gid,
        )
        self._build_shot_table([spec])
        return {
            "feasible": True,
            "target_xyz_w": (round(rx, 3), round(ry, 3), round(rz, 3)),
            "court_hit_xyz": (round(cx, 3), round(cy, 3), round(cz, 3)),
            "tactical_zone_id": gid,
            "tactical_zone_name": TACTICAL_ZONES[gid]["name"],
            "q_hit_deg": list(BADMINTON_READY_ARM_DEG),
            "q_smash_deg": list(BADMINTON_READY_ARM_DEG),
            "position_error_m": 0.0,
        }

    def reset(self) -> None:
        self.odom.reset()
        self.bms_guard.reset()
        self._prev_act18 = np.zeros(18, dtype=np.float32)
        self._prev_q_cmd = self._default_q18.copy()
        self._prev_nom_arm_cmd = self._default_q18[12:].copy()
        self._prev_ee_pos_w: np.ndarray | None = None
        self._ee_vel_filt = np.zeros(3, dtype=np.float64)
        self._last_kp_12 = np.full(12, float(self.cfg.leg_kp), dtype=np.float64)
        self._last_kd_12 = np.full(12, float(self.cfg.leg_kd), dtype=np.float64)
        self._last_ball_pos = np.zeros(3, dtype=np.float64)
        self._last_ball_vel = np.zeros(3, dtype=np.float64)
        self._last_ball_present = False
        self._last_target_valid = False
        self._last_t_rem = 0.0
        for sh in self._shots:
            sh["eval"] = None

    def reset_integrators(self) -> None:
        self.odom.reset()

    def sync_arm_cmd_rad(self, q_arm_6_rad: np.ndarray | list[float]) -> None:
        qa = np.clip(np.asarray(q_arm_6_rad, dtype=np.float64).reshape(6), self._arm_lo, self._arm_hi)
        self._prev_q_cmd[12:] = qa

    def apply_arm_targets_deg(
        self,
        arm_ready_deg: tuple[float, ...] | list[float],
        arm_peak_deg: tuple[float, ...] | list[float] | None = None,
        arm_smash_deg: tuple[float, ...] | list[float] | None = None,
    ) -> None:
        """Compatibility hook for `run_intercept_hardware`; Stage 11 neural RL drives all 6 arm joints end-to-end."""
        _ = (arm_ready_deg, arm_peak_deg, arm_smash_deg)

    def current_leg_gains_12(self, sim_t: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        return self._last_kp_12.copy(), self._last_kd_12.copy()

    def current_leg_gains(self, sim_t: float | None = None) -> tuple[float, float]:
        return float(self._last_kp_12.mean()), float(self._last_kd_12.mean())

    def _active_shot_state(self, sim_t: float) -> tuple[dict[str, Any] | None, np.ndarray, np.ndarray, bool, float, bool]:
        """Return `(shot, ball_p, ball_v, ball_present, time_to_hit_s, target_valid)` at `sim_t`."""
        if (not self._shots) or (sim_t >= float(self.cfg.default_duration_s) - 1e-4):
            return None, np.zeros(3), np.zeros(3), False, 0.0, False

        chosen = None
        for sh in self._shots:
            if sim_t <= sh["t_end"]:
                chosen = sh
                break
        if chosen is None:
            return None, np.zeros(3), np.zeros(3), False, 0.0, False

        spec: NormalHitShotSpec = chosen["spec"]
        t_eff = sim_t + self.arm_lead_s
        t_rem = float(spec.t_hit_s) - t_eff
        target_valid = bool(t_eff >= chosen["t_lock"] and sim_t <= chosen["t_end"])

        ball_present = False
        ball_p = np.zeros(3, dtype=np.float64)
        ball_v = np.zeros(3, dtype=np.float64)
        if chosen["t_launch"] <= t_eff <= float(spec.t_hit_s):
            idx = int(round((t_eff - chosen["t_launch"]) / CONTROL_DT_S))
            idx = max(0, min(len(chosen["p_traj"]) - 1, idx))
            ball_p = chosen["p_traj"][idx].copy()
            ball_v = chosen["v_traj"][idx].copy()
            ball_present = True
        return chosen, ball_p, ball_v, ball_present, t_rem, target_valid

    def in_piper_high_follow_window(self, sim_t: float) -> bool:
        """Enable PiPER `0xAD` High-Follow streaming automatically during active strike windows."""
        if not self._shots:
            return bool(self._last_target_valid and (-0.35 <= float(self._last_t_rem) <= 0.90))
        sh, _, _, _, t_rem, vis = self._active_shot_state(sim_t)
        return bool(sh is not None and vis and (-0.35 <= t_rem <= 0.90))

    def phase_at_time(self, sim_t: float) -> tuple[str, str]:
        if sim_t < float(self.cfg.entry_blend_s):
            return "STAND_READY", "阶段1：普通击球就位待机"
        if not self._shots:
            if not self._last_target_valid:
                return "CALM_STAND", "阶段2：21.47kg 站立稳态体检"
            t_rem_live = float(self._last_t_rem)
            if t_rem_live > 0.25:
                return "APPROACH_PREP", "阶段2：实时动捕步法移位与引拍"
            if t_rem_live >= -0.05:
                return "NORMAL_STRIKE", "阶段3：实时动捕全身协调挥拍击球"
            return "FOLLOW_THROUGH", "阶段4：随挥制动与姿态回正"
        sh, _, _, _, t_rem, vis = self._active_shot_state(sim_t)
        if sh is None or (not vis):
            return "STABLE_RECOVERY", "阶段4：击球后回中稳态保持"
        if t_rem > 0.25:
            return "APPROACH_PREP", f"阶段2：步法移位与引拍 ({sh['spec'].shot_label})"
        if t_rem >= -0.05:
            return "NORMAL_STRIKE", f"阶段3：全身协调挥拍击球 ({sh['spec'].shot_label})"
        return "FOLLOW_THROUGH", "阶段4：随挥制动与姿态回正"

    def virtual_ball_state(self) -> dict[str, Any]:
        """Expose latest virtual shuttlecock & target strike state for telemetry / RTX rendering."""
        return {
            "ball_pos_court": self._last_ball_pos.copy(),
            "ball_vel_court": self._last_ball_vel.copy(),
            "ball_present": bool(self._last_ball_present),
            "cmd_pos_court": self._last_cmd_pos.copy(),
            "cmd_normal_court": self._last_cmd_normal.copy(),
            "cmd_vel_court": self._last_cmd_vel.copy(),
            "time_to_hit_s": float(self._last_t_rem),
            "target_valid": bool(self._last_target_valid),
        }

    def shot_evaluations(self) -> list[dict[str, Any]]:
        out = []
        for sh in self._shots:
            if sh["eval"] is not None:
                out.append(dict(sh["eval"]))
        return out

    def step_numpy(
        self,
        obs_794: np.ndarray,
        sim_t: float,
        *,
        dt_s: float = CONTROL_DT_S,
        tau_est_12: np.ndarray | list[float] | None = None,
        foot_force_4: np.ndarray | list[float] | None = None,
        mocap_state: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute 18-DoF absolute joint targets via frozen `champion_physx_v2` 104D pure-NumPy actor."""
        obs = np.asarray(obs_794, dtype=np.float64).reshape(-1)
        if tau_est_12 is not None:
            self.bms_guard.update(tau_est_12)

        gyro_b = obs[3:6].copy()
        grav_b = obs[6:9].copy()
        q18_meas = obs[9:27] + DEFAULT_QUAD_Q18_RAD
        dq18_meas = obs[27:45].copy()

        # Reorder Go2 SDK foot_force [FR, FL, RR, RL] -> QuadSmash [FL, FR, RL, RR]
        ff_quad: np.ndarray | None = None
        if foot_force_4 is not None:
            ff_arr = np.asarray(foot_force_4, dtype=np.float64).reshape(-1)
            if ff_arr.size >= 4:
                ff_quad = np.array([ff_arr[1], ff_arr[0], ff_arr[3], ff_arr[2]], dtype=np.float64)

        # Estimate base pose & velocity (either mocap_state when provided, or 100% pure onboard odometry!)
        v_odom_b, odom_xy, odom_yaw = self.odom.update(
            q18_meas[:12], dq18_meas[:12], gyro_b, grav_b, foot_force_4=ff_quad
        )
        if mocap_state is not None:
            base_pos_court = np.asarray(mocap_state["base_pos_court"], dtype=np.float64).reshape(3)
            base_quat_wxyz = np.asarray(mocap_state["base_quat_wxyz"], dtype=np.float64).reshape(4)
            base_lin_vel_w = np.asarray(mocap_state["base_lin_vel_w"], dtype=np.float64).reshape(3)
            v_b = _quat_inv_rot(base_quat_wxyz, base_lin_vel_w)
            fwd_w = _quat_rot(base_quat_wxyz, np.array([1.0, 0.0, 0.0], dtype=np.float64))
            h_xy = fwd_w[:2] / max(1e-6, float(np.linalg.norm(fwd_w[:2])))
            if "ee_pos_court" in mocap_state and "ee_normal_court" in mocap_state and "ee_vel_court" in mocap_state:
                ee_pos_court = np.asarray(mocap_state["ee_pos_court"], dtype=np.float64).reshape(3)
                ee_normal_court = np.asarray(mocap_state["ee_normal_court"], dtype=np.float64).reshape(3)
                ee_vel_court = np.asarray(mocap_state["ee_vel_court"], dtype=np.float64).reshape(3)
            else:
                ee_pos_court, ee_normal_court = calibrated_piper_racket_fk_world(
                    q18_meas[12:18], base_pos_court, base_quat_wxyz, calib=self.joint_calib
                )
                ee_vel_court = (
                    (ee_pos_court - self._prev_ee_pos_w) / max(dt_s, 1e-4)
                    if self._prev_ee_pos_w is not None
                    else np.zeros(3)
                )
            if "foot_contact4" in mocap_state:
                foot_c4 = np.asarray(mocap_state["foot_contact4"], dtype=np.float64).reshape(4)
            else:
                foot_c4 = (ff_quad >= 25.0).astype(np.float64) if ff_quad is not None else np.ones(4)
        else:
            R_wb = rotmat_from_gravity_and_yaw(grav_b, odom_yaw)
            base_quat_wxyz = _rotmat_to_quat_wxyz(R_wb)
            # Estimate base height from lowest FK foot in level frame
            foot_pos_b, _ = go2_leg_fk_and_jac(q18_meas[:12])
            foot_lvl_z = (foot_pos_b @ R_wb.T)[:, 2]
            est_base_z = float(np.clip(-float(np.min(foot_lvl_z)) + 0.022, 0.20, 0.44))
            base_pos_court = np.array(
                [self.cfg.home_xy_m[0] + odom_xy[0], self.cfg.home_xy_m[1] + odom_xy[1], est_base_z],
                dtype=np.float64,
            )
            v_b = v_odom_b
            fwd_w = R_wb @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
            h_xy = fwd_w[:2] / max(1e-6, float(np.linalg.norm(fwd_w[:2])))
            ee_pos_court, ee_normal_court = calibrated_piper_racket_fk_world(
                q18_meas[12:18], base_pos_court, base_quat_wxyz, calib=self.joint_calib
            )
            if self._prev_ee_pos_w is not None:
                raw_ev = (ee_pos_court - self._prev_ee_pos_w) / max(dt_s, 1e-4)
                self._ee_vel_filt = 0.20 * self._ee_vel_filt + 0.80 * raw_ev
            else:
                self._ee_vel_filt.fill(0.0)
            ee_vel_court = self._ee_vel_filt.copy()
            if ff_quad is not None and float(ff_quad.max()) > 1.0:
                foot_c4 = (ff_quad >= 25.0).astype(np.float64)
            else:
                z_min = float(np.min(foot_lvl_z))
                foot_c4 = ((foot_lvl_z - z_min) <= 0.025).astype(np.float64)

        self._prev_ee_pos_w = ee_pos_court.copy()

        # Query active shuttlecock & ballistic return strike target:
        # Supports BOTH live real-ball mocap override (`mocap_state["live_target_valid"]`)
        # and deterministic onboard virtual shot table (`self._active_shot_state(sim_t)`).
        if mocap_state is not None and ("live_target_valid" in mocap_state or "live_ball_present" in mocap_state):
            sh = None
            ball_pres = bool(mocap_state.get("live_ball_present", False))
            ball_p = np.asarray(mocap_state.get("live_ball_pos_court", np.zeros(3)), dtype=np.float64).reshape(3)
            ball_v = np.asarray(mocap_state.get("live_ball_vel_court", np.zeros(3)), dtype=np.float64).reshape(3)
            vis = bool(mocap_state.get("live_target_valid", False))
            t_rem = float(mocap_state.get("live_t_rem_s", 0.0)) - self.arm_lead_s
            if vis and "live_cmd_pos_court" in mocap_state:
                cmd_p = np.asarray(mocap_state["live_cmd_pos_court"], dtype=np.float64).reshape(3)
                v_in_c = np.asarray(
                    mocap_state.get("live_cmd_vel_in_court", np.array([-4.6, 0.0, -3.6])),
                    dtype=np.float64,
                ).reshape(3)
                zone_id = int(mocap_state.get("live_tactical_zone_id", 1))
                aim_xy = TACTICAL_ZONES.get(zone_id, TACTICAL_ZONES[1])["center"]
                cmd_n, cmd_v = solve_ballistic_return_command_np(cmd_p, v_in_c, aim_xy)
            else:
                cmd_p = np.zeros(3, dtype=np.float64)
                cmd_n = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                cmd_v = np.zeros(3, dtype=np.float64)
        else:
            sh, ball_p, ball_v, ball_pres, t_rem, vis = self._active_shot_state(sim_t)
            cmd_p = sh["p_hit"] if sh is not None else np.zeros(3)
            cmd_n = sh["n_cmd"] if sh is not None else np.array([1.0, 0.0, 0.0])
            cmd_v = sh["v_cmd"] if sh is not None else np.zeros(3)

        self._last_ball_pos = ball_p
        self._last_ball_vel = ball_v
        self._last_ball_present = ball_pres
        self._last_cmd_pos = cmd_p
        self._last_cmd_normal = cmd_n
        self._last_cmd_vel = cmd_v
        self._last_t_rem = t_rem
        self._last_target_valid = vis

        # Record strike execution metrics right at `t_rem <= 0.0`
        if sh is not None and sh["eval"] is None and t_rem <= 0.0:
            pos_err = float(np.linalg.norm(ee_pos_court - cmd_p))
            n_dot = max(-1.0, min(1.0, float(np.dot(ee_normal_court, cmd_n))))
            ori_err_deg = math.degrees(math.acos(n_dot))
            vel_err = float(np.linalg.norm(ee_vel_court - cmd_v))
            v_out = compute_outgoing_velocity_np(sh["v_in"], ee_normal_court, ee_vel_court)
            fl = rollout_shuttle_flight_rk4_np(ee_pos_court, v_out)
            contact_ok = bool(pos_err <= 0.12)
            sh["eval"] = {
                "shot_label": sh["spec"].shot_label,
                "t_hit_s": round(float(sim_t), 3),
                "target_zone_id": int(sh["spec"].tactical_zone_id),
                "target_zone_name": TACTICAL_ZONES[int(sh["spec"].tactical_zone_id)]["name"],
                "hit_pos_err_cm": round(pos_err * 100.0, 2),
                "hit_8cm": bool(pos_err <= 0.08),
                "hit_12cm": contact_ok,
                "ori_err_deg": round(ori_err_deg, 2),
                "vel_err_mps": round(vel_err, 2),
                "legal_return": bool(contact_ok and fl["legal_return"]),
                "cleared_net": bool(contact_ok and fl["cleared_net"]),
                "zone_hit": bool(contact_ok and fl["legal_return"] and fl["zone_id"] == int(sh["spec"].tactical_zone_id)),
                "land_xy": fl["land_xy"],
                "net_z_m": fl["net_z_m"],
                "base_x_m": round(float(base_pos_court[0]), 3),
                "base_y_m": round(float(base_pos_court[1]), 3),
            }

        # Assemble bit-exact 104D causal Mocap actor observation
        rkt_p_b = _quat_inv_rot(base_quat_wxyz, ee_pos_court - base_pos_court)
        rkt_n_b = _quat_inv_rot(base_quat_wxyz, ee_normal_court)
        rkt_v_b = _quat_inv_rot(base_quat_wxyz, ee_vel_court)

        bp_f = 1.0 if ball_pres else 0.0
        ball_p_b = _quat_inv_rot(base_quat_wxyz, ball_p - base_pos_court) * bp_f
        ball_v_b = _quat_inv_rot(base_quat_wxyz, ball_v) * bp_f
        rel_bp = (ball_p_b - rkt_p_b) * bp_f
        rel_bv = (ball_v_b - rkt_v_b) * bp_f

        vis_f = 1.0 if vis else 0.0
        rel_cmd_p = _quat_inv_rot(base_quat_wxyz, cmd_p - ee_pos_court) * vis_f
        cmd_n_b = _quat_inv_rot(base_quat_wxyz, cmd_n) * vis_f
        cmd_v_b = _quat_inv_rot(base_quat_wxyz, cmd_v) * vis_f
        t_rem_vis = float(np.clip(t_rem, -0.6, 2.5)) * vis_f

        use_tool_retarget = bool(self.joint_calib is not None and self.joint_calib.has_non_nominal_tool)
        q18_obs = q18_meas.copy()
        if use_tool_retarget:
            # Align proprioceptive arm joint offsets to the actor's nominal training manifold
            # while keeping true physical v2 stringbed (rkt_p_b, rkt_n_b, rel_cmd_p) exact!
            arm_track_err = np.clip(q18_meas[12:] - self._prev_q_cmd[12:], -0.35, 0.35)
            q18_obs[12:] = self._prev_nom_arm_cmd + arm_track_err

        actor_obs = np.concatenate(
            [
                v_b.astype(np.float32),
                gyro_b.astype(np.float32),
                grav_b.astype(np.float32),
                h_xy.astype(np.float32),
                base_pos_court[:2].astype(np.float32),
                (q18_obs - self._default_q18).astype(np.float32),
                dq18_meas.astype(np.float32),
                self._prev_act18.astype(np.float32),
                foot_c4.astype(np.float32),
                rkt_p_b.astype(np.float32),
                rkt_n_b.astype(np.float32),
                rkt_v_b.astype(np.float32),
                ball_p_b.astype(np.float32),
                ball_v_b.astype(np.float32),
                np.array([bp_f], dtype=np.float32),
                rel_bp.astype(np.float32),
                rel_bv.astype(np.float32),
                rel_cmd_p.astype(np.float32),
                cmd_n_b.astype(np.float32),
                cmd_v_b.astype(np.float32),
                np.array([t_rem_vis, vis_f], dtype=np.float32),
            ],
            axis=0,
        )
        actor_obs = np.nan_to_num(actor_obs, nan=0.0, posinf=15.0, neginf=-15.0)

        if self.cfg.stand_hold_only:
            # Calm commissioning readiness check: hold default stance at Kp=38, Kd=1.45 with zero
            # horizontal wandering + gentle ±6 deg wrist check at t=1.2..2.8s to verify PiPER 0xAD link.
            q_blend = self._default_q18.copy()
            if 1.2 <= sim_t <= 2.8:
                s = math.sin(2.0 * math.pi * (sim_t - 1.2) / 1.6)
                q_blend[16] += math.radians(6.0) * s  # J5 gentle pitch check
                q_blend[17] += math.radians(6.0) * s  # J6 gentle roll check
            act18 = np.zeros(18, dtype=np.float32)
            u_in = 1.0
        elif (not self._shots) and (mocap_state is None):
            # Live `--mode intercept` ARMED_WAIT / POST_HOLD (when baked virtual shots are cleared
            # and no active shot mocap_state is running): hold calm default stance with zero drift!
            self.odom.reset()
            q_blend = self._default_q18.copy()
            act18 = np.zeros(18, dtype=np.float32)
            u_in = 0.0
        else:
            act18 = np.clip(self.policy.act(actor_obs), -self.policy.action_clip, self.policy.action_clip).astype(np.float32)
            scales = np.concatenate(
                (np.full(12, self.policy.leg_action_scale_rad), np.full(6, self.policy.arm_action_scale_rad))
            )
            q_raw = self._default_q18 + scales * act18.astype(np.float64)

            # Smooth 0.25 s entry blend from PRE_STAND into RL policy (zero initial torque kick)
            u_in = _smoothstep(sim_t / max(float(self.cfg.entry_blend_s), 1e-4))
            q_blend = self._default_q18 + u_in * (q_raw - self._default_q18)

        self._prev_nom_arm_cmd = q_blend[12:].copy()
        arm_des = (
            retarget_nominal_arm_to_calibrated(
                q_blend[12:], self.joint_calib, q_lo=self._arm_lo, q_hi=self._arm_hi
            )
            if use_tool_retarget
            else q_blend[12:]
        )

        q_legs = np.clip(q_blend[:12], self._leg_lo, self._leg_hi)
        q_arm = np.clip(
            self._prev_q_cmd[12:] + np.clip(arm_des - self._prev_q_cmd[12:], -self._arm_max_step, self._arm_max_step),
            self._arm_lo,
            self._arm_hi,
        )
        q18 = np.concatenate((q_legs, q_arm))
        self._prev_q_cmd = q18.copy()
        # Keep `prev_act18` synced to the actual policy output (scaled down smoothly during entry)
        self._prev_act18 = (act18 * float(u_in)).astype(np.float32)

        # Live 69%-SoC BMS pulse headroom clamp on leg Kp (strictly zero tau_ff!)
        h_bms = self.bms_guard.headroom()
        kp_eff = float(self.cfg.bms_taper_floor_kp) + h_bms * max(
            0.0, float(self.cfg.leg_kp) - float(self.cfg.bms_taper_floor_kp)
        )
        self._last_kp_12 = np.full(12, kp_eff, dtype=np.float64)
        self._last_kd_12 = np.full(12, float(self.cfg.leg_kd), dtype=np.float64)
        return q18, act18.astype(np.float64)

    def step_hardware_packet(
        self,
        tick: int,
        sim_t: float,
        obs_1x794: Any,
        *,
        prev_target_q_18: np.ndarray | None = None,
        tau_est_12: np.ndarray | list[float] | None = None,
        foot_force_4: np.ndarray | list[float] | None = None,
        mocap_state: dict[str, np.ndarray] | None = None,
    ) -> tuple[RealRobotCommandPacket, np.ndarray]:
        """Compute one 100 Hz step and emit a Go2 SDK2 + PiPER S-V1.9-0 packet."""
        if hasattr(obs_1x794, "detach"):
            obs_np = obs_1x794.detach().cpu().numpy().reshape(-1)
        else:
            obs_np = np.asarray(obs_1x794, dtype=np.float64).reshape(-1)
        q18, _ = self.step_numpy(
            obs_np,
            sim_t,
            tau_est_12=tau_est_12,
            foot_force_4=foot_force_4,
            mocap_state=mocap_state,
        )
        phase_en, _ = self.phase_at_time(sim_t)
        pkt = build_hardware_packet(
            tick=tick,
            time_s=sim_t,
            target_q_18=q18,
            joint_limits_18x2=self._limits_18,
            prev_target_q_18=prev_target_q_18,
            phase_name=phase_en,
            recovery_gate_active=False,
            arm_max_slew_rad_s=max(float(self.cfg.arm_max_speed_rad_s), float(self.cfg.arm_wrist_max_speed_rad_s)) + 0.5,
        )
        kp_12, kd_12 = self.current_leg_gains_12(sim_t)
        pkt.go2_kp = [float(x) for x in quad_legs_to_go2_sdk(kp_12)]
        pkt.go2_kd = [float(x) for x in quad_legs_to_go2_sdk(kd_12)]
        pkt.go2_tau_ff_nm = [0.0] * 12  # Strictly 0.0 Nm -> BMS safe
        return pkt, q18


def build_stage11_live_mocap_state(
    *,
    go2_pos_local: np.ndarray | list[float],
    go2_quat_local_wxyz: np.ndarray | list[float],
    go2_vel_local: np.ndarray | list[float],
    ball_pos_local: np.ndarray | list[float] | None,
    ball_vel_local: np.ndarray | list[float] | None,
    cmd_pos_local: np.ndarray | list[float] | None,
    cmd_vel_in_local: np.ndarray | list[float] | None,
    t_rem_s: float,
    target_valid: bool,
    home_xy_m: tuple[float, float] = COURT_HOME_XY,
) -> dict[str, Any]:
    """Map settled `launch_origin` local robot/ball states into Stage 11 `court` coordinates."""
    hx, hy = float(home_xy_m[0]), float(home_xy_m[1])
    gp = np.asarray(go2_pos_local, dtype=np.float64).reshape(3)
    gq = np.asarray(go2_quat_local_wxyz, dtype=np.float64).reshape(4)
    gv = np.asarray(go2_vel_local, dtype=np.float64).reshape(3)

    state: dict[str, Any] = {
        "base_pos_court": np.array([hx + gp[0], hy + gp[1], gp[2]], dtype=np.float64),
        "base_quat_wxyz": gq / max(1e-12, float(np.linalg.norm(gq))),
        "base_lin_vel_w": gv,
        "live_ball_present": bool(ball_pos_local is not None),
        "live_ball_pos_court": (
            np.array([hx + float(ball_pos_local[0]), hy + float(ball_pos_local[1]), float(ball_pos_local[2])], dtype=np.float64)
            if ball_pos_local is not None
            else np.zeros(3, dtype=np.float64)
        ),
        "live_ball_vel_court": (
            np.asarray(ball_vel_local, dtype=np.float64).reshape(3)
            if ball_vel_local is not None
            else np.zeros(3, dtype=np.float64)
        ),
        "live_target_valid": bool(target_valid and cmd_pos_local is not None),
        "live_t_rem_s": float(t_rem_s),
    }
    if cmd_pos_local is not None:
        cx = float(np.clip(hx + float(cmd_pos_local[0]), -2.05, 0.95))
        cy = float(np.clip(hy + float(cmd_pos_local[1]), -1.80, 1.80))
        cz = float(np.clip(float(cmd_pos_local[2]), 0.78, 1.48))
        state["live_cmd_pos_court"] = np.array([cx, cy, cz], dtype=np.float64)
        state["live_cmd_vel_in_court"] = (
            np.asarray(cmd_vel_in_local, dtype=np.float64).reshape(3)
            if cmd_vel_in_local is not None
            else np.array([-4.6, 0.0, -3.6], dtype=np.float64)
        )
        if cx >= 0.05:
            gid = 3  # front_drop
        elif cy > 0.25:
            gid = 0  # deep_left
        elif cy < -0.25:
            gid = 2  # deep_right
        else:
            gid = 1  # deep_center
        state["live_tactical_zone_id"] = gid
    return state


def benchmark_normal_hit_latency(
    stage_name: str = "stage11a_mid_center_clear",
    *,
    warmup_iters: int = 30,
    measure_iters: int = 300,
    budget_ms: float = 10.0,
) -> dict[str, Any]:
    """Benchmark pure-NumPy 100 Hz onboard inference latency (zero PyTorch)."""
    ctrl = NormalHitPolicyController(get_normal_hit_stages()[stage_name])
    obs_np = np.zeros(794, dtype=np.float64)
    obs_np[8] = -1.0
    tau_zero = np.zeros(12, dtype=np.float64)
    ff_stand = np.full(4, 50.0, dtype=np.float64)
    for i in range(warmup_iters):
        ctrl.step_numpy(obs_np, 0.01 * i, tau_est_12=tau_zero, foot_force_4=ff_stand)
    ctrl.reset()
    lat_ms: list[float] = []
    for i in range(measure_iters):
        t0 = time.perf_counter()
        q18, _ = ctrl.step_numpy(obs_np, 0.01 * i, tau_est_12=tau_zero, foot_force_4=ff_stand)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if not np.isfinite(q18).all():
            raise RuntimeError("Non-finite joint target during Stage 11 latency benchmark")
    arr = np.asarray(lat_ms, dtype=np.float64)
    p99 = float(np.percentile(arr, 99))
    return {
        "device": "cpu_numpy",
        "stage": stage_name,
        "iterations": int(measure_iters),
        "budget_ms": float(budget_ms),
        "mean_ms": round(float(arr.mean()), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(p99, 4),
        "max_ms": round(float(arr.max()), 4),
        "realtime_100hz_ready": bool(p99 < budget_ms),
    }
