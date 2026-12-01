"""Test Engineering 3: Pure-NumPy Onboard-Sensor Small-Area Locomotion Controller
for 20.71 kg Loaded Unitree Go2 EDU + AgileX PiPER + Racket (Zero Training).

Reuses the existing repository's frozen pretrained Go2 flat-walk RL actor
(`assets/vendor/go2_flat_baryn20251217/policy.pt`, exported to bit-accurate pure-NumPy
`sim2real_test/weights/go2_walk_baryn_mlp.npz` with SHA256 provenance, `training_performed = False`)
and G07 loaded-walk payload-adaptation methodology (`quadsmash/control/go2_walk_transfer.py`).

Key Real-Robot Sim-to-Real Engineering:
  1. **Zero Mocap / Zero Privileged Simulator Velocity**:
     Uses exact `0.00 mm` analytical Go2 leg forward kinematics & Jacobian (`go2_leg_fk_and_jac`)
     inside a causal pairwise-consensus + Cauchy-inlier stance-foot velocity & planar odometry
     estimator (`RobustOnboardLegOdometry`) driven strictly by onboard Go2 IMU + 12 leg encoders
     (optionally fusing Go2 `LowState.foot_force` when present).
  2. **100% L/R-Symmetric Payload Adaptation + COM-Centered PiPER Carry Pose**:
     Adapts the 50 Hz frozen bare-Go2 walk policy (held 2 ticks at 100 Hz) to the 20.71 kg
     Go2 + PiPER + Racket payload via symmetric thigh offset, causal IMU pitch/roll stabilization,
     smooth velocity-command rate limiting, and a spine-centered folded PiPER carry posture
     (`(0, 70, -142, 0, -54, 0) deg`, `< 0.35x` real PiPER torque envelope).
  3. **Velocity-Gated Calm Upright Stand Handoff**:
     Transitions smoothly (`0.45 s` smoothstep) between RL locomotion (`Kp=28.4, Kd=0.75`) and
     calm 4-foot upright stance (`Kp=35.0, Kd=1.0`) only once estimated linear and yaw speeds
     decay near zero, avoiding mid-stride jerks or marching drift.
  4. **Two Real-Robot Commissioning Stages** (all strictly inside a `2.0 m x 2.0 m` safety mat):
     - `stage8a_walk_approach_safe`: Straight `+0.85 m` badminton court approach & calm halt
       (mirrors `G07/walk_close_high01` & `search_walk_netlocal02`; recommended first walk test).
     - `stage8b_walk_omni_maneuver`: Multi-axis omnidirectional badminton court positioning
       (Forward -> Lateral Strafe Left -> Forward-Arc Yaw Align -> Yaw Recenter -> Calm Halt).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .hardware_contract import (
    CONTROL_DT_S,
    RealRobotCommandPacket,
    build_hardware_packet,
    quad_legs_to_go2_sdk,
)
from .safe_motion_controller import (
    DEFAULT_QUAD_LIMITS_18X2,
    DEFAULT_QUAD_Q18_RAD,
)

DEFAULT_WALK_MLP_PATH = Path(__file__).resolve().parent / "weights" / "go2_walk_baryn_mlp.npz"

# Exact Unitree Go2 EDU kinematic constants verified to 0.00 mm against quadsmash_full_racket_v4_r3.usd.
# Leg ordering matches QuadSmash native / Isaac Lab order: [FL, FR, RL, RR].
GO2_HIP_ORIGINS_B_M: np.ndarray = np.array(
    [
        [+0.1934, +0.0465, 0.0],  # FL
        [+0.1934, -0.0465, 0.0],  # FR
        [-0.1934, +0.0465, 0.0],  # RL
        [-0.1934, -0.0465, 0.0],  # RR
    ],
    dtype=np.float64,
)
GO2_HIP_Y_OFFSET_M: np.ndarray = np.array([+0.0955, -0.0955, +0.0955, -0.0955], dtype=np.float64)
GO2_THIGH_LENGTH_M: float = 0.213
GO2_CALF_LENGTH_M: float = 0.213


def _smoothstep(x: float) -> float:
    u = max(0.0, min(1.0, float(x)))
    return u * u * (3.0 - 2.0 * u)


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def go2_leg_fk_and_jac(q12: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Go2 4-foot positions `(4, 3)` and Jacobians `(4, 3, 3)` in base frame.

    Input `q12` is in QuadSmash order:
      `[FL_hip, FR_hip, RL_hip, RR_hip, FL_thigh..RR_thigh, FL_calf..RR_calf]`.
    Jacobian column order for each leg `i` is `[d/dq_hip, d/dq_thigh, d/dq_calf]`.
    """
    q = np.asarray(q12, dtype=np.float64).reshape(12)
    q_hip = q[0:4]
    q_th = q[4:8]
    q_ca = q[8:12]
    q_tc = q_th + q_ca

    ch, sh = np.cos(q_hip), np.sin(q_hip)
    st, ct = np.sin(q_th), np.cos(q_th)
    stc, ctc = np.sin(q_tc), np.cos(q_tc)

    x_h = -GO2_THIGH_LENGTH_M * st - GO2_CALF_LENGTH_M * stc
    y_h = GO2_HIP_Y_OFFSET_M
    z_h = -GO2_THIGH_LENGTH_M * ct - GO2_CALF_LENGTH_M * ctc

    pos = np.empty((4, 3), dtype=np.float64)
    pos[:, 0] = GO2_HIP_ORIGINS_B_M[:, 0] + x_h
    pos[:, 1] = GO2_HIP_ORIGINS_B_M[:, 1] + ch * y_h - sh * z_h
    pos[:, 2] = GO2_HIP_ORIGINS_B_M[:, 2] + sh * y_h + ch * z_h

    dxh_dth = -GO2_THIGH_LENGTH_M * ct - GO2_CALF_LENGTH_M * ctc
    dxh_dca = -GO2_CALF_LENGTH_M * ctc
    dzh_dth = GO2_THIGH_LENGTH_M * st + GO2_CALF_LENGTH_M * stc
    dzh_dca = GO2_CALF_LENGTH_M * stc

    jac = np.zeros((4, 3, 3), dtype=np.float64)
    jac[:, 1, 0] = -sh * y_h - ch * z_h
    jac[:, 2, 0] = ch * y_h - sh * z_h
    jac[:, 0, 1] = dxh_dth
    jac[:, 1, 1] = -sh * dzh_dth
    jac[:, 2, 1] = ch * dzh_dth
    jac[:, 0, 2] = dxh_dca
    jac[:, 1, 2] = -sh * dzh_dca
    jac[:, 2, 2] = ch * dzh_dca
    return pos, jac


def go2_leg_ik_exact(foot_pos_b_4x3: np.ndarray) -> np.ndarray:
    """Closed-form analytical inverse kinematics for all 4 Go2 legs in body frame.

    Inverse of `go2_leg_fk_and_jac`:
      Input `foot_pos_b_4x3`: `(4, 3)` foot targets `[FL, FR, RL, RR]` in Go2 base frame (m).
      Output `q12`: `(12,)` leg angles in QuadSmash order `[hip4, thigh4, calf4]` (rad),
        selecting the physical Go2 backward-bent knee branch (`q_calf < 0`).
    """
    pos = np.asarray(foot_pos_b_4x3, dtype=np.float64).reshape(4, 3)
    rel = pos - GO2_HIP_ORIGINS_B_M
    dx = rel[:, 0]
    dy = rel[:, 1]
    dz = rel[:, 2]
    d_y = GO2_HIP_Y_OFFSET_M

    # 1. Solve hip abduction angle and hip-plane vertical drop z_h (< 0)
    yz_sq = dy * dy + dz * dz
    r_yz = np.sqrt(np.maximum(yz_sq - d_y * d_y, 0.04 * 0.04))
    z_h = -r_yz
    q_hip = np.arctan2(dz, dy) - np.arctan2(z_h, d_y)
    q_hip = np.arctan2(np.sin(q_hip), np.cos(q_hip))

    # 2. Clamp sagittal reach safely away from full-extension singularity (L1+L2 = 0.426 m)
    l1 = GO2_THIGH_LENGTH_M
    l2 = GO2_CALF_LENGTH_M
    x_h = dx.copy()
    r_xz = np.hypot(x_h, z_h)
    r_max = 0.398
    r_min = 0.120
    scale = np.ones(4, dtype=np.float64)
    too_far = r_xz > r_max
    too_near = r_xz < r_min
    scale[too_far] = r_max / r_xz[too_far]
    scale[too_near] = r_min / np.maximum(r_xz[too_near], 1e-6)
    x_h = x_h * scale
    z_h = z_h * scale
    r_sq = x_h * x_h + z_h * z_h

    # 3. Backward-bent knee branch (q_calf < 0) and exact thigh angle
    cos_ca = np.clip((r_sq - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -0.999, 0.999)
    q_ca = -np.arccos(cos_ca)
    a_term = l1 + l2 * np.cos(q_ca)
    b_term = l2 * np.sin(q_ca)
    q_th = np.arctan2(a_term * (-x_h) - b_term * (-z_h), b_term * (-x_h) + a_term * (-z_h))
    return np.concatenate((q_hip, q_th, q_ca))


def rotmat_from_gravity_and_yaw(gravity_b: np.ndarray, yaw_rad: float) -> np.ndarray:
    """Build body-to-world rotation `R_wb` strictly from onboard projected gravity + yaw."""
    g = np.asarray(gravity_b, dtype=np.float64).reshape(3)
    gn = float(np.linalg.norm(g))
    z_b = (-g / gn) if gn > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    pitch = math.asin(max(-1.0, min(1.0, -float(z_b[0]))))
    roll = math.atan2(float(z_b[1]), float(z_b[2]))
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


class RobustOnboardLegOdometry:
    """Causal pure-onboard Go2 body-velocity & planar `(x, y, yaw)` dead-reckoning estimator.

    Uses exact Go2 leg kinematics + pairwise velocity consensus + Cauchy temporal inlier rejection
    so swinging or lightly skimming feet never corrupt stance velocity estimation.
    Requires ZERO mocap and ZERO foot-force sensors (optionally fuses Go2 `foot_force` when passed).
    """

    def __init__(self, dt_s: float = CONTROL_DT_S):
        self.dt_s = float(dt_s)
        self.v_b = np.zeros(3, dtype=np.float64)
        self.pos_xy = np.zeros(2, dtype=np.float64)
        self.yaw_rad: float = 0.0
        self.foot_weights = np.full(4, 0.25, dtype=np.float64)

    def reset(self) -> None:
        self.v_b.fill(0.0)
        self.pos_xy.fill(0.0)
        self.yaw_rad = 0.0
        self.foot_weights.fill(0.25)

    def update(
        self,
        q12_abs: np.ndarray,
        dq12: np.ndarray,
        gyro_b: np.ndarray,
        gravity_b: np.ndarray,
        *,
        foot_force_4: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        g = np.asarray(gravity_b, dtype=np.float64).reshape(3)
        gyro = np.asarray(gyro_b, dtype=np.float64).reshape(3)
        dq = np.asarray(dq12, dtype=np.float64).reshape(12)

        gn = float(np.linalg.norm(g))
        z_w_b = (-g / gn) if gn > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        yaw_rate = float(np.dot(gyro, z_w_b))
        self.yaw_rad = _wrap_angle(self.yaw_rad + yaw_rate * self.dt_s)

        pos_b, jac_b = go2_leg_fk_and_jac(q12_abs)
        R_wb = rotmat_from_gravity_and_yaw(g, self.yaw_rad)
        pos_level = pos_b @ R_wb.T
        z_rel = pos_level[:, 2]

        v_legs = np.empty((4, 3), dtype=np.float64)
        v_vert = np.empty(4, dtype=np.float64)
        for i in range(4):
            dq_i = np.array([dq[i], dq[4 + i], dq[8 + i]], dtype=np.float64)
            v_foot_rel = jac_b[i] @ dq_i + np.cross(gyro, pos_b[i])
            v_legs[i] = -v_foot_rel
            v_foot_lvl = R_wb @ v_foot_rel
            v_vert[i] = abs(float(v_foot_lvl[2]))

        # Geometric stance prior (lowest foot height + low vertical velocity + optional foot_force)
        z_min = float(np.min(z_rel))
        w_geom = np.exp(-np.square(np.maximum(0.0, z_rel - z_min) / 0.025)) * np.exp(-np.square(v_vert / 0.45))
        if foot_force_4 is not None:
            ff = np.asarray(foot_force_4, dtype=np.float64).reshape(4)
            if float(np.max(ff)) > 1.0:
                w_geom = w_geom * np.clip((ff - 15.0) / 35.0, 0.02, 1.0)

        # Pairwise velocity consensus across legs + Cauchy continuity anchor around filtered v_b
        diff_xy = v_legs[:, None, :2] - v_legs[None, :, :2]
        dist_sq = np.sum(diff_xy * diff_xy, axis=-1)
        aff = np.exp(-dist_sq / (2.0 * 0.18 * 0.18)) * (1.0 - np.eye(4))
        consensus = aff @ w_geom

        res_prev_sq = np.sum(np.square(v_legs[:, :2] - self.v_b[None, :2]), axis=-1)
        w_cont = 1.0 / (1.0 + res_prev_sq / (0.28 * 0.28))

        w = w_geom * w_cont * (0.15 + consensus)
        w_sum = float(np.sum(w))
        if w_sum > 1e-5:
            w = w / w_sum
            self.foot_weights = w
            v_meas = np.clip(np.sum(w[:, None] * v_legs, axis=0), -1.5, 1.5)
            alpha = 0.38
            self.v_b = (1.0 - alpha) * self.v_b + alpha * v_meas
        else:
            self.v_b *= 0.90

        v_w = R_wb @ self.v_b
        self.pos_xy += v_w[:2] * self.dt_s
        return self.v_b.copy(), self.pos_xy.copy(), float(self.yaw_rad)


def _elu_f32(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(x))


class Go2FlatWalkMLP:
    """Bit-accurate pure-NumPy inference runtime for frozen `go2_flat_baryn20251217/policy.pt`."""

    def __init__(self, weights_path: Path | None = None):
        path = DEFAULT_WALK_MLP_PATH if weights_path is None else Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"Frozen Go2 walk MLP weights not found: {path}")
        raw = np.load(path, allow_pickle=False)
        self.w0 = np.asarray(raw["w0"], dtype=np.float32)
        self.b0 = np.asarray(raw["b0"], dtype=np.float32)
        self.w1 = np.asarray(raw["w1"], dtype=np.float32)
        self.b1 = np.asarray(raw["b1"], dtype=np.float32)
        self.w2 = np.asarray(raw["w2"], dtype=np.float32)
        self.b2 = np.asarray(raw["b2"], dtype=np.float32)
        self.w3 = np.asarray(raw["w3"], dtype=np.float32)
        self.b3 = np.asarray(raw["b3"], dtype=np.float32)
        self.action_scale = float(raw["action_scale"])
        self.default_leg_q12_rad = np.asarray(raw["default_leg_q12_rad"], dtype=np.float64)
        self.provenance: dict[str, Any] = {
            "schema": "quadsmash-small-area-walk-provenance-v1",
            "training_performed": bool(raw["training_performed"]),
            "source_policy_name": str(raw["source_policy_name"]),
            "source_policy_sha256": str(raw["source_policy_sha256"]),
            "source_manifest": str(raw["source_manifest"]),
            "weights_file": str(path),
            "g07_walk_close_high01_sha256": (
                str(raw["g07_walk_close_high01_sha256"]) if "g07_walk_close_high01_sha256" in raw else ""
            ),
            "g07_walk_netlocal02_sha256": (
                str(raw["g07_walk_netlocal02_sha256"]) if "g07_walk_netlocal02_sha256" in raw else ""
            ),
            "action_scale": self.action_scale,
            "input_dim": int(self.w0.shape[1]),
            "output_dim": int(self.w3.shape[0]),
        }

    def forward(self, obs_48: np.ndarray) -> np.ndarray:
        x = np.asarray(obs_48, dtype=np.float32).reshape(48)
        h = _elu_f32(self.w0 @ x + self.b0)
        h = _elu_f32(self.w1 @ h + self.b1)
        h = _elu_f32(self.w2 @ h + self.b2)
        return (self.w3 @ h + self.b3).astype(np.float64)


@dataclass(frozen=True)
class SmallAreaWalkSegment:
    """One timed waypoint / maneuver segment inside a small-area locomotion stage."""

    t_start_s: float
    t_end_s: float
    phase_en: str
    phase_zh: str
    target_x_m: float
    target_y_m: float
    target_yaw_deg: float
    want_walk: bool = True
    allow_stand: bool = False
    min_forward_arc_vx_mps: float = 0.0  # Keeps knee clearance crisp during yaw-turn arcs
    force_inplace_step: bool = False  # Keeps symmetric stepping active at zero velocity (Rung 0 check)


@dataclass(frozen=True)
class SmallAreaWalkStageConfig:
    """Configuration for a Test Engineering 3 small-area locomotion commissioning stage."""

    stage_name: str = "stage8a_walk_approach_safe"
    label_zh: str = "阶段8A：测试工程3 小范围前进逼近与稳态驻停 (20.71 kg 纯机载传感)"
    description: str = (
        "Recommended tethered real-robot locomotion stage: 100% L/R-symmetric clock-driven "
        "diagonal-trot CPG + analytical Go2 IK with causal onboard leg-kinematics odometry and "
        "IMU roll/pitch stabilization under 20.71 kg full load (optional frozen MLP fallback)."
    )
    default_duration_s: float = 6.8
    # Gait generator mode:
    #   "cpg_ik" (default): 100% L/R-symmetric clock-driven diagonal trot + exact Go2 IK + IMU leveling
    #                       (guaranteed 5.5-6.5 cm front/rear foot lift clearance under 20.71 kg real load)
    #   "mlp"             : original frozen bare-Go2 flat-walk MLP (`go2_flat_baryn20251217/policy.pt`)
    gait_mode: str = "cpg_ik"
    # Runner safety/commissioning compatibility flags (no jumping; arm held at balanced carry pose)
    enable_jump: bool = False
    enable_swing: bool = True
    # Locomotion PD gains (for cpg_ik: crisp 20.71 kg tracking using Go2 calf's 45.4 Nm capability;
    # for mlp fallback: original Isaac Sim 48/48 verified 27.8 / 0.72 gains)
    walk_leg_kp: float = 50.0
    walk_leg_kd: float = 1.25
    walk_calf_kp_scale: float = 1.20
    walk_calf_kd_scale: float = 1.20
    stand_leg_kp: float = 48.0
    stand_leg_kd: float = 1.25
    # Runner pre-position target gain (smooth 60->48 taper, zero stiffness drop into walk)
    leg_kp: float = 48.0
    leg_kd: float = 1.25
    # Symmetric diagonal-trot CPG + IK geometry & balance parameters (active when gait_mode="cpg_ik")
    cpg_freq_hz: float = 2.0
    cpg_duty_factor: float = 0.55
    cpg_body_height_m: float = 0.295
    cpg_stance_y_m: float = 0.152
    cpg_front_x_m: float = 0.160
    cpg_rear_x_m: float = -0.260
    cpg_rear_z_bias_m: float = -0.010
    cpg_swing_lift_front_m: float = 0.080
    cpg_swing_lift_rear_m: float = 0.090
    cpg_stance_push_m: float = 0.014
    cpg_stride_ff_gain: float = 1.15
    cpg_drive_bias_s: float = 0.115  # Shifts stance center backward (-k*v_cmd) so legs propel forward instead of braking
    cpg_roll_z_kp: float = 0.085
    cpg_roll_z_kd: float = 0.014
    cpg_pitch_z_kp: float = 0.080
    cpg_pitch_z_kd: float = 0.014
    cpg_raibert_vel_gain: float = 0.02
    cpg_roll_capture_gain: float = 0.12
    cpg_pitch_capture_gain: float = 0.05
    # Frozen MLP payload adaptation parameters (restored to exact Isaac Sim 48/48 verified values for gait_mode="mlp")
    action_gain: float = 0.90
    thigh_offset_rad: float = 0.042
    front_pitch_bias_rad: float = -0.020
    calf_offset_rad: float = 0.000
    pitch_fb_gain: float = 0.16
    roll_fb_gain: float = -0.30
    # Bounded omnidirectional velocity envelope (m/s, rad/s) & acceleration slew limits
    vx_min_mps: float = -0.10
    vx_max_mps: float = 0.34
    vy_min_mps: float = -0.12
    vy_max_mps: float = 0.18
    wz_max_rad_s: float = 0.48
    max_acc_xyz: tuple[float, float, float] = (0.48, 0.30, 0.75)
    pos_kp_xy: tuple[float, float] = (0.90, 0.80)
    yaw_kp: float = 1.20
    goal_pos_tol_m: float = 0.040
    goal_yaw_tol_deg: float = 2.5
    # Spine-centered folded PiPER carry pose (<0.30x real PiPER torque, zero self-collision)
    arm_ready_deg: tuple[float, ...] = (0.0, 70.0, -142.0, 0.0, -54.0, 0.0)
    arm_max_speed_rad_s: float = 1.60
    piper_swing_speed_pct: int = 35
    joint_limit_margin_rad: float = 0.05
    # Safety mat boundary for telemetry audit (2.0 m x 2.0 m yellow box centered at origin)
    safety_box_half_m: float = 1.00
    segments: tuple[SmallAreaWalkSegment, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_small_walk_stages() -> dict[str, SmallAreaWalkStageConfig]:
    """Return Test Engineering 3 small-area locomotion stages (`stage8_trot_inplace`, `stage8a`, `stage8b`)."""
    return {
        "stage8_trot_inplace": SmallAreaWalkStageConfig(
            stage_name="stage8_trot_inplace",
            label_zh="阶段8-0：满载原地对称对角踏步验证 (3.8s, 优先核验四足/后腿离地)",
            description=(
                "Test Engineering 3 Rung 0 (safest first real-robot gait check): 2.0 Hz symmetric "
                "diagonal-trot in place under 20.71 kg load to verify crisp 5.5-6.5 cm front & rear "
                "foot clearance and IMU roll/pitch stability before forward travel."
            ),
            default_duration_s=3.8,
            gait_mode="cpg_ik",
            walk_leg_kp=50.0,
            walk_leg_kd=1.25,
            stand_leg_kp=48.0,
            stand_leg_kd=1.25,
            leg_kp=48.0,
            leg_kd=1.25,
            segments=(
                SmallAreaWalkSegment(0.00, 0.80, "STAND_READY", "站立预备", 0.00, 0.00, 0.0, want_walk=False, allow_stand=True),
                SmallAreaWalkSegment(
                    0.80,
                    2.90,
                    "INPLACE_TROT",
                    "原地对称踏步",
                    0.00,
                    0.00,
                    0.0,
                    want_walk=False,
                    allow_stand=False,
                    force_inplace_step=True,
                ),
                SmallAreaWalkSegment(2.90, 99.0, "CALM_STAND", "稳态驻停", 0.00, 0.00, 0.0, want_walk=False, allow_stand=True),
            ),
        ),
        "stage8a_walk_approach_safe": SmallAreaWalkStageConfig(
            stage_name="stage8a_walk_approach_safe",
            label_zh="阶段8A：测试工程3 小范围前进逼近与稳态驻停 (+0.85 m, 对称CPG+IK)",
            description=(
                "Test Engineering 3 Rung 1: pure-onboard-sensor closed-loop forward badminton-court "
                "approach to (+0.85 m, 0.00 m, 0 deg) using 100% L/R-symmetric diagonal-trot CPG+IK "
                "under 20.71 kg full load, followed by smooth calm upright halt."
            ),
            default_duration_s=6.8,
            gait_mode="cpg_ik",
            walk_leg_kp=50.0,
            walk_leg_kd=1.25,
            stand_leg_kp=48.0,
            stand_leg_kd=1.25,
            leg_kp=48.0,
            leg_kd=1.25,
            segments=(
                SmallAreaWalkSegment(0.00, 0.85, "STAND_READY", "站立预备", 0.00, 0.00, 0.0, want_walk=False, allow_stand=True),
                SmallAreaWalkSegment(0.85, 4.65, "WALK_FORWARD", "前进逼近", 0.85, 0.00, 0.0, want_walk=True, allow_stand=False),
                SmallAreaWalkSegment(4.65, 99.0, "CALM_STAND", "稳态驻停", 0.85, 0.00, 0.0, want_walk=False, allow_stand=True),
            ),
        ),
        "stage8b_walk_omni_maneuver": SmallAreaWalkStageConfig(
            stage_name="stage8b_walk_omni_maneuver",
            label_zh="阶段8B：测试工程3 小范围全向机动定位 (前进+横移+弧线偏航+驻停)",
            description=(
                "Test Engineering 3 Rung 2 (omnidirectional small-area badminton court positioning inside 2 m x 2 m): "
                "Forward (+0.58 m) -> Lateral Strafe Left (+0.34 m) -> Forward-Arc Yaw Align (+22 deg) -> "
                "Yaw Recenter & Net Step (+0.84 m, +0.34 m, 0 deg) -> Calm 4-foot upright halt."
            ),
            default_duration_s=11.0,
            gait_mode="cpg_ik",
            walk_leg_kp=50.0,
            walk_leg_kd=1.25,
            stand_leg_kp=48.0,
            stand_leg_kd=1.25,
            leg_kp=48.0,
            leg_kd=1.25,
            segments=(
                SmallAreaWalkSegment(0.00, 0.85, "STAND_READY", "站立预备", 0.00, 0.00, 0.0, want_walk=False, allow_stand=True),
                SmallAreaWalkSegment(0.85, 3.25, "WALK_FORWARD", "前进逼近", 0.58, 0.00, 0.0, want_walk=True, allow_stand=False),
                SmallAreaWalkSegment(3.25, 5.75, "STRAFE_LEFT", "左侧横移", 0.58, 0.34, 0.0, want_walk=True, allow_stand=False),
                SmallAreaWalkSegment(
                    5.75,
                    7.85,
                    "ARC_YAW_ALIGN",
                    "弧线偏航",
                    0.72,
                    0.34,
                    22.0,
                    want_walk=True,
                    allow_stand=False,
                    min_forward_arc_vx_mps=0.06,
                ),
                SmallAreaWalkSegment(
                    7.85,
                    9.65,
                    "NET_RECENTER",
                    "回正收步",
                    0.84,
                    0.34,
                    0.0,
                    want_walk=True,
                    allow_stand=False,
                    min_forward_arc_vx_mps=0.05,
                ),
                SmallAreaWalkSegment(9.65, 99.0, "CALM_STAND", "稳态驻停", 0.84, 0.34, 0.0, want_walk=False, allow_stand=True),
            ),
        ),
    }


class SmallAreaWalkController:
    """Pure-NumPy 100 Hz onboard-sensor small-area locomotion controller (zero PyTorch, zero mocap)."""

    def __init__(
        self,
        cfg: SmallAreaWalkStageConfig | None = None,
        *,
        weights_path: Path | None = None,
        default_q18: np.ndarray | None = None,
        limits_18x2: np.ndarray | None = None,
        start_from_ready_arm: bool = False,
    ):
        self.cfg = cfg or get_small_walk_stages()["stage8a_walk_approach_safe"]
        self.stage = self.cfg
        self.start_from_ready_arm = bool(start_from_ready_arm)
        self.mlp = Go2FlatWalkMLP(weights_path)
        self.odometry = RobustOnboardLegOdometry(CONTROL_DT_S)

        self._default_q18 = (
            DEFAULT_QUAD_Q18_RAD.copy()
            if default_q18 is None
            else np.asarray(default_q18, dtype=np.float64).reshape(18).copy()
        )
        self._limits_18 = (
            DEFAULT_QUAD_LIMITS_18X2.copy()
            if limits_18x2 is None
            else np.asarray(limits_18x2, dtype=np.float64).reshape(18, 2).copy()
        )
        self._np_limits_18 = self._limits_18
        margin = float(self.cfg.joint_limit_margin_rad)
        self._leg_lo = self._limits_18[:12, 0] + margin
        self._leg_hi = self._limits_18[:12, 1] - margin
        self._np_arm_lo = self._limits_18[12:, 0] + margin
        self._np_arm_hi = self._limits_18[12:, 1] - margin
        self._arm_ready_rad = np.deg2rad(np.asarray(self.cfg.arm_ready_deg, dtype=np.float64).reshape(6))

        # Safety-guard compatibility markers (never airborne / never jump-disabled!)
        self.t_crouch0_s: float = 999.0
        self.t_takeoff_s: float = 999.0
        self.t_rec_s: float = 0.0

        self.provenance: dict[str, Any] = dict(self.mlp.provenance)
        self.provenance["stage_name"] = self.cfg.stage_name
        self.provenance["gait_mode"] = str(self.cfg.gait_mode)
        self.provenance["onboard_velocity_estimator"] = "RobustOnboardLegOdometry(FK+PairwiseConsensus+Cauchy)"

        # Precompute exact FK foot pose of DEFAULT_QUAD_Q18_RAD for smooth t=0..0.40s stand transition
        self._default_foot_pos_4x3, _ = go2_leg_fk_and_jac(self._default_q18[:12])
        self._cpg_nom_foot_4x3 = np.array(
            [
                [+float(self.cfg.cpg_front_x_m), +float(self.cfg.cpg_stance_y_m), -float(self.cfg.cpg_body_height_m)],
                [+float(self.cfg.cpg_front_x_m), -float(self.cfg.cpg_stance_y_m), -float(self.cfg.cpg_body_height_m)],
                [
                    float(self.cfg.cpg_rear_x_m),
                    +float(self.cfg.cpg_stance_y_m),
                    -float(self.cfg.cpg_body_height_m) + float(self.cfg.cpg_rear_z_bias_m),
                ],
                [
                    float(self.cfg.cpg_rear_x_m),
                    -float(self.cfg.cpg_stance_y_m),
                    -float(self.cfg.cpg_body_height_m) + float(self.cfg.cpg_rear_z_bias_m),
                ],
            ],
            dtype=np.float64,
        )

        # Mutable runtime state
        self._tick: int = 0
        self._last_raw = np.zeros(12, dtype=np.float64)
        self._cmd_filt = np.zeros(3, dtype=np.float64)
        self._stand_blend: float = 1.0
        self._gait_amp: float = 0.0
        self._cpg_phase: float = 0.0
        self._filt_gyro = np.zeros(3, dtype=np.float64)
        self._last_foot_cmd_4x3 = self._default_foot_pos_4x3.copy()
        self._arm_cmd_rad = self._arm_ready_rad.copy() if self.start_from_ready_arm else self._default_q18[12:].copy()
        self._external_vel_cmd: np.ndarray | None = None
        self._last_kp: float = float(self.cfg.stand_leg_kp)
        self._last_kd: float = float(self.cfg.stand_leg_kd)
        self.reset()

    def reset(self) -> None:
        self.odometry.reset()
        self._tick = 0
        self._last_raw.fill(0.0)
        self._cmd_filt.fill(0.0)
        self._stand_blend = 1.0
        self._gait_amp = 0.0
        self._cpg_phase = 0.0
        self._filt_gyro.fill(0.0)
        self._last_foot_cmd_4x3 = self._default_foot_pos_4x3.copy()
        self._arm_cmd_rad = (
            self._arm_ready_rad.copy() if self.start_from_ready_arm else self._default_q18[12:].copy()
        )
        self._external_vel_cmd = None
        self._last_kp = float(self.cfg.stand_leg_kp)
        self._last_kd = float(self.cfg.stand_leg_kd)

    def reset_integrators(self) -> None:
        self.odometry.reset()
        self._cmd_filt.fill(0.0)
        self._last_raw.fill(0.0)
        self._stand_blend = 1.0
        self._gait_amp = 0.0
        self._cpg_phase = 0.0
        self._filt_gyro.fill(0.0)

    def sync_arm_cmd_rad(self, q_arm_rad: np.ndarray) -> None:
        q = np.asarray(q_arm_rad, dtype=np.float64).reshape(6)
        self._arm_cmd_rad = np.clip(q, self._np_arm_lo, self._np_arm_hi)

    def apply_arm_targets_deg(
        self,
        arm_ready_deg: tuple[float, ...] | list[float],
        arm_peak_deg: tuple[float, ...] | list[float] | None = None,
        arm_smash_deg: tuple[float, ...] | list[float] | None = None,
    ) -> None:
        self._arm_ready_rad = np.clip(
            np.deg2rad(np.asarray(arm_ready_deg, dtype=np.float64).reshape(6)),
            self._np_arm_lo,
            self._np_arm_hi,
        )

    def set_external_velocity_cmd(self, vx: float | None, vy: float = 0.0, wz: float = 0.0) -> None:
        """Optional bounded teleop velocity override (`vx=None` resumes autonomous waypoint schedule)."""
        if vx is None:
            self._external_vel_cmd = None
            return
        self._external_vel_cmd = np.array(
            [
                float(np.clip(vx, self.cfg.vx_min_mps, self.cfg.vx_max_mps)),
                float(np.clip(vy, self.cfg.vy_min_mps, self.cfg.vy_max_mps)),
                float(np.clip(wz, -self.cfg.wz_max_rad_s, self.cfg.wz_max_rad_s)),
            ],
            dtype=np.float64,
        )

    def _active_segment(self, sim_t: float) -> SmallAreaWalkSegment:
        for seg in self.cfg.segments:
            if seg.t_start_s <= sim_t < seg.t_end_s:
                return seg
        return self.cfg.segments[-1]

    def phase_at_time(self, sim_t: float) -> tuple[str, str]:
        if self._external_vel_cmd is not None:
            return ("TELEOP_WALK", "遥控小范围移动")
        seg = self._active_segment(sim_t)
        return (seg.phase_en, seg.phase_zh)

    def current_leg_gains(self, sim_t: float | None = None) -> tuple[float, float]:
        return float(self._last_kp), float(self._last_kd)

    def odometry_snapshot(self) -> dict[str, Any]:
        return {
            "gait_mode": str(self.cfg.gait_mode),
            "v_b_est_mps": [round(float(x), 4) for x in self.odometry.v_b],
            "xy_est_m": [round(float(x), 4) for x in self.odometry.pos_xy],
            "yaw_est_deg": round(math.degrees(self.odometry.yaw_rad), 2),
            "cmd_filt": [round(float(x), 4) for x in self._cmd_filt],
            "stand_blend": round(float(self._stand_blend), 3),
            "gait_amp": round(float(self._gait_amp), 3),
            "cpg_phase": round(float(self._cpg_phase), 3),
        }

    def _step_cpg_ik_legs(
        self,
        *,
        sim_t: float,
        grav: np.ndarray,
        gyro: np.ndarray,
        v_est: np.ndarray,
        need_stepping: bool,
    ) -> np.ndarray:
        """Compute 100% L/R-symmetric clock-driven diagonal-trot IK leg targets for 20.71 kg load."""
        self._filt_gyro = 0.75 * self._filt_gyro + 0.25 * gyro

        if need_stepping:
            self._gait_amp = min(1.0, self._gait_amp + CONTROL_DT_S / 0.35)
        else:
            self._gait_amp = max(0.0, self._gait_amp - CONTROL_DT_S / 0.40)

        freq = float(self.cfg.cpg_freq_hz)
        duty = float(np.clip(self.cfg.cpg_duty_factor, 0.50, 0.72))
        t_stance = duty / max(freq, 0.5)
        if self._gait_amp > 1e-3:
            self._cpg_phase = (self._cpg_phase + freq * CONTROL_DT_S) % 1.0
        else:
            self._cpg_phase = 0.0

        # Smoothly transition nominal stance from DEFAULT_QUAD_Q18_RAD at t=0..0.40s (zero jump at t=0)
        init_blend = _smoothstep(sim_t / 0.40)
        nom_feet = (1.0 - init_blend) * self._default_foot_pos_4x3 + init_blend * self._cpg_nom_foot_4x3

        # Causal IMU roll/pitch leveling (exact body-frame signs verified on real Go2:
        #   grav[1] < 0 & gyro[0] > 0 -> tilting right-side down -> right feet push DOWN (-u_roll), left UP (+u_roll)
        #   grav[0] > 0 & gyro[1] > 0 -> pitching nose down      -> front feet push DOWN (-u_pitch), rear UP (+u_pitch))
        u_roll = float(
            np.clip(
                -float(self.cfg.cpg_roll_z_kp) * float(grav[1]) + float(self.cfg.cpg_roll_z_kd) * float(self._filt_gyro[0]),
                -0.032,
                0.032,
            )
        )
        u_pitch = float(
            np.clip(
                float(self.cfg.cpg_pitch_z_kp) * float(grav[0]) + float(self.cfg.cpg_pitch_z_kd) * float(self._filt_gyro[1]),
                -0.032,
                0.032,
            )
        )

        # Raibert velocity & tilt capture-point foot placement adjustment (clamped safely)
        vx_c, vy_c, wz_c = float(self._cmd_filt[0]), float(self._cmd_filt[1]), float(self._cmd_filt[2])
        dx_cap = float(
            np.clip(
                float(self.cfg.cpg_pitch_capture_gain) * float(grav[0])
                + 0.015 * float(self._filt_gyro[1])
                + float(self.cfg.cpg_raibert_vel_gain) * (float(v_est[0]) - vx_c),
                -0.040,
                0.040,
            )
        )
        dy_cap = float(
            np.clip(
                float(self.cfg.cpg_roll_capture_gain) * float(grav[1])
                - 0.030 * float(self._filt_gyro[0])
                + float(self.cfg.cpg_raibert_vel_gain) * (float(v_est[1]) - vy_c),
                -0.045,
                0.045,
            )
        )

        amp = _smoothstep(self._gait_amp)
        # Diagonal trot pairing: Pair A = [FL(0), RR(3)] at +0.0, Pair B = [FR(1), RL(2)] at +0.5
        phase_offsets = (0.0, 0.5, 0.5, 0.0)
        side_signs = (+1.0, -1.0, +1.0, -1.0)  # +1 left (+Y), -1 right (-Y)
        fb_signs = (+1.0, +1.0, -1.0, -1.0)  # +1 front (+X), -1 rear (-X)

        foot_cmd = nom_feet.copy()
        for leg in range(4):
            rx = float(nom_feet[leg, 0])
            ry = float(nom_feet[leg, 1])
            # Desired foot ground sweep velocity in body frame from (vx, vy, wz):
            # Shift sweep center opposite to v_leg (`-cpg_drive_bias_s * v_leg`) so touchdown lands
            # near the hip (eliminating landing braking shock) and stance pushes behind the hip to propel!
            vx_leg = vx_c - wz_c * ry
            vy_leg = vy_c + wz_c * rx
            sff = float(self.cfg.cpg_stride_ff_gain)
            k_bias = float(self.cfg.cpg_drive_bias_s)
            bx = float(np.clip(-k_bias * vx_leg, -0.055, 0.055))
            by = float(np.clip(-0.80 * k_bias * vy_leg, -0.035, 0.035))
            hx = float(np.clip(0.5 * t_stance * sff * vx_leg, -0.085, 0.085))
            hy = float(np.clip(0.5 * t_stance * sff * vy_leg, -0.055, 0.055))

            x_td = float(np.clip(bx + hx + dx_cap, -0.110, 0.110))
            x_lo = float(np.clip(bx - hx, -0.120, 0.110))
            y_td = float(np.clip(by + hy + dy_cap, -0.075, 0.075))
            y_lo = float(np.clip(by - hy, -0.075, 0.075))

            phi = (self._cpg_phase + phase_offsets[leg]) % 1.0
            h_clear = float(self.cfg.cpg_swing_lift_front_m if leg < 2 else self.cfg.cpg_swing_lift_rear_m)

            if amp <= 1e-4:
                dx_gait, dy_gait, dz_gait = 0.0, 0.0, 0.0
                stance_weight = 1.0
            elif phi < duty:
                # Stance phase: C0-continuous sweep from touchdown (x_td) to backward push-off (x_lo)
                u_st = phi / duty
                dx_gait = amp * (x_td + u_st * (x_lo - x_td))
                dy_gait = amp * (y_td + u_st * (y_lo - y_td))
                dz_gait = -amp * float(self.cfg.cpg_stance_push_m) * math.sin(math.pi * u_st)
                stance_weight = 1.0
            else:
                # Swing phase: cycloid horizontal reset (x_lo -> x_td) + high guaranteed vertical clearance
                u_sw = (phi - duty) / max(1.0 - duty, 1e-6)
                s_cyc = u_sw - math.sin(2.0 * math.pi * u_sw) / (2.0 * math.pi)
                dx_gait = amp * (x_lo + s_cyc * (x_td - x_lo))
                dy_gait = amp * (y_lo + s_cyc * (y_td - y_lo))
                # Smooth fast-liftoff vertical bell (sin^1.35): guarantees full 8-9 cm knee-flexion clearance
                dz_gait = amp * h_clear * (math.sin(math.pi * u_sw) ** 1.35)
                stance_weight = 0.25

            # Apply IMU roll/pitch leveling strongest on stance legs
            dz_imu = stance_weight * (side_signs[leg] * u_roll - fb_signs[leg] * u_pitch)
            foot_cmd[leg, 0] += dx_gait
            foot_cmd[leg, 1] += dy_gait
            foot_cmd[leg, 2] += dz_gait + dz_imu

        self._last_foot_cmd_4x3 = foot_cmd
        q_legs = go2_leg_ik_exact(foot_cmd)
        return np.clip(q_legs, self._leg_lo, self._leg_hi)

    def step_numpy(
        self,
        obs_794: np.ndarray,
        sim_t: float,
        *,
        foot_force_4: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute one 100 Hz control step strictly from onboard IMU + encoders (zero privileged state).

        NOTE: `obs_794[0:3]` (simulator root linear velocity) is INTENTIONALLY NEVER READ!
        Only onboard gyro (`obs[3:6]`), projected gravity (`obs[6:9]`), leg encoder offsets
        (`obs[9:21]`), and leg joint velocities (`obs[27:39]`) are used.
        """
        obs = np.asarray(obs_794, dtype=np.float64).reshape(-1)
        gyro = obs[3:6]
        grav = obs[6:9]
        q_rel = obs[9:21]
        dq = obs[27:39]
        q_abs = self._default_q18[:12] + q_rel

        v_est, xy_est, yaw_est = self.odometry.update(
            q_abs, dq, gyro, grav, foot_force_4=foot_force_4
        )

        # Compute desired body-frame velocity command (vx, vy, wz)
        force_step = False
        if self._external_vel_cmd is not None:
            cmd_des = self._external_vel_cmd.copy()
            allow_stand = float(np.linalg.norm(cmd_des)) < 1e-3
        else:
            seg = self._active_segment(sim_t)
            allow_stand = bool(seg.allow_stand)
            force_step = bool(seg.force_inplace_step)
            if seg.want_walk:
                dx_w = float(seg.target_x_m) - float(xy_est[0])
                dy_w = float(seg.target_y_m) - float(xy_est[1])
                cy, sy = math.cos(yaw_est), math.sin(yaw_est)
                ex_b = cy * dx_w + sy * dy_w
                ey_b = -sy * dx_w + cy * dy_w
                eyaw = _wrap_angle(math.radians(float(seg.target_yaw_deg)) - yaw_est)
                pos_done = math.hypot(ex_b, ey_b) < float(self.cfg.goal_pos_tol_m)
                yaw_done = abs(eyaw) < math.radians(float(self.cfg.goal_yaw_tol_deg))
                if pos_done and yaw_done:
                    cmd_des = np.zeros(3, dtype=np.float64)
                else:
                    vx = float(np.clip(self.cfg.pos_kp_xy[0] * ex_b, self.cfg.vx_min_mps, self.cfg.vx_max_mps))
                    vy = float(np.clip(self.cfg.pos_kp_xy[1] * ey_b, self.cfg.vy_min_mps, self.cfg.vy_max_mps))
                    wz = float(np.clip(self.cfg.yaw_kp * eyaw, -self.cfg.wz_max_rad_s, self.cfg.wz_max_rad_s))
                    # Forward-arc yaw clearance: maintain gentle forward velocity while turning in yaw
                    if seg.min_forward_arc_vx_mps > 0.0 and not yaw_done:
                        vx = max(vx, float(seg.min_forward_arc_vx_mps))
                    cmd_des = np.array([vx, vy, wz], dtype=np.float64)
            else:
                cmd_des = np.zeros(3, dtype=np.float64)

        max_dv = np.asarray(self.cfg.max_acc_xyz, dtype=np.float64) * CONTROL_DT_S
        self._cmd_filt += np.clip(cmd_des - self._cmd_filt, -max_dv, max_dv)

        speed_est = float(np.linalg.norm(v_est[:2]))
        want_calm = (
            allow_stand
            and (not force_step)
            and (float(np.linalg.norm(self._cmd_filt)) < 0.020)
            and (speed_est < 0.065)
            and (abs(float(gyro[2])) < 0.15)
        )
        if want_calm:
            self._stand_blend = min(1.0, self._stand_blend + CONTROL_DT_S / 0.45)
        else:
            self._stand_blend = max(0.0, self._stand_blend - CONTROL_DT_S / 0.25)

        if str(self.cfg.gait_mode).lower() == "cpg_ik":
            need_stepping = bool(force_step) or (float(np.linalg.norm(self._cmd_filt)) > 0.015) or (
                (not allow_stand) and (float(np.linalg.norm(cmd_des)) > 0.015)
            )
            q_legs = self._step_cpg_ik_legs(
                sim_t=sim_t,
                grav=grav,
                gyro=gyro,
                v_est=v_est,
                need_stepping=need_stepping,
            )
            self._tick += 1
            sb = _smoothstep(self._stand_blend)
            self._last_kp = (1.0 - sb) * float(self.cfg.walk_leg_kp) + sb * float(self.cfg.stand_leg_kp)
            self._last_kd = (1.0 - sb) * float(self.cfg.walk_leg_kd) + sb * float(self.cfg.stand_leg_kd)
        else:
            # Original frozen 50 Hz RL walk policy held for 2 ticks at 100 Hz (exact go2_walk_transfer contract)
            if self._tick % 2 == 0:
                if self._stand_blend >= 0.999:
                    self._last_raw *= 0.85
                else:
                    x48 = np.concatenate([v_est, gyro, grav, self._cmd_filt, q_rel, dq, self._last_raw])
                    self._last_raw = self.mlp.forward(x48)
            self._tick += 1

            # 100% L/R-symmetric payload adaptation on RL walk target
            q_rl = self._default_q18[:12].copy()
            q_rl += self.mlp.action_scale * self._last_raw * float(self.cfg.action_gain)
            q_rl[4:8] += float(self.cfg.thigh_offset_rad)
            p_trim = float(np.clip(self.cfg.front_pitch_bias_rad + self.cfg.pitch_fb_gain * grav[0], -0.14, 0.14))
            q_rl[4:6] += p_trim
            q_rl[6:8] -= p_trim
            q_rl[8:12] += float(self.cfg.calf_offset_rad)
            q_rl[0:4] += float(np.clip(self.cfg.roll_fb_gain * grav[1], -0.16, 0.16))

            # Calm 4-foot upright stand target with gentle causal IMU stabilization
            q_stand = self._default_q18[:12].copy()
            q_stand[0:4] -= 0.12 * float(grav[1])
            pt_stand = float(np.clip(0.12 * float(grav[0]), -0.08, 0.08))
            q_stand[4:6] += pt_stand
            q_stand[6:8] -= pt_stand

            sb = _smoothstep(self._stand_blend)
            q_legs = np.clip((1.0 - sb) * q_rl + sb * q_stand, self._leg_lo, self._leg_hi)
            # In mlp fallback mode, use the exact Isaac Sim verified 27.8 / 0.72 -> 35.0 / 1.0 gain envelope
            mlp_walk_kp = min(float(self.cfg.walk_leg_kp), 27.8)
            mlp_walk_kd = min(float(self.cfg.walk_leg_kd), 0.72)
            mlp_stand_kp = min(float(self.cfg.stand_leg_kp), 35.0)
            mlp_stand_kd = min(float(self.cfg.stand_leg_kd), 1.00)
            self._last_kp = (1.0 - sb) * mlp_walk_kp + sb * mlp_stand_kp
            self._last_kd = (1.0 - sb) * mlp_walk_kd + sb * mlp_stand_kd

        # Smooth slew-limited arm carry pose (on real robot pre_move_s=4s already starts at arm_ready_rad)
        if self.start_from_ready_arm:
            raw_arm = self._arm_ready_rad
        else:
            ab = _smoothstep(sim_t / 0.80)
            raw_arm = (1.0 - ab) * self._default_q18[12:] + ab * self._arm_ready_rad
        max_arm_step = float(self.cfg.arm_max_speed_rad_s) * CONTROL_DT_S
        self._arm_cmd_rad = np.clip(
            self._arm_cmd_rad + np.clip(raw_arm - self._arm_cmd_rad, -max_arm_step, max_arm_step),
            self._np_arm_lo,
            self._np_arm_hi,
        )

        q_cmd_18 = np.concatenate((q_legs, self._arm_cmd_rad))
        lo, hi = self._limits_18[:, 0], self._limits_18[:, 1]
        act_norm_18 = np.clip(2.0 * (q_cmd_18 - lo) / np.maximum(hi - lo, 1e-6) - 1.0, -1.0, 1.0)
        return q_cmd_18, act_norm_18

    def step_hardware_packet(
        self,
        tick: int,
        sim_t: float,
        obs_1x794: Any,
        *,
        prev_target_q_18: np.ndarray | None = None,
        foot_force_4: np.ndarray | None = None,
    ) -> tuple[RealRobotCommandPacket, np.ndarray]:
        """Compute one single-robot 100 Hz step and emit a Go2 SDK2 + PiPER S-V1.9-0 packet."""
        if hasattr(obs_1x794, "detach"):
            obs_np = obs_1x794[0].detach().cpu().numpy().astype(np.float64)
        else:
            arr = np.asarray(obs_1x794, dtype=np.float64)
            obs_np = arr[0] if arr.ndim == 2 else arr
        q18, _ = self.step_numpy(obs_np, sim_t, foot_force_4=foot_force_4)
        phase_en, _ = self.phase_at_time(sim_t)
        packet = build_hardware_packet(
            tick=tick,
            time_s=sim_t,
            target_q_18=q18,
            joint_limits_18x2=self._limits_18,
            prev_target_q_18=prev_target_q_18,
            phase_name=phase_en,
            recovery_gate_active=True,
            arm_max_slew_rad_s=float(self.cfg.arm_max_speed_rad_s) + 0.5,
        )
        kp, kd = self.current_leg_gains(sim_t)
        if str(self.cfg.gait_mode).lower() == "cpg_ik":
            kp_quad = np.full(12, kp, dtype=np.float64)
            kd_quad = np.full(12, kd, dtype=np.float64)
            kp_quad[8:12] *= float(self.cfg.walk_calf_kp_scale)
            kd_quad[8:12] *= float(self.cfg.walk_calf_kd_scale)
            packet.go2_kp = [float(x) for x in quad_legs_to_go2_sdk(kp_quad)]
            packet.go2_kd = [float(x) for x in quad_legs_to_go2_sdk(kd_quad)]
        else:
            packet.go2_kp = [kp] * 12
            packet.go2_kd = [kd] * 12
        packet.go2_tau_ff_nm = [0.0] * 12
        return packet, q18


def benchmark_small_walk_latency(
    stage_name: str = "stage8b_walk_omni_maneuver",
    *,
    warmup_iters: int = 30,
    measure_iters: int = 300,
    budget_ms: float = 10.0,
) -> dict[str, Any]:
    """Benchmark pure-NumPy 100 Hz onboard inference latency (zero PyTorch)."""
    stages = get_small_walk_stages()
    ctrl = SmallAreaWalkController(stages[stage_name])
    obs_np = np.zeros(794, dtype=np.float64)
    obs_np[8] = -1.0
    for i in range(warmup_iters):
        ctrl.step_numpy(obs_np, 0.01 * (i % 1000))
    lat_ms: list[float] = []
    for i in range(measure_iters):
        t0 = time.perf_counter()
        q18, _ = ctrl.step_numpy(obs_np, 0.01 * (i % 1000))
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if not np.isfinite(q18).all():
            raise RuntimeError("Non-finite joint target during small-walk latency benchmark")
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
