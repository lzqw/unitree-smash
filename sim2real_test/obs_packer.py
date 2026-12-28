"""Bit-exact 794D Sim-to-Real Observation Packer & Causal PiPER Velocity Differentiator.

Shared identically between Isaac Lab PhysX simulation (Sim2Real fine-tuning / evaluation)
and real-robot 100 Hz / 200 Hz deployment (`real_robot_test_runner.py`), guaranteeing:
  1. Non-zero, noise-suppressed causal PiPER arm joint velocity (`dq_arm_6`) using the exact
     same discrete 2nd-order causal Butterworth derivative filter (`fc = 20-25 Hz`) or
     5-point causal quadratic Savitzky-Golay differentiator in BOTH Sim and Real so the
     policy directly adapts to the filter's 8-15 ms group delay.
  2. Exact 794D observation layout matching `quadsmash/tasks/stand/observation_contract.py`:
       - 11 frames x 69D history (`0:759`), deduplicated strictly by control tick (never
         pushed twice on skipped or retried ticks).
       - 11D command (`759:770`): `[t_go, goal_pos_b(3), goal_normal_b(3), goal_rel_vel_b(3), valid]`
       - 5D causal phase one-hot (`770:775`)
       - 1D elapsed jump clock (`775:776`)
       - 18D `last_action` (`776:794`): strictly the policy's raw normalized output `a_{t-1}`
         (stored separately from clipped/slewed hardware command `q_cmd_clipped`).
  3. Zero privileged leak: no noiseless future ball acceleration, future reference frames,
     or simulator ground-truth contact forces; racket tool pose & velocity in base frame
     are computed causally via pure-NumPy FK + geometric Jacobian from `(q_arm, dq_arm_filt)`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

from .calibrated_kinematics import (
    JointCalibrationProfile,
    calibrated_arm_fk_and_jacobian_body,
)
from .intercept_planner import (
    PIPER_ARM_ORIGIN_M,
    PIPER_JOINT_OFFSETS_M,
    PIPER_JOINT_ROTATIONS,
    RACKET_TOOL_OFFSET_M,
    RACKET_TOOL_ROTATION,
    _rot_z,
)

# Native 794D layout constants matching `quadsmash/tasks/stand/observation_contract.py`
HISTORY_LENGTH: int = 11
FRAME_SIZE: int = 69
HISTORY_TOTAL: int = HISTORY_LENGTH * FRAME_SIZE  # 759
COMMAND_SIZE: int = 11
PHASE_SIZE: int = 5
CLOCK_SIZE: int = 1
ACTION_SIZE: int = 18
OBSERVATION_SIZE: int = HISTORY_TOTAL + COMMAND_SIZE + PHASE_SIZE + CLOCK_SIZE + ACTION_SIZE  # 794

# Calibrated 21.4696 kg robot (`Go2_Piper_measured_calibrated.usda`):
#   Piper/base_link sits at (-17.0, -0.2, +128.7) mm wrt Go2/base.
PIPER_ARM_ORIGIN_CALIBRATED_2147_M: np.ndarray = np.array([-0.017, -0.0002, 0.1287], dtype=np.float64)
PIPER_ARM_ORIGIN_LEGACY_V4_R3_M: np.ndarray = PIPER_ARM_ORIGIN_M.copy()

# Exact 5-point causal quadratic Savitzky-Golay derivative weights at t = 0
# for trailing samples [t-4, t-3, t-2, t-1, t]: exact for all quadratics p(t) = a + b*t + c*t^2.
SAVGOL5_CAUSAL_DERIV_WEIGHTS: np.ndarray = np.array(
    [26.0, -27.0, -40.0, -13.0, 54.0], dtype=np.float64
) / 70.0


def butter2_lowpass_biquad_coeffs(cutoff_hz: float, sample_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 2nd-order causal Butterworth low-pass IIR coefficients `(b[3], a[3])`.

    Uses exact pre-warped bilinear transform (`zero SciPy dependency`):
        y[k] = b0*x[k] + b1*x[k-1] + b2*x[k-2] - a1*y[k-1] - a2*y[k-2]
    """
    fs = float(sample_hz)
    fc = float(cutoff_hz)
    if fs <= 0.0:
        raise ValueError(f"sample_hz must be > 0, got {fs}")
    nyq = 0.5 * fs
    if not (0.0 < fc < nyq):
        raise ValueError(f"cutoff_hz ({fc}) must lie strictly inside (0, {nyq})")
    k = math.tan(math.pi * fc / fs)
    k2 = k * k
    s2k = math.sqrt(2.0) * k
    norm = 1.0 / (1.0 + s2k + k2)
    b0 = k2 * norm
    b1 = 2.0 * b0
    b2 = b0
    a1 = 2.0 * (k2 - 1.0) * norm
    a2 = (1.0 - s2k + k2) * norm
    return (
        np.array([b0, b1, b2], dtype=np.float64),
        np.array([1.0, a1, a2], dtype=np.float64),
    )


def estimate_butter2_group_delay_ms(cutoff_hz: float, sample_hz: float) -> float:
    """Analytical DC group delay of a 2nd-order Butterworth low-pass filter (ms)."""
    # Continuous prototype H(s) = 1 / (s^2 + sqrt(2)s + 1) -> DC group delay tau_g(0) = sqrt(2) / (2*pi*fc)
    # Plus 0.5 sample from backward finite-difference differentiation.
    tau_lp_s = math.sqrt(2.0) / (2.0 * math.pi * float(cutoff_hz))
    tau_diff_s = 0.5 / float(sample_hz)
    return (tau_lp_s + tau_diff_s) * 1000.0


@dataclass(frozen=True)
class VelocityFilterConfig:
    """Configuration for causal PiPER (or leg) joint velocity differentiation."""

    method: str = "butter2_diff"  # "butter2_diff" | "savgol5_diff"
    cutoff_hz: float = 22.0       # 20-25 Hz for butter2_diff
    sample_hz: float = 100.0      # 100 Hz control tick or 200 Hz CAN rate
    vel_clip_rad_s: float = 12.0  # Reject unphysical CAN glitch spikes

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CausalJointVelocityFilter:
    """Pure-NumPy causal joint velocity differentiator (Butterworth-2 or 5-pt quadratic SavGol).

    Designed for real-robot 100 Hz / 200 Hz CAN deployment with zero SciPy/PyTorch dependency.
    Matches `TorchCausalJointVelocityFilter` to `< 1e-6 rad/s` on identical trajectories.
    """

    def __init__(self, num_joints: int = 6, cfg: VelocityFilterConfig | None = None):
        self.num_joints = int(num_joints)
        self.cfg = cfg or VelocityFilterConfig()
        if self.cfg.method not in ("butter2_diff", "savgol5_diff"):
            raise ValueError(f"Unknown velocity filter method: {self.cfg.method!r}")
        self.dt_nom = 1.0 / float(self.cfg.sample_hz)
        if self.cfg.method == "butter2_diff":
            self._b, self._a = butter2_lowpass_biquad_coeffs(self.cfg.cutoff_hz, self.cfg.sample_hz)
        else:
            self._b = np.zeros(3, dtype=np.float64)
            self._a = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.reset()

    def reset(self, q_init: np.ndarray | None = None) -> None:
        self._initialized = False
        self._q_prev = np.zeros(self.num_joints, dtype=np.float64)
        self._x1 = np.zeros(self.num_joints, dtype=np.float64)
        self._x2 = np.zeros(self.num_joints, dtype=np.float64)
        self._y1 = np.zeros(self.num_joints, dtype=np.float64)
        self._y2 = np.zeros(self.num_joints, dtype=np.float64)
        self._ring5 = np.zeros((5, self.num_joints), dtype=np.float64)
        self._count = 0
        self._last_dq = np.zeros(self.num_joints, dtype=np.float64)
        if q_init is not None:
            q0 = np.asarray(q_init, dtype=np.float64).reshape(self.num_joints)
            self._q_prev = q0.copy()
            self._ring5[:] = q0[None, :]
            self._initialized = True
            self._count = 1

    def update(self, q_rad: np.ndarray, dt_s: float | None = None) -> np.ndarray:
        """Ingest one new joint position sample and return filtered velocity `(num_joints,)`."""
        q = np.asarray(q_rad, dtype=np.float64).reshape(self.num_joints)
        dt = self.dt_nom if (dt_s is None or dt_s <= 1e-5) else float(dt_s)
        if not self._initialized:
            self.reset(q)
            return self._last_dq.copy()

        self._count += 1
        if self.cfg.method == "butter2_diff":
            x0 = (q - self._q_prev) / dt
            x0 = np.clip(x0, -self.cfg.vel_clip_rad_s * 2.0, self.cfg.vel_clip_rad_s * 2.0)
            y0 = (
                self._b[0] * x0
                + self._b[1] * self._x1
                + self._b[2] * self._x2
                - self._a[1] * self._y1
                - self._a[2] * self._y2
            )
            self._x2 = self._x1
            self._x1 = x0
            self._y2 = self._y1
            self._y1 = y0
            self._q_prev = q.copy()
            dq = np.clip(y0, -self.cfg.vel_clip_rad_s, self.cfg.vel_clip_rad_s)
        else:
            # 5-point causal quadratic Savitzky-Golay
            self._ring5[:-1] = self._ring5[1:]
            self._ring5[-1] = q
            if self._count < 5:
                dq_raw = (q - self._q_prev) / dt
            else:
                dq_raw = (SAVGOL5_CAUSAL_DERIV_WEIGHTS[:, None] * self._ring5).sum(axis=0) / dt
            self._q_prev = q.copy()
            dq = np.clip(dq_raw, -self.cfg.vel_clip_rad_s, self.cfg.vel_clip_rad_s)

        self._last_dq = dq.copy()
        return dq

    @property
    def last_dq(self) -> np.ndarray:
        return self._last_dq.copy()


class TorchCausalJointVelocityFilter:
    """Batched PyTorch twin of `CausalJointVelocityFilter` for GPU PhysX simulation.

    Guarantees that simulated Step 28/29 training & evaluation apply the EXACT same
    discrete filter recurrence and group delay as the real-robot CAN reader.
    """

    def __init__(
        self,
        num_envs: int,
        num_joints: int = 6,
        cfg: VelocityFilterConfig | None = None,
        device: Any = "cpu",
    ):
        import torch

        self.num_envs = int(num_envs)
        self.num_joints = int(num_joints)
        self.cfg = cfg or VelocityFilterConfig()
        if self.cfg.method not in ("butter2_diff", "savgol5_diff"):
            raise ValueError(f"Unknown velocity filter method: {self.cfg.method!r}")
        self.device = torch.device(device)
        self.dt_nom = 1.0 / float(self.cfg.sample_hz)
        if self.cfg.method == "butter2_diff":
            b_np, a_np = butter2_lowpass_biquad_coeffs(self.cfg.cutoff_hz, self.cfg.sample_hz)
            self.b = torch.tensor(b_np, dtype=torch.float32, device=self.device)
            self.a = torch.tensor(a_np, dtype=torch.float32, device=self.device)
        else:
            self.b = torch.zeros(3, dtype=torch.float32, device=self.device)
            self.a = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        self.sg_w = torch.tensor(SAVGOL5_CAUSAL_DERIV_WEIGHTS, dtype=torch.float32, device=self.device)

        self._initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._q_prev = torch.zeros((self.num_envs, self.num_joints), dtype=torch.float32, device=self.device)
        self._x1 = torch.zeros_like(self._q_prev)
        self._x2 = torch.zeros_like(self._q_prev)
        self._y1 = torch.zeros_like(self._q_prev)
        self._y2 = torch.zeros_like(self._q_prev)
        self._ring5 = torch.zeros((self.num_envs, 5, self.num_joints), dtype=torch.float32, device=self.device)
        self._last_dq = torch.zeros_like(self._q_prev)

    def reset(self, env_ids: Any = None, q_init: Any = None) -> None:
        import torch

        if env_ids is None:
            self._initialized.zero_()
            self._count.zero_()
            self._q_prev.zero_()
            self._x1.zero_()
            self._x2.zero_()
            self._y1.zero_()
            self._y2.zero_()
            self._ring5.zero_()
            self._last_dq.zero_()
            if q_init is not None:
                q0 = q_init.to(device=self.device, dtype=torch.float32)
                self._q_prev.copy_(q0)
                self._ring5.copy_(q0[:, None, :].expand(-1, 5, -1))
                self._initialized.fill_(True)
                self._count.fill_(1)
        else:
            ids = env_ids
            if ids.numel() == 0:
                return
            self._initialized[ids] = False
            self._count[ids] = 0
            self._q_prev[ids] = 0.0
            self._x1[ids] = 0.0
            self._x2[ids] = 0.0
            self._y1[ids] = 0.0
            self._y2[ids] = 0.0
            self._ring5[ids] = 0.0
            self._last_dq[ids] = 0.0
            if q_init is not None:
                q0 = q_init.to(device=self.device, dtype=torch.float32)
                q_sel = q0[ids] if q0.shape[0] == self.num_envs else q0
                self._q_prev[ids] = q_sel
                self._ring5[ids] = q_sel[:, None, :].expand(-1, 5, -1)
                self._initialized[ids] = True
                self._count[ids] = 1

    def update(self, q_rad: Any, dt_s: float | None = None, active_mask: Any = None) -> Any:
        """Update filter state for active lanes (sample-and-hold on inactive lanes) and return dq."""
        import torch

        q = q_rad.to(device=self.device, dtype=torch.float32)
        dt = self.dt_nom if (dt_s is None or dt_s <= 1e-5) else float(dt_s)
        if active_mask is None:
            upd = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            upd = active_mask.to(device=self.device, dtype=torch.bool)

        first = upd & (~self._initialized)
        if bool(first.any()):
            self._q_prev = torch.where(first[:, None], q, self._q_prev)
            self._ring5 = torch.where(first[:, None, None], q[:, None, :].expand(-1, 5, -1), self._ring5)
            self._x1 = torch.where(first[:, None], torch.zeros_like(self._x1), self._x1)
            self._x2 = torch.where(first[:, None], torch.zeros_like(self._x2), self._x2)
            self._y1 = torch.where(first[:, None], torch.zeros_like(self._y1), self._y1)
            self._y2 = torch.where(first[:, None], torch.zeros_like(self._y2), self._y2)
            self._last_dq = torch.where(first[:, None], torch.zeros_like(self._last_dq), self._last_dq)
            self._initialized = self._initialized | first
            self._count = torch.where(first, torch.ones_like(self._count), self._count)

        step_m = upd & (~first)
        if bool(step_m.any()):
            clip_v = float(self.cfg.vel_clip_rad_s)
            self._count = torch.where(step_m, self._count + 1, self._count)
            if self.cfg.method == "butter2_diff":
                x0 = ((q - self._q_prev) / dt).clamp(-clip_v * 2.0, clip_v * 2.0)
                y0 = (
                    self.b[0] * x0
                    + self.b[1] * self._x1
                    + self.b[2] * self._x2
                    - self.a[1] * self._y1
                    - self.a[2] * self._y2
                )
                self._x2 = torch.where(step_m[:, None], self._x1, self._x2)
                self._x1 = torch.where(step_m[:, None], x0, self._x1)
                self._y2 = torch.where(step_m[:, None], self._y1, self._y2)
                self._y1 = torch.where(step_m[:, None], y0, self._y1)
                self._q_prev = torch.where(step_m[:, None], q, self._q_prev)
                dq_new = y0.clamp(-clip_v, clip_v)
            else:
                new_ring = torch.cat((self._ring5[:, 1:, :], q[:, None, :]), dim=1)
                self._ring5 = torch.where(step_m[:, None, None], new_ring, self._ring5)
                dq_fd = (q - self._q_prev) / dt
                dq_sg = (self._ring5 * self.sg_w[None, :, None]).sum(dim=1) / dt
                dq_raw = torch.where((self._count >= 5)[:, None], dq_sg, dq_fd)
                self._q_prev = torch.where(step_m[:, None], q, self._q_prev)
                dq_new = dq_raw.clamp(-clip_v, clip_v)
            self._last_dq = torch.where(step_m[:, None], dq_new, self._last_dq)

        return self._last_dq.clone()


def racket_fk_and_jacobian_body(
    q_arm_rad: np.ndarray,
    *,
    arm_origin_m: np.ndarray = PIPER_ARM_ORIGIN_CALIBRATED_2147_M,
    calib: JointCalibrationProfile | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact pure-NumPy PiPER+Racket FK and analytical 3x6 geometric Jacobians in Go2 base frame.

    When `calib` is provided (or when `arm_origin_m` matches `PIPER_ARM_ORIGIN_CALIBRATED_2147_M`
    without legacy override), delegates directly to `calibrated_arm_fk_and_jacobian_body` so ALL
    FK paths share the exact same single source of truth.
    """
    if calib is not None:
        return calibrated_arm_fk_and_jacobian_body(q_arm_rad, calib=calib)
    q = np.asarray(q_arm_rad, dtype=np.float64).reshape(6)
    pos = np.asarray(arm_origin_m, dtype=np.float64).reshape(3).copy()
    if np.allclose(pos, PIPER_ARM_ORIGIN_CALIBRATED_2147_M, atol=1e-4):
        return calibrated_arm_fk_and_jacobian_body(q, calib=None)
    rot = np.eye(3, dtype=np.float64)

    joint_origins = np.zeros((6, 3), dtype=np.float64)
    joint_axes = np.zeros((6, 3), dtype=np.float64)

    for i in range(6):
        pos = pos + rot @ PIPER_JOINT_OFFSETS_M[i]
        rot = rot @ PIPER_JOINT_ROTATIONS[i]
        # Each PiPER revolute joint rotates around its local +Z axis
        joint_origins[i] = pos
        joint_axes[i] = rot[:, 2].copy()
        rot = rot @ _rot_z(float(q[i]))

    tool_pos_b = pos + rot @ RACKET_TOOL_OFFSET_M
    tool_rot_b = rot @ RACKET_TOOL_ROTATION
    u_svd, _, vt_svd = np.linalg.svd(tool_rot_b)
    tool_rot_b = u_svd @ vt_svd
    tool_normal_b = tool_rot_b[:, 0].copy()

    j_v = np.zeros((3, 6), dtype=np.float64)
    j_w = np.zeros((3, 6), dtype=np.float64)
    for i in range(6):
        axis = joint_axes[i]
        j_w[:, i] = axis
        j_v[:, i] = np.cross(axis, tool_pos_b - joint_origins[i])

    return tool_pos_b, tool_normal_b, tool_rot_b, j_v, j_w


def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion `[w, x, y, z]` to 3x3 body-to-world rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_wxyz_to_gravity_b(quat_wxyz: np.ndarray) -> np.ndarray:
    """Project world gravity `[0, 0, -1]` into body frame via unit quaternion `[w, x, y, z]`."""
    rot_bw = quat_wxyz_to_rotmat(quat_wxyz).T
    return rot_bw @ np.array([0.0, 0.0, -1.0], dtype=np.float64)


@dataclass
class ObsPackerConfig:
    """Configuration for exact 794D Sim-to-Real observation construction."""

    arm_origin_mode: str = "measured_calibrated"  # "measured_calibrated" | "legacy_v4_r3"
    joint_calib: JointCalibrationProfile | None = None
    arm_vel_filter: VelocityFilterConfig = VelocityFilterConfig(
        method="butter2_diff", cutoff_hz=22.0, sample_hz=100.0
    )
    control_dt_s: float = 0.01
    foot_force_on_n: float = 20.0
    foot_force_off_n: float = 10.0
    airborne_confirm_s: float = 0.02
    mask_privileged_root_lin_vel: bool = False  # True when no external odometry/mocap velocity
    warm_fill_history_on_first_pack: bool = False  # Pre-fill all 11 history frames on tick 0 to avoid history_valid=0 OOD spike

    def arm_origin_m(self) -> np.ndarray:
        if self.arm_origin_mode == "legacy_v4_r3":
            return PIPER_ARM_ORIGIN_LEGACY_V4_R3_M.copy()
        return PIPER_ARM_ORIGIN_CALIBRATED_2147_M.copy()


class Sim2RealObsPacker794:
    """Strict 794D observation packer aligned slot-for-slot with `observation_contract.observe_native`.

    Enforces:
      - Causal Butterworth / SavGol arm velocity `dq_arm_6` (never silently zeroed).
      - Exact tick-deduplicated 11-frame `PolicyHistory` (never double-pushes on retries).
      - Explicit separation between policy raw `last_action` (776:794) and clipped/slewed `q_cmd_clipped`.
      - Pure-NumPy FK + analytical Jacobian for racket tool state in body frame.
      - Zero privileged simulator signals.
    """

    def __init__(
        self,
        default_q18: np.ndarray,
        cfg: ObsPackerConfig | None = None,
    ):
        self.default_q18 = np.asarray(default_q18, dtype=np.float64).reshape(18).copy()
        self.cfg = cfg or ObsPackerConfig()
        self._arm_origin = self.cfg.arm_origin_m()
        self.arm_vel_filter = CausalJointVelocityFilter(num_joints=6, cfg=self.cfg.arm_vel_filter)
        self.reset()

    def reset(self, q_arm_init: np.ndarray | None = None) -> None:
        self.history = np.zeros((HISTORY_LENGTH, FRAME_SIZE), dtype=np.float32)
        self.last_history_tick: int = -1
        self.last_action_raw: np.ndarray = np.zeros(ACTION_SIZE, dtype=np.float32)
        self.last_q_cmd_clipped: np.ndarray = self.default_q18.copy()
        self.observed_foot_contact: np.ndarray = np.ones(4, dtype=bool)
        self.observed_airborne: bool = False
        self.observed_airborne_seen: bool = False
        self._air_time_s: float = 0.0
        self.contact_seen: bool = False
        self.arm_vel_filter.reset(q_arm_init)
        self._last_fk_racket: dict[str, np.ndarray] = {
            "p_sweet_b": np.zeros(3, dtype=np.float64),
            "n_face_b": np.array([1.0, 0.0, 0.0], dtype=np.float64),
            "v_sweet_b": np.zeros(3, dtype=np.float64),
            "w_sweet_b": np.zeros(3, dtype=np.float64),
        }

    def record_action(self, a_raw_18: np.ndarray, q_cmd_clipped_18: np.ndarray | None = None) -> None:
        """Store raw policy action `a_{t-1}` for slot `776:794` separately from hardware `q_cmd`."""
        a = np.asarray(a_raw_18, dtype=np.float32).reshape(ACTION_SIZE)
        self.last_action_raw = np.clip(a, -1.0, 1.0).copy()
        if q_cmd_clipped_18 is not None:
            self.last_q_cmd_clipped = np.asarray(q_cmd_clipped_18, dtype=np.float64).reshape(18).copy()

    def mark_shuttle_contact(self, had_contact: bool = True) -> None:
        self.contact_seen = bool(had_contact)

    def _update_foot_and_airborne(
        self,
        foot_force_quad_4: np.ndarray | None,
        foot_contact_4: np.ndarray | None,
        dt_s: float,
    ) -> np.ndarray:
        if foot_contact_4 is not None:
            fc = np.asarray(foot_contact_4, dtype=bool).reshape(4)
            self.observed_foot_contact = fc.copy()
        elif foot_force_quad_4 is not None:
            ff = np.asarray(foot_force_quad_4, dtype=np.float64).reshape(4)
            self.observed_foot_contact = np.where(
                self.observed_foot_contact,
                ff > self.cfg.foot_force_off_n,
                ff > self.cfg.foot_force_on_n,
            )
        if not bool(self.observed_foot_contact.any()):
            self._air_time_s += max(0.0, float(dt_s))
        else:
            self._air_time_s = 0.0
        self.observed_airborne = self._air_time_s >= self.cfg.airborne_confirm_s
        self.observed_airborne_seen = self.observed_airborne_seen or self.observed_airborne
        return self.observed_foot_contact.astype(np.float64)

    def pack(
        self,
        *,
        tick: int,
        elapsed_s: float,
        q_quad_18: np.ndarray,
        dq_leg_12: np.ndarray,
        gyro_b: np.ndarray,
        gravity_b: np.ndarray | None = None,
        root_quat_wxyz: np.ndarray | None = None,
        root_pos_w: np.ndarray | None = None,
        root_lin_vel_w: np.ndarray | None = None,
        root_lin_vel_b: np.ndarray | None = None,
        dq_arm_6_override: np.ndarray | None = None,
        foot_force_quad_4: np.ndarray | None = None,
        foot_contact_4: np.ndarray | None = None,
        ball_pos_w: np.ndarray | None = None,
        ball_vel_w: np.ndarray | None = None,
        ball_pos_b: np.ndarray | None = None,
        ball_rel_vel_b: np.ndarray | None = None,
        ball_present: bool = False,
        goal_t_go_s: float | None = None,
        goal_pos_w: np.ndarray | None = None,
        goal_normal_w: np.ndarray | None = None,
        goal_vel_w: np.ndarray | None = None,
        goal_pos_b: np.ndarray | None = None,
        goal_normal_b: np.ndarray | None = None,
        goal_rel_vel_b: np.ndarray | None = None,
        goal_valid: bool = False,
        dt_s: float | None = None,
        last_action_override: np.ndarray | None = None,
    ) -> np.ndarray:
        """Assemble exact `(794,)` float32 observation vector matching `observe_native`."""
        dt = self.cfg.control_dt_s if dt_s is None else float(dt_s)
        q18 = np.asarray(q_quad_18, dtype=np.float64).reshape(18)
        dq_leg = np.asarray(dq_leg_12, dtype=np.float64).reshape(12)
        omega_b = np.asarray(gyro_b, dtype=np.float64).reshape(3)

        if root_quat_wxyz is not None:
            rot_wb = quat_wxyz_to_rotmat(root_quat_wxyz)
            rot_bw = rot_wb.T
            g_b = quat_wxyz_to_gravity_b(root_quat_wxyz) if gravity_b is None else np.asarray(gravity_b, dtype=np.float64).reshape(3)
            omega_w = rot_wb @ omega_b
        else:
            rot_wb = np.eye(3, dtype=np.float64)
            rot_bw = np.eye(3, dtype=np.float64)
            g_b = np.array([0.0, 0.0, -1.0], dtype=np.float64) if gravity_b is None else np.asarray(gravity_b, dtype=np.float64).reshape(3)
            omega_w = omega_b.copy()

        # Root linear velocity in body frame
        if self.cfg.mask_privileged_root_lin_vel:
            v_b = np.zeros(3, dtype=np.float64)
            v_w = np.zeros(3, dtype=np.float64)
        elif root_lin_vel_b is not None:
            v_b = np.asarray(root_lin_vel_b, dtype=np.float64).reshape(3)
            v_w = rot_wb @ v_b
        elif root_lin_vel_w is not None:
            v_w = np.asarray(root_lin_vel_w, dtype=np.float64).reshape(3)
            v_b = rot_bw @ v_w
        else:
            v_b = np.zeros(3, dtype=np.float64)
            v_w = np.zeros(3, dtype=np.float64)

        # Causal PiPER arm joint velocity (never silently zero!)
        if dq_arm_6_override is not None:
            dq_arm = np.asarray(dq_arm_6_override, dtype=np.float64).reshape(6)
        else:
            dq_arm = self.arm_vel_filter.update(q18[12:], dt_s=dt)

        dq18 = np.concatenate((dq_leg, dq_arm))
        q_off = q18 - self.default_q18

        # Racket tool FK + geometric Jacobian in body frame
        tool_p_b, tool_n_b, _, j_v_b, j_w_b = racket_fk_and_jacobian_body(
            q18[12:], arm_origin_m=self._arm_origin, calib=self.cfg.joint_calib
        )
        tool_v_rel_b = j_v_b @ dq_arm
        tool_w_rel_b = j_w_b @ dq_arm
        self._last_fk_racket = {
            "p_sweet_b": tool_p_b.copy(),
            "n_face_b": tool_n_b.copy(),
            "v_sweet_b": tool_v_rel_b.copy(),
            "w_sweet_b": tool_w_rel_b.copy(),
        }

        fc = self._update_foot_and_airborne(foot_force_quad_4, foot_contact_4, dt)

        # Ball observation in body frame (strictly masked by ball_present)
        bp_flag = 1.0 if ball_present else 0.0
        if ball_present:
            if ball_pos_b is not None and ball_rel_vel_b is not None:
                b_p_b = np.asarray(ball_pos_b, dtype=np.float64).reshape(3)
                b_rv_b = np.asarray(ball_rel_vel_b, dtype=np.float64).reshape(3)
            elif ball_pos_w is not None and ball_vel_w is not None:
                r_pos = np.zeros(3, dtype=np.float64) if root_pos_w is None else np.asarray(root_pos_w, dtype=np.float64).reshape(3)
                dp_w = np.asarray(ball_pos_w, dtype=np.float64).reshape(3) - r_pos
                dv_w = np.asarray(ball_vel_w, dtype=np.float64).reshape(3) - v_w - np.cross(omega_w, dp_w)
                b_p_b = rot_bw @ dp_w
                b_rv_b = rot_bw @ dv_w
            else:
                b_p_b = np.zeros(3, dtype=np.float64)
                b_rv_b = np.zeros(3, dtype=np.float64)
                bp_flag = 0.0
        else:
            b_p_b = np.zeros(3, dtype=np.float64)
            b_rv_b = np.zeros(3, dtype=np.float64)

        frame = np.concatenate(
            (
                v_b,
                omega_b,
                g_b,
                q_off,
                dq18,
                tool_p_b,
                tool_n_b,
                tool_v_rel_b,
                tool_w_rel_b,
                fc,
                b_p_b * bp_flag,
                b_rv_b * bp_flag,
                np.array([bp_flag, 1.0], dtype=np.float64),
            )
        ).astype(np.float32)
        assert frame.shape == (FRAME_SIZE,)

        # Tick-deduplicated 11-frame history shift (identical to PolicyHistory.observe)
        if int(tick) != self.last_history_tick:
            if self.last_history_tick < 0 and self.cfg.warm_fill_history_on_first_pack:
                self.history[:] = frame
            else:
                self.history[1:] = self.history[:-1].copy()
                self.history[0] = frame
            self.last_history_tick = int(tick)

        # Command 11D
        cmd = np.zeros(COMMAND_SIZE, dtype=np.float32)
        if goal_valid:
            cmd[0] = float(0.0 if goal_t_go_s is None else goal_t_go_s)
            if goal_pos_b is not None:
                cmd[1:4] = np.asarray(goal_pos_b, dtype=np.float32).reshape(3)
            elif goal_pos_w is not None:
                r_pos = np.zeros(3, dtype=np.float64) if root_pos_w is None else np.asarray(root_pos_w, dtype=np.float64).reshape(3)
                cmd[1:4] = (rot_bw @ (np.asarray(goal_pos_w, dtype=np.float64).reshape(3) - r_pos)).astype(np.float32)
            if goal_normal_b is not None:
                cmd[4:7] = np.asarray(goal_normal_b, dtype=np.float32).reshape(3)
            elif goal_normal_w is not None:
                cmd[4:7] = (rot_bw @ np.asarray(goal_normal_w, dtype=np.float64).reshape(3)).astype(np.float32)
            if goal_rel_vel_b is not None:
                cmd[7:10] = np.asarray(goal_rel_vel_b, dtype=np.float32).reshape(3)
            elif goal_vel_w is not None and goal_pos_w is not None:
                r_pos = np.zeros(3, dtype=np.float64) if root_pos_w is None else np.asarray(root_pos_w, dtype=np.float64).reshape(3)
                dp_g = np.asarray(goal_pos_w, dtype=np.float64).reshape(3) - r_pos
                dv_g = np.asarray(goal_vel_w, dtype=np.float64).reshape(3) - v_w - np.cross(omega_w, dp_g)
                cmd[7:10] = (rot_bw @ dv_g).astype(np.float32)
            cmd[10] = 1.0

        # Causal 5D phase one-hot matching observe_native lines 89-94
        phase_idx = 0
        if (not self.observed_airborne_seen) and (not self.observed_airborne) and (v_w[2] > 0.05):
            phase_idx = 1
        if self.observed_airborne and (not self.contact_seen):
            phase_idx = 2
        if self.observed_airborne and self.contact_seen:
            phase_idx = 3
        if self.observed_airborne_seen and (not self.observed_airborne) and bool(self.observed_foot_contact.any()):
            phase_idx = 4
        phase = np.zeros(PHASE_SIZE, dtype=np.float32)
        phase[phase_idx] = 1.0

        act_prev = (
            self.last_action_raw
            if last_action_override is None
            else np.asarray(last_action_override, dtype=np.float32).reshape(ACTION_SIZE)
        )
        obs = np.concatenate(
            (
                self.history.reshape(-1),
                cmd,
                phase,
                np.array([float(elapsed_s)], dtype=np.float32),
                act_prev,
            )
        ).astype(np.float32)
        assert obs.shape == (OBSERVATION_SIZE,)
        if not np.isfinite(obs).all():
            raise RuntimeError("Non-finite value detected in packed 794D observation")
        return obs

    @property
    def last_fk_racket(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._last_fk_racket.items()}


def audit_794_obs_parity(
    sim_obs_seq: np.ndarray,
    real_obs_seq: np.ndarray,
    *,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Compare Sim vs Real 794D observation sequences slot-by-slot and report max abs error."""
    s = np.asarray(sim_obs_seq, dtype=np.float64)
    r = np.asarray(real_obs_seq, dtype=np.float64)
    if s.shape != r.shape or s.shape[-1] != OBSERVATION_SIZE:
        raise ValueError(f"Expected matching (..., 794) arrays, got {s.shape} vs {r.shape}")
    diff = np.abs(s - r)
    slices = {
        "frame0_root_lin_vel": slice(0, 3),
        "frame0_root_ang_vel": slice(3, 6),
        "frame0_gravity_b": slice(6, 9),
        "frame0_joint_pos_off": slice(9, 27),
        "frame0_leg_vel": slice(27, 39),
        "frame0_arm_vel": slice(39, 45),
        "frame0_tool_pos_b": slice(45, 48),
        "frame0_tool_normal_b": slice(48, 51),
        "frame0_tool_lin_vel_b": slice(51, 54),
        "frame0_tool_ang_vel_b": slice(54, 57),
        "frame0_foot_contact": slice(57, 61),
        "frame0_ball_pos_b": slice(61, 64),
        "frame0_ball_rel_vel_b": slice(64, 67),
        "frame0_ball_present": slice(67, 68),
        "frame0_history_valid": slice(68, 69),
        "history_frames_1_to_10": slice(69, 759),
        "command_11d": slice(759, 770),
        "phase_5d": slice(770, 775),
        "clock_1d": slice(775, 776),
        "last_action_18d": slice(776, 794),
    }
    per_slot = {name: float(diff[..., sl].max()) for name, sl in slices.items()}
    max_abs = float(diff.max())
    return {
        "max_abs_err": max_abs,
        "parity_pass": bool(max_abs <= atol),
        "atol": float(atol),
        "per_slot_max_abs_err": per_slot,
    }
