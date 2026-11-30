"""Sim-to-Real domain-gap perturbation profiles and full-cycle phase analysis.

Models the major real-world transfer gaps between Isaac Sim and physical
Unitree Go2 + AgileX PiPER deployment:
1. Sensor noise & calibration drift (IMU gyro/gravity, leg/arm encoders,
   external ball tracker position/velocity estimation error).
2. Communication & inference transport latency (Go2 DDS + PiPER CAN + vision
   pipeline delay in multiples of the 10 ms control tick).
3. Physical & actuator mismatch (court friction shift, payload/battery mass
   uncertainty, motor PD stiffness/damping mismatch, actuator strength sag,
   post-landing external disturbance impulse).
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch


# Native 69D observation frame slices (from quadsmash/tasks/stand/observation_contract.py):
#   0:3   root_linear_velocity_b
#   3:6   root_angular_velocity_b
#   6:9   gravity_b
#   9:27  joint_position_offset (12 legs + 6 arm)
#   27:45 joint_velocity (12 legs + 6 arm)
#   45:48 tool_position_b
#   48:51 tool_normal_b
#   51:54 tool_relative_linear_velocity_b
#   54:57 tool_relative_angular_velocity_b
#   57:61 foot_contact (4)
#   61:64 ball_position_b
#   64:67 ball_relative_velocity_b
#   67:68 ball_present
#   68:69 history_valid
FRAME_DIM = 69
HISTORY_LEN = 11
HISTORY_TOTAL = FRAME_DIM * HISTORY_LEN  # 759


@dataclass(frozen=True)
class Sim2RealProfile:
    """Explicit specification of one Sim-to-Real stress test condition."""

    name: str
    label_zh: str
    description: str
    # Latency (control ticks at 100 Hz; 1 tick = 10 ms)
    action_delay_ticks: int = 0
    obs_delay_ticks: int = 0
    # Sensor noise std (Gaussian, applied to the live newest 69D frame)
    root_lin_vel_noise_mps: float = 0.0
    imu_ang_vel_noise_rad_s: float = 0.0
    imu_gravity_noise: float = 0.0
    leg_joint_pos_noise_rad: float = 0.0
    arm_joint_pos_noise_rad: float = 0.0
    leg_joint_vel_noise_rad_s: float = 0.0
    arm_joint_vel_noise_rad_s: float = 0.0
    ball_pos_noise_m: float = 0.0
    ball_vel_noise_mps: float = 0.0
    # Dynamics & actuator mismatch
    foot_friction_scale: float = 1.0  # scales nominal 0.8 court/foot friction
    body_mass_scale: float = 1.0  # scales Go2 base + mount + arm mass
    leg_kp_scale: float = 1.0
    leg_kd_scale: float = 1.0
    leg_effort_scale: float = 1.0
    arm_kp_scale: float = 1.0
    arm_kd_scale: float = 1.0
    arm_effort_scale: float = 1.0
    # Initial reset state jitter (real standing pose mismatch before rally)
    init_joint_pos_jitter_rad: float = 0.0
    init_root_xy_jitter_m: float = 0.0
    init_root_yaw_jitter_rad: float = 0.0
    # Optional horizontal landing disturbance impulse applied briefly after touchdown (N)
    landing_push_force_n: float = 0.0
    landing_push_duration_s: float = 0.05

    def is_nominal(self) -> bool:
        return (
            self.action_delay_ticks == 0
            and self.obs_delay_ticks == 0
            and self.root_lin_vel_noise_mps == 0.0
            and self.imu_ang_vel_noise_rad_s == 0.0
            and self.imu_gravity_noise == 0.0
            and self.leg_joint_pos_noise_rad == 0.0
            and self.arm_joint_pos_noise_rad == 0.0
            and self.leg_joint_vel_noise_rad_s == 0.0
            and self.arm_joint_vel_noise_rad_s == 0.0
            and self.ball_pos_noise_m == 0.0
            and self.ball_vel_noise_mps == 0.0
            and self.foot_friction_scale == 1.0
            and self.body_mass_scale == 1.0
            and self.leg_kp_scale == 1.0
            and self.leg_kd_scale == 1.0
            and self.leg_effort_scale == 1.0
            and self.arm_kp_scale == 1.0
            and self.arm_kd_scale == 1.0
            and self.arm_effort_scale == 1.0
            and self.init_joint_pos_jitter_rad == 0.0
            and self.init_root_xy_jitter_m == 0.0
            and self.init_root_yaw_jitter_rad == 0.0
            and self.landing_push_force_n == 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_sim2real_profiles() -> list[Sim2RealProfile]:
    """Standard 4-stage Sim-to-Real evaluation ladder for Go2 + PiPER badminton smash."""
    return [
        Sim2RealProfile(
            name="nominal",
            label_zh="标称仿真基线 (Nominal)",
            description="Exact native physics, zero latency, zero sensor noise, nominal actuators.",
        ),
        Sim2RealProfile(
            name="real_sensors_latency",
            label_zh="真机传感噪声 + 10ms 通信延迟",
            description=(
                "Go2 IMU/encoder noise, PiPER CAN encoder jitter, external vision ball tracker "
                "noise (1.2cm / 0.12m/s), and 1-tick (10ms) control transport latency."
            ),
            action_delay_ticks=1,
            obs_delay_ticks=0,
            root_lin_vel_noise_mps=0.03,
            imu_ang_vel_noise_rad_s=0.025,
            imu_gravity_noise=0.01,
            leg_joint_pos_noise_rad=0.004,
            arm_joint_pos_noise_rad=0.003,
            leg_joint_vel_noise_rad_s=0.05,
            arm_joint_vel_noise_rad_s=0.04,
            ball_pos_noise_m=0.012,
            ball_vel_noise_mps=0.12,
            init_joint_pos_jitter_rad=0.008,
            init_root_xy_jitter_m=0.015,
            init_root_yaw_jitter_rad=0.02,
        ),
        Sim2RealProfile(
            name="real_dynamics_mismatch",
            label_zh="真机动力学失配 (摩擦/负载/PD偏移)",
            description=(
                "Real-world court friction reduction (0.85x), +4% mounted payload mass, "
                "motor PD stiffness/damping drift (-6%/+8%), and 95% actuator strength."
            ),
            foot_friction_scale=0.85,
            body_mass_scale=1.04,
            leg_kp_scale=0.94,
            leg_kd_scale=1.08,
            leg_effort_scale=0.95,
            arm_kp_scale=0.95,
            arm_kd_scale=1.05,
            arm_effort_scale=0.95,
            landing_push_force_n=8.0,
            landing_push_duration_s=0.05,
        ),
        Sim2RealProfile(
            name="real_combined_sim2real",
            label_zh="真机综合 Sim-to-Real 严苛测试",
            description=(
                "Combined realistic deployment gap: sensor/vision noise + 10ms action latency "
                "+ court friction drop (0.88x) + +3% mass + motor gain drift (-5%/+6%) + initial jitter."
            ),
            action_delay_ticks=1,
            obs_delay_ticks=0,
            root_lin_vel_noise_mps=0.025,
            imu_ang_vel_noise_rad_s=0.02,
            imu_gravity_noise=0.008,
            leg_joint_pos_noise_rad=0.004,
            arm_joint_pos_noise_rad=0.003,
            leg_joint_vel_noise_rad_s=0.04,
            arm_joint_vel_noise_rad_s=0.03,
            ball_pos_noise_m=0.010,
            ball_vel_noise_mps=0.10,
            foot_friction_scale=0.88,
            body_mass_scale=1.03,
            leg_kp_scale=0.95,
            leg_kd_scale=1.06,
            leg_effort_scale=0.96,
            arm_kp_scale=0.96,
            arm_kd_scale=1.04,
            arm_effort_scale=0.96,
            init_joint_pos_jitter_rad=0.006,
            init_root_xy_jitter_m=0.012,
            init_root_yaw_jitter_rad=0.015,
            landing_push_force_n=6.0,
            landing_push_duration_s=0.04,
        ),
    ]


class LatencyDelayBuffer:
    """FIFO transport delay buffer modeling DDS/CAN/vision pipeline lag."""

    def __init__(self, delay_ticks: int):
        if delay_ticks < 0:
            raise ValueError("delay_ticks must be non-negative")
        self.delay_ticks = int(delay_ticks)
        self._queue: deque[torch.Tensor] = deque()

    def reset(self) -> None:
        self._queue.clear()

    def push_and_pop(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.delay_ticks == 0:
            return tensor
        snap = tensor.detach().clone()
        if not self._queue:
            for _ in range(self.delay_ticks):
                self._queue.append(snap.clone())
        self._queue.append(snap)
        return self._queue.popleft()


class Sim2RealSensorPerturber:
    """Applies causal, physically consistent sensor noise to the 794D native observation.

    Maintains its own noisy 11-frame history ring buffer so temporal consistency across
    the 11 history frames matches what a real robot sees (each new noisy sample shifts
    backward through history rather than resampling past noise every tick).
    """

    def __init__(self, profile: Sim2RealProfile, num_envs: int, device: torch.device, seed: int = 20261128):
        self.profile = profile
        self.num_envs = int(num_envs)
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self._history = torch.zeros((num_envs, HISTORY_LEN, FRAME_DIM), dtype=torch.float32, device=device)
        self._initialized = False
        self._obs_delay = LatencyDelayBuffer(profile.obs_delay_ticks)

    def reset(self) -> None:
        self._history.zero_()
        self._initialized = False
        self._obs_delay.reset()

    def _randn(self, shape: tuple[int, ...], std: float) -> torch.Tensor:
        if std <= 0.0:
            return torch.zeros(shape, dtype=torch.float32, device=self.device)
        return torch.randn(shape, generator=self.generator, dtype=torch.float32, device=self.device) * std

    @torch.inference_mode()
    def perturb(self, clean_obs: torch.Tensor) -> torch.Tensor:
        """Return a perturbed 794D observation tensor."""
        if self.profile.is_nominal():
            return clean_obs

        p = self.profile
        newest_clean = clean_obs[:, :FRAME_DIM].clone()
        n = newest_clean.shape[0]

        newest_clean[:, 0:3] += self._randn((n, 3), p.root_lin_vel_noise_mps)
        newest_clean[:, 3:6] += self._randn((n, 3), p.imu_ang_vel_noise_rad_s)
        if p.imu_gravity_noise > 0.0:
            g = newest_clean[:, 6:9] + self._randn((n, 3), p.imu_gravity_noise)
            newest_clean[:, 6:9] = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        newest_clean[:, 9:21] += self._randn((n, 12), p.leg_joint_pos_noise_rad)
        newest_clean[:, 21:27] += self._randn((n, 6), p.arm_joint_pos_noise_rad)
        newest_clean[:, 27:39] += self._randn((n, 12), p.leg_joint_vel_noise_rad_s)
        newest_clean[:, 39:45] += self._randn((n, 6), p.arm_joint_vel_noise_rad_s)

        # Only perturb ball observations when ball_present > 0.5 (post-launch).
        ball_mask = (newest_clean[:, 67:68] > 0.5).to(newest_clean.dtype)
        if p.ball_pos_noise_m > 0.0:
            newest_clean[:, 61:64] += self._randn((n, 3), p.ball_pos_noise_m) * ball_mask
        if p.ball_vel_noise_mps > 0.0:
            newest_clean[:, 64:67] += self._randn((n, 3), p.ball_vel_noise_mps) * ball_mask

        if not self._initialized:
            self._history.copy_(clean_obs[:, :HISTORY_TOTAL].reshape(n, HISTORY_LEN, FRAME_DIM))
            self._history[:, 0, :] = newest_clean
            self._initialized = True
        else:
            self._history[:, 1:, :] = self._history[:, :-1, :].clone()
            self._history[:, 0, :] = newest_clean

        out = clean_obs.clone()
        out[:, :HISTORY_TOTAL] = self._history.reshape(n, HISTORY_TOTAL)
        return self._obs_delay.push_and_pop(out)


def classify_episode_phases(
    times_s: np.ndarray,
    root_z_m: np.ndarray,
    foot_contact_count: np.ndarray,
    racket_speed_mps: np.ndarray,
    had_contact: np.ndarray,
    recovery_gate: np.ndarray,
    body_ground_seen: np.ndarray,
    *,
    launch_time_s: float = 2.0,
) -> dict[str, Any]:
    """Segment a single rollout into the 4 explicit Jump -> Swing -> Land & Recover stages.

    Returns both per-frame stage labels (for HUD overlay) and crisp phase timestamps/verdicts.
    """
    t = np.asarray(times_s, dtype=np.float64)
    z = np.asarray(root_z_m, dtype=np.float64)
    feet = np.asarray(foot_contact_count, dtype=np.int64)
    r_spd = np.asarray(racket_speed_mps, dtype=np.float64)
    hit = np.asarray(had_contact, dtype=bool)
    rec_gate = np.asarray(recovery_gate, dtype=bool)
    body_fall = np.asarray(body_ground_seen, dtype=bool)

    n = len(t)
    hit_idx = int(np.argmax(hit)) if hit.any() else -1
    gate_idx = int(np.argmax(rec_gate)) if rec_gate.any() else -1

    # Anchor jump takeoff & landing around the main jump/smash window (not an early run-up trot step).
    post_launch = np.where(t >= launch_time_s - 0.1)[0]
    if hit_idx >= 0:
        anchor_idx = hit_idx
    elif len(post_launch) > 0:
        # Peak height during the active jump window (t in [2.0, 4.0]s if available)
        win = np.where((t >= launch_time_s) & (t <= launch_time_s + 2.0))[0]
        cand = win if len(win) > 0 else post_launch
        anchor_idx = int(cand[int(np.argmax(z[cand]))])
    else:
        anchor_idx = int(np.argmax(z)) if n else -1

    airborne = (feet == 0) & (t >= launch_time_s - 0.1)
    takeoff_idx = -1
    if anchor_idx >= 0:
        # Walk back from anchor (or nearest airborne tick near anchor) to find start of main flight.
        search_start = max(0, anchor_idx - 60)
        search_end = min(n, anchor_idx + 20)
        air_near = np.where(airborne[search_start:search_end])[0] + search_start
        if len(air_near) > 0:
            # Find the contiguous airborne run closest to (or containing) anchor_idx
            seed_air = int(air_near[int(np.argmin(np.abs(air_near - anchor_idx)))])
            t0 = seed_air
            while t0 > 0 and airborne[t0 - 1]:
                t0 -= 1
            takeoff_idx = t0
        elif airborne.any():
            takeoff_idx = int(np.argmax(airborne))

    # Landing: first foot contact strictly after the main airborne smash/apex.
    landing_idx = -1
    if takeoff_idx >= 0:
        land_search_from = max(takeoff_idx, hit_idx if hit_idx >= 0 else anchor_idx)
        after_main = (np.arange(n) > land_search_from) & (feet > 0)
        if after_main.any():
            landing_idx = int(np.argmax(after_main))

    labels_en: list[str] = []
    labels_zh: list[str] = []
    for i in range(n):
        if body_fall[i]:
            labels_en.append("FAULT_BODY_GROUND")
            labels_zh.append("异常：机身触地")
        elif landing_idx >= 0 and i >= landing_idx:
            if t[i] - t[landing_idx] >= 0.8:
                labels_en.append("STABLE_RECOVERY")
                labels_zh.append("阶段4：稳定站立恢复")
            else:
                labels_en.append("LANDING_ABSORB")
                labels_zh.append("阶段3：落地缓冲恢复")
        elif hit_idx >= 0 and i >= hit_idx:
            labels_en.append("POST_SMASH_FLIGHT")
            labels_zh.append("阶段2：挥拍击球完成 (滞空)")
        elif takeoff_idx >= 0 and i >= takeoff_idx:
            labels_en.append("AIRBORNE_SWING")
            labels_zh.append("阶段2：腾空挥拍扣杀")
        elif t[i] >= launch_time_s:
            labels_en.append("CROUCH_JUMP")
            labels_zh.append("阶段1：蓄力起跳")
        else:
            labels_en.append("READY_STANCE")
            labels_zh.append("阶段0：准备站姿")

    jump_verified = takeoff_idx >= 0 and float(z.max() - z[0]) >= 0.15
    swing_verified = hit_idx >= 0 and float(r_spd.max()) >= 2.0
    landing_verified = landing_idx >= 0 and not bool(body_fall.any())

    return {
        "takeoff_time_s": float(t[takeoff_idx]) if takeoff_idx >= 0 else None,
        "contact_time_s": float(t[hit_idx]) if hit_idx >= 0 else None,
        "recovery_gate_time_s": float(t[gate_idx]) if gate_idx >= 0 else None,
        "landing_time_s": float(t[landing_idx]) if landing_idx >= 0 else None,
        "peak_root_z_m": float(z.max()) if n else 0.0,
        "initial_root_z_m": float(z[0]) if n else 0.0,
        "final_root_z_m": float(z[-1]) if n else 0.0,
        "peak_racket_speed_mps": float(r_spd.max()) if n else 0.0,
        "phase_verdicts": {
            "jump_up": bool(jump_verified),
            "racket_swing_hit": bool(swing_verified),
            "landing_no_body_contact": bool(landing_verified),
        },
        "frame_labels_en": labels_en,
        "frame_labels_zh": labels_zh,
    }
