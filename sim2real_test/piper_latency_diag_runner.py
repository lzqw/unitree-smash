#!/usr/bin/env python3
"""Test Engineering 6A: AgileX PiPER (S-V1.9-0) Latency Root-Cause Diagnostic Runner.

Pure-NumPy, Go2-untouched hardware bench diagnostic designed to decompose the real-robot
~211-230 ms PiPER swing lag (measured in Stage 4-10 live logs) into exact millisecond
contributions across 6 independent physical / firmware / software hypotheses:

  L1  CAN RX/TX polling freshness, hardware timestamp jitter, static noise & EEPROM audit
      (reads firmware version, per-joint max_joint_spd [0x473], max_joint_acc [0x47C],
       end V/acc [0x478], and collision protection level [0x47B] — ZERO motion!).
  L2  MotionCtrl_2 (0x151) & JointCtrl (0x155-157) per-tick resend overhead:
      V2a (MC2+JCtrl every 10 ms, current runner) vs V2b (MC2 once + JCtrl 100 Hz)
      vs V2c (MC2+JCtrl single-shot) vs V2d (MC2+JCtrl 200 Hz).
  L3  Step-amplitude nonlinearity sweep (2 / 5 / 10 / 20 / 36 deg on J2, plus optional
      J1/J3/J5): separates pure transport deadtime (t_onset) from firmware kinematic
      velocity/acceleration planner saturation (t_65%, t_90%, peak dq/ddq).
  L4  Host smoothstep ramp vs single-shot & lookahead streaming (50 / 100 / 200 Hz vs
      one-shot vs +150 ms lead waypoint): isolates double-planning compounding between
      host trajectory smoothing and PiPER's internal MOVE_J S-curve planner.
  L5  speed_pct scaling (35 / 60 / 80 / 100%) + strictly opt-in (--enable-advanced-modes)
      canary-guarded probe of MOVE_J high-follow (is_mit_mode=0xAD) and MOVE_CPV (0x05).
  L6  Gravity-load asymmetry (up vs down), motor effort/current saturation, and
      multi-joint synchronization (Stage 10A/10B 4-joint coordinated smash vs single J2).
      Run once with R2.1+AXFORCE80 racket (--racket-state with_racket) and optionally
      without racket (--racket-state no_racket) to isolate racket inertia penalty!

Safety invariants (NEVER violated):
  - Default mode is `--mode dry-run` (zero hardware motion; simulated 3-layer PiPER plant).
  - `--mode probe` performs read-only CAN + EEPROM audit + L1 probe (ZERO motor actuation).
  - `--mode live` requires `--i-understand-hardware-risk`.
  - NEVER touches Go2 DDS or motors.
  - Strictly enforces overhead racket-safe joint bounding box clear of Go2 torso/head/ground.
  - Multi-channel E-stop (SPACE / ESC / Ctrl+C / SIGTERM + arm fault monitor) immediately
    locks PiPER actively in place at 15% speed (NEVER drops arm limp).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import signal
import sys
import time
from typing import Any

import numpy as np

# Ensure repository root is importable when executed directly as a script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sim2real_test.hardware_contract import (
    PIPER_REAL_VEL_LIMIT_RAD_S,
    piper_sdk_to_quad_arm,
    quad_arm_to_piper_sdk,
)
from sim2real_test.obs_packer import CausalJointVelocityFilter, VelocityFilterConfig
from sim2real_test.real_robot_test_runner import (
    DEFAULT_QUAD_LIMITS_18X2,
    TerminalEstopListener,
    _capture_piper_hold_mdeg,
    _enable_piper_and_wait,
    _lock_piper_current_position,
)

# Verified collision-free overhead ready pose from Stage 10A/10B/10C (QuadSmash model frame, deg).
BASE_READY_DEG = np.array([0.0, 52.0, -143.0, 0.0, -54.0, 0.0], dtype=np.float64)
STAGE10A_SMASH_DEG = np.array([0.0, 88.0, -108.0, 0.0, -14.0, 0.0], dtype=np.float64)
STAGE10B_OBLIQUE_SMASH_DEG = np.array([28.0, 88.0, -108.0, 0.0, -14.0, 0.0], dtype=np.float64)

# Strict overhead safety box in QuadSmash model frame (deg): keeps racket strictly above and
# forward/clear of Go2 torso, Orin NX dock, cables, and floor during every bench test.
SAFE_OVERHEAD_BOX_DEG = np.array(
    [
        [-35.0, 35.0],    # J1 yaw
        [40.0, 96.0],     # J2 shoulder pitch (52 ready -> 88 smash; never dips toward torso!)
        [-152.0, -98.0],  # J3 elbow (-143 ready -> -108 smash)
        [-25.0, 25.0],    # J4 forearm roll
        [-64.0, -8.0],    # J5 wrist pitch (-54 ready -> -14 smash)
        [-25.0, 25.0],    # J6 wrist roll
    ],
    dtype=np.float64,
)

SAFE_OVERHEAD_BOX_RAD = np.deg2rad(SAFE_OVERHEAD_BOX_DEG)
ARM_HARD_LIMITS_RAD = DEFAULT_QUAD_LIMITS_18X2[12:].copy()
ARM_SAFE_MIN_RAD = np.maximum(ARM_HARD_LIMITS_RAD[:, 0] + 0.06, SAFE_OVERHEAD_BOX_RAD[:, 0])
ARM_SAFE_MAX_RAD = np.minimum(ARM_HARD_LIMITS_RAD[:, 1] - 0.06, SAFE_OVERHEAD_BOX_RAD[:, 1])

# PiPER firmware S-V1.9-0 CAN MotionCtrl_2 constants
CTRL_MODE_CAN = 0x01
MOVE_MODE_J = 0x01
MOVE_MODE_CPV = 0x05
MIT_FLAG_POS_VEL = 0x00
MIT_FLAG_HIGH_FOLLOW = 0xAD


def clamp_safe_arm_model_rad(q_model_rad: np.ndarray) -> np.ndarray:
    """Clamp 6-DoF PiPER target strictly inside overhead clearance + hardware safety limits."""
    q = np.asarray(q_model_rad, dtype=np.float64).reshape(6)
    if not np.isfinite(q).all():
        raise ValueError("Non-finite PiPER target rejected by Test Eng 6A safety guard")
    return np.clip(q, ARM_SAFE_MIN_RAD, ARM_SAFE_MAX_RAD)


def model_rad_to_sdk_mdeg(q_model_rad: np.ndarray) -> list[int]:
    """Convert QuadSmash model angles (rad) to S-V1.9-0 SDK integer 0.001 deg list."""
    q_clamped = clamp_safe_arm_model_rad(q_model_rad)
    q_sdk = quad_arm_to_piper_sdk(q_clamped)
    return [int(round(math.degrees(float(v)) * 1000.0)) for v in q_sdk]


def smoothstep01(u: float) -> float:
    u_c = max(0.0, min(1.0, float(u)))
    return u_c * u_c * (3.0 - 2.0 * u_c)


@dataclass(frozen=True)
class LatencyTrialSpec:
    """Single atomic trial specification executed by Test Eng 6A."""

    subtest_id: str
    variant_id: str
    description: str
    q_start_deg: tuple[float, ...]
    q_end_deg: tuple[float, ...]
    active_joint: int  # 0..5 for single-joint, -1 for multi-joint
    step_deg: float
    dispatch_pattern: str
    # Supported patterns:
    #   - "mc2_every_tick": resend MotionCtrl_2 + JointCtrl at cmd_hz
    #   - "mc2_once_jctrl_stream": MotionCtrl_2 once, then JointCtrl at cmd_hz
    #   - "oneshot": MotionCtrl_2 + JointCtrl sent exactly once at t=0
    #   - "smoothstep_stream": smoothstep ramp over ramp_s at cmd_hz (MC2 every tick, matching runner)
    #   - "smoothstep_mc2_once": smoothstep ramp over ramp_s at cmd_hz (MC2 once)
    #   - "lead_waypoint_stream": smoothstep ramp with +lead_s lookahead clamp at cmd_hz
    cmd_hz: float = 100.0
    ramp_s: float = 0.0
    lead_s: float = 0.0
    speed_pct: int = 100
    move_mode: int = MOVE_MODE_J
    is_mit_mode: int = MIT_FLAG_POS_VEL
    observe_s: float = 0.90
    repeat_idx: int = 0
    is_canary: bool = False
    canary_group: str = ""


class DryRunPiperSim:
    """Physically realistic simulated PiPER S-V1.9-0 plant for offline dry-run verification.

    Models:
      - CAN TX/RX transport deadtime (`tau_comm_s = 7.5 ms`)
      - Firmware rate/accel-limited S-curve reference generator (`dq_max ≈ 1.45 rad/s`,
        `ddq_max ≈ 5.2 rad/s^2`, `t_track ≈ 0.115 s`) calibrated to real logs
      - Optional simulated `MotionCtrl_2` per-tick planner-stall penalty (`+14 ms` effective)
      - Optional `0xAD` high-follow speedup (`dq_max -> 2.7 rad/s`, `ddq_max -> 14 rad/s^2`)
      - Realistic 200 Hz hardware CAN RX timestamp quantization + encoder noise
    """

    def __init__(self, *, seed: int = 20261207, racket_attached: bool = True):
        self.rng = np.random.default_rng(seed)
        self.racket_attached = bool(racket_attached)
        self.q_model = np.deg2rad(BASE_READY_DEG).copy()
        self.dq_model = np.zeros(6, dtype=np.float64)
        self.q_ref = self.q_model.copy()
        self.dq_ref = np.zeros(6, dtype=np.float64)
        self.q_cmd_latest = self.q_model.copy()
        self._cmd_queue: list[tuple[float, np.ndarray, int, int, int]] = []
        self._t_sim: float = 0.0
        self._last_hw_pub_t: float = 0.0
        self._hw_pub_q = self.q_model.copy()
        self._hw_pub_dq = np.zeros(6, dtype=np.float64)
        self._hw_pub_eff = np.zeros(6, dtype=np.float64)
        self._hw_ts: float = time.time()
        self._speed_pct: int = 100
        self._move_mode: int = MOVE_MODE_J
        self._is_mit_mode: int = MIT_FLAG_POS_VEL
        self._mc2_stall_until: float = -1.0
        self._last_mc2_t: float = -10.0

        # Base SysID-calibrated limits (from real 50-log identification)
        inertia_scale = 1.0 if self.racket_attached else 1.12
        self._base_dq_max = np.array([1.28, 1.46, 1.42, 2.20, 1.48, 2.50], dtype=np.float64) * inertia_scale
        self._base_ddq_max = np.array([4.9, 5.2, 5.0, 9.0, 5.7, 10.0], dtype=np.float64) * inertia_scale
        self._base_t_track = np.array([0.115, 0.118, 0.122, 0.090, 0.105, 0.080], dtype=np.float64)
        self._tau_comm_s = 0.0075

    def query_firmware_audit(self) -> dict[str, Any]:
        return {
            "source": "dry_run_simulated_sv190",
            "firmware_version": "S-V1.9-0-SIM",
            "arm_status": {"ctrl_mode": 1, "arm_status": 0, "mode_feed": 1, "motion_status": 0},
            "motor_max_spd_rad_s": [3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
            "motor_max_acc_rad_s2": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            "end_vel_acc": {
                "end_max_linear_vel_m_s": 1.5,
                "end_max_angular_vel_rad_s": 3.0,
                "end_max_linear_acc_m_s2": 3.0,
                "end_max_angular_acc_rad_s2": 5.0,
            },
            "collision_protection_level": [1, 1, 1, 1, 1, 1],
        }

    def send_motion_ctrl_2(
        self,
        *,
        t_now: float,
        move_mode: int,
        speed_pct: int,
        is_mit_mode: int,
    ) -> None:
        # Simulate modest firmware planner reset micro-stall when 0x151 is re-sent rapidly
        if (t_now - self._last_mc2_t) < 0.025 and (
            move_mode == self._move_mode
            and speed_pct == self._speed_pct
            and is_mit_mode == self._is_mit_mode
        ):
            self._mc2_stall_until = max(self._mc2_stall_until, t_now + 0.004)
        self._last_mc2_t = t_now
        self._move_mode = int(move_mode)
        self._speed_pct = max(1, min(100, int(speed_pct)))
        self._is_mit_mode = int(is_mit_mode)

    def send_joint_ctrl(self, *, t_now: float, q_model_rad: np.ndarray) -> None:
        deliver_t = t_now + self._tau_comm_s + float(self.rng.uniform(-0.0006, 0.0006))
        self._cmd_queue.append(
            (deliver_t, np.asarray(q_model_rad, dtype=np.float64).copy(), self._speed_pct, self._move_mode, self._is_mit_mode)
        )

    def step_to(self, t_target: float) -> None:
        dt_sub = 0.001  # 1 kHz internal plant step
        while self._t_sim + 1e-9 < t_target:
            dt = min(dt_sub, t_target - self._t_sim)
            self._t_sim += dt

            while self._cmd_queue and self._cmd_queue[0][0] <= self._t_sim:
                _, q_c, spd, mm, mit = self._cmd_queue.pop(0)
                self.q_cmd_latest = q_c
                self._speed_pct = spd
                self._move_mode = mm
                self._is_mit_mode = mit

            spd_scale = max(0.08, self._speed_pct / 100.0)
            if self._is_mit_mode == MIT_FLAG_HIGH_FOLLOW:
                mode_vel_mul = 1.90
                mode_acc_mul = 2.60
                t_track_eff = self._base_t_track * 0.45
            elif self._move_mode == MOVE_MODE_CPV:
                mode_vel_mul = 1.55
                mode_acc_mul = 1.95
                t_track_eff = self._base_t_track * 0.62
            else:
                mode_vel_mul = 1.0
                mode_acc_mul = 1.0
                t_track_eff = self._base_t_track

            stall_mul = 0.72 if self._t_sim < self._mc2_stall_until else 1.0
            dq_lim = np.minimum(PIPER_REAL_VEL_LIMIT_RAD_S, self._base_dq_max * spd_scale * mode_vel_mul * stall_mul)
            ddq_lim = self._base_ddq_max * max(0.25, spd_scale) * mode_acc_mul * stall_mul

            # Multi-joint MOVE_J synchronization slowdown when multiple joints move simultaneously
            err_all = self.q_cmd_latest - self.q_ref
            moving_mask = np.abs(err_all) > np.deg2rad(4.0)
            if self._move_mode == MOVE_MODE_J and self._is_mit_mode == MIT_FLAG_POS_VEL and int(moving_mask.sum()) >= 2:
                times = np.abs(err_all[moving_mask]) / np.maximum(dq_lim[moving_mask], 0.1)
                t_sync = max(float(times.max()), 1e-4)
                dq_sync_cap = np.abs(err_all) / t_sync
                dq_des = np.clip(err_all / t_track_eff, -dq_lim, dq_lim)
                dq_des = np.where(moving_mask, np.clip(dq_des, -dq_sync_cap * 1.15, dq_sync_cap * 1.15), dq_des)
            else:
                dq_des = np.clip(err_all / t_track_eff, -dq_lim, dq_lim)

            ddq_ref = np.clip((dq_des - self.dq_ref) / dt, -ddq_lim, ddq_lim)
            self.dq_ref = np.clip(self.dq_ref + ddq_ref * dt, -dq_lim, dq_lim)
            self.q_ref = self.q_ref + self.dq_ref * dt

            # Gravity torque proxy on J2/J3 (larger when lifting against gravity)
            grav_nm = np.zeros(6, dtype=np.float64)
            grav_scale = 1.0 if self.racket_attached else 0.72
            grav_nm[1] = 4.2 * grav_scale * math.sin(float(self.q_model[1]))
            grav_nm[2] = -2.1 * grav_scale * math.cos(float(self.q_model[1] + self.q_model[2]))

            # Inner PD + torque-limited motor dynamics
            kp = np.array([62.0, 68.0, 56.0, 28.0, 28.0, 20.0], dtype=np.float64)
            kd = np.array([3.6, 4.0, 3.2, 1.4, 1.4, 1.0], dtype=np.float64)
            inertia = np.array([0.14, 0.18, 0.11, 0.025, 0.022, 0.012], dtype=np.float64) * (
                1.18 if self.racket_attached else 1.0
            )
            tau_lim = np.array([30.0, 32.0, 25.0, 12.0, 12.0, 8.0], dtype=np.float64)
            tau = np.clip(kp * (self.q_ref - self.q_model) + kd * (self.dq_ref - self.dq_model) + grav_nm, -tau_lim, tau_lim)
            ddq = (tau - grav_nm - 0.35 * self.dq_model) / inertia
            self.dq_model = self.dq_model + ddq * dt
            self.q_model = self.q_model + self.dq_model * dt

            # Publish 200 Hz quantized CAN feedback snapshot
            if self._t_sim - self._last_hw_pub_t >= 0.005 - 1e-6:
                self._last_hw_pub_t = self._t_sim
                self._hw_ts = 1700000000.0 + self._t_sim
                self._hw_pub_q = self.q_model + self.rng.normal(0.0, 1.8e-4, size=6)
                self._hw_pub_dq = self.dq_model + self.rng.normal(0.0, 0.008, size=6)
                self._hw_pub_eff = tau + self.rng.normal(0.0, 0.08, size=6)

    def read_feedback(self) -> dict[str, Any]:
        return {
            "q_meas_model": self._hw_pub_q.copy(),
            "dq_motor_hispd": self._hw_pub_dq.copy(),
            "effort_nm": self._hw_pub_eff.copy(),
            "current_a": np.abs(self._hw_pub_eff) * 0.28,
            "drv_temp_c": np.array([33.0, 36.0, 35.0, 31.0, 32.0, 30.0], dtype=np.float64),
            "bus_vol_v": np.full(6, 24.1, dtype=np.float64),
            "piper_joint_hw_ts": float(self._hw_ts),
            "piper_hispd_hw_ts": float(self._hw_ts),
            "piper_joint_hz": 200.0,
            "piper_hispd_hz": 200.0,
            "arm_status_code": 0,
            "motion_status_code": 0 if float(np.max(np.abs(self.q_cmd_latest - self.q_model))) < 0.015 else 1,
            "fault_reason": None,
        }


def query_live_piper_firmware_audit(piper: Any) -> dict[str, Any]:
    """Read-only CAN parameter enquiry of PiPER S-V1.9-0 EEPROM speed/accel/collision limits."""
    audit: dict[str, Any] = {"source": "live_hardware_can"}
    try:
        if hasattr(piper, "GetPiperFirmwareVersion"):
            fv = piper.GetPiperFirmwareVersion()
            audit["firmware_version"] = str(fv)
    except Exception as exc:
        audit["firmware_version"] = f"error:{exc}"

    # Actively request EEPROM limits & end V/acc & collision rating (strictly read-only queries)
    try:
        for _ in range(2):
            if hasattr(piper, "SearchAllMotorMaxAngleSpd"):
                piper.SearchAllMotorMaxAngleSpd()
            if hasattr(piper, "SearchAllMotorMaxAccLimit"):
                piper.SearchAllMotorMaxAccLimit()
            time.sleep(0.06)
        if hasattr(piper, "ArmParamEnquiryAndConfig"):
            piper.ArmParamEnquiryAndConfig(param_enquiry=0x01)
            time.sleep(0.05)
            piper.ArmParamEnquiryAndConfig(param_enquiry=0x02)
        time.sleep(0.18)
    except Exception as exc:
        audit["query_warning"] = str(exc)

    # Read arm status
    try:
        st_msg = piper.GetArmStatus()
        st = st_msg.arm_status
        audit["arm_status"] = {
            "ctrl_mode": int(getattr(st, "ctrl_mode", -1)),
            "arm_status": int(getattr(st, "arm_status", -1)),
            "mode_feed": int(getattr(st, "mode_feed", -1)),
            "motion_status": int(getattr(st, "motion_status", -1)),
            "teach_status": int(getattr(st, "teach_status", -1)),
            "hz": round(float(getattr(st_msg, "Hz", 0.0)), 2),
        }
    except Exception as exc:
        audit["arm_status"] = {"error": str(exc)}

    # Read per-joint max angle / max speed (0x473; >= V1.5-8 unit is 0.01 rad/s)
    try:
        if hasattr(piper, "GetAllMotorAngleLimitMaxSpd"):
            spd_msg = piper.GetAllMotorAngleLimitMaxSpd()
            container = getattr(spd_msg, "all_motor_angle_limit_max_spd", spd_msg)
            motors = getattr(container, "motor", None)
            if motors is not None:
                raw_spd: list[int] = []
                max_ang: list[float] = []
                min_ang: list[float] = []
                for idx in range(1, 7):
                    if isinstance(motors, dict):
                        m = motors.get(idx)
                    elif isinstance(motors, (list, tuple)):
                        # piper_sdk stores 1-indexed motor[1..6] in a 7-element list (index 0 is dummy)!
                        m = motors[idx] if len(motors) >= 7 else (motors[idx - 1] if len(motors) >= idx else None)
                    else:
                        m = getattr(motors, f"motor_{idx}", None)
                    if m is not None:
                        raw_spd.append(int(getattr(m, "max_joint_spd", 0)))
                        max_ang.append(round(float(getattr(m, "max_angle_limit", 0)) * 0.1, 2))
                        min_ang.append(round(float(getattr(m, "min_angle_limit", 0)) * 0.1, 2))
                audit["motor_max_spd_raw"] = raw_spd
                # S-V1.9-0 (>= V1.5-8) uses 0.01 rad/s; also record /1000 fallback if raw > 500
                scale = 0.001 if (raw_spd and max(raw_spd) > 500) else 0.01
                audit["motor_max_spd_rad_s"] = [round(v * scale, 3) for v in raw_spd]
                audit["motor_angle_limit_deg"] = [[lo, hi] for lo, hi in zip(min_ang, max_ang)]
    except Exception as exc:
        audit["motor_max_spd_error"] = str(exc)

    # Read per-joint max accel limit (0x47C; S-V1.9-0 protocol unit is 0.01 rad/s^2, raw=500 -> 5.0 rad/s^2)
    try:
        if hasattr(piper, "GetAllMotorMaxAccLimit"):
            acc_msg = piper.GetAllMotorMaxAccLimit()
            container = getattr(acc_msg, "all_motor_max_acc_limit", acc_msg)
            motors = getattr(container, "motor", None)
            if motors is not None:
                raw_acc: list[int] = []
                for idx in range(1, 7):
                    if isinstance(motors, dict):
                        m = motors.get(idx)
                    elif isinstance(motors, (list, tuple)):
                        m = motors[idx] if len(motors) >= 7 else (motors[idx - 1] if len(motors) >= idx else None)
                    else:
                        m = getattr(motors, f"motor_{idx}", None)
                    if m is not None:
                        raw_acc.append(int(getattr(m, "max_joint_acc", 0)))
                audit["motor_max_acc_raw"] = raw_acc
                acc_scale = 0.001 if (raw_acc and max(raw_acc) > 1000) else 0.01
                audit["motor_max_acc_rad_s2"] = [round(v * acc_scale, 3) for v in raw_acc]
    except Exception as exc:
        audit["motor_max_acc_error"] = str(exc)

    # Read end-effector V/acc (0x478)
    try:
        if hasattr(piper, "GetCurrentEndVelAndAccParam"):
            ev = piper.GetCurrentEndVelAndAccParam()
            p = getattr(ev, "current_end_vel_acc_param", ev)
            audit["end_vel_acc"] = {
                "end_max_linear_vel_m_s": round(float(getattr(p, "end_max_linear_vel", 0)) * 1e-3, 3),
                "end_max_angular_vel_rad_s": round(float(getattr(p, "end_max_angular_vel", 0)) * 1e-3, 3),
                "end_max_linear_acc_m_s2": round(float(getattr(p, "end_max_linear_acc", 0)) * 1e-3, 3),
                "end_max_angular_acc_rad_s2": round(float(getattr(p, "end_max_angular_acc", 0)) * 1e-3, 3),
            }
    except Exception as exc:
        audit["end_vel_acc_error"] = str(exc)

    # Read collision protection level (0x47B)
    try:
        if hasattr(piper, "GetCrashProtectionLevelFeedback"):
            cp = piper.GetCrashProtectionLevelFeedback()
            f = getattr(cp, "crash_protection_level_feedback", cp)
            audit["collision_protection_level"] = [
                int(getattr(f, f"joint_{i}_protection_level", -1)) for i in range(1, 7)
            ]
    except Exception as exc:
        audit["collision_protection_error"] = str(exc)

    return audit


def read_live_piper_feedback(piper: Any, fallback_q_model: np.ndarray) -> dict[str, Any]:
    """Read synchronized joint angles, high-speed motor speed/current/effort, temps, and status."""
    q_meas = fallback_q_model.copy()
    dq_hispd = np.full(6, np.nan, dtype=np.float64)
    effort = np.full(6, np.nan, dtype=np.float64)
    current = np.full(6, np.nan, dtype=np.float64)
    drv_temp = np.full(6, np.nan, dtype=np.float64)
    bus_vol = np.full(6, np.nan, dtype=np.float64)
    j_ts = 0.0
    j_hz = 0.0
    h_ts = 0.0
    h_hz = 0.0
    arm_status_code = 0
    motion_status_code = 0
    fault_reason: str | None = None

    try:
        arm_msg = piper.GetArmJointMsgs()
        jm = arm_msg.joint_state
        j_ts = float(getattr(arm_msg, "time_stamp", 0.0))
        j_hz = float(getattr(arm_msg, "Hz", 0.0))
        q_sdk_rad = np.deg2rad(
            np.array(
                [jm.joint_1, jm.joint_2, jm.joint_3, jm.joint_4, jm.joint_5, jm.joint_6],
                dtype=np.float64,
            )
            * 1e-3
        )
        if not (j_ts == 0.0 and np.allclose(q_sdk_rad, 0.0)):
            q_meas = piper_sdk_to_quad_arm(q_sdk_rad)
    except Exception:
        pass

    try:
        if hasattr(piper, "GetArmHighSpdInfoMsgs"):
            hi = piper.GetArmHighSpdInfoMsgs()
            h_ts = float(getattr(hi, "time_stamp", 0.0))
            h_hz = float(getattr(hi, "Hz", 0.0))
            for idx in range(6):
                m = getattr(hi, f"motor_{idx + 1}", None)
                if m is not None:
                    sp = getattr(m, "motor_speed", None)
                    ef = getattr(m, "effort", None)
                    cu = getattr(m, "current", None)
                    if sp is not None:
                        dq_hispd[idx] = float(sp) * 1e-3
                    if ef is not None:
                        effort[idx] = float(ef) * 1e-3
                    if cu is not None:
                        current[idx] = float(cu) * 1e-3
    except Exception:
        pass

    try:
        if hasattr(piper, "GetArmLowSpdInfoMsgs"):
            lo = piper.GetArmLowSpdInfoMsgs()
            for idx in range(6):
                m = getattr(lo, f"motor_{idx + 1}", None)
                if m is not None:
                    tv = getattr(m, "foc_temp", getattr(m, "motor_temp", None))
                    vv = getattr(m, "vol", None)
                    if tv is not None:
                        drv_temp[idx] = float(tv)
                    if vv is not None:
                        bus_vol[idx] = float(vv) * 0.1
                    fs = getattr(m, "foc_status", None)
                    if fs is not None:
                        for flag_name in ("collision_status", "driver_overcurrent", "stall_status", "driver_overheating"):
                            if bool(getattr(fs, flag_name, False)):
                                fault_reason = f"piper_j{idx + 1}_{flag_name}"
    except Exception:
        pass

    try:
        if hasattr(piper, "GetArmStatus"):
            st_msg = piper.GetArmStatus()
            st = st_msg.arm_status
            arm_status_code = int(getattr(st, "arm_status", 0))
            motion_status_code = int(getattr(st, "motion_status", 0))
            if arm_status_code not in (0,):
                fault_reason = fault_reason or f"piper_arm_status_0x{arm_status_code:02X}"
    except Exception:
        pass

    return {
        "q_meas_model": q_meas,
        "dq_motor_hispd": dq_hispd,
        "effort_nm": effort,
        "current_a": current,
        "drv_temp_c": drv_temp,
        "bus_vol_v": bus_vol,
        "piper_joint_hw_ts": j_ts,
        "piper_hispd_hw_ts": h_ts,
        "piper_joint_hz": j_hz,
        "piper_hispd_hz": h_hz,
        "arm_status_code": arm_status_code,
        "motion_status_code": motion_status_code,
        "fault_reason": fault_reason,
    }


def build_trial_plan(
    *,
    selected_subtests: set[str],
    repeats: int = 2,
    enable_advanced_modes: bool = False,
    include_extra_joints: bool = True,
) -> list[LatencyTrialSpec]:
    """Construct the complete ordered list of safe, bounded diagnostic trials for Test Eng 6A."""
    trials: list[LatencyTrialSpec] = []
    ready = tuple(float(x) for x in BASE_READY_DEG)

    def _single_joint_pose(joint_idx: int, delta_deg: float) -> tuple[float, ...]:
        arr = BASE_READY_DEG.copy()
        arr[joint_idx] += float(delta_deg)
        return tuple(float(x) for x in arr)

    # ------------------------------------------------------------------
    # L2: MotionCtrl_2 (0x151) & JointCtrl per-tick resend overhead
    # ------------------------------------------------------------------
    if "L2" in selected_subtests:
        q_end = _single_joint_pose(1, 25.0)  # J2: 52 -> 77 deg
        variants_l2 = [
            ("V2a_mc2_every_tick_100hz", "mc2_every_tick", 100.0, "MC2+JCtrl every 10ms (matches current runner)"),
            ("V2b_mc2_once_jctrl_100hz", "mc2_once_jctrl_stream", 100.0, "MC2 once, JCtrl every 10ms"),
            ("V2c_mc2_once_jctrl_oneshot", "oneshot", 100.0, "MC2 once + single-shot JCtrl (no re-send)"),
            ("V2d_mc2_every_tick_200hz", "mc2_every_tick", 200.0, "MC2+JCtrl every 5ms (200 Hz flood test)"),
        ]
        for rep in range(repeats):
            for vid, pat, hz, desc in variants_l2:
                trials.append(
                    LatencyTrialSpec(
                        subtest_id="L2_motionctrl2_overhead",
                        variant_id=vid,
                        description=desc,
                        q_start_deg=ready,
                        q_end_deg=q_end,
                        active_joint=1,
                        step_deg=25.0,
                        dispatch_pattern=pat,
                        cmd_hz=hz,
                        speed_pct=100,
                        observe_s=0.85,
                        repeat_idx=rep,
                    )
                )

    # ------------------------------------------------------------------
    # L3: Step-amplitude nonlinearity sweep (deadtime vs planner cap)
    # ------------------------------------------------------------------
    if "L3" in selected_subtests:
        for amp_deg in (2.0, 5.0, 10.0, 20.0, 36.0):
            q_end = _single_joint_pose(1, amp_deg)
            for rep in range(repeats):
                trials.append(
                    LatencyTrialSpec(
                        subtest_id="L3_amplitude_step_sweep",
                        variant_id=f"V3_j2_step_{int(amp_deg):02d}deg",
                        description=f"Single-shot J2 +{amp_deg:.0f} deg step (52->{52+amp_deg:.0f} deg)",
                        q_start_deg=ready,
                        q_end_deg=q_end,
                        active_joint=1,
                        step_deg=amp_deg,
                        dispatch_pattern="oneshot",
                        cmd_hz=100.0,
                        speed_pct=100,
                        observe_s=0.75 if amp_deg <= 10.0 else 0.95,
                        repeat_idx=rep,
                    )
                )
        if include_extra_joints:
            # Verify whether J1 (yaw), J3 (elbow), J5 (wrist) share identical deadtime & rate cap
            extra_specs = [
                (0, 10.0, "V3_j1_step_10deg"),
                (0, 25.0, "V3_j1_step_25deg"),
                (2, 10.0, "V3_j3_step_10deg"),
                (2, 30.0, "V3_j3_step_30deg"),
                (4, 10.0, "V3_j5_step_10deg"),
                (4, 30.0, "V3_j5_step_30deg"),
            ]
            for j_idx, amp_deg, vid in extra_specs:
                trials.append(
                    LatencyTrialSpec(
                        subtest_id="L3_amplitude_step_sweep",
                        variant_id=vid,
                        description=f"Single-shot J{j_idx+1} +{amp_deg:.0f} deg step",
                        q_start_deg=ready,
                        q_end_deg=_single_joint_pose(j_idx, amp_deg),
                        active_joint=j_idx,
                        step_deg=amp_deg,
                        dispatch_pattern="oneshot",
                        cmd_hz=100.0,
                        speed_pct=100,
                        observe_s=0.85,
                        repeat_idx=0,
                    )
                )

    # ------------------------------------------------------------------
    # L4: Host smoothstep streaming vs one-shot vs lookahead
    # ------------------------------------------------------------------
    if "L4" in selected_subtests:
        q_end = _single_joint_pose(1, 36.0)  # Exact Stage 10A J2 excursion: 52 -> 88 deg
        variants_l4 = [
            ("V4a_smoothstep_100hz_mc2tick", "smoothstep_stream", 100.0, 0.24, 0.0, "Stage10A exact 0.24s smoothstep @ 100Hz + MC2/tick"),
            ("V4b_smoothstep_100hz_mc2once", "smoothstep_mc2_once", 100.0, 0.24, 0.0, "0.24s smoothstep @ 100Hz (MC2 once)"),
            ("V4c_smoothstep_50hz", "smoothstep_mc2_once", 50.0, 0.24, 0.0, "0.24s smoothstep @ 50Hz (MC2 once)"),
            ("V4d_smoothstep_200hz", "smoothstep_mc2_once", 200.0, 0.24, 0.0, "0.24s smoothstep @ 200Hz (MC2 once)"),
            ("V4e_oneshot_jump", "oneshot", 100.0, 0.0, 0.0, "Single-shot target jump (no host ramp)"),
            ("V4f_lead_150ms_100hz", "lead_waypoint_stream", 100.0, 0.24, 0.15, "0.24s smoothstep with +150ms target lookahead @ 100Hz"),
        ]
        for rep in range(repeats):
            for vid, pat, hz, ramp_s, lead_s, desc in variants_l4:
                trials.append(
                    LatencyTrialSpec(
                        subtest_id="L4_stream_vs_oneshot_rate",
                        variant_id=vid,
                        description=desc,
                        q_start_deg=ready,
                        q_end_deg=q_end,
                        active_joint=1,
                        step_deg=36.0,
                        dispatch_pattern=pat,
                        cmd_hz=hz,
                        ramp_s=ramp_s,
                        lead_s=lead_s,
                        speed_pct=100,
                        observe_s=0.95,
                        repeat_idx=rep,
                    )
                )

    # ------------------------------------------------------------------
    # L5: speed_pct scaling + opt-in advanced firmware modes (0xAD / 0x05)
    # ------------------------------------------------------------------
    if "L5" in selected_subtests:
        q_end25 = _single_joint_pose(1, 25.0)
        for spd in (35, 60, 80, 100):
            trials.append(
                LatencyTrialSpec(
                    subtest_id="L5_speed_and_mode_sweep",
                    variant_id=f"V5_movej_spd_{spd:03d}",
                    description=f"Standard MOVE_J (0x00) speed_pct={spd}% on J2 +25 deg",
                    q_start_deg=ready,
                    q_end_deg=q_end25,
                    active_joint=1,
                    step_deg=25.0,
                    dispatch_pattern="oneshot",
                    cmd_hz=100.0,
                    speed_pct=spd,
                    move_mode=MOVE_MODE_J,
                    is_mit_mode=MIT_FLAG_POS_VEL,
                    observe_s=1.25 if spd <= 40 else 0.95,
                    repeat_idx=0,
                )
            )
        if enable_advanced_modes:
            q_canary = _single_joint_pose(1, 5.0)
            # Mandatory 5-deg micro-canary before 25-deg step for MOVE_J + 0xAD (high-follow)
            trials.append(
                LatencyTrialSpec(
                    subtest_id="L5_speed_and_mode_sweep",
                    variant_id="V5_high_follow_0xAD_5deg_canary",
                    description="CANARY 5 deg step: MOVE_J + is_mit_mode=0xAD (high-follow)",
                    q_start_deg=ready,
                    q_end_deg=q_canary,
                    active_joint=1,
                    step_deg=5.0,
                    dispatch_pattern="mc2_once_jctrl_stream",
                    cmd_hz=100.0,
                    speed_pct=100,
                    move_mode=MOVE_MODE_J,
                    is_mit_mode=MIT_FLAG_HIGH_FOLLOW,
                    observe_s=0.70,
                    repeat_idx=0,
                    is_canary=True,
                    canary_group="high_follow_0xAD",
                )
            )
            trials.append(
                LatencyTrialSpec(
                    subtest_id="L5_speed_and_mode_sweep",
                    variant_id="V5_high_follow_0xAD_25deg",
                    description="J2 +25 deg: MOVE_J + is_mit_mode=0xAD (high-follow)",
                    q_start_deg=ready,
                    q_end_deg=q_end25,
                    active_joint=1,
                    step_deg=25.0,
                    dispatch_pattern="mc2_once_jctrl_stream",
                    cmd_hz=100.0,
                    speed_pct=100,
                    move_mode=MOVE_MODE_J,
                    is_mit_mode=MIT_FLAG_HIGH_FOLLOW,
                    observe_s=0.85,
                    repeat_idx=0,
                    is_canary=False,
                    canary_group="high_follow_0xAD",
                )
            )
            # Mandatory 5-deg micro-canary before 25-deg step for MOVE_CPV (0x05)
            trials.append(
                LatencyTrialSpec(
                    subtest_id="L5_speed_and_mode_sweep",
                    variant_id="V5_move_cpv_0x05_5deg_canary",
                    description="CANARY 5 deg step: MOVE_CPV (move_mode=0x05, V1.8-1+)",
                    q_start_deg=ready,
                    q_end_deg=q_canary,
                    active_joint=1,
                    step_deg=5.0,
                    dispatch_pattern="mc2_once_jctrl_stream",
                    cmd_hz=100.0,
                    speed_pct=100,
                    move_mode=MOVE_MODE_CPV,
                    is_mit_mode=MIT_FLAG_POS_VEL,
                    observe_s=0.70,
                    repeat_idx=0,
                    is_canary=True,
                    canary_group="move_cpv_0x05",
                )
            )
            trials.append(
                LatencyTrialSpec(
                    subtest_id="L5_speed_and_mode_sweep",
                    variant_id="V5_move_cpv_0x05_25deg",
                    description="J2 +25 deg: MOVE_CPV (move_mode=0x05, V1.8-1+)",
                    q_start_deg=ready,
                    q_end_deg=q_end25,
                    active_joint=1,
                    step_deg=25.0,
                    dispatch_pattern="mc2_once_jctrl_stream",
                    cmd_hz=100.0,
                    speed_pct=100,
                    move_mode=MOVE_MODE_CPV,
                    is_mit_mode=MIT_FLAG_POS_VEL,
                    observe_s=0.85,
                    repeat_idx=0,
                    is_canary=False,
                    canary_group="move_cpv_0x05",
                )
            )

    # ------------------------------------------------------------------
    # L6: Gravity load asymmetry & multi-joint coordinated smash
    # ------------------------------------------------------------------
    if "L6" in selected_subtests:
        q_high_j2 = _single_joint_pose(1, 36.0)  # J2 = 88 deg
        q_s10a = tuple(float(x) for x in STAGE10A_SMASH_DEG)
        q_s10b = tuple(float(x) for x in STAGE10B_OBLIQUE_SMASH_DEG)
        l6_specs = [
            ("V6a_j2_forward_52_to_88", ready, q_high_j2, 1, 36.0, "oneshot", 0.0, "J2 single-joint 52->88 deg (smash direction)"),
            ("V6b_j2_return_88_to_52", q_high_j2, ready, 1, -36.0, "oneshot", 0.0, "J2 single-joint 88->52 deg (opposite gravity torque)"),
            ("V6c_stage10a_4joint_smoothstep", ready, q_s10a, -1, 36.0, "smoothstep_stream", 0.24, "Stage10A exact 4-joint smash (0.24s smoothstep @ 100Hz)"),
            ("V6d_stage10a_4joint_oneshot", ready, q_s10a, -1, 36.0, "oneshot", 0.0, "Stage10A exact 4-joint smash (single-shot jump)"),
            ("V6e_stage10b_oblique_oneshot", ready, q_s10b, -1, 36.0, "oneshot", 0.0, "Stage10B oblique 4-joint smash (J1=+28 deg, single-shot)"),
        ]
        for rep in range(repeats):
            for vid, qs, qe, aj, sdeg, pat, rs, desc in l6_specs:
                trials.append(
                    LatencyTrialSpec(
                        subtest_id="L6_load_and_multijoint",
                        variant_id=vid,
                        description=desc,
                        q_start_deg=qs,
                        q_end_deg=qe,
                        active_joint=aj,
                        step_deg=sdeg,
                        dispatch_pattern=pat,
                        cmd_hz=100.0,
                        ramp_s=rs,
                        speed_pct=100,
                        observe_s=0.95,
                        repeat_idx=rep,
                    )
                )
            if enable_advanced_modes:
                l6_adv_specs = [
                    (
                        "V6f_stage10a_4joint_0xAD_smooth240ms",
                        ready,
                        q_s10a,
                        -1,
                        36.0,
                        "smoothstep_mc2_once",
                        0.24,
                        "Stage10A full 4-joint smash under 0xAD high-follow (0.24s smoothstep @ 100Hz)",
                    ),
                    (
                        "V6g_stage10a_4joint_0xAD_smooth160ms",
                        ready,
                        q_s10a,
                        -1,
                        36.0,
                        "smoothstep_mc2_once",
                        0.16,
                        "Stage10A full 4-joint smash under 0xAD high-follow (0.16s fast smoothstep @ 100Hz)",
                    ),
                    (
                        "V6h_stage10a_4joint_0xAD_oneshot",
                        ready,
                        q_s10a,
                        -1,
                        36.0,
                        "oneshot",
                        0.0,
                        "Stage10A full 4-joint smash under 0xAD high-follow (single-shot max speed)",
                    ),
                    (
                        "V6i_stage10b_oblique_0xAD_smooth200ms",
                        ready,
                        q_s10b,
                        -1,
                        36.0,
                        "smoothstep_mc2_once",
                        0.20,
                        "Stage10B oblique 4-joint smash (J1=+28 deg) under 0xAD high-follow (0.20s smoothstep)",
                    ),
                ]
                for vid, qs, qe, aj, sdeg, pat, rs, desc in l6_adv_specs:
                    trials.append(
                        LatencyTrialSpec(
                            subtest_id="L6_load_and_multijoint",
                            variant_id=vid,
                            description=desc,
                            q_start_deg=qs,
                            q_end_deg=qe,
                            active_joint=aj,
                            step_deg=sdeg,
                            dispatch_pattern=pat,
                            cmd_hz=100.0,
                            ramp_s=rs,
                            speed_pct=100,
                            move_mode=MOVE_MODE_J,
                            is_mit_mode=MIT_FLAG_HIGH_FOLLOW,
                            observe_s=0.95,
                            repeat_idx=rep,
                        )
                    )

    return trials


def run_l1_can_probe(
    *,
    mode: str,
    piper: Any | None,
    sim: DryRunPiperSim | None,
    duration_s: float = 3.0,
    poll_hz: float = 400.0,
    kbd: TerminalEstopListener | None = None,
    signal_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """L1: Read-only high-rate CAN RX polling & hardware timestamp freshness benchmark."""
    dt = 1.0 / float(poll_hz)
    n_polls = max(20, int(round(duration_s * poll_hz)))
    t_mono: list[float] = []
    hw_j_ts: list[float] = []
    hw_h_ts: list[float] = []
    q_samples: list[np.ndarray] = []
    j_hz_vals: list[float] = []
    h_hz_vals: list[float] = []

    fallback_q = np.deg2rad(BASE_READY_DEG)
    t0 = time.monotonic()
    for i in range(n_polls):
        if signal_reasons:
            raise RuntimeError(f"Operator signal during L1: {signal_reasons[0]}")
        if kbd is not None:
            r = kbd.poll_estop_reason()
            if r:
                raise RuntimeError(f"Operator E-stop during L1: {r}")
        t_now = time.monotonic()
        if mode == "dry-run":
            assert sim is not None
            sim.step_to(i * dt)
            fb = sim.read_feedback()
            t_s = i * dt
        else:
            fb = read_live_piper_feedback(piper, fallback_q)
            fallback_q = fb["q_meas_model"]
            t_s = t_now - t0
            next_t = t0 + (i + 1) * dt
            rem = next_t - time.monotonic()
            if rem > 0.0:
                time.sleep(rem)

        t_mono.append(t_s)
        hw_j_ts.append(float(fb["piper_joint_hw_ts"]))
        hw_h_ts.append(float(fb["piper_hispd_hw_ts"]))
        q_samples.append(np.asarray(fb["q_meas_model"], dtype=np.float64))
        j_hz_vals.append(float(fb["piper_joint_hz"]))
        h_hz_vals.append(float(fb["piper_hispd_hz"]))

    t_arr = np.asarray(t_mono, dtype=np.float64)
    j_ts_arr = np.asarray(hw_j_ts, dtype=np.float64)
    h_ts_arr = np.asarray(hw_h_ts, dtype=np.float64)
    q_arr = np.asarray(q_samples, dtype=np.float64)

    # Detect unique hardware updates via timestamp increments (or angle changes if hw_ts==0)
    dj = np.diff(j_ts_arr)
    changed_j = dj > 1e-9
    if not np.any(changed_j):
        changed_j = np.max(np.abs(np.diff(q_arr, axis=0)), axis=1) > 1e-7
    upd_idx = np.where(changed_j)[0] + 1
    if len(upd_idx) >= 2:
        dt_upd_ms = np.diff(t_arr[upd_idx]) * 1000.0
        eff_rx_hz = float(1000.0 / max(1e-6, float(np.mean(dt_upd_ms))))
        rx_p50_ms = float(np.percentile(dt_upd_ms, 50))
        rx_p95_ms = float(np.percentile(dt_upd_ms, 95))
        rx_max_ms = float(np.max(dt_upd_ms))
    else:
        eff_rx_hz = 0.0
        rx_p50_ms = rx_p95_ms = rx_max_ms = float("nan")

    dup_ratio = float(1.0 - (len(upd_idx) / max(1, len(t_arr) - 1)))
    q_std_deg = np.rad2deg(np.std(q_arr, axis=0))

    return {
        "poll_hz_target": float(poll_hz),
        "samples": int(len(t_arr)),
        "duration_s": round(float(t_arr[-1] - t_arr[0]) if len(t_arr) > 1 else 0.0, 3),
        "unique_joint_updates": int(len(upd_idx)),
        "duplicate_poll_ratio": round(dup_ratio, 4),
        "effective_joint_rx_hz": round(eff_rx_hz, 2),
        "sdk_reported_joint_hz_mean": round(float(np.mean(j_hz_vals)), 2),
        "sdk_reported_hispd_hz_mean": round(float(np.mean(h_hz_vals)), 2),
        "inter_update_dt_ms": {
            "p50": round(rx_p50_ms, 3) if math.isfinite(rx_p50_ms) else None,
            "p95": round(rx_p95_ms, 3) if math.isfinite(rx_p95_ms) else None,
            "max": round(rx_max_ms, 3) if math.isfinite(rx_max_ms) else None,
        },
        "static_encoder_noise_std_deg": [round(float(x), 4) for x in q_std_deg],
        "static_q_mean_model_deg": [round(float(x), 3) for x in np.rad2deg(np.mean(q_arr, axis=0))],
    }


def run_piper_latency_diagnostics(
    *,
    mode: str,
    piper_can: str = "can0",
    subtests: str = "all",
    repeats: int = 2,
    enable_advanced_modes: bool = False,
    include_extra_joints: bool = True,
    racket_state: str = "with_racket",
    l1_duration_s: float = 3.0,
    log_hz: float = 200.0,
    settle_s: float = 0.65,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Test Eng 6A (dry-run, read-only probe, or live hardware bench suite)."""
    if subtests.strip().lower() == "all":
        selected = {"L1", "L2", "L3", "L4", "L5", "L6"}
    else:
        selected = {s.strip().upper() for s in subtests.split(",") if s.strip()}

    if output_dir is None:
        output_dir = _REPO_ROOT / "sim2real_test" / "live_logs" / "piper_latency_diag"
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    stem = f"{ts}_piper_latency_diag_{mode}_{racket_state}"
    npz_path = output_dir / f"{stem}.npz"
    meta_path = output_dir / f"{stem}_meta.json"

    signal_reasons: list[str] = []
    old_sigint = signal.getsignal(signal.SIGINT)
    old_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(signum: int, _frame: Any) -> None:
        name = "SIGTERM" if signum == signal.SIGTERM else "SIGINT"
        if not signal_reasons:
            signal_reasons.append(f"signal_estop:{name}")

    piper: Any = None
    sim: DryRunPiperSim | None = None
    last_mdeg: list[int] | None = None
    initial_q_model: np.ndarray | None = None

    if mode == "dry-run":
        sim = DryRunPiperSim(racket_attached=(racket_state != "no_racket"))
        firmware_audit = sim.query_firmware_audit()
        initial_q_model = np.deg2rad(BASE_READY_DEG).copy()
    else:
        from piper_sdk import C_PiperInterface_V2

        piper = C_PiperInterface_V2(piper_can)
        piper.ConnectPort()
        time.sleep(0.30)
        start_mdeg = _capture_piper_hold_mdeg(piper)
        if start_mdeg is None:
            raise RuntimeError(f"Failed to read initial PiPER angles on CAN interface {piper_can!r}")
        last_mdeg = list(start_mdeg)
        initial_q_model = piper_sdk_to_quad_arm(np.deg2rad(np.asarray(start_mdeg, dtype=np.float64) * 1e-3))
        firmware_audit = query_live_piper_firmware_audit(piper)

    print(f"[TEST-ENG-6A] Mode={mode} | CAN={piper_can} | Racket={racket_state} | Subtests={sorted(selected)}", flush=True)
    print(f"[TEST-ENG-6A] Firmware audit: {json.dumps(firmware_audit, ensure_ascii=False)}", flush=True)

    l1_report: dict[str, Any] | None = None
    records: list[dict[str, Any]] = []
    trial_manifests: list[dict[str, Any]] = []
    skipped_canary_groups: set[str] = set()
    outcome = "COMPLETED"
    error_reason: str | None = None

    sim_clock_s = 0.0

    def _check_estop(kbd: TerminalEstopListener) -> None:
        if signal_reasons:
            raise RuntimeError(signal_reasons[0])
        r = kbd.poll_estop_reason()
        if r:
            raise RuntimeError(r)

    def _move_gentle(kbd: TerminalEstopListener, q_from: np.ndarray, q_to: np.ndarray, duration_s: float, label: str) -> np.ndarray:
        nonlocal last_mdeg, sim_clock_s
        q_a = np.asarray(q_from, dtype=np.float64).reshape(6)
        q_b = clamp_safe_arm_model_rad(q_to)
        max_delta = float(np.max(np.abs(q_b - q_a)))
        eff_dur = max(duration_s, max_delta / 0.50)
        dt_g = 0.02  # 50 Hz gentle interpolation
        n_steps = max(1, int(round(eff_dur / dt_g)))
        reposition_spd = 25
        if mode == "live":
            print(f"[TEST-ENG-6A] Gentle move ({label}, {eff_dur:.2f}s, {reposition_spd}% speed)...", flush=True)
            piper.MotionCtrl_2(CTRL_MODE_CAN, MOVE_MODE_J, reposition_spd, MIT_FLAG_POS_VEL)
        q_cur = q_a.copy()
        for i in range(n_steps):
            _check_estop(kbd)
            u = smoothstep01((i + 1) / n_steps)
            q_des = q_a + u * (q_b - q_a)
            q_cur = q_cur + np.clip(q_des - q_cur, -0.55 * dt_g, 0.55 * dt_g)
            q_cur = clamp_safe_arm_model_rad(q_cur)
            if mode == "dry-run":
                assert sim is not None
                sim_clock_s += dt_g
                if i == 0:
                    sim.send_motion_ctrl_2(t_now=sim_clock_s, move_mode=MOVE_MODE_J, speed_pct=reposition_spd, is_mit_mode=MIT_FLAG_POS_VEL)
                sim.send_joint_ctrl(t_now=sim_clock_s, q_model_rad=q_cur)
                sim.step_to(sim_clock_s)
            else:
                mdeg = model_rad_to_sdk_mdeg(q_cur)
                last_mdeg = mdeg
                piper.JointCtrl(*mdeg)
                time.sleep(dt_g)
        # Closed-loop settle gate: ensure arm fully reaches q_b and comes completely to rest!
        if mode == "dry-run":
            assert sim is not None
            sim.send_joint_ctrl(t_now=sim_clock_s, q_model_rad=q_b)
        else:
            mdeg = model_rad_to_sdk_mdeg(q_b)
            last_mdeg = mdeg
            piper.JointCtrl(*mdeg)
        stable_ticks = 0
        need_stable_ticks = max(3, int(round(settle_s / dt_g)))
        max_wait_ticks = int(round(5.0 / dt_g))
        q_meas_now = q_b.copy()
        prev_q_meas = q_meas_now.copy()
        for w_i in range(max_wait_ticks):
            _check_estop(kbd)
            if mode == "dry-run":
                assert sim is not None
                sim_clock_s += dt_g
                sim.step_to(sim_clock_s)
                fb = sim.read_feedback()
            else:
                time.sleep(dt_g)
                fb = read_live_piper_feedback(piper, q_b)
            q_meas_now = fb["q_meas_model"]
            err_deg = float(np.max(np.abs(np.rad2deg(q_meas_now - q_b))))
            dq_est = float(np.max(np.abs(q_meas_now - prev_q_meas))) / dt_g if w_i > 0 else 1.0
            prev_q_meas = q_meas_now.copy()
            if err_deg <= 0.6 and dq_est <= 0.04:
                stable_ticks += 1
                if stable_ticks >= need_stable_ticks:
                    break
            else:
                stable_ticks = 0
        return q_meas_now

    try:
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)

        with TerminalEstopListener() as kbd:
            # L1 always runs first (read-only!) when selected or in probe mode
            if "L1" in selected or mode == "probe":
                print(f"[TEST-ENG-6A] Running L1 read-only CAN RX freshness probe ({l1_duration_s:.1f}s)...", flush=True)
                l1_report = run_l1_can_probe(
                    mode=mode,
                    piper=piper,
                    sim=sim,
                    duration_s=l1_duration_s,
                    poll_hz=400.0,
                    kbd=kbd,
                    signal_reasons=signal_reasons,
                )
                print(
                    f"[TEST-ENG-6A] L1 result: eff_rx_hz={l1_report['effective_joint_rx_hz']} Hz | "
                    f"dup={l1_report['duplicate_poll_ratio']*100:.1f}% | "
                    f"dt_p50/p95/max={l1_report['inter_update_dt_ms']}",
                    flush=True,
                )

            if mode == "probe":
                outcome = "PROBE_OK"
            else:
                trials = build_trial_plan(
                    selected_subtests=selected,
                    repeats=repeats,
                    enable_advanced_modes=enable_advanced_modes,
                    include_extra_joints=include_extra_joints,
                )
                if mode == "live":
                    print(
                        "[TEST-ENG-6A] E-STOP ARMED: Press SPACE / ESC / Ctrl+C at ANY moment to lock PiPER immediately!",
                        flush=True,
                    )
                    _enable_piper_and_wait(piper, timeout_s=3.0)
                    print("[TEST-ENG-6A] All 6 PiPER motors enabled. Moving gently to overhead ready pose...", flush=True)

                assert initial_q_model is not None
                q_cur_meas = _move_gentle(kbd, initial_q_model, np.deg2rad(BASE_READY_DEG), 3.0 if mode == "live" else 0.4, "initial->ready")
                vel_filt = CausalJointVelocityFilter(
                    num_joints=6,
                    cfg=VelocityFilterConfig(
                        method="butter2_diff",
                        cutoff_hz=22.0,
                        sample_hz=float(log_hz),
                    ),
                )
                vel_filt.reset(q_cur_meas)

                dt_log = 1.0 / float(log_hz)
                for t_idx, spec in enumerate(trials):
                    if spec.canary_group and (not spec.is_canary) and (spec.canary_group in skipped_canary_groups):
                        trial_manifests.append(
                            {
                                "trial_idx": t_idx,
                                "subtest_id": spec.subtest_id,
                                "variant_id": spec.variant_id,
                                "status": "SKIPPED_CANARY_FAILED",
                            }
                        )
                        continue

                    q_start = clamp_safe_arm_model_rad(np.deg2rad(np.asarray(spec.q_start_deg, dtype=np.float64)))
                    q_end = clamp_safe_arm_model_rad(np.deg2rad(np.asarray(spec.q_end_deg, dtype=np.float64)))

                    # Gently position at exact trial start pose in standard safe 15% MOVE_J
                    q_cur_meas = _move_gentle(
                        kbd,
                        q_cur_meas,
                        q_start,
                        0.85 if mode == "live" else 0.15,
                        f"trial#{t_idx}->{spec.variant_id}_start",
                    )
                    vel_filt.reset(q_cur_meas)

                    print(
                        f"[TEST-ENG-6A] Trial {t_idx+1:02d}/{len(trials):02d} | {spec.subtest_id} / {spec.variant_id} "
                        f"| rep={spec.repeat_idx} | spd={spec.speed_pct}% | mode=0x{spec.move_mode:02X}/0x{spec.is_mit_mode:02X}",
                        flush=True,
                    )

                    n_log = max(10, int(round(spec.observe_s * log_hz)))
                    cmd_period_s = 1.0 / max(1.0, float(spec.cmd_hz))
                    next_cmd_t = 0.0
                    mc2_sent_once = False
                    oneshot_sent = False
                    q_cmd_curr = q_start.copy()

                    t_trial0 = time.monotonic()
                    trial_q_trace: list[np.ndarray] = []

                    for k in range(n_log):
                        _check_estop(kbd)
                        t_rel = k * dt_log
                        t_tx_mono = time.monotonic()

                        should_send_cmd = False
                        if spec.dispatch_pattern == "oneshot":
                            if not oneshot_sent:
                                should_send_cmd = True
                                oneshot_sent = True
                                q_cmd_curr = q_end.copy()
                        elif t_rel + 1e-9 >= next_cmd_t:
                            should_send_cmd = True
                            next_cmd_t += cmd_period_s
                            if spec.dispatch_pattern in ("smoothstep_stream", "smoothstep_mc2_once"):
                                u = smoothstep01(t_rel / max(1e-4, spec.ramp_s))
                                q_cmd_curr = q_start + u * (q_end - q_start)
                            elif spec.dispatch_pattern == "lead_waypoint_stream":
                                u = smoothstep01((t_rel + spec.lead_s) / max(1e-4, spec.ramp_s))
                                q_cmd_curr = q_start + u * (q_end - q_start)
                            else:
                                q_cmd_curr = q_end.copy()

                        q_cmd_curr = clamp_safe_arm_model_rad(q_cmd_curr)
                        send_mc2_now = False
                        if should_send_cmd:
                            if spec.dispatch_pattern in ("mc2_every_tick", "smoothstep_stream"):
                                send_mc2_now = True
                            elif not mc2_sent_once:
                                send_mc2_now = True
                                mc2_sent_once = True

                            if mode == "dry-run":
                                assert sim is not None
                                if send_mc2_now:
                                    sim.send_motion_ctrl_2(
                                        t_now=sim_clock_s,
                                        move_mode=spec.move_mode,
                                        speed_pct=spec.speed_pct,
                                        is_mit_mode=spec.is_mit_mode,
                                    )
                                sim.send_joint_ctrl(t_now=sim_clock_s, q_model_rad=q_cmd_curr)
                            else:
                                mdeg = model_rad_to_sdk_mdeg(q_cmd_curr)
                                last_mdeg = mdeg
                                if send_mc2_now:
                                    piper.MotionCtrl_2(
                                        CTRL_MODE_CAN,
                                        spec.move_mode,
                                        int(spec.speed_pct),
                                        spec.is_mit_mode,
                                    )
                                piper.JointCtrl(*mdeg)

                        if mode == "dry-run":
                            assert sim is not None
                            sim_clock_s += dt_log
                            sim.step_to(sim_clock_s)
                            fb = sim.read_feedback()
                            t_rx_mono = t_tx_mono + 0.0002
                        else:
                            fb = read_live_piper_feedback(piper, q_cur_meas)
                            t_rx_mono = time.monotonic()

                        q_meas = fb["q_meas_model"]
                        q_cur_meas = q_meas
                        dq_filt = vel_filt.update(q_meas)
                        trial_q_trace.append(q_meas.copy())

                        # Live safety guard on arm status / fault / excessive overshoot
                        if fb["fault_reason"] is not None:
                            if spec.is_canary and spec.canary_group:
                                print(
                                    f"[TEST-ENG-6A][WARN] Canary {spec.variant_id} tripped {fb['fault_reason']}; "
                                    f"reverting to safe MOVE_J and skipping group {spec.canary_group}.",
                                    flush=True,
                                )
                                skipped_canary_groups.add(spec.canary_group)
                                if mode == "live":
                                    _lock_piper_current_position(piper, fallback_mdeg=last_mdeg, speed_pct=15)
                                break
                            raise RuntimeError(f"PiPER hardware fault during {spec.variant_id}: {fb['fault_reason']}")

                        records.append(
                            {
                                "trial_idx": t_idx,
                                "t_rel_s": t_rel,
                                "t_tx_mono": t_tx_mono,
                                "t_rx_mono": t_rx_mono,
                                "cmd_sent": 1 if should_send_cmd else 0,
                                "mc2_sent": 1 if send_mc2_now else 0,
                                "q_cmd_model": q_cmd_curr.copy(),
                                "q_start_model": q_start.copy(),
                                "q_end_model": q_end.copy(),
                                "q_meas_model": q_meas.copy(),
                                "dq_filt_model": dq_filt.copy(),
                                "dq_motor_hispd": fb["dq_motor_hispd"].copy(),
                                "effort_nm": fb["effort_nm"].copy(),
                                "current_a": fb["current_a"].copy(),
                                "drv_temp_c": fb["drv_temp_c"].copy(),
                                "bus_vol_v": fb["bus_vol_v"].copy(),
                                "piper_joint_hw_ts": float(fb["piper_joint_hw_ts"]),
                                "piper_hispd_hw_ts": float(fb["piper_hispd_hw_ts"]),
                                "arm_status_code": int(fb["arm_status_code"]),
                                "motion_status_code": int(fb["motion_status_code"]),
                            }
                        )

                        if mode == "live":
                            next_tick = t_trial0 + (k + 1) * dt_log
                            rem = next_tick - time.monotonic()
                            if rem > 0.0:
                                time.sleep(rem)

                    # Evaluate canary safety before permitting 25-deg advanced mode test
                    canary_ok = True
                    if spec.is_canary and spec.canary_group not in skipped_canary_groups and trial_q_trace:
                        q_tr = np.rad2deg(np.asarray(trial_q_trace, dtype=np.float64))
                        j = spec.active_joint if spec.active_joint >= 0 else 1
                        sgn = 1.0 if spec.step_deg >= 0 else -1.0
                        end_d = float(spec.q_end_deg[j])
                        overshoot = float(np.max(sgn * (q_tr[:, j] - end_d)))
                        if overshoot > 3.5:
                            canary_ok = False
                            skipped_canary_groups.add(spec.canary_group)
                            print(
                                f"[TEST-ENG-6A][WARN] Canary {spec.variant_id} overshoot={overshoot:.2f} deg > 3.5 deg; "
                                f"skipping {spec.canary_group}.",
                                flush=True,
                            )

                    # Always return cleanly to standard safe MOVE_J mode after any advanced mode trial
                    if mode == "live" and (spec.move_mode != MOVE_MODE_J or spec.is_mit_mode != MIT_FLAG_POS_VEL):
                        piper.MotionCtrl_2(CTRL_MODE_CAN, MOVE_MODE_J, 15, MIT_FLAG_POS_VEL)
                        time.sleep(0.04)

                    trial_manifests.append(
                        {
                            "trial_idx": t_idx,
                            "subtest_id": spec.subtest_id,
                            "variant_id": spec.variant_id,
                            "description": spec.description,
                            "active_joint": spec.active_joint,
                            "step_deg": spec.step_deg,
                            "dispatch_pattern": spec.dispatch_pattern,
                            "cmd_hz": spec.cmd_hz,
                            "ramp_s": spec.ramp_s,
                            "lead_s": spec.lead_s,
                            "speed_pct": spec.speed_pct,
                            "move_mode": spec.move_mode,
                            "is_mit_mode": spec.is_mit_mode,
                            "repeat_idx": spec.repeat_idx,
                            "is_canary": spec.is_canary,
                            "canary_passed": canary_ok if spec.is_canary else None,
                            "status": "OK" if (spec.canary_group not in skipped_canary_groups) else "CANARY_TRIPPED",
                        }
                    )

                # Gently return to ready pose at end of suite
                _move_gentle(kbd, q_cur_meas, np.deg2rad(BASE_READY_DEG), 1.5 if mode == "live" else 0.2, "final->ready")

    except BaseException as exc:
        outcome = "ESTOP_OR_ABORTED"
        error_reason = str(exc)
        print(f"[TEST-ENG-6A][ABORT] {error_reason}", flush=True)
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
        if piper is not None:
            if mode == "live":
                hold_mdeg = _lock_piper_current_position(piper, fallback_mdeg=last_mdeg, speed_pct=15)
                if hold_mdeg is not None:
                    for _ in range(10):
                        try:
                            piper.MotionCtrl_2(CTRL_MODE_CAN, MOVE_MODE_J, 15, MIT_FLAG_POS_VEL)
                            piper.JointCtrl(*hold_mdeg)
                        except Exception:
                            pass
                        time.sleep(0.02)
                    print(
                        f"[TEST-ENG-6A] PiPER actively locked at {[round(v * 1e-3, 2) for v in hold_mdeg]} deg.",
                        flush=True,
                    )
            if hasattr(piper, "DisconnectPort"):
                try:
                    piper.DisconnectPort()
                except Exception:
                    pass

    # Save telemetry NPZ & metadata JSON
    if records:
        np.savez_compressed(
            npz_path,
            trial_idx=np.array([r["trial_idx"] for r in records], dtype=np.int32),
            t_rel_s=np.array([r["t_rel_s"] for r in records], dtype=np.float64),
            t_tx_mono=np.array([r["t_tx_mono"] for r in records], dtype=np.float64),
            t_rx_mono=np.array([r["t_rx_mono"] for r in records], dtype=np.float64),
            cmd_sent=np.array([r["cmd_sent"] for r in records], dtype=np.int8),
            mc2_sent=np.array([r["mc2_sent"] for r in records], dtype=np.int8),
            q_cmd_model=np.array([r["q_cmd_model"] for r in records], dtype=np.float64),
            q_start_model=np.array([r["q_start_model"] for r in records], dtype=np.float64),
            q_end_model=np.array([r["q_end_model"] for r in records], dtype=np.float64),
            q_meas_model=np.array([r["q_meas_model"] for r in records], dtype=np.float64),
            dq_filt_model=np.array([r["dq_filt_model"] for r in records], dtype=np.float64),
            dq_motor_hispd=np.array([r["dq_motor_hispd"] for r in records], dtype=np.float64),
            effort_nm=np.array([r["effort_nm"] for r in records], dtype=np.float64),
            current_a=np.array([r["current_a"] for r in records], dtype=np.float64),
            drv_temp_c=np.array([r["drv_temp_c"] for r in records], dtype=np.float64),
            bus_vol_v=np.array([r["bus_vol_v"] for r in records], dtype=np.float64),
            piper_joint_hw_ts=np.array([r["piper_joint_hw_ts"] for r in records], dtype=np.float64),
            piper_hispd_hw_ts=np.array([r["piper_hispd_hw_ts"] for r in records], dtype=np.float64),
            arm_status_code=np.array([r["arm_status_code"] for r in records], dtype=np.int16),
            motion_status_code=np.array([r["motion_status_code"] for r in records], dtype=np.int16),
        )

    meta: dict[str, Any] = {
        "schema": "quadsmash-test-eng-6a-piper-latency-v1",
        "timestamp": ts,
        "mode": mode,
        "piper_can": piper_can,
        "racket_state": racket_state,
        "log_hz": float(log_hz),
        "selected_subtests": sorted(selected),
        "enable_advanced_modes": bool(enable_advanced_modes),
        "outcome": outcome,
        "error_reason": error_reason,
        "firmware_audit": firmware_audit,
        "l1_can_probe": l1_report,
        "trials": trial_manifests,
        "total_samples": int(len(records)),
        "npz_file": str(npz_path) if records else None,
        "meta_file": str(meta_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"[TEST-ENG-6A] Saved meta -> {meta_path}", flush=True)
    if records:
        print(f"[TEST-ENG-6A] Saved NPZ  -> {npz_path} ({len(records)} samples)", flush=True)
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Test Eng 6A: AgileX PiPER S-V1.9-0 Latency Root-Cause Diagnostic Runner")
    ap.add_argument(
        "--mode",
        choices=("dry-run", "probe", "live"),
        default="dry-run",
        help="dry-run (simulated plant), probe (read-only CAN/EEPROM audit, zero motion), or live (real PiPER).",
    )
    ap.add_argument("--piper-can", default="can0", help="SocketCAN interface for PiPER (default: can0).")
    ap.add_argument(
        "--subtests",
        default="all",
        help="Comma-separated subtests to run: all, or subset of L1,L2,L3,L4,L5,L6 (default: all).",
    )
    ap.add_argument("--repeats", type=int, default=2, help="Repeats per variant for L2/L3/L4/L6 (default: 2).")
    ap.add_argument(
        "--enable-advanced-modes",
        action="store_true",
        help="Opt-in canary-guarded probe of MOVE_J high-follow (0xAD) and MOVE_CPV (0x05) in L5.",
    )
    ap.add_argument(
        "--no-extra-joints",
        action="store_true",
        help="Skip J1/J3/J5 checks in L3 (run J2 only for faster bench test).",
    )
    ap.add_argument(
        "--racket-state",
        choices=("with_racket", "no_racket"),
        default="with_racket",
        help="Tag whether R2.1+AXFORCE80 racket is mounted (for with/without inertia comparison).",
    )
    ap.add_argument("--l1-duration-s", type=float, default=3.0, help="Duration of L1 read-only CAN probe (s).")
    ap.add_argument("--log-hz", type=float, default=200.0, help="Telemetry sampling rate during trials (Hz).")
    ap.add_argument("--settle-s", type=float, default=0.65, help="Settle pause before each trial (s).")
    ap.add_argument("--output-dir", type=Path, default=None, help="Output directory for NPZ + meta JSON.")
    ap.add_argument(
        "--i-understand-hardware-risk",
        action="store_true",
        help="Mandatory safety acknowledgement required for --mode live.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "live" and not args.i_understand_hardware_risk:
        print(
            "[ERROR] --mode live actuates the physical PiPER arm and requires --i-understand-hardware-risk.\n"
            "        Use --mode probe for read-only CAN/EEPROM audit or --mode dry-run for offline test.",
            file=sys.stderr,
        )
        return 2
    meta = run_piper_latency_diagnostics(
        mode=args.mode,
        piper_can=args.piper_can,
        subtests=args.subtests,
        repeats=max(1, int(args.repeats)),
        enable_advanced_modes=bool(args.enable_advanced_modes),
        include_extra_joints=(not bool(args.no_extra_joints)),
        racket_state=args.racket_state,
        l1_duration_s=float(args.l1_duration_s),
        log_hz=float(args.log_hz),
        settle_s=float(args.settle_s),
        output_dir=args.output_dir,
    )
    return 0 if meta["outcome"] in ("COMPLETED", "PROBE_OK") else 1


if __name__ == "__main__":
    raise SystemExit(main())
