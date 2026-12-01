"""Zero-training Real-Robot Safe Motion-Flow Controller for Unitree Go2 + AgileX PiPER + Racket.

Designed specifically for ball-free real-robot validation of the complete motion sequence:
  Stand Ready -> Crouch & Vertical Jump Takeoff -> Airborne Overhead Badminton Swing
  -> Cushioned Landing Absorption -> Calm 4-Foot Upright Recovery (ZERO falls, ZERO ball tracker).

Reuses frozen pretrained G04 elite jump-recovery parameters from existing repository artifacts
(`reports/G04/guided_teacher_search02/metrics.json`, zero training) augmented with:
  1. 0g-timed, CPU-FK-verified collision-free sky-high overhead PiPER badminton swing
     (stays strictly inside real PiPER torque `[30, 32, 25, 12, 12, 8] Nm` & velocity specs).
  2. Real-robot onboard-sensor-only landing stabilization (Go2 IMU gravity/gyro + 12 leg encoders:
     deadbanded anti-sag height leveling, pitch PI+D, hip roll damping, and smooth calm-hold taper).
  3. Three staged hardware commissioning modes (`stage1_arm_only`, `stage2_gentle_hop`,
     `stage3_full_motion`) plus an online software safety guard (`RealRobotSafetyGuard`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - standalone laptop deployment without PyTorch
    torch = None  # type: ignore[assignment]

if torch is not None:
    try:
        from quadsmash.control.jump_teacher import teacher_action
    except ImportError:
        # Standalone fallback (identical to quadsmash/control/jump_teacher.py)
        def teacher_action(observation: "torch.Tensor", parameters: "torch.Tensor") -> "torch.Tensor":
            t = observation[:, 775]
            ct, pt, cth, cca, eth, eca, bias, tt, tth, tca, damp, post, rbias, pgain = parameters.unbind(1)
            crouch = (t >= 0.8) & (t < 0.8 + ct)
            push = (t >= 0.8 + ct) & (t < 0.8 + ct + pt)
            tuck = (t >= 0.8 + ct + pt) & (t < 0.8 + ct + pt + tt)
            recovery = t >= 0.8 + ct + pt + tt
            action = torch.zeros((len(t), 18), device=observation.device, dtype=observation.dtype)
            action[:, 4:8] = torch.where(crouch, cth, torch.where(push, -eth, torch.where(tuck, tth, post * recovery)))[:, None]
            action[:, 8:12] = torch.where(crouch, -cca, torch.where(push, eca, torch.where(tuck, tca, -2.0 * post * recovery)))[:, None]
            offset = push * bias + recovery * (rbias + pgain * observation[:, 6])
            action[:, 4:6] += offset[:, None]
            action[:, 6:8] -= offset[:, None]
            action[:, :12] -= (recovery * damp)[:, None] * observation[:, 27:39]
            return action.clamp(-1.0, 1.0)
else:
    teacher_action = None  # type: ignore[assignment]


def teacher_action_numpy(obs_794: np.ndarray, params_14: np.ndarray) -> np.ndarray:
    """Exact pure-NumPy single-robot equivalent of `quadsmash.control.jump_teacher.teacher_action`."""
    t = float(obs_794[775])
    ct, pt, cth, cca, eth, eca, bias, tt, tth, tca, damp, post, rbias, pgain = [float(x) for x in params_14]
    crouch = (t >= 0.8) and (t < 0.8 + ct)
    push = (t >= 0.8 + ct) and (t < 0.8 + ct + pt)
    tuck = (t >= 0.8 + ct + pt) and (t < 0.8 + ct + pt + tt)
    recovery = t >= 0.8 + ct + pt + tt
    action = np.zeros(18, dtype=np.float64)
    if crouch:
        action[4:8] = cth
        action[8:12] = -cca
    elif push:
        action[4:8] = -eth
        action[8:12] = eca
    elif tuck:
        action[4:8] = tth
        action[8:12] = tca
    elif recovery:
        action[4:8] = post
        action[8:12] = -2.0 * post
    offset = (bias if push else 0.0) + ((rbias + pgain * float(obs_794[6])) if recovery else 0.0)
    action[4:6] += offset
    action[6:8] -= offset
    if recovery:
        action[:12] -= damp * np.asarray(obs_794[27:39], dtype=np.float64)
    return np.clip(action, -1.0, 1.0)

from .hardware_contract import (
    CONTROL_DT_S,
    RealRobotCommandPacket,
    build_hardware_packet,
)

BUNDLED_G04_ELITE_PATH = Path(__file__).resolve().parent / "weights" / "g04_elite_metrics.json"
WORKSTATION_G04_ELITE_PATH = Path("/home/autodrive/LZQW/unitree_smash/reports/G04/guided_teacher_search02/metrics.json")
DEFAULT_G04_ELITE_PATH = BUNDLED_G04_ELITE_PATH if BUNDLED_G04_ELITE_PATH.is_file() else WORKSTATION_G04_ELITE_PATH
DEFAULT_FULL_RACKET_USD = Path("/home/autodrive/LZQW/unitree_smash/assets/quadsmash_full_racket_v4_r3.usd")

# QuadSmash default standing joint angles (12 Go2 legs + 6 PiPER arm, rad).
DEFAULT_QUAD_Q18_RAD: np.ndarray = np.array(
    [
        0.1, -0.1, 0.1, -0.1,        # FL, FR, RL, RR hip
        0.8, 0.8, 1.0, 1.0,          # FL, FR, RL, RR thigh
        -1.5, -1.5, -1.5, -1.5,      # FL, FR, RL, RR calf
        0.0, 1.0, -1.0, 0.0, 0.0, 0.0,  # PiPER joint1..joint6 (~[0, 57.3, -57.3, 0, 0, 0] deg)
    ],
    dtype=np.float64,
)

# Standard QuadSmash joint position limits (18x2, rad) used for offline CPU dry-runs.
DEFAULT_QUAD_LIMITS_18X2: np.ndarray = np.array(
    [
        [-1.0472, 1.0472], [-1.0472, 1.0472], [-1.0472, 1.0472], [-1.0472, 1.0472],
        [-1.5708, 3.4907], [-1.5708, 3.4907], [-0.5236, 4.5379], [-0.5236, 4.5379],
        [-2.7227, -0.8378], [-2.7227, -0.8378], [-2.7227, -0.8378], [-2.7227, -0.8378],
        [-2.6180, 2.1677], [0.0, 3.1398], [-2.9671, 0.0],
        [-1.7453, 1.7453], [-1.2200, 1.2200], [-2.0944, 2.0944],
    ],
    dtype=np.float64,
)


def _inference_mode(fn):
    """Apply `torch.inference_mode()` when PyTorch is installed; no-op in pure-NumPy deployments."""
    return torch.inference_mode()(fn) if torch is not None else fn


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


@dataclass(frozen=True)
class SafeMotionStageConfig:
    """Configuration for one real-robot safe commissioning stage (zero training)."""

    stage_name: str
    label_zh: str
    description: str
    enable_jump: bool = True
    enable_swing: bool = True
    # Jump shaping relative to frozen pretrained G04 elite parameters
    crouch_scale: float = 0.85
    extend_thigh: float = 0.82
    extend_calf: float = 0.96
    push_time_s: float = 0.163
    front_bias: float = -0.12
    # Pre-stand & recovery stabilization (real onboard IMU + leg encoders only)
    pre_stand_posture: float = -0.14
    catch_rec_posture: float = -0.08
    settle_rec_posture: float = -0.11
    catch_front_bias: float = -0.138
    settle_front_bias: float = -0.02
    catch_damp: float = 0.064
    calm_damp: float = 0.015
    catch_pitch_fb: float = -0.58
    calm_pitch_fb: float = -0.38
    catch_pitch_d: float = 0.090
    calm_pitch_d: float = 0.025
    catch_roll_kp: float = -0.64
    calm_roll_kp: float = -0.35
    catch_roll_kd: float = 0.060
    calm_roll_kd: float = 0.020
    vel_lpf_alpha: float = 0.78
    target_calf_off: float = 0.01
    kp_sag: float = 0.14
    ki_sag: float = 0.20
    ki_pitch: float = 0.28
    settle_t0_s: float = 1.75
    settle_dur_s: float = 0.65
    calm_t0_s: float = 2.25
    calm_dur_s: float = 0.65
    # Collision-free sky-high overhead PiPER badminton swing (deg, sagittal J1=J4=J6=0)
    arm_ready_deg: tuple[float, ...] = (0.0, 73.0, -148.0, 0.0, -50.0, 0.0)
    arm_peak_deg: tuple[float, ...] = (0.0, 44.0, -134.0, 0.0, -50.0, 0.0)
    arm_smash_deg: tuple[float, ...] = (0.0, 92.0, -96.0, 0.0, -22.0, 0.0)
    arm_max_speed_rad_s: float = 2.05
    # Swing start offset relative to t_takeoff_s (default +0.03s in sim; negative leads hardware lag)
    swing_start_offset_s: float = 0.03
    swing_peak_dur_s: float = 0.16
    swing_smash_dur_s: float = 0.34
    piper_swing_speed_pct: int = 80
    retract_delay_s: float = 0.85
    retract_dur_s: float = 1.35
    # Go2 low-level PD gains (sim default 25/0.5; non-jump standing stages can use stiffer 35/1.0)
    leg_kp: float = 25.0
    leg_kd: float = 0.5
    # Optional push-phase dynamic Kp boost (tapered smoothly back to leg_kp after takeoff for soft landing)
    leg_push_kp: float | None = None
    # Optional calf push-bias coupling (multiplies front_bias on calves during push: front -bias, rear +bias)
    push_calf_bias_scale: float = 0.0
    # Optional airborne tuck scaling relative to frozen G04 elite tuck_thigh / tuck_calf
    tuck_thigh_scale: float = 1.0
    tuck_calf_scale: float = 1.0
    # Optional crouch->push smoothstep onset ramp (s) to prevent single-tick J2 inertial torque spikes
    push_onset_ramp_s: float = 0.0
    # SafetyGuard airborne & dynamic-jump guard windows after takeoff (s)
    airborne_guard_window_s: float = 0.35
    dynamic_jump_window_s: float = 0.55

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_commissioning_stages() -> dict[str, SafeMotionStageConfig]:
    """Return the real-robot commissioning ladder (Stage 0.5B + Stage 1/2/3)."""
    return {
        "stage0_stand_only": SafeMotionStageConfig(
            stage_name="stage0_stand_only",
            label_zh="阶段0.5B：Go2 温和起身与原地稳站验证 (不起跳、不挥拍)",
            description="Go2 stands up gently and holds calm 4-foot upright stance while PiPER stays stationary.",
            enable_jump=False,
            enable_swing=False,
            arm_max_speed_rad_s=0.80,
            leg_kp=35.0,
            leg_kd=1.0,
        ),
        "stage1_arm_only": SafeMotionStageConfig(
            stage_name="stage1_arm_only",
            label_zh="阶段1：原地站立 + 机械臂高位挥拍验证 (不起跳)",
            description="Go2 holds calm 4-foot upright stance (<11 Nm) while PiPER runs the full overhead badminton swing.",
            enable_jump=False,
            enable_swing=True,
            arm_max_speed_rad_s=1.80,
            leg_kp=35.0,
            leg_kd=1.0,
        ),
        "stage2_gentle_hop": SafeMotionStageConfig(
            stage_name="stage2_gentle_hop",
            label_zh="阶段2：低幅缓冲小跳 + 高位挥拍 + 稳定恢复",
            description="Reduced-impulse vertical hop with overhead swing and full upright landing stabilization.",
            enable_jump=True,
            enable_swing=True,
            crouch_scale=0.72,
            extend_thigh=0.65,
            extend_calf=0.78,
            push_time_s=0.145,
            front_bias=-0.20,
            catch_front_bias=-0.138,
            settle_front_bias=0.0,
            settle_t0_s=1.45,
            settle_dur_s=0.45,
            arm_smash_deg=(0.0, 86.0, -100.0, 0.0, -24.0, 0.0),
            arm_max_speed_rad_s=2.05,
            leg_kp=35.0,
            leg_kd=1.0,
            push_calf_bias_scale=1.0,
        ),
        "stage3_full_motion": SafeMotionStageConfig(
            stage_name="stage3_full_motion",
            label_zh="阶段3：完整起跳-空中高位挥拍-落地直立恢复 (真机推荐)",
            description=(
                "Verified CHAMP1 full motion flow calibrated on real Go2+PiPER: vertical jump, "
                "0g sky-high unidirectional overhead badminton swing synchronized with jump apex, and calm 4-foot upright recovery."
            ),
            enable_jump=True,
            enable_swing=True,
            crouch_scale=0.80,
            extend_thigh=0.78,
            extend_calf=0.90,
            push_time_s=0.158,
            front_bias=-0.28,
            catch_front_bias=-0.138,
            settle_front_bias=0.0,
            settle_t0_s=1.48,
            settle_dur_s=0.45,
            arm_ready_deg=(0.0, 50.0, -140.0, 0.0, -50.0, 0.0),
            arm_peak_deg=(0.0, 50.0, -140.0, 0.0, -50.0, 0.0),
            arm_smash_deg=(0.0, 92.0, -96.0, 0.0, -22.0, 0.0),
            arm_max_speed_rad_s=3.10,
            swing_start_offset_s=-0.18,
            swing_peak_dur_s=0.01,
            swing_smash_dur_s=0.22,
            piper_swing_speed_pct=100,
            retract_delay_s=0.55,
            leg_kp=35.0,
            leg_kd=1.0,
            push_calf_bias_scale=1.15,
        ),
        "stage4_triggered_intercept": SafeMotionStageConfig(
            stage_name="stage4_triggered_intercept",
            label_zh="阶段4：外部触发 + 3D 目标点自适应空中拦截挥拍 (路线 B1)",
            description=(
                "Built on the real-robot-verified Stage 3 zero-fall jump-recovery base (Kp=35, Kd=1.0): "
                "holds symmetric spine-centered armed stance (J1=0, J2=52) during crouch & vertical takeoff "
                "(<0.2 deg airborne roll), then sweeps J1/J2/J3/J5 unidirectionally through the 3D target."
            ),
            enable_jump=True,
            enable_swing=True,
            crouch_scale=0.80,
            extend_thigh=0.78,
            extend_calf=0.90,
            push_time_s=0.158,
            front_bias=-0.28,
            catch_front_bias=-0.138,
            settle_front_bias=0.0,
            settle_t0_s=1.48,
            settle_dur_s=0.45,
            arm_ready_deg=(0.0, 52.0, -138.0, 0.0, -48.0, 0.0),
            arm_peak_deg=(0.0, 52.0, -138.0, 0.0, -48.0, 0.0),
            arm_smash_deg=(0.0, 86.0, -100.0, 0.0, -24.0, 0.0),
            arm_max_speed_rad_s=2.65,
            swing_start_offset_s=-0.06,
            swing_peak_dur_s=0.01,
            swing_smash_dur_s=0.25,
            piper_swing_speed_pct=100,
            retract_delay_s=0.55,
            leg_kp=35.0,
            leg_kd=1.0,
            push_calf_bias_scale=1.15,
        ),
        "stage5a_high_jump": SafeMotionStageConfig(
            stage_name="stage5a_high_jump",
            label_zh="阶段5A：方案A 高跳阶梯 Rung 1（90%深蹲+动态推力Kp+0g空中挥拍）",
            description=(
                "Plan A Rung 1 athletic high jump built on the real-robot-verified Stage 3/4 controller: "
                "90% G04 crouch/extension stroke, dynamic push-phase Kp=37.5 tapering back to 35 for soft landing, "
                "enhanced midair leg tuck, and centered J2=54 deg 0g midair overhead smash."
            ),
            enable_jump=True,
            enable_swing=True,
            crouch_scale=0.90,
            extend_thigh=0.88,
            extend_calf=0.96,
            push_time_s=0.164,
            front_bias=-0.28,
            catch_rec_posture=-0.09,
            catch_damp=0.075,
            catch_front_bias=-0.138,
            settle_front_bias=0.0,
            settle_t0_s=1.55,
            settle_dur_s=0.45,
            arm_ready_deg=(0.0, 52.0, -138.0, 0.0, -48.0, 0.0),
            arm_peak_deg=(0.0, 52.0, -138.0, 0.0, -48.0, 0.0),
            arm_smash_deg=(0.0, 84.0, -102.0, 0.0, -24.0, 0.0),
            arm_max_speed_rad_s=2.45,
            swing_start_offset_s=-0.12,
            swing_peak_dur_s=0.01,
            swing_smash_dur_s=0.24,
            piper_swing_speed_pct=100,
            retract_delay_s=0.55,
            leg_kp=35.0,
            leg_kd=1.0,
            leg_push_kp=40.0,
            push_calf_bias_scale=1.15,
            tuck_thigh_scale=1.05,
            tuck_calf_scale=1.08,
            push_onset_ramp_s=0.055,
            airborne_guard_window_s=0.58,
            dynamic_jump_window_s=0.85,
        ),
        "stage5b_max_jump": SafeMotionStageConfig(
            stage_name="stage5b_max_jump",
            label_zh="阶段5B：方案A 极限高跳 Rung 2（93%深蹲+动态推力Kp42+深度收腿）",
            description=(
                "Plan A Rung 2 maximum athletic high jump: 93% crouch/extension stroke, "
                "dynamic push-phase Kp=42.0 tapering back to 35 before touchdown, real-robot calibrated "
                "front_bias=-0.28 / push_calf_bias_scale=1.15 pitch balance, and 0g midair overhead smash."
            ),
            enable_jump=True,
            enable_swing=True,
            crouch_scale=0.93,
            extend_thigh=0.92,
            extend_calf=0.98,
            push_time_s=0.168,
            front_bias=-0.28,
            catch_rec_posture=-0.09,
            catch_damp=0.075,
            catch_front_bias=-0.138,
            settle_front_bias=0.0,
            settle_t0_s=1.58,
            settle_dur_s=0.45,
            arm_ready_deg=(0.0, 52.0, -138.0, 0.0, -48.0, 0.0),
            arm_peak_deg=(0.0, 52.0, -138.0, 0.0, -48.0, 0.0),
            arm_smash_deg=(0.0, 84.0, -102.0, 0.0, -24.0, 0.0),
            arm_max_speed_rad_s=2.45,
            swing_start_offset_s=-0.12,
            swing_peak_dur_s=0.01,
            swing_smash_dur_s=0.24,
            piper_swing_speed_pct=100,
            retract_delay_s=0.55,
            leg_kp=35.0,
            leg_kd=1.0,
            leg_push_kp=42.0,
            push_calf_bias_scale=1.15,
            tuck_thigh_scale=1.08,
            tuck_calf_scale=1.12,
            push_onset_ramp_s=0.072,
            airborne_guard_window_s=0.60,
            dynamic_jump_window_s=0.90,
        ),
    }


def load_g04_elite_provenance(elite_path: Path | None = None) -> tuple[list[float], dict[str, Any]]:
    """Load frozen pretrained G04 elite parameters from disk (zero training) with SHA256 audit."""
    if elite_path is None:
        env_override = os.environ.get("QUADSMASH_G04_ELITE_PATH")
        if env_override:
            path = Path(env_override).expanduser().resolve()
        elif BUNDLED_G04_ELITE_PATH.is_file():
            path = BUNDLED_G04_ELITE_PATH.resolve()
        else:
            path = WORKSTATION_G04_ELITE_PATH.resolve()
    else:
        path = Path(elite_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Pretrained G04 elite metrics file not found: {path}")
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    meta = json.loads(raw_bytes.decode("utf-8"))
    elite0 = meta["elite"][0]
    params = [float(x) for x in elite0["parameters"]]
    if len(params) != 14:
        raise ValueError(f"Expected 14 G04 elite jump-recovery parameters, got {len(params)}")
    provenance = {
        "schema": "quadsmash-safe-motion-provenance-v1",
        "training_performed": False,
        "source_artifact": str(path),
        "sha256": sha256,
        "generation": int(meta.get("generation", -1)),
        "seed": int(meta.get("seed", -1)),
        "elite_score": float(elite0.get("score", 0.0)),
        "parameter_names": list(meta.get("parameter_names", [])),
    }
    return params, provenance


@dataclass(frozen=True)
class SafetyGuardConfig:
    """Online real-robot E-stop guardrails aligned with Go2 & PiPER hardware safety."""

    max_tilt_stand_deg: float = 35.0
    max_tilt_airborne_deg: float = 55.0
    max_motor_temp_c: float = 65.0
    max_state_age_s: float = 0.10
    max_tracking_error_stand_deg: float = 45.0
    damping_kd_go2: float = 2.0


@dataclass
class SafetyGuardVerdict:
    safe: bool
    reason: str
    tilt_deg: float
    max_temp_c: float
    state_age_s: float
    max_tracking_err_deg: float


class RealRobotSafetyGuard:
    """Stateless-plus-latch real-robot E-stop supervisor (Go2 damping shutdown + PiPER hold)."""

    def __init__(self, cfg: SafetyGuardConfig | None = None):
        self.cfg = cfg or SafetyGuardConfig()
        self.tripped: bool = False
        self.trip_reason: str = ""

    def reset(self) -> None:
        self.tripped = False
        self.trip_reason = ""

    def trip_external(self, reason: str, *, state_age_s: float = 0.0) -> SafetyGuardVerdict:
        """Immediately latch an external/operator emergency stop (remote, keyboard, signal)."""
        return self._trip(str(reason), 0.0, 0.0, float(state_age_s), 0.0)

    def check(
        self,
        *,
        gravity_b: np.ndarray,
        q_meas_18: np.ndarray,
        q_cmd_18: np.ndarray,
        motor_temps_12: np.ndarray | None = None,
        state_age_s: float = 0.0,
        airborne: bool = False,
        check_tracking_err: bool = True,
        max_tracking_err_deg_override: float | None = None,
        external_estop_reason: str | None = None,
    ) -> SafetyGuardVerdict:
        if self.tripped:
            return SafetyGuardVerdict(False, self.trip_reason, 0.0, 0.0, state_age_s, 0.0)
        if external_estop_reason:
            return self.trip_external(external_estop_reason, state_age_s=state_age_s)

        g = np.asarray(gravity_b, dtype=np.float64).reshape(3)
        qm = np.asarray(q_meas_18, dtype=np.float64).reshape(18)
        qc = np.asarray(q_cmd_18, dtype=np.float64).reshape(18)
        if not (np.isfinite(g).all() and np.isfinite(qm).all() and np.isfinite(qc).all()):
            return self._trip("non_finite_state_or_command", 999.0, 0.0, state_age_s, 999.0)

        gnorm = float(np.linalg.norm(g))
        if gnorm < 0.2:
            return self._trip("invalid_imu_gravity_vector", 999.0, 0.0, state_age_s, 0.0)
        tilt_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, -g[2] / gnorm)))))
        max_temp = float(np.max(motor_temps_12)) if motor_temps_12 is not None else 35.0
        track_err_deg = float(math.degrees(np.max(np.abs(qc[:12] - qm[:12]))))

        if state_age_s > self.cfg.max_state_age_s:
            return self._trip(f"state_timeout:{state_age_s:.3f}s", tilt_deg, max_temp, state_age_s, track_err_deg)
        if max_temp >= self.cfg.max_motor_temp_c:
            return self._trip(f"motor_overtemp:{max_temp:.1f}C", tilt_deg, max_temp, state_age_s, track_err_deg)
        tilt_lim = self.cfg.max_tilt_airborne_deg if airborne else self.cfg.max_tilt_stand_deg
        if tilt_deg > tilt_lim:
            return self._trip(f"excessive_tilt:{tilt_deg:.1f}deg>{tilt_lim:.0f}deg", tilt_deg, max_temp, state_age_s, track_err_deg)
        track_lim = (
            float(max_tracking_err_deg_override)
            if max_tracking_err_deg_override is not None
            else self.cfg.max_tracking_error_stand_deg
        )
        if check_tracking_err and (not airborne) and track_err_deg > track_lim:
            return self._trip(
                f"leg_tracking_error:{track_err_deg:.1f}deg>{track_lim:.0f}deg",
                tilt_deg,
                max_temp,
                state_age_s,
                track_err_deg,
            )

        return SafetyGuardVerdict(True, "ok", tilt_deg, max_temp, state_age_s, track_err_deg)

    def _trip(self, reason: str, tilt: float, temp: float, age: float, err: float) -> SafetyGuardVerdict:
        self.tripped = True
        self.trip_reason = reason
        return SafetyGuardVerdict(False, reason, tilt, temp, age, err)


class SafeMotionFlowController:
    """Batched PyTorch/CPU 100 Hz ball-free Jump -> Overhead Swing -> Upright Recovery controller.

    Uses ONLY real-robot onboard sensors (Go2 IMU gravity/gyro + 12 Go2 leg joint encoders + clock).
    """

    def __init__(
        self,
        stage_cfg: SafeMotionStageConfig,
        *,
        num_envs: int = 1,
        device: str | Any = "cpu",
        default_q18: Any = None,
        limits_18x2: Any = None,
        elite_path: Path | None = None,
        start_from_ready_arm: bool = False,
    ):
        self.stage = stage_cfg
        self.num_envs = int(num_envs)
        self.start_from_ready_arm = bool(start_from_ready_arm)
        elite_list, self.provenance = load_g04_elite_provenance(elite_path)

        np_params = np.asarray(elite_list, dtype=np.float64).copy()
        np_params[1] = float(stage_cfg.push_time_s)
        np_params[2] *= float(stage_cfg.crouch_scale)
        np_params[3] *= float(stage_cfg.crouch_scale)
        np_params[4] = float(stage_cfg.extend_thigh)
        np_params[5] = float(stage_cfg.extend_calf)
        np_params[6] = float(stage_cfg.front_bias)
        if float(stage_cfg.tuck_thigh_scale) != 1.0:
            np_params[8] = float(np.clip(np_params[8] * float(stage_cfg.tuck_thigh_scale), -0.96, 0.96))
        if float(stage_cfg.tuck_calf_scale) != 1.0:
            np_params[9] = float(np.clip(np_params[9] * float(stage_cfg.tuck_calf_scale), -0.96, 0.96))
        np_params[10] = float(stage_cfg.catch_damp)
        np_params[11] = float(stage_cfg.catch_rec_posture)
        np_params[12] = float(stage_cfg.catch_front_bias)
        np_params[13] = float(stage_cfg.catch_pitch_fb)
        self._np_base_params = np_params

        self.crouch_time_s = float(np_params[0])
        self.push_time_s = float(np_params[1])
        self.tuck_time_s = float(np_params[7])
        self.t_crouch0_s = 0.80
        self.t_push0_s = self.t_crouch0_s + self.crouch_time_s
        self.t_takeoff_s = self.t_push0_s + self.push_time_s
        self.t_rec_s = self.t_takeoff_s + self.tuck_time_s

        if default_q18 is None:
            q18_np = DEFAULT_QUAD_Q18_RAD.copy()
        elif torch is not None and isinstance(default_q18, torch.Tensor):
            q18_np = default_q18.detach().cpu().numpy().astype(np.float64).reshape(18)
        else:
            q18_np = np.asarray(default_q18, dtype=np.float64).reshape(18).copy()

        if limits_18x2 is None:
            lim_np = DEFAULT_QUAD_LIMITS_18X2.copy()
        elif torch is not None and isinstance(limits_18x2, torch.Tensor):
            lim_np = limits_18x2.detach().cpu().numpy().astype(np.float64).reshape(18, 2)
        else:
            lim_np = np.asarray(limits_18x2, dtype=np.float64).reshape(18, 2).copy()

        self._np_default_q18 = q18_np
        self._np_limits_18 = lim_np
        self._np_arm_lo = lim_np[12:, 0] + 0.08
        self._np_arm_hi = lim_np[12:, 1] - 0.08
        self._np_q_default_arm = np.clip(q18_np[12:].copy(), self._np_arm_lo, self._np_arm_hi)
        self._np_q_ready_arm = np.clip(np.deg2rad(stage_cfg.arm_ready_deg), self._np_arm_lo, self._np_arm_hi)
        self._np_q_peak_arm = np.clip(np.deg2rad(stage_cfg.arm_peak_deg), self._np_arm_lo, self._np_arm_hi)
        self._np_q_smash_arm = np.clip(np.deg2rad(stage_cfg.arm_smash_deg), self._np_arm_lo, self._np_arm_hi)
        self._np_side_sign = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)

        if torch is not None:
            self.device = torch.device(device)
            self.base_params = torch.tensor(np_params, dtype=torch.float32, device=self.device)
            self.default_q18 = torch.as_tensor(q18_np, dtype=torch.float32, device=self.device).reshape(18).clone()
            self.limits_18 = torch.as_tensor(lim_np, dtype=torch.float32, device=self.device).reshape(18, 2).clone()
            self.arm_lo = self.limits_18[12:, 0] + 0.08
            self.arm_hi = self.limits_18[12:, 1] - 0.08
            self.q_default_arm = torch.clamp(self.default_q18[12:].clone(), self.arm_lo, self.arm_hi)
            self.q_ready_arm = torch.clamp(
                torch.tensor([math.radians(a) for a in stage_cfg.arm_ready_deg], dtype=torch.float32, device=self.device),
                self.arm_lo,
                self.arm_hi,
            )
            self.q_peak_arm = torch.clamp(
                torch.tensor([math.radians(a) for a in stage_cfg.arm_peak_deg], dtype=torch.float32, device=self.device),
                self.arm_lo,
                self.arm_hi,
            )
            self.q_smash_arm = torch.clamp(
                torch.tensor([math.radians(a) for a in stage_cfg.arm_smash_deg], dtype=torch.float32, device=self.device),
                self.arm_lo,
                self.arm_hi,
            )
            self.side_sign = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float32, device=self.device)[None, :]
        else:
            self.device = "cpu"
        self.reset()

    def apply_arm_targets_deg(
        self,
        arm_ready_deg: tuple[float, ...] | list[float] | np.ndarray,
        arm_peak_deg: tuple[float, ...] | list[float] | np.ndarray,
        arm_smash_deg: tuple[float, ...] | list[float] | np.ndarray,
    ) -> None:
        """Dynamically update PiPER ready/peak/smash poses (deg) for Route B1 target-adaptive strikes."""
        self._np_q_ready_arm = np.clip(np.deg2rad(arm_ready_deg), self._np_arm_lo, self._np_arm_hi)
        self._np_q_peak_arm = np.clip(np.deg2rad(arm_peak_deg), self._np_arm_lo, self._np_arm_hi)
        self._np_q_smash_arm = np.clip(np.deg2rad(arm_smash_deg), self._np_arm_lo, self._np_arm_hi)
        if torch is not None:
            self.q_ready_arm = torch.as_tensor(self._np_q_ready_arm, dtype=torch.float32, device=self.device).clone()
            self.q_peak_arm = torch.as_tensor(self._np_q_peak_arm, dtype=torch.float32, device=self.device).clone()
            self.q_smash_arm = torch.as_tensor(self._np_q_smash_arm, dtype=torch.float32, device=self.device).clone()

    def sync_arm_cmd_rad(self, q_arm_6_rad: np.ndarray | list[float]) -> None:
        """Synchronize internal arm slew-limiter state with an external arm pose (zero-step handoff)."""
        q_arm = np.clip(np.asarray(q_arm_6_rad, dtype=np.float64).reshape(6), self._np_arm_lo, self._np_arm_hi)
        self._np_prev_arm_cmd = q_arm.copy()
        if torch is not None:
            t_arm = torch.as_tensor(q_arm, dtype=torch.float32, device=self.device)
            self.prev_arm_cmd = t_arm[None].expand(self.num_envs, -1).clone()

    def reset_integrators(self) -> None:
        """Reset landing pitch/sag integrators before launching a new triggered shot."""
        self._np_pitch_int = 0.0
        self._np_sag_int = 0.0
        if torch is not None:
            self.pitch_int.zero_()
            self.sag_int.zero_()

    def reset(self) -> None:
        init_arm_np = self._np_q_ready_arm if self.start_from_ready_arm else self._np_q_default_arm
        self._np_prev_arm_cmd = init_arm_np.copy()
        self._np_pitch_int = 0.0
        self._np_sag_int = 0.0
        self._np_filt_wx = 0.0
        self._np_filt_wy = 0.0
        self._np_filt_qd = np.zeros(12, dtype=np.float64)
        if torch is not None:
            n = self.num_envs
            d = self.device
            init_arm_t = self.q_ready_arm if self.start_from_ready_arm else self.q_default_arm
            self.prev_arm_cmd = init_arm_t[None].expand(n, -1).clone()
            self.pitch_int = torch.zeros((n, 1), dtype=torch.float32, device=d)
            self.sag_int = torch.zeros((n, 1), dtype=torch.float32, device=d)
            self.filt_wx = torch.zeros((n, 1), dtype=torch.float32, device=d)
            self.filt_wy = torch.zeros((n, 1), dtype=torch.float32, device=d)
            self.filt_qd = torch.zeros((n, 12), dtype=torch.float32, device=d)

    def phase_at_time(self, sim_t: float) -> tuple[str, str]:
        """Return (english_code, chinese_label) for the current motion-flow timestamp."""
        if not self.stage.enable_jump:
            if sim_t < self.t_takeoff_s + 0.03:
                return "READY_STANCE", "阶段1：原地站立预备"
            if sim_t < self.t_takeoff_s + 0.70:
                return "AIRBORNE_SWING", "阶段2：机械臂高位挥拍验证"
            return "STABLE_RECOVERY", "阶段3：挥拍后平稳站立保持"
        if sim_t < self.t_crouch0_s:
            return "READY_STANCE", "阶段1：四足站立与臂姿预备"
        if sim_t < self.t_takeoff_s:
            return "CROUCH_JUMP", "阶段2：下蹲蓄力与蹬伸起跳"
        if sim_t < self.t_takeoff_s + 0.36:
            return "AIRBORNE_SWING", "阶段3：四足腾空与高位挥拍"
        if sim_t < 2.25:
            return "LANDING_ABSORB", "阶段4：四足着陆缓冲与姿态调平"
        return "STABLE_RECOVERY", "阶段5：直立稳定站立恢复"

    @_inference_mode
    def step(
        self,
        obs_policy: torch.Tensor,
        sim_t: float,
        dt_s: float = CONTROL_DT_S,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute 18-DoF absolute joint targets (rad) and normalized leg actions from 794D obs.

        Only onboard proprioceptive slices of `obs_policy` are read:
          - `obs[:, 3:6]`   IMU angular velocity `(wx, wy, wz)`
          - `obs[:, 6:9]`   IMU projected gravity `(gx, gy, gz)`
          - `obs[:, 17:21]` Go2 calf encoder offset relative to default
          - `obs[:, 27:39]` Go2 12-joint velocities
          - `obs[:, 775]`   elapsed clock (if omitted, `sim_t` is used)
        """
        st = self.stage
        n = obs_policy.shape[0]
        if n != self.num_envs:
            raise ValueError(f"Expected batch {self.num_envs}, got {n}")

        # 1. Causal velocity low-pass filter (100% onboard real-robot sensors)
        a_vel = float(st.vel_lpf_alpha)
        self.filt_wx = (1.0 - a_vel) * self.filt_wx + a_vel * obs_policy[:, 3:4]
        self.filt_wy = (1.0 - a_vel) * self.filt_wy + a_vel * obs_policy[:, 4:5]
        self.filt_qd = (1.0 - a_vel) * self.filt_qd + a_vel * obs_policy[:, 27:39]

        gx = obs_policy[:, 6:7]
        gy = obs_policy[:, 7:8]

        # 2. Compute 12-DoF Go2 leg target command
        if not st.enable_jump:
            # Stage 1: calm upright 4-foot stance with onboard anti-sag height PI + pitch/roll stabilization
            act = torch.zeros((n, 18), dtype=torch.float32, device=self.device)
            u_ramp = _smoothstep(sim_t / 0.35)
            calf_off_mean = obs_policy[:, 17:21].mean(dim=1, keepdim=True)
            sag_err = (st.target_calf_off - calf_off_mean).clamp(0.0, 0.30)
            if sim_t >= 0.25:
                self.pitch_int = (self.pitch_int + (-st.ki_pitch * gx) * dt_s).clamp(-0.25, 0.25)
                self.sag_int = (self.sag_int + (st.ki_sag * sag_err) * dt_s).clamp(0.0, 0.16)
            sag_lift = (st.kp_sag * sag_err + self.sag_int) * u_ramp
            act[:, 4:8] = (st.settle_rec_posture * u_ramp - sag_lift).clamp(-1.0, 1.0)
            act[:, 8:12] = (-2.0 * st.settle_rec_posture * u_ramp + 2.0 * sag_lift).clamp(-1.0, 1.0)
            dp = st.settle_front_bias * u_ramp + st.calm_pitch_fb * gx + self.pitch_int - st.calm_pitch_d * self.filt_wy
            # Couple thigh (+dp/-dp) with calf (-2*dp/+2*dp) for pure vertical pitch leveling (keeps feet planted!)
            act[:, 4:6] = (act[:, 4:6] + dp).clamp(-1.0, 1.0)
            act[:, 6:8] = (act[:, 6:8] - dp).clamp(-1.0, 1.0)
            act[:, 8:10] = (act[:, 8:10] - 2.0 * dp).clamp(-1.0, 1.0)
            act[:, 10:12] = (act[:, 10:12] + 2.0 * dp).clamp(-1.0, 1.0)
            act[:, :4] = ((st.calm_roll_kp * gy - st.calm_roll_kd * self.filt_wx) * self.side_sign).clamp(-1.0, 1.0)
            act[:, :12] = (act[:, :12] - st.calm_damp * self.filt_qd).clamp(-1.0, 1.0)
            q_legs = self.default_q18[None, :12] + 0.55 * act[:, :12]
        else:
            obs_filt = obs_policy.clone()
            obs_filt[:, 27:39] = self.filt_qd
            # Subtract 0.5 ms so t=0.800s acts as a deterministic 1-tick neutral bridge between
            # pre-stand and crouch across both float32 (PhysX GPU) and float64 (real-robot CPU).
            obs_filt[:, 775] = float(sim_t) - 5.0e-4

            u_settle = _smoothstep((sim_t - st.settle_t0_s) / st.settle_dur_s)
            u_calm = _smoothstep((sim_t - st.calm_t0_s) / st.calm_dur_s)

            p_cur = self.base_params.clone()
            p_cur[10] = st.catch_damp + (st.calm_damp - st.catch_damp) * u_calm
            p_cur[11] = st.catch_rec_posture + (st.settle_rec_posture - st.catch_rec_posture) * u_settle
            p_cur[12] = st.catch_front_bias + (st.settle_front_bias - st.catch_front_bias) * u_settle
            p_cur[13] = st.catch_pitch_fb + (st.calm_pitch_fb - st.catch_pitch_fb) * u_calm

            act = teacher_action(obs_filt, p_cur[None, :].expand(n, -1))
            t_eff = float(sim_t) - 5.0e-4
            if st.push_calf_bias_scale != 0.0 and (self.t_push0_s <= t_eff < self.t_takeoff_s):
                cb = float(st.front_bias) * float(st.push_calf_bias_scale)
                act[:, 8:10] = (act[:, 8:10] - cb).clamp(-1.0, 1.0)
                act[:, 10:12] = (act[:, 10:12] + cb).clamp(-1.0, 1.0)
            if st.push_onset_ramp_s > 0.0 and (self.t_push0_s <= t_eff < self.t_push0_s + float(st.push_onset_ramp_s)):
                u_push = _smoothstep((t_eff - self.t_push0_s) / float(st.push_onset_ramp_s))
                c_th = p_cur[2]
                c_ca = -p_cur[3]
                act[:, 4:8] = (c_th + u_push * (act[:, 4:8] - c_th)).clamp(-1.0, 1.0)
                act[:, 8:12] = (c_ca + u_push * (act[:, 8:12] - c_ca)).clamp(-1.0, 1.0)
            if sim_t < self.t_crouch0_s:
                u_pre = _smoothstep(sim_t / 0.30)
                act[:, 4:8] = st.pre_stand_posture * u_pre
                act[:, 8:12] = -2.0 * st.pre_stand_posture * u_pre
                dp_pre = (st.calm_pitch_fb * gx - st.calm_pitch_d * self.filt_wy) * u_pre
                act[:, 4:6] = (act[:, 4:6] + dp_pre).clamp(-1.0, 1.0)
                act[:, 6:8] = (act[:, 6:8] - dp_pre).clamp(-1.0, 1.0)
                act[:, 8:10] = (act[:, 8:10] - 2.0 * dp_pre).clamp(-1.0, 1.0)
                act[:, 10:12] = (act[:, 10:12] + 2.0 * dp_pre).clamp(-1.0, 1.0)
                act[:, :4] = (-0.50 * gy - 0.035 * self.filt_wx) * self.side_sign
            elif sim_t >= self.t_rec_s:
                calf_off_mean = obs_policy[:, 17:21].mean(dim=1, keepdim=True)
                sag_err = (st.target_calf_off - calf_off_mean).clamp(0.0, 0.30)
                if sim_t >= st.settle_t0_s:
                    self.pitch_int = (self.pitch_int + (-st.ki_pitch * gx) * dt_s).clamp(-0.22, 0.22)
                    self.sag_int = (self.sag_int + (st.ki_sag * sag_err) * dt_s).clamp(0.0, 0.14)

                sag_lift = (st.kp_sag * sag_err + self.sag_int) * u_settle
                act[:, 4:8] = (act[:, 4:8] - sag_lift).clamp(-1.0, 1.0)
                act[:, 8:12] = (act[:, 8:12] + 2.0 * sag_lift).clamp(-1.0, 1.0)

                cur_pd = st.catch_pitch_d + (st.calm_pitch_d - st.catch_pitch_d) * u_calm
                dp = self.pitch_int - cur_pd * self.filt_wy
                act[:, 4:6] = (act[:, 4:6] + dp).clamp(-1.0, 1.0)
                act[:, 6:8] = (act[:, 6:8] - dp).clamp(-1.0, 1.0)
                if u_settle > 0.0:
                    total_dp = p_cur[12] + p_cur[13] * gx + dp
                    act[:, 8:10] = (act[:, 8:10] - 2.0 * total_dp * u_settle).clamp(-1.0, 1.0)
                    act[:, 10:12] = (act[:, 10:12] + 2.0 * total_dp * u_settle).clamp(-1.0, 1.0)

                cur_rkp = st.catch_roll_kp + (st.calm_roll_kp - st.catch_roll_kp) * u_calm
                cur_rkd = st.catch_roll_kd + (st.calm_roll_kd - st.catch_roll_kd) * u_calm
                roll_hip = (cur_rkp * gy - cur_rkd * self.filt_wx) * self.side_sign
                act[:, :4] = (act[:, :4] + roll_hip).clamp(-1.0, 1.0)

            leg_scale = 0.25 if sim_t < self.t_crouch0_s else 0.55
            q_legs = self.default_q18[None, :12] + leg_scale * act[:, :12]

        # 3. Compute 6-DoF PiPER collision-free sky-high overhead badminton swing
        if not st.enable_swing:
            raw_arm_1 = self.q_default_arm
        else:
            t_sw0 = self.t_takeoff_s + float(st.swing_start_offset_s)
            t_sw_peak = t_sw0 + float(st.swing_peak_dur_s)
            t_sw_smash = t_sw_peak + float(st.swing_smash_dur_s)
            t_ret0 = max(t_sw_smash + 0.15, self.t_takeoff_s + st.retract_delay_s)
            t_ret1 = t_ret0 + st.retract_dur_s
            if (not self.start_from_ready_arm) and sim_t < 0.12:
                raw_arm_1 = self.q_default_arm
            elif (not self.start_from_ready_arm) and sim_t < 0.72:
                raw_arm_1 = torch.lerp(self.q_default_arm, self.q_ready_arm, _smoothstep((sim_t - 0.12) / 0.60))
            elif sim_t < t_sw0:
                raw_arm_1 = self.q_ready_arm
            elif sim_t < t_sw_peak:
                raw_arm_1 = torch.lerp(self.q_ready_arm, self.q_peak_arm, _smoothstep((sim_t - t_sw0) / float(st.swing_peak_dur_s)))
            elif sim_t < t_sw_smash:
                raw_arm_1 = torch.lerp(self.q_peak_arm, self.q_smash_arm, _smoothstep((sim_t - t_sw_peak) / float(st.swing_smash_dur_s)))
            elif sim_t < t_ret0:
                raw_arm_1 = self.q_smash_arm
            elif sim_t < t_ret1:
                raw_arm_1 = torch.lerp(self.q_smash_arm, self.q_ready_arm, _smoothstep((sim_t - t_ret0) / st.retract_dur_s))
            else:
                raw_arm_1 = self.q_ready_arm

        raw_arm = raw_arm_1[None].expand(n, -1)
        arm_max_step = float(st.arm_max_speed_rad_s) * dt_s
        q_arm = (self.prev_arm_cmd + (raw_arm - self.prev_arm_cmd).clamp(-arm_max_step, arm_max_step)).clamp(
            self.arm_lo[None], self.arm_hi[None]
        )
        self.prev_arm_cmd = q_arm.clone()

        q_cmd_18 = torch.cat((q_legs, q_arm), dim=-1).clamp(self.limits_18[None, :, 0], self.limits_18[None, :, 1])
        return q_cmd_18, act

    def step_numpy(
        self,
        obs_794: np.ndarray,
        sim_t: float,
        dt_s: float = CONTROL_DT_S,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pure-NumPy single-robot step (identical to `step()` when PyTorch is unavailable)."""
        obs = np.asarray(obs_794, dtype=np.float64).reshape(-1)
        st = self.stage
        a_vel = float(st.vel_lpf_alpha)
        self._np_filt_wx = (1.0 - a_vel) * self._np_filt_wx + a_vel * float(obs[3])
        self._np_filt_wy = (1.0 - a_vel) * self._np_filt_wy + a_vel * float(obs[4])
        self._np_filt_qd = (1.0 - a_vel) * self._np_filt_qd + a_vel * obs[27:39]

        gx = float(obs[6])
        gy = float(obs[7])
        side = self._np_side_sign

        if not st.enable_jump:
            act = np.zeros(18, dtype=np.float64)
            u_ramp = _smoothstep(sim_t / 0.35)
            calf_off_mean = float(np.mean(obs[17:21]))
            sag_err = float(np.clip(st.target_calf_off - calf_off_mean, 0.0, 0.30))
            if sim_t >= 0.25:
                self._np_pitch_int = float(np.clip(self._np_pitch_int + (-st.ki_pitch * gx) * dt_s, -0.25, 0.25))
                self._np_sag_int = float(np.clip(self._np_sag_int + (st.ki_sag * sag_err) * dt_s, 0.0, 0.16))
            sag_lift = (st.kp_sag * sag_err + self._np_sag_int) * u_ramp
            act[4:8] = np.clip(st.settle_rec_posture * u_ramp - sag_lift, -1.0, 1.0)
            act[8:12] = np.clip(-2.0 * st.settle_rec_posture * u_ramp + 2.0 * sag_lift, -1.0, 1.0)
            dp = st.settle_front_bias * u_ramp + st.calm_pitch_fb * gx + self._np_pitch_int - st.calm_pitch_d * self._np_filt_wy
            # Couple thigh (+dp/-dp) with calf (-2*dp/+2*dp) for pure vertical pitch leveling (keeps feet planted!)
            act[4:6] = np.clip(act[4:6] + dp, -1.0, 1.0)
            act[6:8] = np.clip(act[6:8] - dp, -1.0, 1.0)
            act[8:10] = np.clip(act[8:10] - 2.0 * dp, -1.0, 1.0)
            act[10:12] = np.clip(act[10:12] + 2.0 * dp, -1.0, 1.0)
            act[:4] = np.clip((st.calm_roll_kp * gy - st.calm_roll_kd * self._np_filt_wx) * side, -1.0, 1.0)
            act[:12] = np.clip(act[:12] - st.calm_damp * self._np_filt_qd, -1.0, 1.0)
            q_legs = self._np_default_q18[:12] + 0.55 * act[:12]
        else:
            obs_filt = obs.copy()
            obs_filt[27:39] = self._np_filt_qd
            obs_filt[775] = float(sim_t) - 5.0e-4

            u_settle = _smoothstep((sim_t - st.settle_t0_s) / st.settle_dur_s)
            u_calm = _smoothstep((sim_t - st.calm_t0_s) / st.calm_dur_s)

            p_cur = self._np_base_params.copy()
            p_cur[10] = st.catch_damp + (st.calm_damp - st.catch_damp) * u_calm
            p_cur[11] = st.catch_rec_posture + (st.settle_rec_posture - st.catch_rec_posture) * u_settle
            p_cur[12] = st.catch_front_bias + (st.settle_front_bias - st.catch_front_bias) * u_settle
            p_cur[13] = st.catch_pitch_fb + (st.calm_pitch_fb - st.catch_pitch_fb) * u_calm

            act = teacher_action_numpy(obs_filt, p_cur)
            t_eff = float(sim_t) - 5.0e-4
            if st.push_calf_bias_scale != 0.0 and (self.t_push0_s <= t_eff < self.t_takeoff_s):
                cb = float(st.front_bias) * float(st.push_calf_bias_scale)
                act[8:10] = np.clip(act[8:10] - cb, -1.0, 1.0)
                act[10:12] = np.clip(act[10:12] + cb, -1.0, 1.0)
            if st.push_onset_ramp_s > 0.0 and (self.t_push0_s <= t_eff < self.t_push0_s + float(st.push_onset_ramp_s)):
                u_push = _smoothstep((t_eff - self.t_push0_s) / float(st.push_onset_ramp_s))
                c_th = float(p_cur[2])
                c_ca = -float(p_cur[3])
                act[4:8] = np.clip(c_th + u_push * (act[4:8] - c_th), -1.0, 1.0)
                act[8:12] = np.clip(c_ca + u_push * (act[8:12] - c_ca), -1.0, 1.0)
            if sim_t < self.t_crouch0_s:
                u_pre = _smoothstep(sim_t / 0.30)
                act[4:8] = st.pre_stand_posture * u_pre
                act[8:12] = -2.0 * st.pre_stand_posture * u_pre
                dp_pre = (st.calm_pitch_fb * gx - st.calm_pitch_d * self._np_filt_wy) * u_pre
                act[4:6] = np.clip(act[4:6] + dp_pre, -1.0, 1.0)
                act[6:8] = np.clip(act[6:8] - dp_pre, -1.0, 1.0)
                act[8:10] = np.clip(act[8:10] - 2.0 * dp_pre, -1.0, 1.0)
                act[10:12] = np.clip(act[10:12] + 2.0 * dp_pre, -1.0, 1.0)
                act[:4] = (-0.50 * gy - 0.035 * self._np_filt_wx) * side
            elif sim_t >= self.t_rec_s:
                calf_off_mean = float(np.mean(obs[17:21]))
                sag_err = float(np.clip(st.target_calf_off - calf_off_mean, 0.0, 0.30))
                if sim_t >= st.settle_t0_s:
                    self._np_pitch_int = float(np.clip(self._np_pitch_int + (-st.ki_pitch * gx) * dt_s, -0.22, 0.22))
                    self._np_sag_int = float(np.clip(self._np_sag_int + (st.ki_sag * sag_err) * dt_s, 0.0, 0.14))

                sag_lift = (st.kp_sag * sag_err + self._np_sag_int) * u_settle
                act[4:8] = np.clip(act[4:8] - sag_lift, -1.0, 1.0)
                act[8:12] = np.clip(act[8:12] + 2.0 * sag_lift, -1.0, 1.0)

                cur_pd = st.catch_pitch_d + (st.calm_pitch_d - st.catch_pitch_d) * u_calm
                dp = self._np_pitch_int - cur_pd * self._np_filt_wy
                act[4:6] = np.clip(act[4:6] + dp, -1.0, 1.0)
                act[6:8] = np.clip(act[6:8] - dp, -1.0, 1.0)
                if u_settle > 0.0:
                    total_dp = float(p_cur[12]) + float(p_cur[13]) * gx + dp
                    act[8:10] = np.clip(act[8:10] - 2.0 * total_dp * u_settle, -1.0, 1.0)
                    act[10:12] = np.clip(act[10:12] + 2.0 * total_dp * u_settle, -1.0, 1.0)

                cur_rkp = st.catch_roll_kp + (st.calm_roll_kp - st.catch_roll_kp) * u_calm
                cur_rkd = st.catch_roll_kd + (st.calm_roll_kd - st.catch_roll_kd) * u_calm
                roll_hip = (cur_rkp * gy - cur_rkd * self._np_filt_wx) * side
                act[:4] = np.clip(act[:4] + roll_hip, -1.0, 1.0)

            leg_scale = 0.25 if sim_t < self.t_crouch0_s else 0.55
            q_legs = self._np_default_q18[:12] + leg_scale * act[:12]

        if not st.enable_swing:
            raw_arm = self._np_q_default_arm
        else:
            t_sw0 = self.t_takeoff_s + float(st.swing_start_offset_s)
            t_sw_peak = t_sw0 + float(st.swing_peak_dur_s)
            t_sw_smash = t_sw_peak + float(st.swing_smash_dur_s)
            t_ret0 = max(t_sw_smash + 0.15, self.t_takeoff_s + st.retract_delay_s)
            t_ret1 = t_ret0 + st.retract_dur_s
            if (not self.start_from_ready_arm) and sim_t < 0.12:
                raw_arm = self._np_q_default_arm
            elif (not self.start_from_ready_arm) and sim_t < 0.72:
                u = _smoothstep((sim_t - 0.12) / 0.60)
                raw_arm = self._np_q_default_arm + u * (self._np_q_ready_arm - self._np_q_default_arm)
            elif sim_t < t_sw0:
                raw_arm = self._np_q_ready_arm
            elif sim_t < t_sw_peak:
                u = _smoothstep((sim_t - t_sw0) / float(st.swing_peak_dur_s))
                raw_arm = self._np_q_ready_arm + u * (self._np_q_peak_arm - self._np_q_ready_arm)
            elif sim_t < t_sw_smash:
                u = _smoothstep((sim_t - t_sw_peak) / float(st.swing_smash_dur_s))
                raw_arm = self._np_q_peak_arm + u * (self._np_q_smash_arm - self._np_q_peak_arm)
            elif sim_t < t_ret0:
                raw_arm = self._np_q_smash_arm
            elif sim_t < t_ret1:
                u = _smoothstep((sim_t - t_ret0) / st.retract_dur_s)
                raw_arm = self._np_q_smash_arm + u * (self._np_q_ready_arm - self._np_q_smash_arm)
            else:
                raw_arm = self._np_q_ready_arm

        arm_max_step = float(st.arm_max_speed_rad_s) * dt_s
        q_arm = np.clip(
            self._np_prev_arm_cmd + np.clip(raw_arm - self._np_prev_arm_cmd, -arm_max_step, arm_max_step),
            self._np_arm_lo,
            self._np_arm_hi,
        )
        self._np_prev_arm_cmd = q_arm.copy()
        q_cmd_18 = np.clip(np.concatenate((q_legs, q_arm)), self._np_limits_18[:, 0], self._np_limits_18[:, 1])
        return q_cmd_18, act

    def current_leg_gains(self, sim_t: float) -> tuple[float, float]:
        """Return active Go2 (Kp, Kd) at `sim_t` (supports smooth push-phase Kp boost + soft-landing taper)."""
        base_kp = float(self.stage.leg_kp)
        base_kd = float(self.stage.leg_kd)
        push_kp = self.stage.leg_push_kp
        if push_kp is None or (not self.stage.enable_jump):
            return base_kp, base_kd
        p_kp = float(push_kp)
        t_up0 = self.t_crouch0_s
        t_up1 = self.t_crouch0_s + 0.12
        t_dn0 = self.t_takeoff_s + 0.02
        t_dn1 = self.t_takeoff_s + 0.14
        if sim_t < t_up0 or sim_t >= t_dn1:
            return base_kp, base_kd
        if sim_t < t_up1:
            u = _smoothstep((sim_t - t_up0) / (t_up1 - t_up0))
            return base_kp + u * (p_kp - base_kp), base_kd
        if sim_t < t_dn0:
            return p_kp, base_kd
        u = _smoothstep((sim_t - t_dn0) / (t_dn1 - t_dn0))
        return p_kp + u * (base_kp - p_kp), base_kd

    def step_hardware_packet(
        self,
        tick: int,
        sim_t: float,
        obs_1x794: "torch.Tensor | np.ndarray",
        *,
        prev_target_q_18: np.ndarray | None = None,
    ) -> tuple[RealRobotCommandPacket, np.ndarray]:
        """Compute one single-robot 100 Hz step and emit a Go2 SDK2 + PiPER S-V1.9-0 packet."""
        if torch is not None and isinstance(obs_1x794, torch.Tensor):
            q_cmd_t, _ = self.step(obs_1x794, sim_t)
            q18 = q_cmd_t[0].detach().cpu().numpy().astype(np.float64)
        else:
            q18, _ = self.step_numpy(np.asarray(obs_1x794, dtype=np.float64), sim_t)
        phase_en, _ = self.phase_at_time(sim_t)
        packet = build_hardware_packet(
            tick=tick,
            time_s=sim_t,
            target_q_18=q18,
            joint_limits_18x2=self._np_limits_18,
            prev_target_q_18=prev_target_q_18,
            phase_name=phase_en,
            recovery_gate_active=bool(sim_t >= self.t_rec_s),
            arm_max_slew_rad_s=float(self.stage.arm_max_speed_rad_s) + 0.5,
        )
        kp, kd = self.current_leg_gains(sim_t)
        packet.go2_kp = [kp] * 12
        packet.go2_kd = [kd] * 12
        return packet, q18


@_inference_mode
def benchmark_safe_motion_latency(
    stage_name: str = "stage3_full_motion",
    *,
    device: str = "cpu",
    warmup_iters: int = 30,
    measure_iters: int = 300,
    budget_ms: float = 10.0,
) -> dict[str, Any]:
    """Benchmark 100 Hz single-robot latency of SafeMotionFlowController."""
    stages = get_commissioning_stages()
    ctrl = SafeMotionFlowController(stages[stage_name], num_envs=1, device=device)
    use_torch = (torch is not None) and (device != "numpy")
    if use_torch:
        obs = torch.zeros((1, 794), dtype=torch.float32, device=ctrl.device)
        obs[:, 8] = -1.0
        for i in range(warmup_iters):
            ctrl.step(obs, 0.01 * (i % 450))
        if ctrl.device.type == "cuda":
            torch.cuda.synchronize(ctrl.device)
        lat_ms: list[float] = []
        for i in range(measure_iters):
            t0 = time.perf_counter()
            q18, _ = ctrl.step(obs, 0.01 * (i % 450))
            if ctrl.device.type == "cuda":
                torch.cuda.synchronize(ctrl.device)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if not torch.isfinite(q18).all():
                raise RuntimeError("Non-finite joint target during benchmark")
    else:
        obs_np = np.zeros(794, dtype=np.float64)
        obs_np[8] = -1.0
        for i in range(warmup_iters):
            ctrl.step_numpy(obs_np, 0.01 * (i % 450))
        lat_ms = []
        for i in range(measure_iters):
            t0 = time.perf_counter()
            q18_np, _ = ctrl.step_numpy(obs_np, 0.01 * (i % 450))
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if not np.isfinite(q18_np).all():
                raise RuntimeError("Non-finite joint target during benchmark")

    arr = np.asarray(lat_ms, dtype=np.float64)
    p99 = float(np.percentile(arr, 99))
    return {
        "device": str(ctrl.device) if use_torch else "cpu_numpy",
        "stage": stage_name,
        "iterations": int(measure_iters),
        "budget_ms": float(budget_ms),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": p99,
        "max_ms": float(arr.max()),
        "realtime_100hz_ready": p99 < budget_ms,
    }
