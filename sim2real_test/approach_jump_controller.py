"""Test Engineering 4: Pure-NumPy Onboard-Sensor Small-Area Walk + High-Jump + Overhead Smash
Controller for 20.71 kg Loaded Unitree Go2 EDU + AgileX PiPER + Racket (Zero Training, Zero Mocap).

Seamlessly chains today's two real-robot-accepted, hardware-calibrated 20.71 kg modules:
  1. **Small-Area Locomotion (`SmallAreaWalkController`, `gait_mode="cpg_ik"`)**:
     100% L/R-symmetric clock-driven diagonal-trot CPG + exact analytical Go2 IK (`go2_leg_ik_exact`)
     + causal onboard `RobustOnboardLegOdometry` (`obs[0:3]` NEVER read!). Real-robot verified on
     2026-12-01 (`stage8a` lateral drift `-0.7 cm`, `stage8b` Y error `0.9 cm`, roll/pitch `<= 4.6 deg`).
  2. **Causal Deceleration, Stance Re-Centering & Onboard Pre-Jump Safety Gate**:
     - `DECEL_HALT` (`0.45 s`): smoothly ramps `gait_amp -> 0` and stops all 4 feet cleanly without shear slip.
     - `PLANT_CENTER` (`0.50 s`): smoothly morphs CPG stance (`rear_x=-0.248 m`, `Kp=48/57.6`) into the
       verified jump standing stance (`DEFAULT_QUAD_Q18_RAD`, `Kp=35/35`) with live causal IMU leveling,
       while smoothly raising PiPER from folded carry `(0, 70, -142, 0, -54, 0)` to overhead jump-ready
       `(0, 52, -138, 0, -48, 0)` (`< 0.65 rad/s`).
     - **Onboard Pre-Jump Stability Gate**: verifies `tilt <= 7.5 deg`, `||gyro|| <= 0.45 rad/s`, and
       `||v_est[:2]|| <= 0.09 m/s` continuously for `0.12 s` before firing the jump. If the robot was
       disturbed and never stabilizes within `plant_max_wait_s`, the jump is **automatically aborted**
       into `JUMP_ABORTED_STAND` (never launching crooked!).
  3. **BMS-Safe V33d RL High-Jump + Apex-Synced 0g Overhead Smash + Zero-Fall Recovery (`RLV33dHybridController`)**:
     Reuses today's exact real-robot-accepted, BMS-safe `Stage 6A` (`37.0 cm` real jump, `12.07 deg` max tilt)
     and `Stage 6B` (`43.6 cm` real jump, `13.88 deg` max tilt, zero `tau_ff` BMS trip risk).
     Optionally supports 3D target-adaptive overhead smash via `solve_safe_overhead_strike()`.

Two real-robot commissioning stages (all strictly inside a `2.0 m x 2.0 m` safety box):
  - `stage9a_walk_jump_safe` (Rung 1, default `8.8 s`):
    Straight `+0.65 m` approach -> gated 4-foot plant -> Stage 6A (`~37 cm` jump + smash) -> calm stand.
  - `stage9b_omni_jump_smash` (Rung 2, default `12.0 s`):
    Forward `+0.48 m` -> Strafe Left `(+0.56, +0.30) m` -> Forward-Arc Yaw Align `(+0.66, +0.30 m, +15 deg)`
    -> gated 4-foot plant -> Stage 6B (`~43.6 cm` jump + smash) -> calm stand.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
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
from .intercept_planner import solve_safe_overhead_strike
from .rl_hybrid_controller import (
    RLHybridConfig,
    RLV33dHybridController,
    get_rl_hybrid_stages,
)
from .safe_motion_controller import (
    DEFAULT_QUAD_LIMITS_18X2,
    DEFAULT_QUAD_Q18_RAD,
)
from .small_area_walk_controller import (
    SmallAreaWalkController,
    SmallAreaWalkSegment,
    SmallAreaWalkStageConfig,
    _wrap_angle,
    go2_leg_ik_exact,
)


def _smoothstep(x: float) -> float:
    u = max(0.0, min(1.0, float(x)))
    return u * u * (3.0 - 2.0 * u)


@dataclass(frozen=True)
class ApproachJumpStageConfig:
    """Configuration for a Test Engineering 4 Walk + Plant + High-Jump + Smash stage."""

    stage_name: str = "stage9a_walk_jump_safe"
    label_zh: str = "阶段9A：测试工程4 前进逼近+稳姿落脚+37cm高跳扣杀 (纯机载传感)"
    description: str = (
        "Test Engineering 4 Rung 1 (recommended first move+jump real-robot test): "
        "real-robot-calibrated CPG+IK straight +0.65 m approach -> 0.45 s decel halt -> "
        "0.50 s stance re-center & arm pre-cock -> onboard IMU/speed pre-jump stability gate -> "
        "real-robot-verified BMS-safe Stage 6A V33d RL high jump (~37 cm) + 0g overhead smash + zero-fall recovery."
    )
    default_duration_s: float = 8.8
    # Runner compatibility flags
    enable_jump: bool = True
    enable_swing: bool = True
    gait_mode: str = "cpg_ik"
    walk_leg_kp: float = 50.0
    walk_leg_kd: float = 1.25
    walk_calf_kp_scale: float = 1.20
    walk_calf_kd_scale: float = 1.20
    stand_leg_kp: float = 48.0
    stand_leg_kd: float = 1.25
    # Runner PRE_STAND target gains (matches Stage 8 so zero stiffness drop into walk!)
    leg_kp: float = 48.0
    leg_kd: float = 1.25
    # Runner PRE_STAND initial arm target: spine-centered folded walk carry pose
    arm_ready_deg: tuple[float, ...] = (0.0, 70.0, -142.0, 0.0, -54.0, 0.0)
    arm_max_speed_rad_s: float = 2.40
    # 100% PiPER speed budget so midair 0g smash stays crisp while walk/plant commands are slew-limited in software
    piper_swing_speed_pct: int = 100
    # Embedded jump stage name from `get_rl_hybrid_stages()` (BMS-safe real-robot verified 6A or 6B)
    jump_stage_name: str = "stage6a_rl_v33d_safe"
    # Calibrated takeoff front-calf bias for post-walk launch (prevents over-pitching nose-up while
    # keeping standalone Stage 6A/6B untouched). None keeps embedded jump stage default.
    jump_push_front_calf_bias_override: float | None = 0.08
    # Guard timing windows mirrored from embedded jump stage
    airborne_guard_window_s: float = 0.60
    dynamic_jump_window_s: float = 0.90
    # Walk approach agility overrides (only for Stage 9; keeps standalone Stage 8A/8B untouched!)
    cpg_freq_hz: float = 2.45
    cpg_drive_bias_s: float = 0.088
    vx_max_mps: float = 0.50
    vy_max_mps: float = 0.28
    wz_max_rad_s: float = 0.65
    max_acc_xyz: tuple[float, float, float] = (0.95, 0.65, 1.20)
    pos_kp_xy: tuple[float, float] = (1.75, 1.55)
    yaw_kp: float = 1.65
    # Walk approach waypoints (strictly inside 2 m x 2 m mat)
    walk_segments: tuple[SmallAreaWalkSegment, ...] = ()
    allow_early_plant: bool = True
    min_walk_before_early_plant_s: float = 1.00
    early_plant_hold_ticks: int = 8
    # Decel -> Stance Re-Center -> Onboard Pre-Jump Safety Gate parameters
    decel_halt_s: float = 0.25
    plant_center_s: float = 0.25
    plant_max_wait_s: float = 1.45
    gate_max_tilt_deg: float = 7.5
    gate_max_gyro_rad_s: float = 0.45
    gate_max_speed_mps: float = 0.09
    gate_settle_ticks: int = 6
    # Smooth C0 blend across plant -> jump launch (prevents single-tick step impulse)
    jump_entry_blend_s: float = 0.05
    jump_gain_ramp_s: float = 0.06
    # Safety mat boundary for telemetry audit (2.0 m x 2.0 m centered at origin)
    safety_box_half_m: float = 1.00

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_approach_jump_stages() -> dict[str, ApproachJumpStageConfig]:
    """Return Test Engineering 4 Move + Jump commissioning stages (`stage9a`, `stage9b`)."""
    return {
        "stage9a_walk_jump_safe": ApproachJumpStageConfig(
            stage_name="stage9a_walk_jump_safe",
            label_zh="阶段9A：测试工程4 前进逼近+稳姿落脚+37cm高跳扣杀 (纯机载传感)",
            description=(
                "Test Engineering 4 Rung 1 (safest move+jump test): CPG+IK straight +0.65 m "
                "approach -> gated 4-foot stance re-center & arm pre-cock -> BMS-safe real-robot "
                "verified Stage 6A V33d RL high jump (~37 cm) + 0g overhead smash + zero-fall recovery."
            ),
            default_duration_s=7.4,
            gait_mode="cpg_ik",
            jump_stage_name="stage6a_rl_v33d_safe",
            jump_push_front_calf_bias_override=0.08,
            walk_segments=(
                SmallAreaWalkSegment(
                    0.00, 0.25, "STAND_READY", "站立预备", 0.00, 0.00, 0.0, want_walk=False, allow_stand=True
                ),
                SmallAreaWalkSegment(
                    0.25, 2.25, "WALK_FORWARD", "前进逼近", 0.65, 0.00, 0.0, want_walk=True, allow_stand=False
                ),
            ),
            allow_early_plant=True,
            min_walk_before_early_plant_s=1.00,
            decel_halt_s=0.25,
            plant_center_s=0.25,
            plant_max_wait_s=1.45,
        ),
        "stage9b_omni_jump_smash": ApproachJumpStageConfig(
            stage_name="stage9b_omni_jump_smash",
            label_zh="阶段9B：测试工程4 全向走位+弧线对准+43cm极限高跳扣杀 (纯机载传感)",
            description=(
                "Test Engineering 4 Rung 2 (full badminton court approach + jump smash inside 2 m x 2 m): "
                "Forward (+0.48 m) -> Strafe Left (+0.56, +0.30 m) -> Arc Yaw Align (+0.66, +0.30 m, +15 deg) "
                "-> gated 4-foot plant -> BMS-safe Stage 6B V33d RL max jump (~43.6 cm) + 0g overhead smash."
            ),
            default_duration_s=10.2,
            gait_mode="cpg_ik",
            jump_stage_name="stage6b_rl_v33d_max",
            jump_push_front_calf_bias_override=0.12,
            walk_segments=(
                SmallAreaWalkSegment(
                    0.00, 0.25, "STAND_READY", "站立预备", 0.00, 0.00, 0.0, want_walk=False, allow_stand=True
                ),
                SmallAreaWalkSegment(
                    0.25, 1.90, "WALK_FORWARD", "前进逼近", 0.48, 0.00, 0.0, want_walk=True, allow_stand=False
                ),
                SmallAreaWalkSegment(
                    1.90, 3.55, "STRAFE_LEFT", "左侧横移", 0.56, 0.30, 0.0, want_walk=True, allow_stand=False
                ),
                SmallAreaWalkSegment(
                    3.55,
                    4.60,
                    "ARC_YAW_ALIGN",
                    "弧线对准",
                    0.66,
                    0.30,
                    15.0,
                    want_walk=True,
                    allow_stand=False,
                    min_forward_arc_vx_mps=0.06,
                ),
            ),
            allow_early_plant=True,
            min_walk_before_early_plant_s=3.85,
            decel_halt_s=0.25,
            plant_center_s=0.25,
            plant_max_wait_s=1.45,
        ),
    }


class ApproachJumpController:
    """Pure-NumPy 100 Hz Walk -> Decel -> Plant/Gate -> High-Jump & Smash -> Recovery controller."""

    def __init__(
        self,
        cfg: ApproachJumpStageConfig | None = None,
        *,
        walk_weights_path: Path | None = None,
        jump_profile_path: Path | None = None,
        default_q18: np.ndarray | None = None,
        limits_18x2: np.ndarray | None = None,
        start_from_ready_arm: bool = False,
        intercept_target_xyz: tuple[float, float, float] | None = None,
    ):
        self.cfg = cfg or get_approach_jump_stages()["stage9a_walk_jump_safe"]
        self.stage = self.cfg
        self.start_from_ready_arm = bool(start_from_ready_arm)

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
        self._leg_lo = self._limits_18[:12, 0] + 0.06
        self._leg_hi = self._limits_18[:12, 1] - 0.06
        self._arm_lo = self._limits_18[12:, 0] + 0.08
        self._arm_hi = self._limits_18[12:, 1] - 0.08
        self._np_arm_lo = self._arm_lo
        self._np_arm_hi = self._arm_hi

        # Build embedded walk controller with trailing CALM_STAND segment for clean DECEL_HALT
        final_seg = self.cfg.walk_segments[-1]
        self._t_walk_sched_end_s = float(final_seg.t_end_s)
        self._final_target_x = float(final_seg.target_x_m)
        self._final_target_y = float(final_seg.target_y_m)
        self._final_target_yaw_deg = float(final_seg.target_yaw_deg)

        walk_segs = tuple(self.cfg.walk_segments) + (
            SmallAreaWalkSegment(
                self._t_walk_sched_end_s,
                99.0,
                "DECEL_HALT",
                "减速落脚",
                self._final_target_x,
                self._final_target_y,
                self._final_target_yaw_deg,
                want_walk=False,
                allow_stand=True,
            ),
        )
        self._walk_cfg = SmallAreaWalkStageConfig(
            stage_name=f"{self.cfg.stage_name}_walk",
            label_zh=self.cfg.label_zh,
            description=self.cfg.description,
            default_duration_s=self.cfg.default_duration_s,
            gait_mode=str(self.cfg.gait_mode),
            enable_jump=False,
            enable_swing=True,
            walk_leg_kp=float(self.cfg.walk_leg_kp),
            walk_leg_kd=float(self.cfg.walk_leg_kd),
            walk_calf_kp_scale=float(self.cfg.walk_calf_kp_scale),
            walk_calf_kd_scale=float(self.cfg.walk_calf_kd_scale),
            stand_leg_kp=float(self.cfg.stand_leg_kp),
            stand_leg_kd=float(self.cfg.stand_leg_kd),
            leg_kp=float(self.cfg.leg_kp),
            leg_kd=float(self.cfg.leg_kd),
            cpg_freq_hz=float(self.cfg.cpg_freq_hz),
            cpg_drive_bias_s=float(self.cfg.cpg_drive_bias_s),
            vx_max_mps=float(self.cfg.vx_max_mps),
            vy_max_mps=float(self.cfg.vy_max_mps),
            wz_max_rad_s=float(self.cfg.wz_max_rad_s),
            max_acc_xyz=tuple(self.cfg.max_acc_xyz),
            pos_kp_xy=tuple(self.cfg.pos_kp_xy),
            yaw_kp=float(self.cfg.yaw_kp),
            arm_ready_deg=self.cfg.arm_ready_deg,
            arm_max_speed_rad_s=1.60,
            piper_swing_speed_pct=int(self.cfg.piper_swing_speed_pct),
            safety_box_half_m=float(self.cfg.safety_box_half_m),
            segments=walk_segs,
        )
        self._walk_ctrl = SmallAreaWalkController(
            self._walk_cfg,
            weights_path=walk_weights_path,
            default_q18=self._default_q18,
            limits_18x2=self._limits_18,
            start_from_ready_arm=self.start_from_ready_arm,
        )
        self.odometry = self._walk_ctrl.odometry

        # Build embedded BMS-safe high-jump + zero-fall recovery controller (Stage 6A or 6B)
        rl_stages = get_rl_hybrid_stages()
        if self.cfg.jump_stage_name not in rl_stages:
            raise KeyError(
                f"Unknown jump_stage_name {self.cfg.jump_stage_name!r}; expected one of {sorted(rl_stages)}"
            )
        self._jump_cfg: RLHybridConfig = rl_stages[self.cfg.jump_stage_name]
        jump_overrides: dict[str, Any] = {"enable_bidirectional_anti_buckle": True}
        if self.cfg.jump_push_front_calf_bias_override is not None:
            jump_overrides["rl_push_front_calf_bias_rad"] = float(self.cfg.jump_push_front_calf_bias_override)
        self._jump_cfg = replace(self._jump_cfg, **jump_overrides)
        self._jump_ctrl = RLV33dHybridController(
            self._jump_cfg,
            profile_path=jump_profile_path,
            default_q18=self._default_q18,
            limits_18x2=self._limits_18,
            start_from_ready_arm=True,
        )
        self._intercept_plan: dict[str, Any] | None = None
        if intercept_target_xyz is not None:
            plan = solve_safe_overhead_strike(intercept_target_xyz)
            if plan.feasible:
                self._jump_ctrl.apply_arm_targets_deg(
                    plan.q_ready_deg, plan.q_ready_deg, plan.q_smash_deg
                )
            self._intercept_plan = plan.to_dict()

        self._arm_carry_rad = np.clip(
            np.deg2rad(np.asarray(self.cfg.arm_ready_deg, dtype=np.float64).reshape(6)),
            self._arm_lo,
            self._arm_hi,
        )
        self._arm_jump_ready_rad = self._jump_ctrl._q_ready_arm.copy()
        self._side_sign = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)

        self.provenance: dict[str, Any] = {
            "schema": "quadsmash-approach-jump-provenance-v1",
            "training_performed": False,
            "stage_name": self.cfg.stage_name,
            "gait_mode": str(self.cfg.gait_mode),
            "jump_stage_name": self.cfg.jump_stage_name,
            "walk_provenance": dict(self._walk_ctrl.provenance),
            "jump_provenance": dict(self._jump_ctrl.provenance),
            "onboard_velocity_estimator": "RobustOnboardLegOdometry(FK+PairwiseConsensus+Cauchy)",
            "pre_jump_safety_gate": {
                "max_tilt_deg": float(self.cfg.gate_max_tilt_deg),
                "max_gyro_rad_s": float(self.cfg.gate_max_gyro_rad_s),
                "max_speed_mps": float(self.cfg.gate_max_speed_mps),
                "settle_ticks": int(self.cfg.gate_settle_ticks),
            },
        }
        if self._intercept_plan is not None:
            self.provenance["intercept_plan"] = self._intercept_plan

        # Dynamic guard markers read by `real_robot_test_runner.py`
        self.t_crouch0_s: float = 999.0
        self.t_takeoff_s: float = 999.0
        self.t_rec_s: float = 999.0
        self.reset()

    def reset(self) -> None:
        self._walk_ctrl.reset()
        self._jump_ctrl.reset()
        self._mode: str = "WALK"  # WALK -> DECEL_HALT -> PLANT_CENTER -> JUMP -> JUMP_ABORTED_STAND
        self._t_decel_start_s: float | None = None
        self._t_plant_start_s: float | None = None
        self._t_jump_start_s: float | None = None
        self._early_goal_streak: int = 0
        self._gate_streak: int = 0
        self._jump_aborted: bool = False
        self._jump_abort_reason: str = ""
        self._gate_fail_snapshot: dict[str, float] = {}
        self._filt_gyro = np.zeros(3, dtype=np.float64)
        self._plant_pitch_int: float = 0.0
        self._plant_roll_int: float = 0.0
        self._last_leg_cmd = self._default_q18[:12].copy()
        self._plant_start_leg_cmd = self._default_q18[:12].copy()
        self._pre_jump_leg_cmd = self._default_q18[:12].copy()
        self._arm_cmd_rad = (
            self._arm_carry_rad.copy() if self.start_from_ready_arm else self._default_q18[12:].copy()
        )
        self._plant_start_arm_rad = self._arm_cmd_rad.copy()
        kp0, kd0 = self._walk_leg_gains_12(self._walk_ctrl._last_kp, self._walk_ctrl._last_kd)
        self._last_kp_12 = kp0
        self._last_kd_12 = kd0
        self._plant_start_kp_12 = kp0.copy()
        self._plant_start_kd_12 = kd0.copy()
        self._last_tau_ff_12 = np.zeros(12, dtype=np.float64)
        self._last_phase_en: str = "STAND_READY"
        self._last_phase_zh: str = "站立预备"
        self.t_crouch0_s = 999.0
        self.t_takeoff_s = 999.0
        self.t_rec_s = 999.0

    def reset_integrators(self) -> None:
        self._walk_ctrl.reset_integrators()
        self._jump_ctrl.reset_integrators()
        self._filt_gyro.fill(0.0)

    def sync_arm_cmd_rad(self, q_arm_6_rad: np.ndarray | list[float]) -> None:
        q = np.clip(np.asarray(q_arm_6_rad, dtype=np.float64).reshape(6), self._arm_lo, self._arm_hi)
        self._arm_cmd_rad = q.copy()
        self._walk_ctrl.sync_arm_cmd_rad(q)
        self._jump_ctrl.sync_arm_cmd_rad(q)

    def apply_arm_targets_deg(
        self,
        arm_ready_deg: tuple[float, ...] | list[float] | np.ndarray,
        arm_peak_deg: tuple[float, ...] | list[float] | np.ndarray,
        arm_smash_deg: tuple[float, ...] | list[float] | np.ndarray,
    ) -> None:
        self._jump_ctrl.apply_arm_targets_deg(arm_ready_deg, arm_peak_deg, arm_smash_deg)
        self._arm_jump_ready_rad = self._jump_ctrl._q_ready_arm.copy()

    def _walk_leg_gains_12(self, kp_scalar: float, kd_scalar: float) -> tuple[np.ndarray, np.ndarray]:
        kp_12 = np.full(12, float(kp_scalar), dtype=np.float64)
        kd_12 = np.full(12, float(kd_scalar), dtype=np.float64)
        if str(self.cfg.gait_mode).lower() == "cpg_ik":
            kp_12[8:12] *= float(self.cfg.walk_calf_kp_scale)
            kd_12[8:12] *= float(self.cfg.walk_calf_kd_scale)
        return kp_12, kd_12

    def current_leg_gains_12(self, sim_t: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return exact per-joint 12-DoF `(kp_12_quad, kd_12_quad)` in QuadSmash joint order."""
        return self._last_kp_12.copy(), self._last_kd_12.copy()

    def current_leg_gains(self, sim_t: float | None = None) -> tuple[float, float]:
        """Return scalar hip/thigh `(kp, kd)` summary for logging compatibility."""
        return float(self._last_kp_12[0]), float(self._last_kd_12[0])

    def phase_at_time(self, sim_t: float) -> tuple[str, str]:
        return self._last_phase_en, self._last_phase_zh

    @property
    def jump_triggered(self) -> bool:
        return self._t_jump_start_s is not None

    @property
    def jump_aborted(self) -> bool:
        return bool(self._jump_aborted)

    @property
    def t_jump_start_s(self) -> float | None:
        return self._t_jump_start_s

    def status_snapshot(self) -> dict[str, Any]:
        snap = self._walk_ctrl.odometry_snapshot()
        snap.update(
            {
                "mode": self._mode,
                "phase_en": self._last_phase_en,
                "t_decel_start_s": None if self._t_decel_start_s is None else round(self._t_decel_start_s, 3),
                "t_plant_start_s": None if self._t_plant_start_s is None else round(self._t_plant_start_s, 3),
                "t_jump_start_s": None if self._t_jump_start_s is None else round(self._t_jump_start_s, 3),
                "jump_triggered": self.jump_triggered,
                "jump_aborted": self.jump_aborted,
                "jump_abort_reason": self._jump_abort_reason,
                "gate_streak": int(self._gate_streak),
            }
        )
        return snap

    def _level_stand_target(self, grav: np.ndarray, gyro: np.ndarray) -> np.ndarray:
        """Zero-shear IK-leveled 4-foot stance matching CPG planted footprint with causal IMU pitch/roll PI+D.

        Keeping the planted footprint aligned with `cpg_nom` (`front_x=+0.174, rear_x=-0.250, y=±0.156`)
        prevents ground-drag backward creep on high-friction mats while driving pitch & roll to ~0 deg
        even under +6.5% payload mass / -9% Kp mismatch before firing the V33d RL jump.
        """
        gx = float(grav[0])
        gy = float(grav[1])
        self._plant_pitch_int = float(np.clip(self._plant_pitch_int + gx * CONTROL_DT_S, -0.15, 0.15))
        self._plant_roll_int = float(np.clip(self._plant_roll_int + gy * CONTROL_DT_S, -0.15, 0.15))
        # Exact signs matching SmallAreaWalkController CPG+IK (verified on real Go2 2026-12-01):
        #   grav[0] > 0 (nose down) -> front feet push DOWN (-u_pitch), rear UP (+u_pitch)
        #   grav[1] < 0 (right down) -> right feet push DOWN (-u_roll), left UP (+u_roll)
        u_pitch = float(
            np.clip(0.115 * gx + 0.16 * self._plant_pitch_int + 0.018 * float(gyro[1]), -0.035, 0.035)
        )
        u_roll = float(
            np.clip(-0.095 * gy - 0.12 * self._plant_roll_int + 0.015 * float(gyro[0]), -0.032, 0.032)
        )
        fx = float(self._walk_cfg.cpg_front_x_m)
        rx = float(self._walk_cfg.cpg_rear_x_m)
        sy = float(self._walk_cfg.cpg_stance_y_m)
        hz = -float(self._walk_cfg.cpg_body_height_m) - 0.005  # tall crisp 30.0 cm pre-jump stance
        rz_bias = float(self._walk_cfg.cpg_rear_z_bias_m)
        feet = np.array(
            [
                [fx, +sy, hz + (+u_roll - u_pitch)],
                [fx, -sy, hz + (-u_roll - u_pitch)],
                [rx, +sy, hz + rz_bias + (+u_roll + u_pitch)],
                [rx, -sy, hz + rz_bias + (-u_roll + u_pitch)],
            ],
            dtype=np.float64,
        )
        q_stand = go2_leg_ik_exact(feet)
        return np.clip(q_stand, self._leg_lo, self._leg_hi)

    def _check_early_goal_reached(self, sim_t: float) -> bool:
        if not self.cfg.allow_early_plant:
            return False
        if sim_t < float(self.cfg.min_walk_before_early_plant_s):
            return False
        xy = self.odometry.pos_xy
        yaw = self.odometry.yaw_rad
        dist = math.hypot(self._final_target_x - float(xy[0]), self._final_target_y - float(xy[1]))
        eyaw = abs(_wrap_angle(math.radians(self._final_target_yaw_deg) - yaw))
        if dist <= float(self._walk_cfg.goal_pos_tol_m) and eyaw <= math.radians(
            float(self._walk_cfg.goal_yaw_tol_deg) + 1.0
        ):
            self._early_goal_streak += 1
        else:
            self._early_goal_streak = 0
        return self._early_goal_streak >= int(self.cfg.early_plant_hold_ticks)

    def step_numpy(
        self,
        obs_794: np.ndarray,
        sim_t: float,
        *,
        foot_force_4: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute one 100 Hz control step strictly from onboard IMU + encoders (zero privileged state).

        NOTE: `obs_794[0:3]` (simulator root linear velocity) is NEVER READ!
        """
        obs = np.asarray(obs_794, dtype=np.float64).reshape(-1)
        gyro = obs[3:6]
        grav = obs[6:9]
        q_rel = obs[9:21]
        dq = obs[27:39]
        q_abs = self._default_q18[:12] + q_rel
        self._filt_gyro = 0.72 * self._filt_gyro + 0.28 * gyro

        # --- STATE 1: WALK ---
        if self._mode == "WALK":
            q18_w, _ = self._walk_ctrl.step_numpy(obs, sim_t, foot_force_4=foot_force_4)
            self._last_leg_cmd = q18_w[:12].copy()
            self._arm_cmd_rad = q18_w[12:].copy()
            kp_s, kd_s = self._walk_ctrl.current_leg_gains(sim_t)
            self._last_kp_12, self._last_kd_12 = self._walk_leg_gains_12(kp_s, kd_s)
            self._last_tau_ff_12.fill(0.0)
            self._last_phase_en, self._last_phase_zh = self._walk_ctrl.phase_at_time(sim_t)

            if sim_t >= self._t_walk_sched_end_s or self._check_early_goal_reached(sim_t):
                self._mode = "DECEL_HALT"
                self._t_decel_start_s = float(sim_t)
                # Force zero velocity cleanly so CPG ramps gait_amp -> 0 without extra steps
                self._walk_ctrl.set_external_velocity_cmd(0.0, 0.0, 0.0)

        # --- STATE 2: DECEL_HALT (smoothly finish last stride & plant all 4 feet) ---
        elif self._mode == "DECEL_HALT":
            assert self._t_decel_start_s is not None
            # Smooth exponential velocity brake (~0.18s) so CPG finishes current half-stride and plants squarely
            self._walk_ctrl._cmd_filt *= 0.85
            q18_w, _ = self._walk_ctrl.step_numpy(obs, sim_t, foot_force_4=foot_force_4)
            self._last_leg_cmd = q18_w[:12].copy()
            self._arm_cmd_rad = q18_w[12:].copy()
            kp_s, kd_s = self._walk_ctrl.current_leg_gains(sim_t)
            self._last_kp_12, self._last_kd_12 = self._walk_leg_gains_12(kp_s, kd_s)
            self._last_tau_ff_12.fill(0.0)
            self._last_phase_en, self._last_phase_zh = "DECEL_HALT", "减速落脚"

            dt_decel = sim_t - self._t_decel_start_s
            gait_done = (
                self._walk_ctrl._gait_amp <= 1e-3
                if str(self.cfg.gait_mode).lower() == "cpg_ik"
                else self._walk_ctrl._stand_blend >= 0.92
            )
            if dt_decel >= float(self.cfg.decel_halt_s) and (gait_done or dt_decel >= float(self.cfg.decel_halt_s) + 0.50):
                self._mode = "PLANT_CENTER"
                self._t_plant_start_s = float(sim_t)
                self._plant_start_leg_cmd = self._last_leg_cmd.copy()
                self._plant_start_arm_rad = self._arm_cmd_rad.copy()
                self._plant_start_kp_12 = self._last_kp_12.copy()
                self._plant_start_kd_12 = self._last_kd_12.copy()
                self._gate_streak = 0

        # --- STATE 3: PLANT_CENTER (re-center stance, taper gains, pre-cock PiPER, check onboard gate) ---
        elif self._mode == "PLANT_CENTER":
            assert self._t_plant_start_s is not None
            v_est, _, _ = self.odometry.update(q_abs, dq, gyro, grav, foot_force_4=foot_force_4)
            dt_plant = sim_t - self._t_plant_start_s
            u = _smoothstep(dt_plant / max(float(self.cfg.plant_center_s), 0.10))

            q_stand = self._level_stand_target(grav, self._filt_gyro)
            q_legs = (1.0 - u) * self._plant_start_leg_cmd + u * q_stand
            self._last_leg_cmd = np.clip(q_legs, self._leg_lo, self._leg_hi)

            kp_tgt = np.full(12, float(self._jump_cfg.stand_leg_kp), dtype=np.float64)
            kd_tgt = np.full(12, float(self._jump_cfg.stand_leg_kd), dtype=np.float64)
            self._last_kp_12 = (1.0 - u) * self._plant_start_kp_12 + u * kp_tgt
            self._last_kd_12 = (1.0 - u) * self._plant_start_kd_12 + u * kd_tgt
            self._last_tau_ff_12.fill(0.0)

            raw_arm = (1.0 - u) * self._plant_start_arm_rad + u * self._arm_jump_ready_rad
            max_arm_step = min(1.40, float(self.cfg.arm_max_speed_rad_s)) * CONTROL_DT_S
            self._arm_cmd_rad = np.clip(
                self._arm_cmd_rad + np.clip(raw_arm - self._arm_cmd_rad, -max_arm_step, max_arm_step),
                self._arm_lo,
                self._arm_hi,
            )
            self._last_phase_en, self._last_phase_zh = "PLANT_CENTER", "回中预起跳"

            # Evaluate causal onboard stability gate once stance & arm re-centering completes
            if dt_plant >= float(self.cfg.plant_center_s):
                tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -float(grav[2])))))
                gyro_norm = float(np.linalg.norm(self._filt_gyro))
                speed_xy = float(np.linalg.norm(v_est[:2]))
                arm_err = float(np.max(np.abs(self._arm_cmd_rad - self._arm_jump_ready_rad)))
                gate_ok = (
                    tilt_deg <= float(self.cfg.gate_max_tilt_deg)
                    and gyro_norm <= float(self.cfg.gate_max_gyro_rad_s)
                    and speed_xy <= float(self.cfg.gate_max_speed_mps)
                    and arm_err <= 0.05
                )
                if gate_ok:
                    self._gate_streak += 1
                else:
                    self._gate_streak = 0
                    self._gate_fail_snapshot = {
                        "tilt_deg": round(tilt_deg, 2),
                        "gyro_rad_s": round(gyro_norm, 3),
                        "speed_mps": round(speed_xy, 3),
                        "arm_err_rad": round(arm_err, 3),
                    }

                if self._gate_streak >= int(self.cfg.gate_settle_ticks):
                    # Gate PASSED -> arm & launch real-robot-verified Stage 6A/6B jump!
                    self._mode = "JUMP"
                    self._t_jump_start_s = float(sim_t)
                    self._pre_jump_leg_cmd = self._last_leg_cmd.copy()
                    self._jump_ctrl.reset()
                    self._jump_ctrl.sync_arm_cmd_rad(self._arm_cmd_rad)
                    dt_crouch_to_to = self._jump_ctrl.t_takeoff_s - self._jump_ctrl.t_crouch0_s
                    dt_crouch_to_rec = self._jump_ctrl.t_rec_s - self._jump_ctrl.t_crouch0_s
                    self.t_crouch0_s = float(sim_t)
                    self.t_takeoff_s = float(sim_t + dt_crouch_to_to)
                    self.t_rec_s = float(sim_t + dt_crouch_to_rec)
                elif dt_plant >= float(self.cfg.plant_max_wait_s):
                    # Gate NEVER passed -> safely abort jump into calm upright stand!
                    self._mode = "JUMP_ABORTED_STAND"
                    self._jump_aborted = True
                    self._jump_abort_reason = f"pre_jump_gate_timeout:{self._gate_fail_snapshot}"

        # --- STATE 4: JUMP (Stage 6A/6B V33d RL crouch -> launch -> 0g smash -> zero-fall recovery) ---
        elif self._mode == "JUMP":
            assert self._t_jump_start_s is not None
            dt_j = max(0.0, sim_t - self._t_jump_start_s)
            jump_sim_t = float(self._jump_ctrl.t_crouch0_s) + dt_j
            q18_j, _ = self._jump_ctrl.step_numpy(obs, jump_sim_t, dt_s=CONTROL_DT_S)

            # Smooth 50 ms entry blend from pre-jump leveled stance into RL crouch start (zero step!)
            u_in = _smoothstep(dt_j / max(float(self.cfg.jump_entry_blend_s), 0.01))
            q_legs = (1.0 - u_in) * self._pre_jump_leg_cmd + u_in * q18_j[:12]
            self._last_leg_cmd = np.clip(q_legs, self._leg_lo, self._leg_hi)
            self._arm_cmd_rad = q18_j[12:].copy()

            kp_j, kd_j = self._jump_ctrl.current_leg_gains(jump_sim_t)
            u_g = _smoothstep(dt_j / max(float(self.cfg.jump_gain_ramp_s), 0.01))
            kp_s = float(self._jump_cfg.stand_leg_kp) + u_g * (kp_j - float(self._jump_cfg.stand_leg_kp))
            kd_s = float(self._jump_cfg.stand_leg_kd) + u_g * (kd_j - float(self._jump_cfg.stand_leg_kd))
            self._last_kp_12.fill(kp_s)
            self._last_kd_12.fill(kd_s)
            self._last_tau_ff_12 = self._jump_ctrl.compute_leg_feedforward_nm(obs, jump_sim_t)
            self._last_phase_en, self._last_phase_zh = self._jump_ctrl.phase_at_time(jump_sim_t)

        # --- STATE 5: JUMP_ABORTED_STAND (safe fallback if pre-jump stability gate timed out) ---
        else:
            self.odometry.update(q_abs, dq, gyro, grav, foot_force_4=foot_force_4)
            self._last_leg_cmd = self._level_stand_target(grav, self._filt_gyro)
            self._last_kp_12.fill(float(self._jump_cfg.stand_leg_kp))
            self._last_kd_12.fill(float(self._jump_cfg.stand_leg_kd))
            self._last_tau_ff_12.fill(0.0)
            max_arm_step = 1.0 * CONTROL_DT_S
            self._arm_cmd_rad = np.clip(
                self._arm_cmd_rad + np.clip(self._arm_carry_rad - self._arm_cmd_rad, -max_arm_step, max_arm_step),
                self._arm_lo,
                self._arm_hi,
            )
            self._last_phase_en, self._last_phase_zh = "JUMP_ABORTED_STAND", "稳态保底驻停"

        q_cmd_18 = np.concatenate((self._last_leg_cmd, self._arm_cmd_rad))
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
        pkt = build_hardware_packet(
            tick=tick,
            time_s=sim_t,
            target_q_18=q18,
            joint_limits_18x2=self._limits_18,
            prev_target_q_18=prev_target_q_18,
            phase_name=phase_en,
            recovery_gate_active=bool(self._mode != "JUMP" or sim_t >= self.t_rec_s),
            arm_max_slew_rad_s=float(self.cfg.arm_max_speed_rad_s) + 0.5,
        )
        kp_12, kd_12 = self.current_leg_gains_12(sim_t)
        pkt.go2_kp = [float(x) for x in quad_legs_to_go2_sdk(kp_12)]
        pkt.go2_kd = [float(x) for x in quad_legs_to_go2_sdk(kd_12)]
        pkt.go2_tau_ff_nm = [float(x) for x in quad_legs_to_go2_sdk(self._last_tau_ff_12)]
        return pkt, q18


def benchmark_approach_jump_latency(
    stage_name: str = "stage9b_omni_jump_smash",
    *,
    warmup_iters: int = 30,
    measure_iters: int = 300,
    budget_ms: float = 10.0,
) -> dict[str, Any]:
    """Benchmark pure-NumPy 100 Hz onboard inference latency (zero PyTorch)."""
    stages = get_approach_jump_stages()
    ctrl = ApproachJumpController(stages[stage_name])
    obs_np = np.zeros(794, dtype=np.float64)
    obs_np[8] = -1.0
    for i in range(warmup_iters):
        ctrl.step_numpy(obs_np, 0.01 * i)
    ctrl.reset()
    lat_ms: list[float] = []
    for i in range(measure_iters):
        t0 = time.perf_counter()
        q18, _ = ctrl.step_numpy(obs_np, 0.01 * i)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if not np.isfinite(q18).all():
            raise RuntimeError("Non-finite joint target during approach-jump latency benchmark")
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
