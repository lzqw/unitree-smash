"""Plan B: Pure-NumPy Real-Robot Safe Hybrid Wrapper for Frozen V33d BacklineGuard RL Jump-Spike.

Combines:
  1. Frozen champion `V33d BacklineGuard` (`final_joint_complete5_optimal.pt` + G07 base)
     100 Hz RL deep-crouch -> explosive full-stroke launch -> ultra-deep midair tuck leg commands
     (symmetrized left/right and strictly clamped >=0.05 rad inside Go2 hardware limits).
  2. Real-hardware-clean balanced overhead PiPER smash (`J2_ready=54 deg` spine-centered launch pose,
     0g midair swing strictly <=2.40 rad/s, <1.0x real PiPER torque envelope).
  3. Automatic smooth handoff at pre-landing into our real-robot-verified zero-fall landing catch
     and vertical-coupled PI+D upright recovery (`SafeMotionFlowController`).

Runs 100% in pure NumPy (ZERO PyTorch, ZERO mocap/world-position dependency, <0.4 ms per 100 Hz tick).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from .hardware_contract import (
    CONTROL_DT_S,
    GO2_EDU_REAL_TORQUE_LIMIT_12_NM,
    RealRobotCommandPacket,
    build_hardware_packet,
    quad_legs_to_go2_sdk,
)
from .safe_motion_controller import (
    DEFAULT_QUAD_LIMITS_18X2,
    DEFAULT_QUAD_Q18_RAD,
    SafeMotionFlowController,
    SafeMotionStageConfig,
)

DEFAULT_V33D_PROFILE_PATH = Path(__file__).resolve().parent / "weights" / "v33d_rl_jump_profile.npz"


def _smoothstep(x: float) -> float:
    u = max(0.0, min(1.0, float(x)))
    return u * u * (3.0 - 2.0 * u)


@dataclass(frozen=True)
class RLHybridConfig:
    """Safety & blending parameters for the Plan B V33d RL hybrid real-robot controller."""

    stage_name: str = "stage6a_rl_v33d_safe"
    label_zh: str = "阶段6A：方案B 冠军RL(V33d) 安全高跳+真机零摔倒落地混合"
    description: str = (
        "Plan B hybrid controller: frozen champion V33d BacklineGuard RL deep-crouch -> explosive launch -> "
        "midair tuck leg trajectory (L/R symmetrized, >=0.06 rad inside limits, causal IMU stabilization) "
        "paired with spine-centered 0g overhead PiPER smash and verified zero-fall landing recovery."
    )
    t_rl_start_s: float = 0.80       # Start of V33d RL deep-crouch -> push -> tuck sequence
    rl_leg_scale: float = 0.72       # Real-robot stroke scaling (0.72/0.80 Stage 6; 1.00 Stage 7 unleashed)
    push_speed_scale: float = 1.0    # Optional push-phase time-warp (>1.0 crispens RL knee extension)
    rl_leg_kp: float = 28.0          # Trained at Kp=25; 28 (Stage 6) or 50-56 (Stage 7 unleashed)
    rl_leg_kd: float = 0.7           # Crisp launch damping during RL push phase
    catch_leg_kp: float = 36.5       # Firm landing-catch Kp before tapering back to calm stand_leg_kp
    catch_leg_kd: float | None = None  # Optional landing-catch Kd (defaults to stand_leg_kd when None)
    catch_hold_s: float = 0.45       # Duration to hold catch gains after handoff before tapering
    catch_taper_s: float = 0.35      # Duration to taper catch gains back to calm stand gains
    stand_leg_kp: float = 35.0       # Real-robot-verified calm stand Kp
    stand_leg_kd: float = 1.0        # Real-robot-verified calm stand & default landing catch Kd
    rl_handoff_ticks: int = 62       # Hand off from V33d midair tuck -> extended landing catch
    handoff_blend_s: float = 0.10    # Smooth leg extension into landing catch before touchdown
    crouch_thigh_max_rad: float = 1.45  # Gentle ground-phase floor guard preserving V33d pitch balance
    crouch_calf_min_rad: float = -2.20  # Preserves balanced front/rear squat while midair tuck is unrestricted
    joint_limit_margin_rad: float = 0.06  # Strict margin from hard limits (zero limit-hit warnings)
    imu_pitch_stab_gain: float = 0.18     # Mild causal IMU pitch stabilization during RL squat/push
    imu_pitch_stab_max_rad: float = 0.14  # Clamp on causal IMU pitch trim during RL phase
    imu_roll_stab_gain: float = 0.25      # Mild causal IMU roll hip stabilization during RL squat/push
    catch_damp: float = 0.085             # Landing-catch joint-velocity damping ratio
    catch_rec_posture: float = -0.10      # Landing-catch crouch absorption posture offset (calibrated on real Go2)
    catch_front_bias: float = -0.138      # Landing-catch front/rear balance trim
    settle_offset_s: float = 0.45         # Post-handoff offset when settle phase begins
    calm_offset_s: float = 0.85           # Post-handoff offset when calm stand phase begins
    anti_buckle_window_s: float = 0.95    # Extended window with smooth 0.25s taper (prevents hard-cutoff step!)
    anti_buckle_gain: float = 1.40        # Nose-down front-calf extension gain (rad per g_x rad)
    anti_buckle_max_rad: float = 0.38     # Max front-calf anti-buckle extension (rad)
    enable_bidirectional_anti_buckle: bool = False  # Also enable nose-up rear brace when True (Stage 9)
    rl_push_front_calf_bias_rad: float = 0.0  # Optional push-window front-calf lead (+front, -0.55*rear) for real-robot balance
    rl_push_ramp_s: float = 0.0               # Optional smooth push-onset filter (s) to prevent BMS 8-motor stall current spike
    airborne_guard_window_s: float = 0.60  # Guard airborne tilt relaxation window after takeoff
    dynamic_jump_window_s: float = 0.90    # Guard tracking-error relaxation window after takeoff
    # Optional Test Engineering 2 front-lead, encoder-gated & IMU-trimmed Go2 LowCmd feedforward torque (Nm).
    # Defaults to 0.0 Nm so Stage 6A/6B are bit-for-bit unchanged.
    ff_front_calf_nm: float = 0.0
    ff_rear_calf_nm: float = 0.0
    ff_front_thigh_nm: float = 0.0
    ff_rear_thigh_nm: float = 0.0
    ff_start_s: float = 1.08
    ff_rear_delay_s: float = 0.030
    ff_calf_cutoff_rad: float = -1.24
    ff_thigh_cutoff_rad: float = 0.22
    arm_ready_deg: tuple[float, ...] = (0.0, 54.0, -138.0, 0.0, -48.0, 0.0)
    arm_smash_deg: tuple[float, ...] = (0.0, 82.0, -104.0, 0.0, -26.0, 0.0)
    arm_max_speed_rad_s: float = 2.15
    piper_swing_speed_pct: int = 100
    swing_start_offset_ticks: int = 49   # Start 0g overhead swing right after V33d liftoff (k=45)
    swing_dur_s: float = 0.26
    retract_start_s: float = 2.05
    retract_dur_s: float = 0.75

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_rl_hybrid_stages() -> dict[str, RLHybridConfig]:
    """Return the Plan B (Stage 6A/6B) and Test Eng 2 Unleashed (Stage 7A/7B) RL hybrid stages."""
    return {
        "stage6a_rl_v33d_safe": RLHybridConfig(
            stage_name="stage6a_rl_v33d_safe",
            label_zh="阶段6A：方案B 冠军RL(V33d) 安全高跳+真机零摔倒落地混合 (72%幅度)",
            description=(
                "Plan B Rung 1 (recommended first RL jump test): frozen V33d BacklineGuard at 72% stroke "
                "(Kp=38, Kd=0.85 + real-robot front-calf takeoff lead) -> apex-synced 0g midair PiPER smash "
                "-> verified zero-fall landing recovery with smooth anti-buckle taper."
            ),
            rl_leg_scale=0.72,
            rl_leg_kp=38.0,
            rl_leg_kd=0.85,
            rl_handoff_ticks=62,
            handoff_blend_s=0.10,
            crouch_thigh_max_rad=1.45,
            crouch_calf_min_rad=-2.20,
            rl_push_front_calf_bias_rad=0.16,
            arm_ready_deg=(0.0, 52.0, -138.0, 0.0, -48.0, 0.0),
            arm_smash_deg=(0.0, 82.0, -104.0, 0.0, -26.0, 0.0),
            arm_max_speed_rad_s=2.40,
            swing_start_offset_ticks=34,
            swing_dur_s=0.24,
            retract_start_s=1.72,
        ),
        "stage6b_rl_v33d_max": RLHybridConfig(
            stage_name="stage6b_rl_v33d_max",
            label_zh="阶段6B：方案B 冠军RL(V33d) 极限高跳+真机零摔倒落地混合 (80%幅度)",
            description=(
                "Plan B Rung 2 (maximum RL jump height): frozen V33d BacklineGuard at 80% stroke "
                "(Kp=40, Kd=0.85 + real-robot front-calf takeoff lead) -> deep midair tuck -> "
                "apex-synced 0g overhead smash -> verified zero-fall landing recovery."
            ),
            rl_leg_scale=0.80,
            rl_leg_kp=40.0,
            rl_leg_kd=0.85,
            rl_handoff_ticks=64,
            handoff_blend_s=0.10,
            crouch_thigh_max_rad=1.45,
            crouch_calf_min_rad=-2.20,
            rl_push_front_calf_bias_rad=0.17,
            arm_ready_deg=(0.0, 52.0, -138.0, 0.0, -48.0, 0.0),
            arm_smash_deg=(0.0, 82.0, -104.0, 0.0, -26.0, 0.0),
            arm_max_speed_rad_s=2.40,
            swing_start_offset_ticks=34,
            swing_dur_s=0.24,
            retract_start_s=1.75,
        ),
        "stage7a_unleashed_safe": RLHybridConfig(
            stage_name="stage7a_unleashed_safe",
            label_zh="阶段7A：测试工程2 解除人为限制安全高跳 (防BMS过流平滑前馈, 90%幅度)",
            description=(
                "Test Engineering 2 Rung 1 (BMS-safe real-robot unleashed jump): 90% V33d RL stroke "
                "(Kp=42, Kd=0.80, 45ms anti-stall push ramp) + staggered front-lead encoder-gated Go2 "
                "feedforward torque (+12/+7 Nm calf, -6/-1 Nm thigh, 35ms front lead) + zero-bounce "
                "landing catch + apex-synced 0g overhead PiPER smash."
            ),
            rl_leg_scale=0.90,
            push_speed_scale=1.00,
            rl_leg_kp=42.0,
            rl_leg_kd=0.80,
            catch_leg_kp=38.0,
            catch_leg_kd=1.4,
            catch_hold_s=0.70,
            catch_taper_s=0.45,
            stand_leg_kp=35.0,
            stand_leg_kd=1.0,
            rl_handoff_ticks=68,
            handoff_blend_s=0.12,
            crouch_thigh_max_rad=1.55,
            crouch_calf_min_rad=-2.30,
            joint_limit_margin_rad=0.10,
            imu_pitch_stab_gain=0.20,
            imu_pitch_stab_max_rad=0.15,
            imu_roll_stab_gain=0.25,
            catch_damp=0.080,
            catch_rec_posture=-0.14,
            catch_front_bias=-0.145,
            settle_offset_s=0.65,
            calm_offset_s=1.10,
            anti_buckle_window_s=0.95,
            anti_buckle_gain=2.40,
            anti_buckle_max_rad=0.52,
            rl_push_front_calf_bias_rad=0.10,
            rl_push_ramp_s=0.045,
            airborne_guard_window_s=0.78,
            dynamic_jump_window_s=1.15,
            ff_front_calf_nm=12.0,
            ff_rear_calf_nm=7.0,
            ff_front_thigh_nm=-6.0,
            ff_rear_thigh_nm=-1.0,
            ff_start_s=1.08,
            ff_rear_delay_s=0.035,
            ff_calf_cutoff_rad=-1.24,
            ff_thigh_cutoff_rad=0.22,
            arm_ready_deg=(0.0, 52.0, -138.0, 0.0, -48.0, 0.0),
            arm_smash_deg=(0.0, 84.0, -96.0, 0.0, -20.0, 0.0),
            arm_max_speed_rad_s=2.40,
            swing_start_offset_ticks=36,
            swing_dur_s=0.26,
            retract_start_s=1.72,
            retract_dur_s=0.95,
        ),
        "stage7b_limit_max": RLHybridConfig(
            stage_name="stage7b_limit_max",
            label_zh="阶段7B：测试工程2 20.71 kg 满载实机高跳上限 (防BMS过流平滑前馈, 96%幅度)",
            description=(
                "Test Engineering 2 Rung 2 (BMS-safe 20.71 kg real-robot ceiling): 96% V33d RL stroke "
                "(Kp=46, Kd=0.70, 40ms anti-stall push ramp) + staggered front-lead encoder-gated & "
                "bidirectional-IMU-trimmed Go2 feedforward torque (+16/+10 Nm calf, -8/-1.5 Nm thigh, "
                "35ms front lead) + zero-bounce landing catch + apex-synced 0g overhead PiPER smash."
            ),
            rl_leg_scale=0.96,
            push_speed_scale=1.00,
            rl_leg_kp=46.0,
            rl_leg_kd=0.70,
            catch_leg_kp=38.0,
            catch_leg_kd=1.5,
            catch_hold_s=0.70,
            catch_taper_s=0.45,
            stand_leg_kp=35.0,
            stand_leg_kd=1.0,
            rl_handoff_ticks=70,
            handoff_blend_s=0.12,
            crouch_thigh_max_rad=1.60,
            crouch_calf_min_rad=-2.36,
            joint_limit_margin_rad=0.10,
            imu_pitch_stab_gain=0.20,
            imu_pitch_stab_max_rad=0.15,
            imu_roll_stab_gain=0.25,
            catch_damp=0.080,
            catch_rec_posture=-0.16,
            catch_front_bias=-0.15,
            settle_offset_s=0.68,
            calm_offset_s=1.15,
            anti_buckle_window_s=0.95,
            anti_buckle_gain=2.40,
            anti_buckle_max_rad=0.52,
            rl_push_front_calf_bias_rad=0.10,
            rl_push_ramp_s=0.040,
            airborne_guard_window_s=0.78,
            dynamic_jump_window_s=1.15,
            ff_front_calf_nm=16.0,
            ff_rear_calf_nm=10.0,
            ff_front_thigh_nm=-8.0,
            ff_rear_thigh_nm=-1.5,
            ff_start_s=1.08,
            ff_rear_delay_s=0.035,
            ff_calf_cutoff_rad=-1.24,
            ff_thigh_cutoff_rad=0.22,
            arm_ready_deg=(0.0, 52.0, -138.0, 0.0, -48.0, 0.0),
            arm_smash_deg=(0.0, 84.0, -96.0, 0.0, -20.0, 0.0),
            arm_max_speed_rad_s=2.40,
            swing_start_offset_ticks=36,
            swing_dur_s=0.26,
            retract_start_s=1.75,
            retract_dur_s=0.95,
        ),
    }


class RLV33dHybridController:
    """Pure-NumPy 100 Hz Plan B controller: Frozen V33d RL Jump + Verified Zero-Fall Recovery."""

    def __init__(
        self,
        cfg: RLHybridConfig | None = None,
        *,
        profile_path: Path | None = None,
        default_q18: np.ndarray | None = None,
        limits_18x2: np.ndarray | None = None,
        start_from_ready_arm: bool = False,
    ):
        self.cfg = cfg or RLHybridConfig()
        self.start_from_ready_arm = bool(start_from_ready_arm)
        path = DEFAULT_V33D_PROFILE_PATH if profile_path is None else Path(profile_path)
        if not path.is_file():
            raise FileNotFoundError(f"V33d RL jump profile not found: {path}")

        raw = np.load(path, allow_pickle=False)
        q_raw = np.asarray(raw["q_target_18"], dtype=np.float64)
        self.idx_crouch = int(raw["idx_crouch"])
        self.idx_takeoff = int(raw["idx_takeoff"])
        self.idx_apex = int(raw["idx_apex"])
        self.idx_land = int(raw["idx_land"])

        self.provenance: dict[str, Any] = {
            "schema": "quadsmash-plan-b-rl-hybrid-provenance-v1",
            "training_performed": False,
            "source_label": str(raw["source_label"]),
            "v33d_checkpoint_sha256": str(raw["v33d_checkpoint_sha256"]),
            "g07_base_sha256": str(raw["g07_base_sha256"]),
            "profile_file": str(path),
            "profile_ticks": int(len(q_raw)),
            "rl_leg_scale": float(self.cfg.rl_leg_scale),
        }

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
        m = float(self.cfg.joint_limit_margin_rad)
        self._leg_lo = self._limits_18[:12, 0] + m
        self._leg_hi = self._limits_18[:12, 1] - m
        self._arm_lo = self._limits_18[12:, 0] + 0.08
        self._arm_hi = self._limits_18[12:, 1] - 0.08
        self._np_arm_lo = self._arm_lo
        self._np_arm_hi = self._arm_hi

        # Symmetrize V33d's 12-DoF RL leg commands left/right (eliminates lateral roll drift
        # that originally stemmed from V33d's asymmetrical side-body arm swing!) and apply rl_leg_scale.
        q_leg_sym = np.zeros((len(q_raw), 12), dtype=np.float64)
        for k in range(len(q_raw)):
            ql = q_raw[k, :12].copy()
            # Front/Rear hip symmetric outward/inward magnitude
            fh = 0.5 * (ql[0] - ql[1])
            rh = 0.5 * (ql[2] - ql[3])
            q_leg_sym[k, 0], q_leg_sym[k, 1] = fh, -fh
            q_leg_sym[k, 2], q_leg_sym[k, 3] = rh, -rh
            # Front/Rear thigh & calf left-right averaged
            ft = 0.5 * (ql[4] + ql[5])
            rt = 0.5 * (ql[6] + ql[7])
            fc = 0.5 * (ql[8] + ql[9])
            rc = 0.5 * (ql[10] + ql[11])
            q_leg_sym[k, 4:6] = ft
            q_leg_sym[k, 6:8] = rt
            q_leg_sym[k, 8:10] = fc
            q_leg_sym[k, 10:12] = rc
            # Blend stroke magnitude cleanly around default standing posture
            q_leg_sym[k] = self._default_q18[:12] + float(self.cfg.rl_leg_scale) * (
                q_leg_sym[k] - self._default_q18[:12]
            )
            # Ground-phase squat floor guard: prevents belly-floor graze under weak calves / +mass,
            # while leaving V33d's deep midair tuck (k >= idx_takeoff) completely unrestricted!
            if k < self.idx_takeoff:
                q_leg_sym[k, 4:8] = np.minimum(q_leg_sym[k, 4:8], float(self.cfg.crouch_thigh_max_rad))
                q_leg_sym[k, 8:12] = np.maximum(q_leg_sym[k, 8:12], float(self.cfg.crouch_calf_min_rad))
            q_leg_sym[k] = np.clip(q_leg_sym[k], self._leg_lo, self._leg_hi)
        self._rl_leg_traj = q_leg_sym

        # Timing landmarks aligned with SafeMotionFlowController conventions
        self._push_speed = max(0.5, float(self.cfg.push_speed_scale))
        t_push_warped = ((self.idx_takeoff - self.idx_crouch) * CONTROL_DT_S) / self._push_speed
        self.t_crouch0_s = float(self.cfg.t_rl_start_s)
        self.t_takeoff_s = self.t_crouch0_s + self.idx_crouch * CONTROL_DT_S + t_push_warped
        self.t_rec_s = self.t_takeoff_s + (self.cfg.rl_handoff_ticks - self.idx_takeoff) * CONTROL_DT_S
        self._has_feedforward = any(
            abs(v) > 1e-9
            for v in (
                self.cfg.ff_front_calf_nm,
                self.cfg.ff_rear_calf_nm,
                self.cfg.ff_front_thigh_nm,
                self.cfg.ff_rear_thigh_nm,
            )
        )

        # Embed our real-robot-verified zero-fall landing catch & upright recovery controller
        rec_cfg = SafeMotionStageConfig(
            stage_name=self.cfg.stage_name,
            label_zh=self.cfg.label_zh,
            description=self.cfg.description,
            enable_jump=True,
            enable_swing=True,
            leg_kp=self.cfg.stand_leg_kp,
            leg_kd=self.cfg.stand_leg_kd,
            arm_ready_deg=self.cfg.arm_ready_deg,
            arm_peak_deg=self.cfg.arm_ready_deg,
            arm_smash_deg=self.cfg.arm_smash_deg,
            arm_max_speed_rad_s=self.cfg.arm_max_speed_rad_s,
            piper_swing_speed_pct=self.cfg.piper_swing_speed_pct,
            catch_damp=self.cfg.catch_damp,
            catch_rec_posture=self.cfg.catch_rec_posture,
            catch_front_bias=self.cfg.catch_front_bias,
            settle_front_bias=0.0,
            settle_t0_s=self.t_rec_s + float(self.cfg.settle_offset_s),
            settle_dur_s=0.45,
            calm_t0_s=self.t_rec_s + float(self.cfg.calm_offset_s),
            calm_dur_s=0.65,
            airborne_guard_window_s=float(self.cfg.airborne_guard_window_s),
            dynamic_jump_window_s=float(self.cfg.dynamic_jump_window_s),
        )
        self.stage = rec_cfg
        self._recovery_ctrl = SafeMotionFlowController(
            rec_cfg,
            num_envs=1,
            device="cpu",
            default_q18=self._default_q18,
            limits_18x2=self._limits_18,
            start_from_ready_arm=self.start_from_ready_arm,
        )
        # Align recovery controller's phase clock to our RL handoff timestamp
        self._recovery_ctrl.t_rec_s = self.t_rec_s
        self._recovery_ctrl.t_takeoff_s = self.t_takeoff_s

        self._q_default_arm = np.clip(self._default_q18[12:].copy(), self._arm_lo, self._arm_hi)
        self._q_ready_arm = np.clip(np.deg2rad(self.cfg.arm_ready_deg), self._arm_lo, self._arm_hi)
        self._q_smash_arm = np.clip(np.deg2rad(self.cfg.arm_smash_deg), self._arm_lo, self._arm_hi)
        self._side_sign = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self._recovery_ctrl.reset()
        self._prev_arm_cmd = (self._q_ready_arm if self.start_from_ready_arm else self._q_default_arm).copy()
        self._last_rl_leg_cmd = self._default_q18[:12].copy()
        self._filt_wx = 0.0
        self._filt_wy = 0.0

    def reset_integrators(self) -> None:
        self._recovery_ctrl.reset_integrators()

    def sync_arm_cmd_rad(self, q_arm_6_rad: np.ndarray | list[float]) -> None:
        q_arm = np.clip(np.asarray(q_arm_6_rad, dtype=np.float64).reshape(6), self._arm_lo, self._arm_hi)
        self._prev_arm_cmd = q_arm.copy()
        self._recovery_ctrl.sync_arm_cmd_rad(q_arm)

    def apply_arm_targets_deg(
        self,
        arm_ready_deg: tuple[float, ...] | list[float] | np.ndarray,
        arm_peak_deg: tuple[float, ...] | list[float] | np.ndarray,
        arm_smash_deg: tuple[float, ...] | list[float] | np.ndarray,
    ) -> None:
        self._q_ready_arm = np.clip(np.deg2rad(arm_ready_deg), self._arm_lo, self._arm_hi)
        self._q_smash_arm = np.clip(np.deg2rad(arm_smash_deg), self._arm_lo, self._arm_hi)
        self._recovery_ctrl.apply_arm_targets_deg(arm_ready_deg, arm_peak_deg, arm_smash_deg)

    def current_leg_gains(self, sim_t: float) -> tuple[float, float]:
        """Return (kp, kd) for Go2 legs: RL launch -> firm landing catch -> calm verified stand."""
        catch_kd = (
            float(self.cfg.stand_leg_kd)
            if self.cfg.catch_leg_kd is None
            else float(self.cfg.catch_leg_kd)
        )
        if self.t_crouch0_s <= sim_t < self.t_rec_s:
            return float(self.cfg.rl_leg_kp), float(self.cfg.rl_leg_kd)
        if self.t_rec_s <= sim_t < self.t_rec_s + self.cfg.handoff_blend_s:
            u = _smoothstep((sim_t - self.t_rec_s) / self.cfg.handoff_blend_s)
            kp = self.cfg.rl_leg_kp + u * (self.cfg.catch_leg_kp - self.cfg.rl_leg_kp)
            kd = self.cfg.rl_leg_kd + u * (catch_kd - self.cfg.rl_leg_kd)
            return float(kp), float(kd)
        t_catch_end = self.t_rec_s + float(self.cfg.catch_hold_s)
        if self.t_rec_s + self.cfg.handoff_blend_s <= sim_t < t_catch_end:
            return float(self.cfg.catch_leg_kp), catch_kd
        t_taper = float(self.cfg.catch_taper_s)
        if t_catch_end <= sim_t < t_catch_end + t_taper:
            u = _smoothstep((sim_t - t_catch_end) / t_taper)
            kp = self.cfg.catch_leg_kp + u * (self.cfg.stand_leg_kp - self.cfg.catch_leg_kp)
            kd = catch_kd + u * (self.cfg.stand_leg_kd - catch_kd)
            return float(kp), float(kd)
        return float(self.cfg.stand_leg_kp), float(self.cfg.stand_leg_kd)

    def _rl_trajectory_index(self, sim_t: float) -> float:
        """Map simulation time to continuous V33d RL trajectory index (optional push-phase time-warp)."""
        dt_rel = sim_t - self.t_crouch0_s
        if abs(self._push_speed - 1.0) < 1e-9:
            return dt_rel / CONTROL_DT_S
        t_crouch = self.idx_crouch * CONTROL_DT_S
        if dt_rel <= t_crouch:
            return dt_rel / CONTROL_DT_S
        push_ticks = self.idx_takeoff - self.idx_crouch
        t_push_warped = (push_ticks * CONTROL_DT_S) / self._push_speed
        if dt_rel <= t_crouch + t_push_warped:
            return self.idx_crouch + (dt_rel - t_crouch) * self._push_speed / CONTROL_DT_S
        return self.idx_takeoff + (dt_rel - t_crouch - t_push_warped) / CONTROL_DT_S

    def compute_leg_feedforward_nm(self, obs_794: np.ndarray, sim_t: float) -> np.ndarray:
        """Compute front-lead, encoder-gated, IMU-trimmed Go2 leg feedforward torque (QuadSmash order).

        Strictly zero for Stage 6A/6B (default ff_* == 0.0). For Stage 7A/7B, activates only during
        the explosive push window `[ff_start_s, t_takeoff_s]`, fires front legs before rear legs to
        lift the front-mounted +4.62 kg PiPER payload level, gates smoothly to zero before Go2 knee/hip
        mechanical stops (`ff_calf_cutoff_rad` / `ff_thigh_cutoff_rad`), and clamps within real Go2 EDU
        per-joint torque specs (`23.7 / 23.7 / 45.4 Nm`).
        """
        tau_ff = np.zeros(12, dtype=np.float64)
        if not self._has_feedforward:
            return tau_ff
        t_f0 = float(self.cfg.ff_start_s)
        t_r0 = t_f0 + float(self.cfg.ff_rear_delay_s)
        if not (t_f0 <= sim_t <= self.t_takeoff_s):
            return tau_ff

        obs = np.asarray(obs_794, dtype=np.float64).reshape(-1)
        q_meas_leg = self._default_q18[:12] + obs[9:21]
        wy = float(obs[4])
        gx = float(obs[6])

        u_f = _smoothstep((sim_t - t_f0) / 0.020) * (1.0 - _smoothstep((sim_t - (self.t_takeoff_s - 0.020)) / 0.020))
        u_r = (
            _smoothstep((sim_t - t_r0) / 0.020) * (1.0 - _smoothstep((sim_t - (self.t_takeoff_s - 0.020)) / 0.020))
            if sim_t >= t_r0
            else 0.0
        )
        # Bidirectional causal onboard IMU pitch-rate/tilt trim:
        #   - Nose pitching DOWN (wy>0, gx>0) -> trim rear push
        #   - Nose pitching UP   (wy<0, gx<0) -> trim front push (prevents backward pitch on stiff floor / 2 kHz!)
        rear_trim = float(np.clip(1.0 - 0.25 * max(0.0, wy) - 1.8 * max(0.0, gx), 0.20, 1.05))
        front_trim = float(np.clip(1.0 - 0.28 * max(0.0, -wy) - 2.0 * max(0.0, -gx), 0.25, 1.05))
        ca_cut = float(self.cfg.ff_calf_cutoff_rad)
        th_cut = float(self.cfg.ff_thigh_cutoff_rad)

        for leg_i in range(4):
            q_ca = float(q_meas_leg[8 + leg_i])
            g_ca = _smoothstep((ca_cut - q_ca) / 0.30)
            q_th = float(q_meas_leg[4 + leg_i])
            g_th = _smoothstep((q_th - th_cut) / 0.35)
            if leg_i < 2:  # Front legs (FL, FR)
                tau_ff[8 + leg_i] = float(self.cfg.ff_front_calf_nm) * front_trim * u_f * g_ca
                tau_ff[4 + leg_i] = float(self.cfg.ff_front_thigh_nm) * front_trim * u_f * g_th
            else:  # Rear legs (RL, RR)
                tau_ff[8 + leg_i] = float(self.cfg.ff_rear_calf_nm) * rear_trim * u_r * g_ca
                tau_ff[4 + leg_i] = float(self.cfg.ff_rear_thigh_nm) * rear_trim * u_r * g_th

        return np.clip(tau_ff, -GO2_EDU_REAL_TORQUE_LIMIT_12_NM, GO2_EDU_REAL_TORQUE_LIMIT_12_NM)

    def phase_at_time(self, sim_t: float) -> tuple[str, str]:
        if sim_t < self.t_crouch0_s:
            return "READY_STANCE", "阶段1：站立预备 (V33d RL)"
        if sim_t < self.t_takeoff_s:
            return "RL_CROUCH_JUMP", "阶段2：V33d RL 深蹲爆发起跳"
        if sim_t < self.t_rec_s:
            return "RL_AIRBORNE_SWING", "阶段3：V33d RL 腾空收腿与高位挥拍"
        if sim_t < self.t_rec_s + float(self.cfg.calm_offset_s) + 0.08:
            return "SAFE_LAND_CATCH", "阶段4：真机安全着陆接管缓冲"
        return "STABLE_RECOVERY", "阶段5：直立平稳恢复"

    def step_numpy(
        self,
        obs_794: np.ndarray,
        sim_t: float,
        dt_s: float = CONTROL_DT_S,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute 18-DoF absolute joint targets (rad) using pure onboard sensors."""
        obs = np.asarray(obs_794, dtype=np.float64).reshape(-1)
        self._filt_wx = 0.72 * self._filt_wx + 0.28 * float(obs[3])
        self._filt_wy = 0.72 * self._filt_wy + 0.28 * float(obs[4])
        gx = float(obs[6])
        gy = float(obs[7])

        # 1. Leg targets: calm pre-stand -> V33d RL jump-tuck -> smooth handoff to verified zero-fall catch
        if sim_t < self.t_crouch0_s:
            q_rec, act = self._recovery_ctrl.step_numpy(obs, sim_t, dt_s=dt_s)
            q_legs = q_rec[:12].copy()
            self._last_rl_leg_cmd = q_legs.copy()
        elif sim_t < self.t_rec_s:
            idx_f = self._rl_trajectory_index(sim_t)
            i0 = int(np.clip(math.floor(idx_f), 0, len(self._rl_leg_traj) - 1))
            i1 = min(i0 + 1, len(self._rl_leg_traj) - 1)
            frac = idx_f - i0
            q_rl = (1.0 - frac) * self._rl_leg_traj[i0] + frac * self._rl_leg_traj[i1]
            # Smooth 80ms ramp from standing posture into RL squat start (zero step impulse!)
            u_in = _smoothstep((sim_t - self.t_crouch0_s) / 0.08)
            q_legs = self._default_q18[:12] + u_in * (q_rl - self._default_q18[:12])
            # Mild causal onboard IMU pitch/roll stabilization during RL crouch & launch
            p_lim = float(self.cfg.imu_pitch_stab_max_rad)
            dp = float(np.clip(-self.cfg.imu_pitch_stab_gain * gx - 0.03 * self._filt_wy, -p_lim, p_lim))
            dr = float(np.clip(self.cfg.imu_roll_stab_gain * gy - 0.03 * self._filt_wx, -0.12, 0.12))
            q_legs[4:6] += dp
            q_legs[6:8] -= dp
            q_legs[0:4] += dr * self._side_sign
            # Optional real-robot front-calf takeoff lead during push phase (prevents rear-first tail kick)
            push_fb = float(self.cfg.rl_push_front_calf_bias_rad)
            if abs(push_fb) > 1e-6 and (self.t_crouch0_s + 0.24 <= sim_t <= self.t_takeoff_s + 0.02):
                u_fb = _smoothstep((sim_t - (self.t_crouch0_s + 0.24)) / 0.04) * (
                    1.0 - _smoothstep((sim_t - (self.t_takeoff_s - 0.02)) / 0.04)
                )
                q_legs[8:10] += push_fb * u_fb
                q_legs[10:12] -= 0.55 * push_fb * u_fb
            q_legs = np.clip(q_legs, self._leg_lo, self._leg_hi)
            # Optional BMS anti-stall push-onset low-pass filter (prevents 80 deg single-tick locked-rotor current spike)
            ramp_s = float(self.cfg.rl_push_ramp_s)
            if ramp_s > 1e-4 and (self.t_crouch0_s + 0.24 <= sim_t <= self.t_takeoff_s):
                alpha_p = min(1.0, dt_s / max(ramp_s * 0.45, dt_s))
                q_legs = self._last_rl_leg_cmd + alpha_p * (q_legs - self._last_rl_leg_cmd)
            self._last_rl_leg_cmd = q_legs.copy()
            act = np.clip((q_legs - self._default_q18[:12]) / 0.55, -1.0, 1.0)
            act = np.concatenate((act, np.zeros(6, dtype=np.float64)))
        else:
            # Map sim_t seamlessly into verified recovery controller's post-tuck landing phase
            rec_sim_t = self._recovery_ctrl.t_rec_s + (sim_t - self.t_rec_s)
            q_rec, act = self._recovery_ctrl.step_numpy(obs, rec_sim_t, dt_s=dt_s)
            u_out = _smoothstep((sim_t - self.t_rec_s) / self.cfg.handoff_blend_s)
            q_legs = (1.0 - u_out) * self._last_rl_leg_cmd + u_out * q_rec[:12]
            # Causal IMU landing anti-buckle brace with smooth 0.25s tail fade-out (zero hard-cutoff step!):
            #   - Nose-down (gx > +0.10): extend front calves to stop forward face-plant
            #   - Nose-up   (gx < -0.10, Stage 7 unleashed): extend rear calves to stop rear tail-strike / back-flip
            ab_win = float(self.cfg.anti_buckle_window_s)
            dt_rec = sim_t - self.t_rec_s
            if dt_rec < ab_win:
                ab_fade = 1.0 - _smoothstep((dt_rec - max(0.0, ab_win - 0.25)) / 0.25)
                if gx > 0.10:
                    nose_down_brace = ab_fade * min(
                        float(self.cfg.anti_buckle_max_rad),
                        float(self.cfg.anti_buckle_gain) * (gx - 0.10),
                    )
                    q_legs[8:10] += nose_down_brace
                elif (self._has_feedforward or bool(self.cfg.enable_bidirectional_anti_buckle)) and gx < -0.10:
                    nose_up_brace = ab_fade * min(
                        float(self.cfg.anti_buckle_max_rad),
                        float(self.cfg.anti_buckle_gain) * (-gx - 0.10),
                    )
                    # Extend rear calves and sweep rear thighs slightly backward (+thigh) as a rear kickstand
                    q_legs[10:12] += nose_up_brace
                    q_legs[6:8] += 0.22 * nose_up_brace
            q_legs = np.clip(q_legs, self._leg_lo, self._leg_hi)

        # 2. Balanced hardware-clean 0g overhead PiPER swing synced to V33d takeoff apex
        t_sw0 = self.t_takeoff_s + (self.cfg.swing_start_offset_ticks - self.idx_takeoff) * CONTROL_DT_S
        t_sw1 = t_sw0 + self.cfg.swing_dur_s
        t_ret0 = self.cfg.retract_start_s
        t_ret1 = t_ret0 + self.cfg.retract_dur_s
        if (not self.start_from_ready_arm) and sim_t < 0.12:
            raw_arm = self._q_default_arm
        elif (not self.start_from_ready_arm) and sim_t < 0.72:
            u = _smoothstep((sim_t - 0.12) / 0.60)
            raw_arm = self._q_default_arm + u * (self._q_ready_arm - self._q_default_arm)
        elif sim_t < t_sw0:
            raw_arm = self._q_ready_arm
        elif sim_t < t_sw1:
            u = _smoothstep((sim_t - t_sw0) / self.cfg.swing_dur_s)
            raw_arm = self._q_ready_arm + u * (self._q_smash_arm - self._q_ready_arm)
        elif sim_t < t_ret0:
            raw_arm = self._q_smash_arm
        elif sim_t < t_ret1:
            u = _smoothstep((sim_t - t_ret0) / self.cfg.retract_dur_s)
            raw_arm = self._q_smash_arm + u * (self._q_ready_arm - self._q_smash_arm)
        else:
            raw_arm = self._q_ready_arm

        max_step = float(self.cfg.arm_max_speed_rad_s) * dt_s
        q_arm = np.clip(
            self._prev_arm_cmd + np.clip(raw_arm - self._prev_arm_cmd, -max_step, max_step),
            self._arm_lo,
            self._arm_hi,
        )
        self._prev_arm_cmd = q_arm.copy()
        q18 = np.clip(np.concatenate((q_legs, q_arm)), self._limits_18[:, 0], self._limits_18[:, 1])
        return q18, act

    def step_hardware_packet(
        self,
        tick: int,
        sim_t: float,
        obs_1x794: Any,
        *,
        prev_target_q_18: np.ndarray | None = None,
    ) -> tuple[RealRobotCommandPacket, np.ndarray]:
        if hasattr(obs_1x794, "detach"):
            obs_np = obs_1x794.detach().cpu().numpy().reshape(-1)
        else:
            obs_np = np.asarray(obs_1x794, dtype=np.float64).reshape(-1)
        q18, _ = self.step_numpy(obs_np, sim_t)
        tau_ff_12 = self.compute_leg_feedforward_nm(obs_np, sim_t)
        phase_en, _ = self.phase_at_time(sim_t)
        kp, kd = self.current_leg_gains(sim_t)
        pkt = build_hardware_packet(
            tick=tick,
            time_s=sim_t,
            target_q_18=q18,
            joint_limits_18x2=self._limits_18,
            prev_target_q_18=prev_target_q_18,
            phase_name=phase_en,
            recovery_gate_active=bool(sim_t >= self.t_rec_s),
            arm_max_slew_rad_s=float(self.cfg.arm_max_speed_rad_s) + 0.5,
        )
        pkt.go2_kp = [kp] * 12
        pkt.go2_kd = [kd] * 12
        pkt.go2_tau_ff_nm = quad_legs_to_go2_sdk(tau_ff_12).tolist()
        return pkt, q18
