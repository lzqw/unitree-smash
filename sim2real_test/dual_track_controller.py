"""Dual-Track Controller Architecture (Track-A: Step 28/29 Online Actor & Track-B: Route B1 Backup)
with Interpretable Low-Dimensional Real-Robot Physical Residual Calibration.

Maintains both deployment tracks under the exact same clock-sync, RK4 ball interception
(`intercept_planner.py`), 794D causal observation packer (`obs_packer.py`), and safety/telemetry
contract (`real_robot_test_runner.py`):
  - **Track-A (`Step28OnlineDeployController`)**:
      Hardware-aligned online 4-regime 794D->18D Step 28 / Step 29 Sim2Real-finetuned Actor
      with live 69%-SoC BMS pulse guard, causal Butterworth PiPER joint velocity, and
      bounded low-dim physical residual calibration (`LowDimRealCalibConfig`).
  - **Track-B (`RouteB1CalibratedController`)**:
      Zero-fall Stage 10A/10B/10C Step 22b Tri-Band Directed Oblique Jump-Smash controller
      augmented with PiPER 210 ms servo lead compensation, optional 20-30 ms soft takeoff
      ramp / foot-force-gated tuck, and the same bounded low-dim physical residual wrapper
      (guaranteeing uninterrupted IROS real-robot progress regardless of Track-A readiness).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .advanced_jump_smash_controller import (
    AdvJumpSmashConfig,
    AdvancedJumpSmashController,
    Go2BMS69SoCGuardNumpy,
    _smoothstep,
    get_adv_jump_smash_stages,
)
from .hardware_contract import (
    CONTROL_DT_S,
    PIPER_REAL_VEL_LIMIT_RAD_S,
    RealRobotCommandPacket,
    build_hardware_packet,
    quad_legs_to_go2_sdk,
)
from .intercept_planner import (
    DEFAULT_INTERCEPT_TARGET_XYZ,
    PIPER_0XAD_HIGHSPD_SYSID_RAD_S,
    PIPER_0XAD_WHIP_MAX_RAD_S,
    solve_safe_overhead_strike,
)
from .obs_packer import (
    OBSERVATION_SIZE,
    ObsPackerConfig,
    Sim2RealObsPacker794,
    racket_fk_and_jacobian_body,
)
from .safe_motion_controller import (
    DEFAULT_QUAD_LIMITS_18X2,
    DEFAULT_QUAD_Q18_RAD,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class LowDimRealCalibConfig:
    """Bounded 3-5D physically interpretable real-robot calibration residual `xi`.

    NEVER adds high-dimensional 18D action white noise on the real robot!
    Fixed per episode (never jumps mid-swing), with strict trust-region bounds:
      - `dt_swing_s`       in `[-0.020, +0.020] s` (swing trigger time offset, 5-10 ms step)
      - `dx_hit_m`         in `[-0.008, +0.008] m` (target strike X bias)
      - `dz_hit_m`         in `[-0.008, +0.008] m` (target strike Z bias)
      - `dtheta_pitch_deg` in `[-1.5, +1.5] deg`   (wrist J5 strike pitch trim)
      - `dtheta_yaw_deg`   in `[-1.5, +1.5] deg`   (wrist J6 / J1 strike yaw trim)

    Supports first-order affine generalization across Zone B / Zone C1:
        xi(z_hit, t_go) = xi_0 + K_z * (z_hit - z_ref) + K_t * (t_go - t_ref)
    """

    dt_swing_s: float = 0.0
    dx_hit_m: float = 0.0
    dz_hit_m: float = 0.0
    dtheta_pitch_deg: float = 0.0
    dtheta_yaw_deg: float = 0.0
    # Optional first-order affine slopes (Zone B / C1) around reference (z_ref_m, t_ref_s)
    affine_enabled: bool = False
    z_ref_m: float = 1.36
    t_ref_s: float = 0.75
    k_dt_per_z: float = 0.0
    k_dt_per_t: float = 0.0
    k_dx_per_z: float = 0.0
    k_dz_per_z: float = 0.0
    k_pitch_per_z: float = 0.0
    k_yaw_per_t: float = 0.0
    # Trust-region hard bounds
    max_abs_dt_swing_s: float = 0.020
    max_abs_dpos_m: float = 0.008
    max_abs_dtheta_deg: float = 1.5
    # Provenance metadata
    source_zone: str = "zone_a"
    notes: str = ""

    def clamp_values(
        self,
        dt_s: float,
        dx_m: float,
        dz_m: float,
        dpitch_deg: float,
        dyaw_deg: float,
    ) -> dict[str, float]:
        return {
            "dt_swing_s": float(np.clip(dt_s, -self.max_abs_dt_swing_s, self.max_abs_dt_swing_s)),
            "dx_hit_m": float(np.clip(dx_m, -self.max_abs_dpos_m, self.max_abs_dpos_m)),
            "dz_hit_m": float(np.clip(dz_m, -self.max_abs_dpos_m, self.max_abs_dpos_m)),
            "dtheta_pitch_deg": float(np.clip(dpitch_deg, -self.max_abs_dtheta_deg, self.max_abs_dtheta_deg)),
            "dtheta_yaw_deg": float(np.clip(dyaw_deg, -self.max_abs_dtheta_deg, self.max_abs_dtheta_deg)),
        }

    def evaluate(self, z_hit_m: float | None = None, t_go_s: float | None = None) -> dict[str, float]:
        """Evaluate bounded residual `(dt_swing_s, dx_hit_m, dz_hit_m, dtheta_pitch_deg, dtheta_yaw_deg)`."""
        dz_feat = 0.0 if (not self.affine_enabled or z_hit_m is None) else (float(z_hit_m) - self.z_ref_m)
        dt_feat = 0.0 if (not self.affine_enabled or t_go_s is None) else (float(t_go_s) - self.t_ref_s)
        return self.clamp_values(
            self.dt_swing_s + self.k_dt_per_z * dz_feat + self.k_dt_per_t * dt_feat,
            self.dx_hit_m + self.k_dx_per_z * dz_feat,
            self.dz_hit_m + self.k_dz_per_z * dz_feat,
            self.dtheta_pitch_deg + self.k_pitch_per_z * dz_feat,
            self.dtheta_yaw_deg + self.k_yaw_per_t * dt_feat,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "LowDimRealCalibConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class RouteB1CalibratedController:
    """Track-B backup controller: Stage 10A/B/C + PiPER servo lead + soft takeoff + low-dim calib.

    Wraps `AdvancedJumpSmashController` non-destructively so existing Stage 10A/B/C behavior stays
    bit-identical while adding:
      - Real PiPER 210 ms servo lead compensation (`piper_lead_s`, default 0.21 s on calibrated stages)
      - Optional 25 ms soft takeoff push ramp (suppressing <15 ms 8-motor stall current spikes)
      - Foot-force-gated airborne tuck (eliminating the -38.7 Nm pre-liftoff retraction brake)
      - Bounded 3-5D `LowDimRealCalibConfig` physical residual applied cleanly per episode.
    """

    track_name: str = "track_b_route_b1"

    def __init__(
        self,
        base_stage_name: str = "stage10a_adv_highz_smash",
        *,
        piper_lead_s: float = 0.20,
        piper_high_follow: bool = False,
        yaw_lead_cap_s: float = 0.04,
        takeoff_ramp_s: float = 0.035,
        foot_force_tuck_gate_n: float = 25.0,
        calib: LowDimRealCalibConfig | None = None,
        start_from_ready_arm: bool = False,
        intercept_target_xyz: tuple[float, float, float] | None = None,
    ):
        stages = get_adv_jump_smash_stages()
        if base_stage_name not in stages:
            raise KeyError(f"Unknown Track-B base stage {base_stage_name!r}; expected {sorted(stages)}")
        base_cfg = stages[base_stage_name]
        self.piper_high_follow = bool(piper_high_follow)
        lead_ticks = int(round(float(piper_lead_s) / CONTROL_DT_S))
        # Advance (or delay if negative) pitch swing start by piper_lead_s
        new_sw_ticks = max(8, int(base_cfg.swing_start_offset_ticks) - lead_ticks)
        # Keep lateral J1 yaw pre-aim aligned near takeoff (never delay yaw turn behind pitch smash)
        yaw_lead_eff = max(0.0, min(float(piper_lead_s), max(0.0, float(yaw_lead_cap_s))))
        yaw_sw_ticks = max(8, int(base_cfg.swing_start_offset_ticks) - int(round(yaw_lead_eff / CONTROL_DT_S)))
        cfg_dict = base_cfg.to_dict()
        cfg_dict["swing_start_offset_ticks"] = new_sw_ticks
        if self.piper_high_follow:
            # 0xAD unlocks real 3.09 rad/s J2 & 4.5+ rad/s J5 -> crisp 0.19 s airborne smash within PiPER spec!
            cfg_dict["arm_max_speed_rad_s"] = max(float(base_cfg.arm_max_speed_rad_s), 3.10)
            cfg_dict["swing_dur_s"] = min(float(base_cfg.swing_dur_s), 0.19)
        if float(piper_lead_s) >= 0.08:
            cfg_dict["retract_start_s"] = max(1.54, float(base_cfg.retract_start_s) - float(piper_lead_s) - 0.04)
            cfg_dict["retract_dur_s"] = min(float(base_cfg.retract_dur_s), 0.42)
        else:
            cfg_dict["retract_start_s"] = max(1.60, float(base_cfg.retract_start_s) - 0.5 * float(piper_lead_s))
        self._base_cfg = AdvJumpSmashConfig(**cfg_dict)
        self.ctrl = AdvancedJumpSmashController(
            self._base_cfg,
            start_from_ready_arm=start_from_ready_arm,
            intercept_target_xyz=intercept_target_xyz,
        )
        # Ensure true downward wrist snap (J3=-108, J5=-14) instead of legacy upward-facing J5=-38!
        # Preserve IK-solved J1 yaw (e.g. +28 deg on 10B) while enforcing forward-downward smash follow-through.
        self._enforce_smash_posture_margins()

        self.stage = self.ctrl.stage
        self.bms_guard = self.ctrl.bms_guard
        self.t_crouch0_s = self.ctrl.t_crouch0_s
        self.t_takeoff_s = self.ctrl.t_takeoff_s
        self.t_rec_s = self.ctrl.t_rec_s
        self._np_arm_lo = self.ctrl._np_arm_lo
        self._np_arm_hi = self.ctrl._np_arm_hi

        self.piper_lead_s = float(piper_lead_s)
        self.yaw_lead_cap_s = float(yaw_lead_cap_s)
        self._yaw_sw_ticks = int(yaw_sw_ticks)
        self.takeoff_ramp_s = float(takeoff_ramp_s)
        self.foot_force_tuck_gate_n = float(foot_force_tuck_gate_n)
        self.calib = calib or LowDimRealCalibConfig()
        self._active_xi: dict[str, float] = self.calib.evaluate()
        self._prev_leg_cmd: np.ndarray = DEFAULT_QUAD_Q18_RAD[:12].copy()
        self._calib_prev_arm_cmd: np.ndarray = self.ctrl._prev_arm_cmd.copy()
        self._airborne_confirmed: bool = False
        # Closed-loop C1 Cubic Hermite swing timing state (synchronizes physical 0xAD whip to live ball arrival!)
        self._cl_active: bool = False
        self._cl_started: bool = False
        self._cl_t_anchor: float = 0.0
        self._cl_t_cmd_hit: float = 0.0
        self._cl_t_ft: float = 0.14
        self._cl_t_ret0: float = float(self._base_cfg.retract_start_s)
        self._cl_t_ret1: float = float(self._base_cfg.retract_start_s + self._base_cfg.retract_dur_s)
        self._cl_q_ready: np.ndarray = self.ctrl._q_ready_arm.copy()
        self._cl_q_anchor: np.ndarray = self.ctrl._q_ready_arm.copy()
        self._cl_v_anchor: np.ndarray = np.zeros(6, dtype=np.float64)
        self._cl_q_hit: np.ndarray = self.ctrl._q_smash_arm.copy()
        self._cl_v_hit: np.ndarray = np.zeros(6, dtype=np.float64)
        self._cl_q_smash: np.ndarray = self.ctrl._q_smash_arm.copy()
        self._cl_dq_cmd: np.ndarray = np.zeros(6, dtype=np.float64)
        self.provenance: dict[str, Any] = {
            **self.ctrl.provenance,
            "track": self.track_name,
            "piper_lead_s": self.piper_lead_s,
            "piper_high_follow": self.piper_high_follow,
            "arm_smash_deg_eff": [round(float(x), 2) for x in np.rad2deg(self.ctrl._q_smash_arm)],
            "yaw_lead_cap_s": self.yaw_lead_cap_s,
            "swing_start_offset_ticks": new_sw_ticks,
            "yaw_swing_start_offset_ticks": self._yaw_sw_ticks,
            "takeoff_ramp_s": self.takeoff_ramp_s,
            "foot_force_tuck_gate_n": self.foot_force_tuck_gate_n,
            "low_dim_calib": self.calib.to_dict(),
        }

    def _enforce_smash_posture_margins(self) -> None:
        """Ensure true downward smash wrist angle (J2 >= 84 deg, J3 >= -108 deg, J5 >= -14 deg) and 0xAD overshoot margin."""
        q_sm_deg = np.rad2deg(self.ctrl._q_smash_arm).astype(np.float64, copy=True)
        q_sm_deg[1] = max(float(q_sm_deg[1]), 84.0)
        q_sm_deg[2] = max(float(q_sm_deg[2]), -108.0)
        q_sm_deg[4] = max(float(q_sm_deg[4]), -14.0)
        if self.piper_high_follow:
            # Keep >=6-8 deg margin from joint hard limits to absorb 0xAD's measured 4.0-4.6 deg overshoot
            q_sm_deg[1] = min(float(q_sm_deg[1]), 86.0)
            q_sm_deg[4] = min(float(q_sm_deg[4]), -14.0)
        self.ctrl._q_smash_arm = np.clip(np.deg2rad(q_sm_deg), self.ctrl._arm_lo, self.ctrl._arm_hi)
        if hasattr(self, "provenance"):
            self.provenance["arm_smash_deg_eff"] = [round(float(x), 2) for x in np.rad2deg(self.ctrl._q_smash_arm)]

    def in_piper_high_follow_window(self, sim_t: float) -> bool:
        """Return True strictly during active airborne smash sweep when `piper_high_follow=True`.

        Outside this ~0.32 s window (standing, crouch, retract, post-hold, sit-down, E-stop),
        the runner stays in safe standard MOVE_J (0x00) mode.
        """
        if not self.piper_high_follow:
            return False
        if self._cl_active:
            t_hi_cl_end = getattr(self, "_cl_t_ret1", self._cl_t_cmd_hit + self._cl_t_ft) + 0.14
            return bool((self._cl_t_anchor - 0.04) <= float(sim_t) <= t_hi_cl_end)
        xi = self._active_xi
        t_sw0_p = (
            self.t_takeoff_s
            + (int(self._base_cfg.swing_start_offset_ticks) - self.ctrl.idx_takeoff) * CONTROL_DT_S
            + xi["dt_swing_s"]
        )
        t_sw1_p = t_sw0_p + float(self._base_cfg.swing_dur_s)
        t_hi_end = min(float(self._base_cfg.retract_start_s), t_sw1_p + 0.28)
        return bool((t_sw0_p - 0.02) <= float(sim_t) <= t_hi_end)

    def set_real_calib(self, calib: LowDimRealCalibConfig, z_hit_m: float | None = None, t_go_s: float | None = None) -> dict[str, float]:
        self.calib = calib
        self._active_xi = self.calib.evaluate(z_hit_m=z_hit_m, t_go_s=t_go_s)
        self.provenance["low_dim_calib"] = self.calib.to_dict()
        return dict(self._active_xi)

    def set_oblique_target_fast(
        self,
        target_xyz: tuple[float, float, float],
        *,
        nominal_xy: tuple[float, float] = (0.52, 0.0),
        nominal_z: float = 1.48,
        t_go_s: float | None = None,
    ) -> dict[str, float]:
        """Zero-IK (<0.01 ms) oblique jump vectoring + LowDimRealCalibConfig residual update."""
        xi = self.calib.evaluate(z_hit_m=float(target_xyz[2]), t_go_s=t_go_s)
        self._active_xi = xi
        shifted = (
            float(target_xyz[0]) + xi["dx_hit_m"],
            float(target_xyz[1]),
            float(target_xyz[2]) + xi["dz_hit_m"],
        )
        return self.ctrl.set_oblique_target_fast(shifted, nominal_xy=nominal_xy, nominal_z=nominal_z)

    def apply_target_3d(
        self,
        target_xyz: tuple[float, float, float],
        *,
        update_oblique: bool = True,
        t_go_s: float | None = None,
    ) -> dict[str, Any]:
        xi = self.calib.evaluate(z_hit_m=float(target_xyz[2]), t_go_s=t_go_s)
        self._active_xi = xi
        shifted = (
            float(target_xyz[0]) + xi["dx_hit_m"],
            float(target_xyz[1]),
            float(target_xyz[2]) + xi["dz_hit_m"],
        )
        res = self.ctrl.apply_target_3d(shifted, update_oblique=update_oblique)
        self._enforce_smash_posture_margins()
        return res

    def apply_arm_targets_deg(
        self,
        arm_ready_deg,
        arm_peak_deg,
        arm_smash_deg,
        *,
        preserve_ik_wrist: bool = True,
    ) -> None:
        self.ctrl.apply_arm_targets_deg(arm_ready_deg, arm_peak_deg, arm_smash_deg)
        if preserve_ik_wrist:
            # Preserve exact collinear IK pass-through (ready -> q_hit -> smash); for legacy 4-DoF planar
            # targets (J4=J6=0), cap J2/J5 0xAD overshoot, while for 6-DoF forearm-pronated smash plans
            # (`SAFE_6DOF_SMASH_BOUNDS_DEG` already includes safety margins!) keep full 6-axis collinearity!
            q_sm_deg = np.rad2deg(self.ctrl._q_smash_arm).astype(np.float64, copy=True)
            is_6dof_pronated = abs(float(q_sm_deg[3])) > 1.0 or abs(float(q_sm_deg[5])) > 1.0
            if self.piper_high_follow and not is_6dof_pronated:
                q_sm_deg[1] = min(float(q_sm_deg[1]), 86.0)
                q_sm_deg[4] = min(float(q_sm_deg[4]), -12.0)
            self.ctrl._q_smash_arm = np.clip(np.deg2rad(q_sm_deg), self.ctrl._arm_lo, self.ctrl._arm_hi)
            if hasattr(self, "provenance"):
                self.provenance["arm_smash_deg_eff"] = [round(float(x), 2) for x in np.rad2deg(self.ctrl._q_smash_arm)]
        else:
            self._enforce_smash_posture_margins()

    def apply_strike_plan_closed_loop(
        self,
        plan: Any,
        *,
        sim_t_now: float,
        t_rem_to_hit_s: float,
        q_meas_arm_rad: np.ndarray | list[float] | None = None,
    ) -> dict[str, float]:
        """Synchronize 6-DoF C1 Cubic Hermite whip trajectory to live remaining ball time & arm progress.

        Compensates PiPER servo transport + tracking lag (`0.096 s` in 0xAD high-follow, `0.175 s` in 0x00 MOVE_J,
        plus user `piper_lead_s`), computes velocity-bounded pre-hit & follow-through durations, and when
        re-aimed mid-swing, re-anchors C1-continuously from `(q_cmd_cur, dq_cmd_cur)` with ZERO velocity stall!
        """
        q_r = np.clip(np.deg2rad(plan.q_ready_deg), self.ctrl._arm_lo, self.ctrl._arm_hi)
        q_h = np.clip(np.deg2rad(plan.q_hit_deg), self.ctrl._arm_lo, self.ctrl._arm_hi)
        q_s = np.clip(np.deg2rad(plan.q_smash_deg), self.ctrl._arm_lo, self.ctrl._arm_hi)
        self.apply_arm_targets_deg(plan.q_ready_deg, plan.q_hit_deg, plan.q_smash_deg, preserve_ik_wrist=True)

        v_max_6 = (
            PIPER_0XAD_HIGHSPD_SYSID_RAD_S
            if (self.piper_high_follow and bool(self._base_cfg.enable_jump) and float(self.piper_lead_s) > 0.01)
            else PIPER_0XAD_WHIP_MAX_RAD_S * (1.0 if self.piper_high_follow else 0.78)
        )
        dq_pre_nom = q_h - q_r
        dq_post_nom = q_s - q_h
        dq_tot = q_s - q_r
        t_pre_nom = max(0.16, 1.38 * float(np.max(np.abs(dq_pre_nom) / v_max_6)))
        if bool(self._base_cfg.enable_jump):
            # Compact 85 ms post-impact follow-through (>= 70 ms J5/J2 filter tau so servo reaches full q_hit, then tucks before touchdown!)
            t_ft = min(0.095, max(0.080, 0.90 * float(np.max(np.abs(dq_post_nom) / v_max_6))))
        else:
            t_ft = max(0.12, 1.38 * float(np.max(np.abs(dq_post_nom) / v_max_6)))
        active_axes = np.abs(dq_tot) > 1e-4
        if np.any(active_axes):
            gamma_lim = 0.88 * float(np.min(v_max_6[active_axes] / np.abs(dq_tot[active_axes])))
        else:
            gamma_lim = 2.5
        gamma = min(1.20 / max(0.20, t_pre_nom + t_ft), gamma_lim)
        v_hit = np.clip(gamma * dq_tot, -0.94 * v_max_6, 0.94 * v_max_6)

        # Dec-29 55-jump real 0xAD SysID effective lag (gated on high-speed mode `piper_lead_s > 0.01`):
        # J2=114ms, J5=110ms, J3=96ms -> base 0.105s + piper_lead_s (~120ms); legacy <=0.01 keeps 0.096s!
        is_highspd_sysid = bool(self.piper_high_follow and bool(self._base_cfg.enable_jump) and float(self.piper_lead_s) > 0.01)
        tau_lag_s = (0.105 if is_highspd_sysid else (0.096 if self.piper_high_follow else 0.175)) + float(self.piper_lead_s)
        t_now = float(sim_t_now)
        t_cmd_hit_new = t_now + float(t_rem_to_hit_s) - tau_lag_s
        t_rem_cmd = t_cmd_hit_new - t_now

        if (not self._cl_active) or (not self._cl_started) or (t_now <= self._cl_t_anchor + 1e-4):
            # Pre-swing: anchor from pre-aimed ready pose (or current command if still slewing to ready)
            self._cl_q_ready = q_r
            self._cl_q_hit = q_h
            self._cl_q_smash = q_s
            self._cl_v_hit = v_hit
            self._cl_t_ft = t_ft
            q_anc = q_r.copy()
            if q_meas_arm_rad is not None:
                q_m = np.clip(np.asarray(q_meas_arm_rad, dtype=np.float64).reshape(6), self.ctrl._arm_lo, self.ctrl._arm_hi)
                # If launch fires right before pre-aim finished slewing, start smoothly from current command
                if float(np.max(np.abs(self._calib_prev_arm_cmd - q_r))) > 0.04:
                    q_anc = self._calib_prev_arm_cmd.copy()
                    t_pre_nom = max(0.15, 1.38 * float(np.max(np.abs(q_h - q_anc) / v_max_6)))
                elif float(np.max(np.abs(q_m - q_r))) > 0.10:
                    q_anc = 0.5 * q_r + 0.5 * q_m
            if bool(self._base_cfg.enable_jump):
                # Allow smooth pre-cock uncoil from `t_crouch0 + 0.14 s` (0.94 s) so large `v2` J2/J3
                # strokes NEVER saturate the 3.10 rad/s rate limiter and reach `q_hit` on time!
                min_swing_start = max(t_now, float(self.t_crouch0_s) + 0.14)
                self._cl_t_cmd_hit = max(min_swing_start + 0.16, t_cmd_hit_new)
                self._cl_t_anchor = max(min_swing_start, self._cl_t_cmd_hit - t_pre_nom)
            else:
                self._cl_t_cmd_hit = max(t_now + 0.06, t_cmd_hit_new)
                self._cl_t_anchor = max(t_now, self._cl_t_cmd_hit - t_pre_nom)
            self._cl_q_anchor = q_anc
            self._cl_v_anchor = np.zeros(6, dtype=np.float64)
            self._cl_started = False
        elif t_rem_cmd >= 0.015:
            # Mid-swing closed-loop re-aim: C1-continuous Hermite re-anchor from current (q_cmd, dq_cmd)
            # bounded inside the velocity-feasible reachable cone so airborne base/ball updates track
            # cleanly right down to 15 ms before command-hit (~131 ms before physical ball impact)!
            q_anc = self._calib_prev_arm_cmd.copy()
            v_anc = self._cl_dq_cmd.copy()
            q_hit_eff = q_h.copy()
            if q_meas_arm_rad is not None:
                q_m = np.asarray(q_meas_arm_rad, dtype=np.float64).reshape(6)
                q_m_expected = q_anc - min(tau_lag_s, max(0.0, t_now - self._cl_t_anchor)) * v_anc
                e_servo = np.clip(q_m - q_m_expected, -0.10, 0.10)
                q_hit_eff = np.clip(q_h - 0.30 * e_servo, self.ctrl._arm_lo, self.ctrl._arm_hi)
            self._cl_q_ready = q_r
            self._cl_q_hit = np.clip(q_hit_eff, self.ctrl._arm_lo, self.ctrl._arm_hi)
            self._cl_q_smash = np.clip(self._cl_q_hit + (q_s - q_h), self.ctrl._arm_lo, self.ctrl._arm_hi)
            self._cl_v_hit = v_hit
            self._cl_t_ft = t_ft
            self._cl_t_anchor = t_now
            self._cl_q_anchor = q_anc
            self._cl_v_anchor = v_anc
            self._cl_t_cmd_hit = t_cmd_hit_new
            self._cl_started = True
        elif t_rem_cmd >= -0.045:
            # Final 70..130 ms before physical impact: PiPER 0xAD filter (~96 ms lag) is STILL driving
            # physically toward `q_hit`, so allow smooth <=8 deg endpoint trim without resetting phase!
            trim = np.clip(q_h - self._cl_q_hit, -0.14, 0.14)
            self._cl_q_hit = np.clip(self._cl_q_hit + 0.65 * trim, self.ctrl._arm_lo, self.ctrl._arm_hi)
            self._cl_q_smash = np.clip(self._cl_q_smash + 0.65 * trim, self.ctrl._arm_lo, self.ctrl._arm_hi)
        # Once t_rem_cmd < -45 ms (<70 ms before physical contact), hold spline frozen through impact!

        if bool(self._base_cfg.enable_jump):
            # Never yank command backward into landing tuck BEFORE physical ball impact (`t_phys_hit = t_now + t_rem_to_hit_s`)!
            # Caps retract start at `t_takeoff + 0.35 s` (`1.59 s`) with `0.115 s` fast tuck so the arm STILL
            # reaches centered `[0, 50, -134]` deg BEFORE `~1.71 s` touchdown for flat 4-paw landing.
            t_phys_hit = t_now + float(t_rem_to_hit_s)
            latest_safe_ret0 = float(self.t_takeoff_s) + 0.35
            self._cl_t_ret0 = min(
                latest_safe_ret0,
                max(self._cl_t_cmd_hit + self._cl_t_ft + 0.008, t_phys_hit + 0.015),
            )
            self._cl_t_ret1 = self._cl_t_ret0 + 0.115
            self._cl_q_land = np.clip(
                np.array(
                    [
                        0.0,
                        math.radians(50.0),
                        math.radians(-134.0),
                        float(self._cl_q_hit[3]),
                        math.radians(-22.0),
                        float(self._cl_q_hit[5]),
                    ],
                    dtype=np.float64,
                ),
                self.ctrl._arm_lo,
                self.ctrl._arm_hi,
            )
        else:
            self._cl_t_ret0 = max(float(self._base_cfg.retract_start_s), self._cl_t_cmd_hit + self._cl_t_ft + 0.12)
            self._cl_t_ret1 = self._cl_t_ret0 + max(0.45, float(self._base_cfg.retract_dur_s))
            self._cl_q_land = self._cl_q_ready.copy()
        self._cl_active = True
        return {
            "t_anchor_sim_s": round(self._cl_t_anchor, 4),
            "t_cmd_hit_sim_s": round(self._cl_t_cmd_hit, 4),
            "tau_lag_s": round(tau_lag_s, 4),
            "t_ft_s": round(self._cl_t_ft, 4),
        }

    def sync_arm_cmd_rad(self, q_arm_6_rad) -> None:
        self.ctrl.sync_arm_cmd_rad(q_arm_6_rad)
        self._calib_prev_arm_cmd = self.ctrl._prev_arm_cmd.copy()

    def reset(self) -> None:
        self.ctrl.reset()
        self._prev_leg_cmd = self.ctrl._default_q18[:12].copy()
        self._calib_prev_arm_cmd = self.ctrl._prev_arm_cmd.copy()
        self._airborne_confirmed = False
        self._cl_active = False
        self._cl_started = False
        self._cl_dq_cmd = np.zeros(6, dtype=np.float64)

    def reset_integrators(self) -> None:
        self.ctrl.reset_integrators()
        self._cl_active = False
        self._cl_started = False
        self._cl_dq_cmd = np.zeros(6, dtype=np.float64)

    def phase_at_time(self, sim_t: float) -> tuple[str, str]:
        return self.ctrl.phase_at_time(sim_t)

    def _arm_axis_profile(
        self,
        sim_t: float,
        q_ready: float,
        q_smash: float,
        q_default: float,
        t_sw0: float,
        t_sw1: float,
        t_ret0: float,
        t_ret1: float,
    ) -> float:
        if (not self.ctrl.start_from_ready_arm) and sim_t < 0.12:
            return q_default
        if (not self.ctrl.start_from_ready_arm) and sim_t < 0.72:
            u = _smoothstep((sim_t - 0.12) / 0.60)
            return q_default + u * (q_ready - q_default)
        if sim_t < t_sw0:
            return q_ready
        if sim_t < t_sw1:
            u = _smoothstep((sim_t - t_sw0) / max(t_sw1 - t_sw0, 1e-4))
            return q_ready + u * (q_smash - q_ready)
        if sim_t < t_ret0:
            return q_smash
        if sim_t < t_ret1:
            u = _smoothstep((sim_t - t_ret0) / max(t_ret1 - t_ret0, 1e-4))
            return q_smash + u * (q_ready - q_smash)
        return q_ready

    def step_numpy(
        self,
        obs_794: np.ndarray,
        sim_t: float,
        *,
        dt_s: float = CONTROL_DT_S,
        tau_est_12: np.ndarray | list[float] | None = None,
        foot_force_4: np.ndarray | list[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        xi = self._active_xi
        q_nom, act = self.ctrl.step_numpy(
            obs_794, sim_t, dt_s=dt_s, tau_est_12=tau_est_12, foot_force_4=foot_force_4
        )
        q18 = q_nom.copy()

        # Soft 35 ms ramp across sudden takeoff step to avoid <15 ms 8-motor stall surge
        if self.takeoff_ramp_s > 1e-4 and (self.t_crouch0_s + 0.20 <= sim_t <= self.t_takeoff_s + 0.02):
            max_leg_step = (1.35 / max(self.takeoff_ramp_s, 0.01)) * dt_s
            q18[:12] = self._prev_leg_cmd + np.clip(q18[:12] - self._prev_leg_cmd, -max_leg_step, max_leg_step)

        # Foot-force-gated retraction: prevent premature airborne leg tuck while feet still push >= 25 N
        if foot_force_4 is not None and (self.t_takeoff_s - 0.05 <= sim_t <= self.t_takeoff_s + 0.12):
            ff = np.asarray(foot_force_4, dtype=np.float64).reshape(-1)
            if ff.size >= 4:
                if float(np.max(ff[:4])) < self.foot_force_tuck_gate_n:
                    self._airborne_confirmed = True
                elif not self._airborne_confirmed and sim_t >= self.t_takeoff_s - 0.02:
                    # Keep extension held gently on both thighs & calves until ground force unloads
                    q18[4:8] = np.minimum(q18[4:8], self._prev_leg_cmd[4:8] + 0.030)
                    q18[8:12] = np.maximum(q18[8:12], self._prev_leg_cmd[8:12] - 0.025)

        # Decoupled Pitch (J2/J3/J5) vs Lateral Yaw (J1/J4/J6) swing lead + fast post-apex retract:
        #   - J2/J3/J5 lead by full piper_lead_s so J2 hits 75-86 deg right at apex (~1.49 s).
        #   - J1/J4/J6 lead capped to <= yaw_lead_cap_s (0.04 s) so lateral shoulder rotation NEVER
        #     perturbs roll angular momentum during the grounded explosive push!
        t_sw0_p = (
            self.t_takeoff_s
            + (int(self._base_cfg.swing_start_offset_ticks) - self.ctrl.idx_takeoff) * CONTROL_DT_S
            + xi["dt_swing_s"]
        )
        t_sw1_p = t_sw0_p + float(self._base_cfg.swing_dur_s)
        t_ret0 = float(self._base_cfg.retract_start_s)
        t_ret1 = t_ret0 + float(self._base_cfg.retract_dur_s)

        t_sw0_y = (
            self.t_takeoff_s
            + (self._yaw_sw_ticks - self.ctrl.idx_takeoff) * CONTROL_DT_S
            + xi["dt_swing_s"]
        )
        yaw_dur = min(float(self._base_cfg.swing_dur_s), max(0.18, t_ret0 - t_sw0_y - 0.02))
        t_sw1_y = t_sw0_y + yaw_dur

        raw_arm = np.zeros(6, dtype=np.float64)
        if self._cl_active:
            # True closed-loop C1 Cubic Hermite swing profile synchronized to live ball arrival time!
            if sim_t < self._cl_t_anchor:
                raw_arm = self._cl_q_anchor.copy()
            elif sim_t <= self._cl_t_cmd_hit:
                self._cl_started = True
                T_seg = max(0.025, self._cl_t_cmd_hit - self._cl_t_anchor)
                s = float(np.clip((sim_t - self._cl_t_anchor) / T_seg, 0.0, 1.0))
                s2 = s * s
                s3 = s2 * s
                h00 = 2.0 * s3 - 3.0 * s2 + 1.0
                h10 = s3 - 2.0 * s2 + s
                h01 = -2.0 * s3 + 3.0 * s2
                h11 = s3 - s2
                raw_arm = (
                    h00 * self._cl_q_anchor
                    + h10 * (T_seg * self._cl_v_anchor)
                    + h01 * self._cl_q_hit
                    + h11 * (T_seg * self._cl_v_hit)
                )
            elif sim_t <= self._cl_t_cmd_hit + self._cl_t_ft:
                self._cl_started = True
                T_ft = max(0.04, self._cl_t_ft)
                s = float(np.clip((sim_t - self._cl_t_cmd_hit) / T_ft, 0.0, 1.0))
                s2 = s * s
                s3 = s2 * s
                h00 = 2.0 * s3 - 3.0 * s2 + 1.0
                h10 = s3 - 2.0 * s2 + s
                h01 = -2.0 * s3 + 3.0 * s2
                raw_arm = h00 * self._cl_q_hit + h10 * (T_ft * self._cl_v_hit) + h01 * self._cl_q_smash
            elif sim_t < self._cl_t_ret0:
                raw_arm = self._cl_q_smash.copy()
            elif sim_t < self._cl_t_ret1:
                q_ret_tgt = getattr(self, "_cl_q_land", self._cl_q_ready)
                u_ret = _smoothstep((sim_t - self._cl_t_ret0) / max(self._cl_t_ret1 - self._cl_t_ret0, 1e-4))
                raw_arm = self._cl_q_smash + u_ret * (q_ret_tgt - self._cl_q_smash)
            else:
                raw_arm = getattr(self, "_cl_q_land", self._cl_q_ready).copy()
        else:
            for j_idx in range(6):
                is_pitch_axis = j_idx in (1, 2, 4)
                s0 = t_sw0_p if is_pitch_axis else t_sw0_y
                s1 = t_sw1_p if is_pitch_axis else t_sw1_y
                raw_arm[j_idx] = self._arm_axis_profile(
                    sim_t,
                    float(self.ctrl._q_ready_arm[j_idx]),
                    float(self.ctrl._q_smash_arm[j_idx]),
                    float(self.ctrl._q_default_arm[j_idx]),
                    s0,
                    s1,
                    t_ret0,
                    t_ret1,
                )

            if t_sw0_p <= sim_t <= t_sw1_p + 0.10:
                w_trim = math.sin(math.pi * max(0.0, min(1.0, (sim_t - t_sw0_p) / max(t_sw1_p - t_sw0_p + 0.10, 1e-4))))
                raw_arm[4] += math.radians(xi["dtheta_pitch_deg"]) * w_trim  # PiPER J5 wrist pitch
                raw_arm[5] += math.radians(xi["dtheta_yaw_deg"]) * w_trim    # PiPER J6 wrist roll/yaw

        # Full 6-axis vector-collinear rate limiting strictly inside PiPER hardware spec
        # ([3.10, 3.10, 3.10, 3.85, 3.85, 3.85] <= [3.14, 3.14, 3.14, 3.92, 3.92, 3.92] rad/s):
        # scales all 6 joints by a single scalar so 6-DoF pronated sweet-spot & face normal never skew!
        is_6dof_arm = (
            self._cl_active
            or abs(float(self.ctrl._q_smash_arm[3])) > 0.02
            or abs(float(self.ctrl._q_smash_arm[5])) > 0.02
        )
        delta_arm = raw_arm - self._calib_prev_arm_cmd
        if is_6dof_arm:
            v_lim_6 = (
                PIPER_0XAD_HIGHSPD_SYSID_RAD_S
                if (
                    self._cl_active
                    and self.piper_high_follow
                    and bool(self._base_cfg.enable_jump)
                    and float(self.piper_lead_s) > 0.01
                )
                else PIPER_0XAD_WHIP_MAX_RAD_S * (1.0 if self.piper_high_follow else 0.80)
            )
            max_steps_6 = np.maximum(v_lim_6 * dt_s, 1e-9)
            # Scale the 4 active whip joints (J1, J2, J3, J5) collinearly while slewing pronation
            # joints (J4, J6) independently so a mid-air roll/pronation trim NEVER brakes the whip!
            whip_idx = [0, 1, 2, 4]
            whip_ratio = float(np.max(np.abs(delta_arm[whip_idx]) / max_steps_6[whip_idx]))
            if whip_ratio > 1.0:
                delta_arm[whip_idx] = delta_arm[whip_idx] / whip_ratio
            delta_arm[[3, 5]] = np.clip(delta_arm[[3, 5]], -max_steps_6[[3, 5]], max_steps_6[[3, 5]])
        else:
            max_step = float(self._base_cfg.arm_max_speed_rad_s) * dt_s
            pitch_max_abs = float(np.max(np.abs(delta_arm[[1, 2, 4]])))
            if pitch_max_abs > max_step and pitch_max_abs > 1e-9:
                delta_arm[[1, 2, 4]] *= max_step / pitch_max_abs
            delta_arm[[0, 3, 5]] = np.clip(delta_arm[[0, 3, 5]], -max_step, max_step)
        q_arm = np.clip(
            self._calib_prev_arm_cmd + delta_arm,
            self.ctrl._arm_lo,
            self.ctrl._arm_hi,
        )
        self._cl_dq_cmd = (q_arm - self._calib_prev_arm_cmd) / max(dt_s, 1e-4)
        self._calib_prev_arm_cmd = q_arm.copy()
        q18[12:] = q_arm

        q18 = np.clip(q18, self.ctrl._limits_18[:, 0], self.ctrl._limits_18[:, 1])
        self._prev_leg_cmd = q18[:12].copy()
        return q18, act

    def step_hardware_packet(
        self,
        tick: int,
        sim_t: float,
        obs_1x794: Any,
        *,
        prev_target_q_18: np.ndarray | None = None,
        tau_est_12: np.ndarray | list[float] | None = None,
        foot_force_4: np.ndarray | list[float] | None = None,
        dt_s: float = CONTROL_DT_S,
    ) -> tuple[RealRobotCommandPacket, np.ndarray]:
        if hasattr(obs_1x794, "detach"):
            obs_np = obs_1x794.detach().cpu().numpy().reshape(-1)
        else:
            obs_np = np.asarray(obs_1x794, dtype=np.float64).reshape(-1)
        eff_dt = float(np.clip(dt_s, 0.002, 0.120))
        q18, _ = self.step_numpy(obs_np, sim_t, dt_s=eff_dt, tau_est_12=tau_est_12, foot_force_4=foot_force_4)
        phase_en, _ = self.phase_at_time(sim_t)
        pkt = build_hardware_packet(
            tick=tick,
            time_s=sim_t,
            target_q_18=q18,
            joint_limits_18x2=self.ctrl._limits_18,
            prev_target_q_18=prev_target_q_18,
            phase_name=phase_en,
            recovery_gate_active=bool(sim_t >= self.t_rec_s),
            dt_s=eff_dt,
            arm_max_slew_rad_s=max(float(self._base_cfg.arm_max_speed_rad_s) + 0.5, float(PIPER_REAL_VEL_LIMIT_RAD_S.max()) + 0.2),
        )
        kp_12, kd_12 = self.ctrl.current_leg_gains_12(sim_t)
        pkt.go2_kp = [float(x) for x in quad_legs_to_go2_sdk(kp_12)]
        pkt.go2_kd = [float(x) for x in quad_legs_to_go2_sdk(kd_12)]
        pkt.go2_tau_ff_nm = [0.0] * 12
        return pkt, q18


@dataclass(frozen=True)
class Step28DeployStageConfig:
    """Runner-compatible stage config for Track-A (Step 28/29 Online 794D->18D Actor)."""

    stage_name: str = "stage11_step28_online_actor"
    label_zh: str = "阶段11 (Track-A)：硬件对齐版 Step 28/29 在线 794D-18D 跳扣策略"
    description: str = (
        "Track-A online 4-regime 794D->18D residual actor (Step 28 / Step 29 Sim2Real-finetuned) "
        "with bit-exact 794D obs packer, causal Butterworth PiPER velocity, 69%-SoC BMS pulse guard, "
        "zero tau_ff, and bounded low-dim physical calibration."
    )
    enable_jump: bool = True
    enable_swing: bool = True
    leg_kp: float = 25.0
    leg_kd: float = 0.50
    push_kp: float = 31.8
    push_kd: float = 0.44
    settle_kd: float = 1.45
    arm_ready_deg: tuple[float, ...] = (0.0, 57.3, -57.3, 0.0, 0.0, 0.0)
    piper_swing_speed_pct: int = 100
    arm_max_speed_rad_s: float = 3.14
    airborne_guard_window_s: float = 0.70
    dynamic_jump_window_s: float = 1.00
    default_duration_s: float = 5.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Step28OnlineDeployController:
    """Track-A online 794D->18D Step 28 / Step 29 deployment controller.

    Loads a frozen 4-regime Step 28 / Step 29 `.pt` checkpoint on CPU (or CUDA if available),
    computes causal 4-regime blending from predicted `(dy, dz, ev_t)`, applies the exact
    Go2 69%-SoC BMS guard + post-hit `settle_kd` schedule + bounded `LowDimRealCalibConfig`,
    and emits hardware-safe `RealRobotCommandPacket` frames at 100 Hz.
    """

    track_name: str = "track_a_step28_online"

    def __init__(
        self,
        policy_ckpt: Path,
        *,
        cfg: Step28DeployStageConfig | None = None,
        calib: LowDimRealCalibConfig | None = None,
        device: str = "cpu",
        default_q18: np.ndarray | None = None,
        limits_18x2: np.ndarray | None = None,
        obs_packer_cfg: ObsPackerConfig | None = None,
        execution_root: Path | None = None,
    ):
        import sys
        import torch

        self.policy_ckpt = Path(policy_ckpt).resolve()
        if not self.policy_ckpt.is_file():
            raise FileNotFoundError(f"Step 28/29 checkpoint not found: {self.policy_ckpt}")

        self.cfg = cfg or Step28DeployStageConfig()
        self.stage = self.cfg
        self.calib = calib or LowDimRealCalibConfig()
        self.device = torch.device(device)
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
        self._np_arm_lo = self._limits_18[12:, 0] + 0.08
        self._np_arm_hi = self._limits_18[12:, 1] - 0.08

        # Ensure SuperMimic actor loader is importable
        rec_root = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
        if rec_root.is_dir() and str(rec_root) not in sys.path:
            sys.path.insert(0, str(rec_root))
        from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor

        trained = torch.load(self.policy_ckpt, map_location="cpu", weights_only=False)
        self.ckpt_sha256 = _sha256_file(self.policy_ckpt)
        self.meta_c: dict[str, Any] = (
            trained.get("metadata", {}).get("causal_highz_dual")
            or trained.get("metadata", {}).get("t2_30nm_complete5")
            or {}
        )
        source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
        if not source_path.is_file() and execution_root is not None:
            cand = Path(execution_root) / source_path.name
            if cand.is_file():
                source_path = cand

        def _load_reg(key: str):
            a, _ = load_ppo_initialized_actor(source_path, self.device)
            a.load_state_dict(trained[key], strict=True)
            a.configure_approach_gate(0.25)
            a.eval()
            return a

        self.actor_nom = _load_reg("actor")
        self.actor_hz = _load_reg("actor_highz_specialist") if "actor_highz_specialist" in trained else None
        self.actor_ext = _load_reg("actor_ext_highz_specialist") if "actor_ext_highz_specialist" in trained else None
        self.actor_lf = _load_reg("actor_lf_specialist") if "actor_lf_specialist" in trained else None

        self.dz_gate_lo = float(self.meta_c.get("dz_gate_lo", 0.028))
        self.dz_gate_span = float(self.meta_c.get("dz_gate_span", 0.012))
        self.dz_ext_lo = float(self.meta_c.get("dz_ext_lo", 0.050))
        self.dz_ext_span = float(self.meta_c.get("dz_ext_span", 0.010))
        self.dy_lf_lo = float(self.meta_c.get("dy_lf_lo", 0.085))
        self.dy_lf_span = float(self.meta_c.get("dy_lf_span", 0.030))
        self.fast_lf_hi = float(self.meta_c.get("fast_lf_hi", 2.715))
        self.fast_lf_span = float(self.meta_c.get("fast_lf_span", 0.035))

        # Residual scale matching G07 contract (used when standalone residual decoding is invoked)
        src_ck = torch.load(source_path, map_location="cpu", weights_only=False)
        scales = src_ck.get("residual_joint_scale_rad", [0.35] * 12 + [0.60] * 6)
        self._residual_scale_18 = np.asarray(scales, dtype=np.float64).reshape(18)

        self.obs_packer = Sim2RealObsPacker794(self._default_q18, cfg=obs_packer_cfg)
        self.bms_guard = Go2BMS69SoCGuardNumpy(CONTROL_DT_S)
        self.t_crouch0_s: float = 0.80
        self.t_takeoff_s: float = 1.24
        self.t_rec_s: float = 1.50

        self._target_xyz_w: tuple[float, float, float] = DEFAULT_INTERCEPT_TARGET_XYZ
        self._predicted_ev_t: float = 2.75
        self._last_a_raw: np.ndarray = np.zeros(18, dtype=np.float64)
        self._last_q_cmd: np.ndarray = self._default_q18.copy()
        self._recovery_latched: bool = False
        self._release_time_s: float = 0.0
        self._last_kp_12: np.ndarray = np.full(12, float(self.cfg.leg_kp), dtype=np.float64)
        self._last_kd_12: np.ndarray = np.full(12, float(self.cfg.leg_kd), dtype=np.float64)

        self.provenance: dict[str, Any] = {
            "schema": "quadsmash-track-a-step28-deploy-v1",
            "track": self.track_name,
            "policy_ckpt": str(self.policy_ckpt),
            "policy_sha256": self.ckpt_sha256,
            "has_4regime": bool(self.actor_hz is not None and self.actor_ext is not None and self.actor_lf is not None),
            "robot_mass_kg": self.meta_c.get("robot_mass_kg", 21.4696),
            "arm_vel_filter": self.obs_packer.cfg.arm_vel_filter.to_dict(),
            "low_dim_calib": self.calib.to_dict(),
        }

    def reset(self) -> None:
        self.obs_packer.reset()
        self.bms_guard.reset()
        self._last_a_raw = np.zeros(18, dtype=np.float64)
        self._last_q_cmd = self._default_q18.copy()
        self._recovery_latched = False
        self._release_time_s = 0.0
        self._last_kp_12 = np.full(12, float(self.cfg.leg_kp), dtype=np.float64)
        self._last_kd_12 = np.full(12, float(self.cfg.leg_kd), dtype=np.float64)

    def reset_integrators(self) -> None:
        self._recovery_latched = False

    def sync_arm_cmd_rad(self, q_arm_6_rad: np.ndarray | list[float]) -> None:
        self._last_q_cmd[12:] = np.clip(np.asarray(q_arm_6_rad, dtype=np.float64).reshape(6), self._np_arm_lo, self._np_arm_hi)

    def apply_arm_targets_deg(self, arm_ready_deg, arm_peak_deg, arm_smash_deg) -> None:
        # Track-A online actor generates arm commands end-to-end; store ready pose for pre-launch hold
        self._last_q_cmd[12:] = np.clip(np.deg2rad(arm_ready_deg), self._np_arm_lo, self._np_arm_hi)

    def apply_target_3d(self, target_xyz: tuple[float, float, float], *, update_oblique: bool = True, event_time_s: float = 2.75) -> dict[str, Any]:
        xi = self.calib.evaluate(z_hit_m=float(target_xyz[2]), t_go_s=event_time_s - 2.0)
        self._target_xyz_w = (
            float(target_xyz[0]) + xi["dx_hit_m"],
            float(target_xyz[1]),
            float(target_xyz[2]) + xi["dz_hit_m"],
        )
        self._predicted_ev_t = float(event_time_s) + xi["dt_swing_s"]
        plan = solve_safe_overhead_strike(self._target_xyz_w)
        return plan.to_dict()

    def _regime_weights(self, dz_m: float, dy_m: float, ev_t: float) -> tuple[float, float, float]:
        w_hz = float(np.clip((dz_m - self.dz_gate_lo) / max(self.dz_gate_span, 1e-4), 0.0, 1.0)) if self.actor_hz is not None else 0.0
        w_ext = float(np.clip((dz_m - self.dz_ext_lo) / max(self.dz_ext_span, 1e-4), 0.0, 1.0)) if self.actor_ext is not None else 0.0
        if self.actor_lf is not None:
            w_left = float(np.clip((dy_m - self.dy_lf_lo) / max(self.dy_lf_span, 1e-4), 0.0, 1.0))
            w_fast = float(np.clip((self.fast_lf_hi - ev_t) / max(self.fast_lf_span, 1e-4), 0.0, 1.0))
            w_lf = max(w_left, w_fast)
        else:
            w_lf = 0.0
        return w_hz, w_ext, w_lf

    def infer_raw_action(
        self,
        obs_794: np.ndarray,
        *,
        recovery_gate_val: float = 0.0,
        release_time_s: float = 0.0,
        target_offset_world: tuple[float, float, float] = (0.0, 0.0, 0.0),
        event_time_s: float = 2.75,
    ) -> np.ndarray:
        """Exact deterministic 4-regime Step 28/29 actor forward pass returning raw `a_18 in [-1, 1]`."""
        import torch

        obs_t = torch.as_tensor(np.asarray(obs_794, dtype=np.float32).reshape(1, OBSERVATION_SIZE), device=self.device)
        rg_t = torch.tensor([[float(recovery_gate_val)]], dtype=torch.float32, device=self.device)
        rt_t = torch.tensor([float(release_time_s)], dtype=torch.float32, device=self.device)
        w_hz, w_ext, w_lf = self._regime_weights(float(target_offset_world[2]), float(target_offset_world[1]), float(event_time_s))

        with torch.inference_mode():
            loc = self.actor_nom._gated_distribution(obs_t, rg_t, release_time=rt_t).loc
            if self.actor_lf is not None and w_lf > 0.0:
                loc_lf = self.actor_lf._gated_distribution(obs_t, rg_t, release_time=rt_t).loc
                loc = (1.0 - w_lf) * loc + w_lf * loc_lf
            if self.actor_hz is not None and w_hz > 0.0:
                loc_hz = self.actor_hz._gated_distribution(obs_t, rg_t, release_time=rt_t).loc
                if self.actor_ext is not None and w_ext > 0.0:
                    loc_ext = self.actor_ext._gated_distribution(obs_t, rg_t, release_time=rt_t).loc
                    loc_hz = (1.0 - w_ext) * loc_hz + w_ext * loc_ext
                loc = (1.0 - w_hz) * loc + w_hz * loc_hz
            a_raw = loc.clamp(-1.0, 1.0)[0].detach().cpu().numpy().astype(np.float64)
        return a_raw

    def phase_at_time(self, sim_t: float) -> tuple[str, str]:
        if sim_t < self.t_crouch0_s:
            return "STEP28_READY", "Track-A：Step28 站立预备"
        if sim_t < self.t_takeoff_s:
            return "STEP28_TAKEOFF", "Track-A：Step28 起跳推进"
        if not self._recovery_latched and sim_t < self.t_rec_s:
            return "STEP28_APPROACH_SWING", "Track-A：Step28 腾空接近挥拍"
        return "STEP28_LAND_RECOVERY", "Track-A：Step28 着陆恢复"

    def step_hardware_packet(
        self,
        tick: int,
        sim_t: float,
        obs_1x794: Any,
        *,
        prev_target_q_18: np.ndarray | None = None,
        tau_est_12: np.ndarray | list[float] | None = None,
        target_offset_world: tuple[float, float, float] | None = None,
    ) -> tuple[RealRobotCommandPacket, np.ndarray]:
        if hasattr(obs_1x794, "detach"):
            obs_np = obs_1x794.detach().cpu().numpy().reshape(OBSERVATION_SIZE)
        else:
            obs_np = np.asarray(obs_1x794, dtype=np.float32).reshape(OBSERVATION_SIZE)

        if tau_est_12 is not None:
            self.bms_guard.update(tau_est_12)

        if (not self._recovery_latched) and (sim_t >= self.t_rec_s or float(obs_np[773]) > 0.5 or float(obs_np[774]) > 0.5):
            self._recovery_latched = True
            self._release_time_s = float(sim_t)

        dz_off = (
            target_offset_world
            if target_offset_world is not None
            else (
                self._target_xyz_w[0] - DEFAULT_INTERCEPT_TARGET_XYZ[0],
                self._target_xyz_w[1] - DEFAULT_INTERCEPT_TARGET_XYZ[1],
                self._target_xyz_w[2] - DEFAULT_INTERCEPT_TARGET_XYZ[2],
            )
        )
        a_raw = self.infer_raw_action(
            obs_np,
            recovery_gate_val=(1.0 if self._recovery_latched else 0.0),
            release_time_s=self._release_time_s,
            target_offset_world=dz_off,
            event_time_s=self._predicted_ev_t,
        )
        self._last_a_raw = a_raw.copy()

        # Decode bounded residual around neutral pose + low-dim wrist trim
        q_target = self._default_q18 + a_raw * self._residual_scale_18
        xi = self.calib.evaluate(z_hit_m=self._target_xyz_w[2], t_go_s=max(0.0, self._predicted_ev_t - sim_t))
        if self.t_takeoff_s - 0.15 <= sim_t <= self.t_rec_s + 0.05:
            q_target[16] += math.radians(xi["dtheta_pitch_deg"])
            q_target[17] += math.radians(xi["dtheta_yaw_deg"])

        q_target = np.clip(q_target, self._limits_18[:, 0] + 0.04, self._limits_18[:, 1] - 0.04)
        self.obs_packer.record_action(a_raw, q_cmd_clipped_18=q_target)
        self._last_q_cmd = q_target.copy()

        # BMS-safe PD gain schedule matching Step 28 contract
        h_bms = self.bms_guard.headroom()
        kp_val = float(self.cfg.leg_kp)
        kd_val = float(self.cfg.leg_kd)
        if self.t_crouch0_s + 0.24 <= sim_t <= self.t_takeoff_s:
            kp_val = float(self.cfg.leg_kp) + h_bms * (float(self.cfg.push_kp) - float(self.cfg.leg_kp))
            kd_val = float(self.cfg.push_kd)
        elif self._recovery_latched:
            dt_rel = max(0.0, sim_t - self._release_time_s)
            u_set = _smoothstep((dt_rel - 0.48) / 0.25)
            kd_val = float(self.cfg.leg_kd) + u_set * (float(self.cfg.settle_kd) - float(self.cfg.leg_kd))

        self._last_kp_12 = np.full(12, kp_val, dtype=np.float64)
        self._last_kd_12 = np.full(12, kd_val, dtype=np.float64)
        phase_en, _ = self.phase_at_time(sim_t)
        pkt = build_hardware_packet(
            tick=tick,
            time_s=sim_t,
            target_q_18=q_target,
            joint_limits_18x2=self._limits_18,
            prev_target_q_18=prev_target_q_18,
            phase_name=phase_en,
            recovery_gate_active=self._recovery_latched,
            arm_max_slew_rad_s=float(self.cfg.arm_max_speed_rad_s),
        )
        pkt.go2_kp = [float(x) for x in quad_legs_to_go2_sdk(self._last_kp_12)]
        pkt.go2_kd = [float(x) for x in quad_legs_to_go2_sdk(self._last_kd_12)]
        pkt.go2_tau_ff_nm = [0.0] * 12
        return pkt, q_target

    @property
    def last_raw_action_18(self) -> np.ndarray:
        return self._last_a_raw.copy()


def _elu_np(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0))).astype(np.float32, copy=False)


def _mlp_elu_np(x: np.ndarray, layers: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    h = x.astype(np.float32, copy=False)
    last = len(layers) - 1
    for i, (w, b) in enumerate(layers):
        h = h @ w.T + b
        if i < last:
            h = _elu_np(h)
    return h


class _SingleRegimeTrackANumpyActor:
    """Bit-accurate pure-NumPy replica of `ResidualPPOInitializedActor._gated_distribution`."""

    def __init__(self, weights: dict[str, np.ndarray], prefix: str, meta: dict[str, Any]):
        p = f"{prefix}__"
        self.mean = weights[f"{p}norm_mean"].astype(np.float32).reshape(1, OBSERVATION_SIZE)
        self.std = weights[f"{p}norm_std"].astype(np.float32).reshape(1, OBSERVATION_SIZE)
        self.norm_eps = float(meta.get("normalizer_eps", 0.01))
        self.inv_std = (1.0 / (self.std + self.norm_eps)).astype(np.float32)

        self.base = [
            (weights[f"{p}base_0_w"].astype(np.float32), weights[f"{p}base_0_b"].astype(np.float32)),
            (weights[f"{p}base_2_w"].astype(np.float32), weights[f"{p}base_2_b"].astype(np.float32)),
            (weights[f"{p}base_4_w"].astype(np.float32), weights[f"{p}base_4_b"].astype(np.float32)),
            (weights[f"{p}base_6_w"].astype(np.float32), weights[f"{p}base_6_b"].astype(np.float32)),
        ]
        self.recovery = [
            (weights[f"{p}recovery_0_w"].astype(np.float32), weights[f"{p}recovery_0_b"].astype(np.float32)),
            (weights[f"{p}recovery_2_w"].astype(np.float32), weights[f"{p}recovery_2_b"].astype(np.float32)),
            (weights[f"{p}recovery_4_w"].astype(np.float32), weights[f"{p}recovery_4_b"].astype(np.float32)),
        ]
        self.approach = [
            (weights[f"{p}approach_0_w"].astype(np.float32), weights[f"{p}approach_0_b"].astype(np.float32)),
            (weights[f"{p}approach_2_w"].astype(np.float32), weights[f"{p}approach_2_b"].astype(np.float32)),
            (weights[f"{p}approach_4_w"].astype(np.float32), weights[f"{p}approach_4_b"].astype(np.float32)),
        ]
        if f"{p}relref_0_w" in weights:
            self.release_arm_ref: list[tuple[np.ndarray, np.ndarray]] | None = [
                (weights[f"{p}relref_0_w"].astype(np.float32), weights[f"{p}relref_0_b"].astype(np.float32)),
                (weights[f"{p}relref_2_w"].astype(np.float32), weights[f"{p}relref_2_b"].astype(np.float32)),
                (weights[f"{p}relref_4_w"].astype(np.float32), weights[f"{p}relref_4_b"].astype(np.float32)),
            ]
        else:
            self.release_arm_ref = None

        self.recovery_scale = float(meta.get("recovery_scale", 1.0))
        self.approach_scale = float(meta.get("approach_scale", 1.0))
        self.core_distance_m = float(meta.get("core_distance_m", 0.2))
        self.decay_length_m = float(meta.get("decay_length_m", 0.9))
        self.history_frames = int(meta.get("history_frames", 6))
        prep = meta.get("arm_preparation_seconds", None)
        self.preparation_seconds = None if (prep is None or float(prep) <= 0.0) else float(prep)

    def _public_aerial_gate(self, raw: np.ndarray) -> np.ndarray:
        history = raw[:, :759].reshape(-1, 11, 69)[:, : self.history_frames]
        valid = np.clip(history[:, :, 68], 0.0, 1.0)
        supported = np.clip(np.max(history[:, :, 57:61], axis=2), 0.0, 1.0)
        aerial = np.sum((1.0 - supported) * valid, axis=1, keepdims=True) / np.maximum(
            np.sum(valid, axis=1, keepdims=True), 1.0
        )
        distance = np.linalg.norm(raw[:, 61:64] - raw[:, 45:48], axis=1, keepdims=True)
        separation = np.maximum((distance - self.core_distance_m) / self.decay_length_m, 0.0)
        proximity = np.exp(-(separation * separation))
        return (aerial * proximity * np.clip(raw[:, 67:68], 0.0, 1.0)).astype(np.float32)

    def _approach_action_gate(self, raw: np.ndarray) -> np.ndarray:
        legacy = self._public_aerial_gate(raw)
        if self.preparation_seconds is None:
            return legacy
        displacement = raw[:, 61:64] - raw[:, 45:48]
        relative = raw[:, 64:67] - raw[:, 51:54]
        closing = -np.sum(displacement * relative, axis=-1, keepdims=True)
        rel_sq = np.maximum(np.sum(relative * relative, axis=-1, keepdims=True), 1e-6)
        closest_time = closing / rel_sq
        closest = displacement + np.clip(closest_time, 0.0, self.preparation_seconds) * relative
        ramp = np.clip((self.preparation_seconds - closest_time) / 0.05, 0.0, 1.0)
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        closest_norm = np.linalg.norm(closest, axis=-1, keepdims=True)
        proximity = np.exp(-((closest_norm / 0.6) ** 2))
        post_hit = (raw[:, 773:774] > 0.5) | (raw[:, 774:775] > 0.5)
        early = (
            ramp
            * proximity
            * (closing > 0.0).astype(np.float32)
            * np.clip(raw[:, 67:68], 0.0, 1.0)
            * (~post_hit).astype(np.float32)
        ).astype(np.float32)
        leg_g = np.broadcast_to(legacy, (raw.shape[0], 12))
        arm_g = np.broadcast_to(np.maximum(legacy, early), (raw.shape[0], 6))
        return np.concatenate((leg_g, arm_g), axis=-1)

    def forward_loc(
        self,
        obs_2d: np.ndarray,
        recovery_gate_val: float,
        release_time_s: float,
        *,
        obs_z_clip: float | None = None,
    ) -> np.ndarray:
        raw = np.asarray(obs_2d, dtype=np.float32).reshape(-1, OBSERVATION_SIZE)
        norm = (raw - self.mean) / (self.std + np.float32(self.norm_eps))
        if obs_z_clip is not None:
            z_lim = np.float32(obs_z_clip)
            norm = np.clip(norm, -z_lim, z_lim)
        rec = _mlp_elu_np(norm, self.recovery)
        if self.release_arm_ref is not None:
            ready = (raw[:, 775:776] - float(release_time_s)) >= 0.04
            ref_arm = _mlp_elu_np(norm, self.release_arm_ref)[:, 12:]
            rec = np.concatenate((rec[:, :12], np.where(ready, rec[:, 12:], ref_arm)), axis=-1)
        base_out = _mlp_elu_np(norm, self.base)
        app_out = _mlp_elu_np(norm, self.approach)
        app_gate = self._approach_action_gate(raw)
        mean = (
            base_out
            + np.float32(recovery_gate_val) * rec * np.float32(self.recovery_scale)
            + app_gate * app_out * np.float32(self.approach_scale)
        )
        return mean


class FourRegimeTrackANumpyModel:
    """Zero-PyTorch 4-regime (`nom`, `lf`, `hz`, `ext`) online 794D->18D RL actor loader."""

    def __init__(self, npz_path: Path):
        self.npz_path = Path(npz_path).resolve()
        if not self.npz_path.is_file():
            raise FileNotFoundError(f"Track-A NumPy policy not found: {self.npz_path}")
        self.sha256 = _sha256_file(self.npz_path)
        with np.load(self.npz_path, allow_pickle=False) as zf:
            weights = {k: zf[k] for k in zf.files if k != "meta_json"}
            self.meta: dict[str, Any] = json.loads(str(zf["meta_json"].item()))

        self.actor_nom = _SingleRegimeTrackANumpyActor(weights, "nom", self.meta)
        self.actor_lf = _SingleRegimeTrackANumpyActor(weights, "lf", self.meta) if "lf__norm_mean" in weights else None
        self.actor_hz = _SingleRegimeTrackANumpyActor(weights, "hz", self.meta) if "hz__norm_mean" in weights else None
        self.actor_ext = _SingleRegimeTrackANumpyActor(weights, "ext", self.meta) if "ext__norm_mean" in weights else None

        self.dz_gate_lo = float(self.meta.get("dz_gate_lo", -0.008))
        self.dz_gate_span = float(self.meta.get("dz_gate_span", 0.014))
        self.dz_ext_lo = float(self.meta.get("dz_ext_lo", 0.014))
        self.dz_ext_span = float(self.meta.get("dz_ext_span", 0.014))
        self.dy_lf_lo = float(self.meta.get("dy_lf_lo", 0.068))
        self.dy_lf_span = float(self.meta.get("dy_lf_span", 0.022))
        self.fast_lf_hi = float(self.meta.get("fast_lf_hi", 2.715))
        self.fast_lf_span = float(self.meta.get("fast_lf_span", 0.035))
        scales = self.meta.get("residual_joint_scale_rad", [0.40] * 18)
        self.residual_scale_18 = np.asarray(scales, dtype=np.float64).reshape(18)

    def regime_weights(self, dz_m: float, dy_m: float, ev_t: float) -> tuple[float, float, float]:
        w_hz = float(np.clip((dz_m - self.dz_gate_lo) / max(self.dz_gate_span, 1e-4), 0.0, 1.0)) if self.actor_hz is not None else 0.0
        w_ext = float(np.clip((dz_m - self.dz_ext_lo) / max(self.dz_ext_span, 1e-4), 0.0, 1.0)) if self.actor_ext is not None else 0.0
        if self.actor_lf is not None:
            w_left = float(np.clip((dy_m - self.dy_lf_lo) / max(self.dy_lf_span, 1e-4), 0.0, 1.0))
            w_fast = float(np.clip((self.fast_lf_hi - ev_t) / max(self.fast_lf_span, 1e-4), 0.0, 1.0))
            w_lf = max(w_left, w_fast)
        else:
            w_lf = 0.0
        return w_hz, w_ext, w_lf

    def infer_raw_action(
        self,
        obs_794: np.ndarray,
        *,
        recovery_gate_val: float = 0.0,
        release_time_s: float = 0.0,
        target_offset_world: tuple[float, float, float] = (0.0, 0.0, 0.0),
        event_time_s: float = 2.75,
        obs_z_clip: float | None = None,
    ) -> np.ndarray:
        obs_2d = np.asarray(obs_794, dtype=np.float32).reshape(1, OBSERVATION_SIZE)
        w_hz, w_ext, w_lf = self.regime_weights(
            float(target_offset_world[2]), float(target_offset_world[1]), float(event_time_s)
        )
        loc = self.actor_nom.forward_loc(obs_2d, recovery_gate_val, release_time_s, obs_z_clip=obs_z_clip)
        if self.actor_lf is not None and w_lf > 0.0:
            loc_lf = self.actor_lf.forward_loc(obs_2d, recovery_gate_val, release_time_s, obs_z_clip=obs_z_clip)
            loc = (1.0 - w_lf) * loc + w_lf * loc_lf
        if self.actor_hz is not None and w_hz > 0.0:
            loc_hz = self.actor_hz.forward_loc(obs_2d, recovery_gate_val, release_time_s, obs_z_clip=obs_z_clip)
            if self.actor_ext is not None and w_ext > 0.0:
                loc_ext = self.actor_ext.forward_loc(obs_2d, recovery_gate_val, release_time_s, obs_z_clip=obs_z_clip)
                loc_hz = (1.0 - w_ext) * loc_hz + w_ext * loc_ext
            loc = (1.0 - w_hz) * loc + w_hz * loc_hz
        return np.clip(loc[0], -1.0, 1.0).astype(np.float64)


DEFAULT_TRACK_A_NUMPY_WEIGHTS = Path(__file__).resolve().parent / "weights" / "sim2real_arena_rl_smash_v1.npz"


class TrackANumpyDeployController:
    """Zero-PyTorch 100 Hz Online Sim2Real RL Jump-Smash Controller (`--track track_a_numpy`).

    Combines:
      1. The Dec-25 real-robot-verified 21.47 kg Go2 + PiPER Tri-Band jump-smash base
         (`RouteB1CalibratedController`, proven +28.9..+31.1 cm upright jump & zero-stall
         oblique vectoring on the real robot), AND
      2. The hardware-calibrated Sim2Real-finetuned 4-regime 794D->18D online Neural RL Actor
         (`FourRegimeTrackANumpyModel`, < 0.6 ms/tick in pure NumPy) reading live 120 Hz mocap
         Go2 pose + shuttlecock trajectory + Butterworth PiPER velocity + IMU + foot forces to
         output closed-loop aerial approach, wrist/arm strike, and landing-recovery residuals!

    `rl_residual_scale` provides a safe hardware commissioning knob (`0.0` = pure verified base,
    `0.5` = recommended first live test, `1.0` = full Sim2Real RL authority).
    """

    track_name: str = "track_a_numpy_online_rl"
    accepts_foot_force_4: bool = True
    accepts_mocap_state: bool = True

    def __init__(
        self,
        policy_npz: Path | None = None,
        *,
        base_stage_name: str = "stage10a_adv_highz_smash",
        piper_lead_s: float = 0.04,
        piper_high_follow: bool = True,
        rl_residual_scale: float = 0.50,
        rl_leg_scale: float | None = None,
        rl_arm_scale: float | None = None,
        obs_z_clip: float | None = 4.5,
        calib: LowDimRealCalibConfig | None = None,
        obs_packer_cfg: ObsPackerConfig | None = None,
        start_from_ready_arm: bool = False,
    ):
        self.policy_npz = Path(policy_npz or DEFAULT_TRACK_A_NUMPY_WEIGHTS).resolve()
        self.model = FourRegimeTrackANumpyModel(self.policy_npz)
        self.base_ctrl = RouteB1CalibratedController(
            base_stage_name,
            piper_lead_s=float(piper_lead_s),
            piper_high_follow=bool(piper_high_follow),
            calib=calib,
            start_from_ready_arm=start_from_ready_arm,
        )
        self.stage = self.base_ctrl.stage
        self.bms_guard = self.base_ctrl.bms_guard
        self.t_crouch0_s = self.base_ctrl.t_crouch0_s
        self.t_takeoff_s = self.base_ctrl.t_takeoff_s
        self.t_rec_s = self.base_ctrl.t_rec_s
        self._np_arm_lo = self.base_ctrl._np_arm_lo
        self._np_arm_hi = self.base_ctrl._np_arm_hi
        self._limits_18 = DEFAULT_QUAD_LIMITS_18X2.copy()
        self._default_q18 = DEFAULT_QUAD_Q18_RAD.copy()

        base_sc = float(np.clip(rl_residual_scale, 0.0, 1.0))
        # Keep landing upright stability rock-solid (verified 0.8-1.7 deg post-landing tilt on real Go2)
        # by attenuating free-6DoF leg residuals while giving full authority to 3D aerial arm/pitch whip!
        self.rl_leg_scale = float(np.clip(min(base_sc * 0.35, 0.20) if rl_leg_scale is None else rl_leg_scale, 0.0, 1.0))
        self.rl_arm_scale = float(np.clip(base_sc if rl_arm_scale is None else rl_arm_scale, 0.0, 1.0))
        self.obs_z_clip: float | None = None if obs_z_clip is None else float(obs_z_clip)
        # Bound per-joint RL residual authority safely around the real-verified base trajectory
        self._max_leg_res_rad = 0.10
        self._max_arm_res_rad = 0.30

        eff_obs_cfg = (
            ObsPackerConfig(
                foot_force_on_n=24.0,
                foot_force_off_n=16.0,
                airborne_confirm_s=0.05,
                warm_fill_history_on_first_pack=True,
            )
            if obs_packer_cfg is None
            else obs_packer_cfg
        )
        self.obs_packer = Sim2RealObsPacker794(self._default_q18, cfg=eff_obs_cfg)
        self._nm_obs = self.model.actor_nom.mean[0].astype(np.float32).copy()
        q_train_arm = self._default_q18[12:] + self._nm_obs[21:27].astype(np.float64)
        _, _, _, self._j_v_train, _ = racket_fk_and_jacobian_body(
            q_train_arm,
            arm_origin_m=eff_obs_cfg.arm_origin_m(),
            calib=eff_obs_cfg.joint_calib,
        )
        # Reshape 11x69 indices once for fast (<0.02 ms) vectorized branch-aligned observation assembly
        self._nm_hist = self._nm_obs[:759].reshape(11, 69).copy()
        self._target_xyz_w: tuple[float, float, float] = DEFAULT_INTERCEPT_TARGET_XYZ
        self._predicted_ev_t: float = 2.75
        self._recovery_latched: bool = False
        self._release_time_s: float = 0.0
        self._last_a_raw: np.ndarray = np.zeros(18, dtype=np.float64)
        self._last_q_cmd: np.ndarray = self._default_q18.copy()
        self._last_kp_12: np.ndarray = np.full(12, float(self.stage.leg_kp), dtype=np.float64)
        self._last_kd_12: np.ndarray = np.full(12, float(self.stage.leg_kd), dtype=np.float64)

        self.provenance: dict[str, Any] = {
            **self.base_ctrl.provenance,
            "schema": "quadsmash-track-a-numpy-deploy-v1",
            "track": self.track_name,
            "policy_npz": str(self.policy_npz),
            "policy_npz_sha256": self.model.sha256,
            "policy_meta": {
                k: self.model.meta.get(k)
                for k in ("schema", "aero_length_m", "drag_k_per_m", "arm_preparation_seconds", "source_ckpt_sha256")
            },
            "rl_leg_scale": self.rl_leg_scale,
            "rl_arm_scale": self.rl_arm_scale,
            "obs_z_clip": self.obs_z_clip,
            "has_4regime": bool(
                self.model.actor_hz is not None
                and self.model.actor_ext is not None
                and self.model.actor_lf is not None
            ),
        }

    def reset(self) -> None:
        self.base_ctrl.reset()
        self.obs_packer.reset()
        self._recovery_latched = False
        self._release_time_s = 0.0
        self._last_a_raw = np.zeros(18, dtype=np.float64)
        self._last_q_cmd = self._default_q18.copy()

    def reset_integrators(self) -> None:
        self.base_ctrl.reset_integrators()
        self.obs_packer.reset(q_arm_init=self._last_q_cmd[12:])
        self._recovery_latched = False
        self._release_time_s = 0.0
        self._last_a_raw.fill(0.0)

    def sync_arm_cmd_rad(self, q_arm_6_rad: np.ndarray | list[float]) -> None:
        self.base_ctrl.sync_arm_cmd_rad(q_arm_6_rad)
        self._last_q_cmd[12:] = np.clip(np.asarray(q_arm_6_rad, dtype=np.float64).reshape(6), self._np_arm_lo, self._np_arm_hi)

    def apply_arm_targets_deg(self, arm_ready_deg, arm_peak_deg, arm_smash_deg) -> None:
        self.base_ctrl.apply_arm_targets_deg(arm_ready_deg, arm_peak_deg, arm_smash_deg)

    def set_oblique_target_fast(
        self,
        target_xyz: tuple[float, float, float],
        *,
        nominal_xy: tuple[float, float] = (0.50, 0.0),
        nominal_z: float = 1.56,
    ) -> dict[str, float]:
        self._target_xyz_w = tuple(float(x) for x in target_xyz)
        return self.base_ctrl.set_oblique_target_fast(
            self._target_xyz_w,
            nominal_xy=nominal_xy,
            nominal_z=nominal_z,
        )

    def apply_target_3d(
        self,
        target_xyz: tuple[float, float, float],
        *,
        update_oblique: bool = True,
        event_time_s: float = 2.75,
    ) -> dict[str, Any]:
        self._target_xyz_w = tuple(float(x) for x in target_xyz)
        self._predicted_ev_t = float(event_time_s)
        return self.base_ctrl.apply_target_3d(target_xyz, update_oblique=update_oblique)

    def apply_strike_plan_closed_loop(
        self,
        plan: Any,
        *,
        sim_t_now: float,
        t_rem_to_hit_s: float,
        q_meas_arm_rad: np.ndarray | list[float] | None = None,
    ) -> dict[str, float]:
        self._target_xyz_w = tuple(float(x) for x in plan.target_xyz_w)
        self._predicted_ev_t = 2.00 + max(0.0, float(sim_t_now) - float(self.t_crouch0_s)) + float(t_rem_to_hit_s)
        return self.base_ctrl.apply_strike_plan_closed_loop(
            plan,
            sim_t_now=sim_t_now,
            t_rem_to_hit_s=t_rem_to_hit_s,
            q_meas_arm_rad=q_meas_arm_rad,
        )

    def in_piper_high_follow_window(self, sim_t: float) -> bool:
        return self.base_ctrl.in_piper_high_follow_window(sim_t)

    def phase_at_time(self, sim_t: float) -> tuple[str, str]:
        en, zh = self.base_ctrl.phase_at_time(sim_t)
        return f"RL_{en}", f"在线RL+{zh}"

    def step_hardware_packet(
        self,
        tick: int,
        sim_t: float,
        obs_1x794: Any,
        *,
        prev_target_q_18: np.ndarray | None = None,
        tau_est_12: np.ndarray | list[float] | None = None,
        foot_force_4: np.ndarray | list[float] | None = None,
        mocap_state: dict[str, Any] | None = None,
        dt_s: float = CONTROL_DT_S,
    ) -> tuple[RealRobotCommandPacket, np.ndarray]:
        if hasattr(obs_1x794, "detach"):
            obs_raw = obs_1x794.detach().cpu().numpy().reshape(OBSERVATION_SIZE)
        else:
            obs_raw = np.asarray(obs_1x794, dtype=np.float32).reshape(OBSERVATION_SIZE)
        eff_dt = float(np.clip(dt_s, 0.002, 0.120))

        # 1. Step real-verified base trajectory (already handles BMS guard, oblique jump, 0xAD lead)
        pkt_base, q_base = self.base_ctrl.step_hardware_packet(
            tick,
            sim_t,
            obs_raw,
            prev_target_q_18=prev_target_q_18,
            tau_est_12=tau_est_12,
            foot_force_4=foot_force_4,
            dt_s=eff_dt,
        )

        # During pre-launch ARMED_WAIT (sim_t < t_crouch0_s), hold rock-solid calm base stance
        # without polluting obs_packer history/airborne latches or executing RL inference.
        if float(sim_t) < float(self.t_crouch0_s) - 1e-4:
            self._recovery_latched = False
            self._last_a_raw.fill(0.0)
            self._last_q_cmd = q_base.copy()
            return pkt_base, q_base

        # Reorder Go2 SDK foot_force [FR, FL, RR, RL] -> QuadSmash [FL, FR, RL, RR]
        ff_quad: np.ndarray | None = None
        if foot_force_4 is not None:
            ff_arr = np.asarray(foot_force_4, dtype=np.float64).reshape(-1)
            if ff_arr.size >= 4:
                ff_quad = np.array([ff_arr[1], ff_arr[0], ff_arr[3], ff_arr[2]], dtype=np.float64)
        # Prevent pre-takeoff crouch squat unweighting dips from falsely latching observed_airborne_seen!
        pre_takeoff_fc4 = np.ones(4, dtype=bool) if float(sim_t) < (float(self.t_takeoff_s) - 0.01) else None

        # 2. Assemble live 794D observation (upgraded with live 120 Hz mocap pose & shuttle when available)
        if mocap_state is not None:
            q_meas_18 = self._default_q18 + obs_raw[9:27].astype(np.float64)
            dq_leg_12 = obs_raw[27:39].astype(np.float64)
            gyro_b = obs_raw[3:6].astype(np.float64)
            gravity_b = obs_raw[6:9].astype(np.float64)
            # Map runner local sim_t onto Sim2Real jump clock (crouch starts at j_clock ~ 2.00 s)
            j_clock_s = 2.00 + max(0.0, float(sim_t) - float(self.t_crouch0_s))
            goal_pw_in = mocap_state.get("goal_pos_w")
            goal_pb_in = mocap_state.get("goal_pos_b")
            goal_pos_w_cmd = None if goal_pw_in is None else np.asarray(goal_pw_in, dtype=np.float64).reshape(3)
            goal_pos_b_cmd = None if goal_pb_in is None else np.asarray(goal_pb_in, dtype=np.float64).reshape(3)
            goal_nw_in = mocap_state.get("goal_normal_w")
            goal_norm_w_cmd = None if goal_nw_in is None else np.asarray(goal_nw_in, dtype=np.float64).reshape(3)
            goal_norm_b_cmd = (
                None
                if (goal_norm_w_cmd is not None and "goal_normal_b" not in mocap_state)
                else np.asarray(mocap_state.get("goal_normal_b", [0.935, 0.0, 0.108]), dtype=np.float64).reshape(3)
            )
            goal_rvel_cmd = np.asarray(
                mocap_state.get("goal_rel_vel_b", [-0.26, 0.0, -0.07]), dtype=np.float64
            ).reshape(3)
            obs_live = self.obs_packer.pack(
                tick=tick,
                elapsed_s=j_clock_s,
                q_quad_18=q_meas_18,
                dq_leg_12=dq_leg_12,
                gyro_b=gyro_b,
                gravity_b=gravity_b,
                root_quat_wxyz=mocap_state.get("root_quat_wxyz"),
                root_pos_w=mocap_state.get("root_pos_w"),
                root_lin_vel_w=mocap_state.get("root_lin_vel_w"),
                foot_force_quad_4=ff_quad,
                foot_contact_4=pre_takeoff_fc4,
                ball_pos_w=mocap_state.get("ball_pos_w"),
                ball_vel_w=mocap_state.get("ball_vel_w"),
                ball_present=bool(mocap_state.get("ball_present", False)),
                goal_t_go_s=mocap_state.get("goal_t_go_s"),
                goal_pos_w=goal_pos_w_cmd,
                goal_pos_b=goal_pos_b_cmd,
                goal_normal_w=goal_norm_w_cmd,
                goal_normal_b=goal_norm_b_cmd,
                goal_rel_vel_b=goal_rvel_cmd,
                goal_valid=bool(mocap_state.get("goal_valid", False)),
                dt_s=eff_dt,
                last_action_override=(self._nm_obs[776:794] + 0.25 * self._last_a_raw.astype(np.float32)),
            )
            leg_track_err = np.clip((q_meas_18[:12] - q_base[:12]).astype(np.float32), -0.35, 0.35)
            arm_track_err = np.clip((q_meas_18[12:] - q_base[12:]).astype(np.float32), -0.35, 0.35)
        else:
            obs_live = obs_raw
            leg_track_err = np.zeros(12, dtype=np.float32)
            arm_track_err = np.zeros(6, dtype=np.float32)

        # Latch recovery strictly AFTER impact window (t_takeoff + 0.28s..0.32s) so mid-air inertial
        # foot-force spikes before impact NEVER prematurely trigger landing arm-retraction!
        t_rec_rl_s = max(float(self.t_rec_s), float(self.t_takeoff_s) + 0.32)
        post_flight_contact = (float(sim_t) >= float(self.t_takeoff_s) + 0.27) and (
            float(obs_live[773]) > 0.5 or float(obs_live[774]) > 0.5
        )
        if (not self._recovery_latched) and (float(sim_t) >= t_rec_rl_s or post_flight_contact):
            self._recovery_latched = True
            self._release_time_s = float(obs_live[775])

        # 3. 100 Hz Pure-NumPy 4-Regime Online RL inference (< 0.8 ms) with kinematic-branch alignment:
        #    Step 28 RL was trained around USD reference joints (J1=-42 deg, J4=-49 deg, J6=-31 deg)
        #    holding the same physical overhead Cartesian tool_p_b=[-0.05, 0.05, 1.13]m. Aligning
        #    proprioceptive joint offsets around the actor manifold while preserving exact 3D physical
        #    racket FK + live 120 Hz shuttlecock vectors eliminates 10-sigma OOD saturation, and
        #    mapping the centered 4-regime task-space action through the calibrated planar Jacobian
        #    refines (J1, J2, J3, J5) 3D intercept without rotating the blade edge-on!
        obs_actor = self._nm_obs.copy()
        live_hist = obs_live[:759].reshape(11, 69)
        act_hist = self._nm_hist.copy()
        act_hist[:, 0:9] = live_hist[:, 0:9]
        act_hist[:, 9:21] = self._nm_hist[:, 9:21] + leg_track_err[None, :]
        act_hist[:, 21:27] = self._nm_hist[:, 21:27] + arm_track_err[None, :]
        act_hist[:, 45:69] = live_hist[:, 45:69]
        obs_actor[:759] = act_hist.reshape(-1)
        obs_actor[759:776] = obs_live[759:776]
        obs_actor[776:794] = self._nm_obs[776:794] + 0.25 * self._last_a_raw.astype(np.float32)

        obs_ref = obs_actor.copy()
        ref_hist = act_hist.copy()
        ref_hist[:, 61:67] = self._nm_hist[:, 61:67]
        obs_ref[:759] = ref_hist.reshape(-1)
        obs_ref[759:770] = self._nm_obs[759:770]

        dz_off = (
            self._target_xyz_w[0] - DEFAULT_INTERCEPT_TARGET_XYZ[0],
            self._target_xyz_w[1] - DEFAULT_INTERCEPT_TARGET_XYZ[1],
            self._target_xyz_w[2] - DEFAULT_INTERCEPT_TARGET_XYZ[2],
        )
        eff_z_clip = 3.5 if self.obs_z_clip is None else min(float(self.obs_z_clip), 3.5)
        rec_gate = 1.0 if self._recovery_latched else 0.0
        obs_pair = np.stack((obs_actor, obs_ref), axis=0)
        nom_pair = self.model.actor_nom.forward_loc(
            obs_pair, rec_gate, self._release_time_s, obs_z_clip=eff_z_clip
        )
        loc_live = nom_pair[0:1]
        w_hz, w_ext, w_lf = self.model.regime_weights(
            float(dz_off[2]), float(dz_off[1]), float(self._predicted_ev_t)
        )
        if self.model.actor_lf is not None and w_lf > 0.0:
            loc_lf = self.model.actor_lf.forward_loc(
                obs_pair[0:1], rec_gate, self._release_time_s, obs_z_clip=eff_z_clip
            )
            loc_live = (1.0 - w_lf) * loc_live + w_lf * loc_lf
        if self.model.actor_hz is not None and w_hz > 0.0:
            loc_hz = self.model.actor_hz.forward_loc(
                obs_pair[0:1], rec_gate, self._release_time_s, obs_z_clip=eff_z_clip
            )
            if self.model.actor_ext is not None and w_ext > 0.0:
                loc_ext = self.model.actor_ext.forward_loc(
                    obs_pair[0:1], rec_gate, self._release_time_s, obs_z_clip=eff_z_clip
                )
                loc_hz = (1.0 - w_ext) * loc_hz + w_ext * loc_ext
            loc_live = (1.0 - w_hz) * loc_live + w_hz * loc_hz
        a_live = np.clip(loc_live[0], -1.0, 1.0).astype(np.float64)
        a_ref = np.clip(nom_pair[1], -1.0, 1.0).astype(np.float64)
        da_rl = np.clip(a_live - a_ref, -0.65, 0.65)
        self._last_a_raw = da_rl.copy()

        # 4. Smoothly blend bounded RL residual onto verified base during active jump/aerial/recovery
        #    (strictly 0.0 during pre-launch ARMED_WAIT so standing stays rock-solid quiet!)
        w_active = _smoothstep((float(sim_t) - float(self.t_crouch0_s)) / 0.12)
        if float(sim_t) > float(self.t_rec_s) + 1.20:
            # Smoothly taper RL residual back to 0 during post-landing quiet hold
            w_active *= 1.0 - _smoothstep((float(sim_t) - (float(self.t_rec_s) + 1.20)) / 0.35)

        d_leg = np.clip(
            da_rl[:12] * self.model.residual_scale_18[:12] * self.rl_leg_scale * w_active,
            -self._max_leg_res_rad,
            self._max_leg_res_rad,
        )
        w_air_arm = (
            _smoothstep((float(sim_t) - (float(self.t_takeoff_s) + 0.04)) / 0.08)
            * (1.0 - _smoothstep((float(sim_t) - (float(self.t_takeoff_s) + 0.28)) / 0.05))
        )
        dp_rl_b = (self._j_v_train @ (da_rl[12:] * self.model.residual_scale_18[12:])) * 0.16
        # Keep sagittal whip non-retarding so RL never steals 3.10 rad/s forward downswing budget
        dp_rl_b[0] = max(0.0, float(dp_rl_b[0]))
        dp_tot_b = self.rl_arm_scale * w_air_arm * dp_rl_b
        _, _, _, j_v_cur, _ = racket_fk_and_jacobian_body(
            q_base[12:],
            arm_origin_m=self.obs_packer.cfg.arm_origin_m(),
            calib=self.obs_packer.cfg.joint_calib,
        )
        is_6dof_base = abs(float(q_base[15])) > 0.02 or abs(float(q_base[17])) > 0.02
        if is_6dof_base:
            dq6 = j_v_cur.T @ np.linalg.solve(j_v_cur @ j_v_cur.T + (0.18 ** 2) * np.eye(3), dp_tot_b)
            d_arm = np.clip(dq6, -0.75 * self._max_arm_res_rad, 0.75 * self._max_arm_res_rad)
        else:
            j_planar = j_v_cur[:, [0, 1, 2, 4]]
            dq4 = j_planar.T @ np.linalg.solve(j_planar @ j_planar.T + (0.16 ** 2) * np.eye(3), dp_tot_b)
            dq4[1] = max(0.0, float(dq4[1]))
            d_arm = np.zeros(6, dtype=np.float64)
            d_arm[[0, 1, 2, 4]] = np.clip(dq4, -self._max_arm_res_rad, self._max_arm_res_rad)
        q_target = q_base.copy()
        q_target[:12] = np.clip(
            q_base[:12] + d_leg,
            self._limits_18[:12, 0] + 0.04,
            self._limits_18[:12, 1] - 0.04,
        )
        raw_arm_target = np.clip(
            q_base[12:] + d_arm,
            self._np_arm_lo,
            self._np_arm_hi,
        )
        prev_arm = (
            np.asarray(prev_target_q_18, dtype=np.float64).reshape(18)[12:]
            if prev_target_q_18 is not None
            else self._last_q_cmd[12:]
        )
        arm_delta = raw_arm_target - prev_arm
        if is_6dof_base:
            v_lim_6 = PIPER_0XAD_WHIP_MAX_RAD_S * (1.0 if self.base_ctrl.piper_high_follow else 0.80)
            max_steps_6 = np.maximum(v_lim_6 * eff_dt, 1e-9)
            whip_idx = [0, 1, 2, 4]
            whip_ratio = float(np.max(np.abs(arm_delta[whip_idx]) / max_steps_6[whip_idx]))
            if whip_ratio > 1.0:
                arm_delta[whip_idx] = arm_delta[whip_idx] / whip_ratio
            arm_delta[[3, 5]] = np.clip(arm_delta[[3, 5]], -max_steps_6[[3, 5]], max_steps_6[[3, 5]])
        else:
            max_arm_step = float(self.stage.arm_max_speed_rad_s) * eff_dt
            pitch_max_abs = float(np.max(np.abs(arm_delta[[1, 2, 4]])))
            if pitch_max_abs > max_arm_step and pitch_max_abs > 1e-9:
                arm_delta[[1, 2, 4]] *= max_arm_step / pitch_max_abs
            arm_delta[[0, 3, 5]] = np.clip(arm_delta[[0, 3, 5]], -max_arm_step, max_arm_step)
        q_target[12:] = np.clip(
            prev_arm + arm_delta,
            self._np_arm_lo,
            self._np_arm_hi,
        )
        self.obs_packer.record_action(
            self._nm_obs[776:794] + 0.25 * da_rl.astype(np.float32),
            q_cmd_clipped_18=q_target,
        )
        self._last_q_cmd = q_target.copy()

        phase_en, _ = self.phase_at_time(sim_t)
        pkt = build_hardware_packet(
            tick=tick,
            time_s=sim_t,
            target_q_18=q_target,
            joint_limits_18x2=self._limits_18,
            prev_target_q_18=prev_target_q_18,
            phase_name=phase_en,
            recovery_gate_active=self._recovery_latched,
            dt_s=eff_dt,
            arm_max_slew_rad_s=max(
                float(self.stage.arm_max_speed_rad_s) + 0.5,
                float(PIPER_REAL_VEL_LIMIT_RAD_S.max()) + 0.2,
            ),
        )
        pkt.go2_kp = list(pkt_base.go2_kp)
        pkt.go2_kd = list(pkt_base.go2_kd)
        pkt.go2_tau_ff_nm = [0.0] * 12
        return pkt, q_target

    @property
    def last_raw_action_18(self) -> np.ndarray:
        return self._last_a_raw.copy()


class SoftReplayMdmDeployController:
    """Zero-PyTorch 100 Hz Soft-Replay + Transformer-MDM + Full-Gap DR Closed-Loop Smash Controller.

    Wraps the real-verified `RouteB1CalibratedController` (`v2` 6-DoF pronated IK + C1 Hermite)
    and layers the `< 0.10 ms/tick` pure-NumPy `SoftReplayMdmSmashPolicyNumpy` trained with:
      1. Physics-informed Transformer Motion Diffusion Model (MDM) synthetic shuttle trajectories;
      2. Annealed Soft-Replay physics-to-contact coupling (real stringbed + RK4 over-net physics);
      3. Full 6-gap Sim2Real DR (IMU self-drift, asymmetric mocap/CAN latency, Wi-Fi stalls,
         ceiling blind zones, Go2 jump/stance variability, and v2 calibration uncertainty).
    """

    track_name: str = "track_mdm_soft_replay"
    accepts_foot_force_4: bool = True
    accepts_mocap_state: bool = True

    def __init__(
        self,
        policy_npz: Path | None = None,
        *,
        base_stage_name: str = "stage10a_adv_highz_smash",
        piper_lead_s: float = 0.02,
        piper_high_follow: bool = True,
        rl_residual_scale: float = 1.0,
        calib: LowDimRealCalibConfig | None = None,
        start_from_ready_arm: bool = False,
    ):
        from .soft_replay_mdm_policy import (
            DEFAULT_SOFT_REPLAY_MDM_WEIGHTS,
            SoftReplayMdmSmashPolicyNumpy,
            build_soft_replay_obs_38,
        )

        self._build_obs_38 = build_soft_replay_obs_38
        self.policy_npz = Path(policy_npz or DEFAULT_SOFT_REPLAY_MDM_WEIGHTS).resolve()
        self.policy = (
            SoftReplayMdmSmashPolicyNumpy.from_npz(self.policy_npz)
            if self.policy_npz.is_file()
            else SoftReplayMdmSmashPolicyNumpy.zeros()
        )
        self.base_ctrl = RouteB1CalibratedController(
            base_stage_name,
            piper_lead_s=float(piper_lead_s),
            piper_high_follow=bool(piper_high_follow),
            calib=calib,
            start_from_ready_arm=start_from_ready_arm,
        )
        self.stage = self.base_ctrl.stage
        self.bms_guard = self.base_ctrl.bms_guard
        self.t_crouch0_s = self.base_ctrl.t_crouch0_s
        self.t_takeoff_s = self.base_ctrl.t_takeoff_s
        self.t_rec_s = self.base_ctrl.t_rec_s
        self._np_arm_lo = self.base_ctrl._np_arm_lo
        self._np_arm_hi = self.base_ctrl._np_arm_hi
        self._limits_18 = DEFAULT_QUAD_LIMITS_18X2.copy()
        self._default_q18 = DEFAULT_QUAD_Q18_RAD.copy()
        self.rl_residual_scale = float(np.clip(rl_residual_scale, 0.0, 1.0))
        self._target_xyz_w: tuple[float, float, float] = DEFAULT_INTERCEPT_TARGET_XYZ
        self._last_q_cmd: np.ndarray = self._default_q18.copy()
        self._last_act: dict[str, Any] = {
            "dq_arm_rad": np.zeros(6, dtype=np.float64),
            "dtarget_xyz_m": np.zeros(3, dtype=np.float64),
            "dt_lead_s": 0.0,
            "raw_10": np.zeros(10, dtype=np.float64),
        }
        self.provenance: dict[str, Any] = {
            **self.base_ctrl.provenance,
            "schema": "quadsmash-soft-replay-mdm-deploy-v1",
            "track": self.track_name,
            "policy_npz": str(self.policy_npz),
            "policy_npz_sha256": self.policy.sha256,
            "rl_residual_scale": self.rl_residual_scale,
        }

    def reset(self) -> None:
        self.base_ctrl.reset()
        self._last_q_cmd = self._default_q18.copy()
        self._last_act = {
            "dq_arm_rad": np.zeros(6, dtype=np.float64),
            "dtarget_xyz_m": np.zeros(3, dtype=np.float64),
            "dt_lead_s": 0.0,
            "raw_10": np.zeros(10, dtype=np.float64),
        }

    def reset_integrators(self) -> None:
        self.base_ctrl.reset_integrators()

    def sync_arm_cmd_rad(self, q_arm_6_rad: np.ndarray | list[float]) -> None:
        self.base_ctrl.sync_arm_cmd_rad(q_arm_6_rad)
        self._last_q_cmd[12:] = np.clip(
            np.asarray(q_arm_6_rad, dtype=np.float64).reshape(6), self._np_arm_lo, self._np_arm_hi
        )

    def apply_arm_targets_deg(self, arm_ready_deg, arm_peak_deg, arm_smash_deg) -> None:
        self.base_ctrl.apply_arm_targets_deg(arm_ready_deg, arm_peak_deg, arm_smash_deg)

    def set_oblique_target_fast(
        self,
        target_xyz: tuple[float, float, float],
        *,
        nominal_xy: tuple[float, float] = (0.42, 0.0),
        nominal_z: float = 1.48,
    ) -> dict[str, float]:
        self._target_xyz_w = tuple(float(x) for x in target_xyz)
        return self.base_ctrl.set_oblique_target_fast(self._target_xyz_w, nominal_xy=nominal_xy, nominal_z=nominal_z)

    def apply_target_3d(self, target_xyz: tuple[float, float, float], *, update_oblique: bool = True) -> dict[str, Any]:
        self._target_xyz_w = tuple(float(x) for x in target_xyz)
        return self.base_ctrl.apply_target_3d(target_xyz, update_oblique=update_oblique)

    def apply_strike_plan_closed_loop(
        self,
        plan: Any,
        *,
        sim_t_now: float,
        t_rem_to_hit_s: float,
        q_meas_arm_rad: np.ndarray | list[float] | None = None,
    ) -> dict[str, float]:
        self._target_xyz_w = tuple(float(x) for x in plan.target_xyz_w)
        t_rem_adj = max(0.050, float(t_rem_to_hit_s) + float(self._last_act.get("dt_lead_s", 0.0)))
        return self.base_ctrl.apply_strike_plan_closed_loop(
            plan,
            sim_t_now=sim_t_now,
            t_rem_to_hit_s=t_rem_adj,
            q_meas_arm_rad=q_meas_arm_rad,
        )

    def query_policy_correction(
        self,
        *,
        fused_6dof: dict[str, Any] | None,
        q_meas_arm_rad: np.ndarray,
        dq_meas_arm_rad: np.ndarray,
        pred_hit_xyz_loc: tuple[float, float, float] | np.ndarray,
        t_rem_to_hit_s: float,
        ball_blind_age_s: float,
        sim_t: float,
    ) -> dict[str, Any]:
        """Query the pure-NumPy Soft-Replay MDM policy (<0.10 ms) for target-lead, timing & arm residuals."""
        if self.rl_residual_scale <= 0.0:
            return self._last_act
        f = fused_6dof or {}
        pos = np.asarray(f.get("pos_loc", [0.0, 0.0, 0.285]), dtype=np.float64)
        vel = np.asarray(f.get("vel_loc", [0.0, 0.0, 0.0]), dtype=np.float64)
        rpy = (float(f.get("roll_deg", 0.0)), float(f.get("pitch_deg", 0.0)), float(f.get("yaw_deg", 0.0)))
        gyr = np.asarray(f.get("gyro_corr", [0.0, 0.0, 0.0]), dtype=np.float64)
        obs38 = self._build_obs_38(
            fused_pos_loc=pos,
            fused_vel_loc=vel,
            fused_rpy_deg=rpy,
            gyro_corr=gyr,
            mc_age_ms=float(f.get("mc_age_ms", 40.0)),
            mc_fresh=bool(f.get("mc_fresh", False)),
            q_arm_meas_rad=q_meas_arm_rad,
            dq_arm_meas_rad=dq_meas_arm_rad,
            q_arm_cmd_prev_rad=self._last_q_cmd[12:],
            pred_hit_xyz_loc=pred_hit_xyz_loc,
            t_rem_to_hit_s=float(t_rem_to_hit_s),
            ball_blind_age_s=float(ball_blind_age_s),
            sim_t=float(sim_t),
        )
        self._last_act = self.policy.act_decoded(obs38, residual_scale=self.rl_residual_scale)
        return self._last_act

    def in_piper_high_follow_window(self, sim_t: float) -> bool:
        return self.base_ctrl.in_piper_high_follow_window(sim_t)

    def phase_at_time(self, sim_t: float) -> tuple[str, str]:
        en, zh = self.base_ctrl.phase_at_time(sim_t)
        return f"MDM_SR_{en}", f"扩散SoftReplay+{zh}"

    def step_hardware_packet(
        self,
        tick: int,
        sim_t: float,
        obs_1x794: Any,
        *,
        prev_target_q_18: np.ndarray | None = None,
        tau_est_12: np.ndarray | list[float] | None = None,
        foot_force_4: np.ndarray | list[float] | None = None,
        mocap_state: dict[str, Any] | None = None,
        dt_s: float = CONTROL_DT_S,
    ) -> tuple[RealRobotCommandPacket, np.ndarray]:
        if hasattr(obs_1x794, "detach"):
            obs_raw = obs_1x794.detach().cpu().numpy().reshape(OBSERVATION_SIZE)
        else:
            obs_raw = np.asarray(obs_1x794, dtype=np.float32).reshape(OBSERVATION_SIZE)
        eff_dt = float(np.clip(dt_s, 0.002, 0.120))
        pkt_base, q_base = self.base_ctrl.step_hardware_packet(
            tick,
            sim_t,
            obs_raw,
            prev_target_q_18=prev_target_q_18,
            tau_est_12=tau_est_12,
            foot_force_4=foot_force_4,
            dt_s=eff_dt,
        )
        if float(sim_t) < float(self.t_crouch0_s) - 1e-4 or self.rl_residual_scale <= 0.0:
            self._last_q_cmd = q_base.copy()
            return pkt_base, q_base

        # Update closed-loop Soft-Replay MDM policy from live fused 6-DoF mocap + IMU + PiPER state
        q_meas_arm = self._default_q18[12:] + obs_raw[21:27].astype(np.float64)
        dq_meas_arm = obs_raw[39:45].astype(np.float64)
        mc = mocap_state or {}
        fused_in = mc.get("fused_6dof")
        if fused_in is None:
            fused_in = {
                "pos_loc": mc.get("root_pos_w", [0.0, 0.0, 0.285]),
                "vel_loc": mc.get("root_lin_vel_w", [0.0, 0.0, 0.0]),
                "roll_deg": 0.0,
                "pitch_deg": 0.0,
                "yaw_deg": 0.0,
                "gyro_corr": obs_raw[3:6].astype(np.float64),
                "mc_age_ms": 40.0,
                "mc_fresh": bool(mc.get("root_pos_w") is not None),
            }
        act = self.query_policy_correction(
            fused_6dof=fused_in,
            q_meas_arm_rad=q_meas_arm,
            dq_meas_arm_rad=dq_meas_arm,
            pred_hit_xyz_loc=mc.get("goal_pos_w", self._target_xyz_w),
            t_rem_to_hit_s=float(mc.get("goal_t_go_s", max(0.0, 1.50 - float(sim_t)))),
            ball_blind_age_s=float(mc.get("ball_blind_age_s", 0.0)),
            sim_t=float(sim_t),
        )

        q_target = q_base.copy()
        t_ret0 = float(getattr(self.base_ctrl, "_cl_t_ret0", 1.59))
        prev_arm = (
            np.asarray(prev_target_q_18, dtype=np.float64).reshape(18)[12:]
            if prev_target_q_18 is not None
            else self._last_q_cmd[12:]
        )
        if 0.90 <= float(sim_t) < t_ret0:
            w_in = float(np.clip((float(sim_t) - 0.90) / 0.12, 0.0, 1.0))
            w_out = float(np.clip((t_ret0 - float(sim_t)) / 0.04, 0.0, 1.0))
            w_sw = w_in * w_out
            q_des_arm = np.clip(q_base[12:] + w_sw * act["dq_arm_rad"], self._np_arm_lo, self._np_arm_hi)
        else:
            q_des_arm = q_base[12:]
        v_lim_sr = (
            PIPER_0XAD_HIGHSPD_SYSID_RAD_S
            if (getattr(self.base_ctrl, "_cl_active", False) and self.base_ctrl.piper_high_follow)
            else np.minimum(PIPER_0XAD_WHIP_MAX_RAD_S, 3.10)
        )
        max_step = v_lim_sr * eff_dt
        q_target[12:] = np.clip(
            prev_arm + np.clip(q_des_arm - prev_arm, -max_step, max_step),
            self._np_arm_lo,
            self._np_arm_hi,
        )

        self._last_q_cmd = q_target.copy()
        phase_en, _ = self.phase_at_time(sim_t)
        pkt = build_hardware_packet(
            tick=tick,
            time_s=sim_t,
            target_q_18=q_target,
            joint_limits_18x2=self._limits_18,
            prev_target_q_18=prev_target_q_18,
            phase_name=phase_en,
            recovery_gate_active=False,
            dt_s=eff_dt,
            arm_max_slew_rad_s=max(
                float(self.stage.arm_max_speed_rad_s) + 0.5,
                float(PIPER_REAL_VEL_LIMIT_RAD_S.max()) + 0.2,
            ),
        )
        pkt.go2_kp = list(pkt_base.go2_kp)
        pkt.go2_kd = list(pkt_base.go2_kd)
        pkt.go2_tau_ff_nm = [0.0] * 12
        return pkt, q_target
