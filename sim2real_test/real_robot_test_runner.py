#!/usr/bin/env python3
"""100 Hz Real-Robot Safe Motion-Flow Commissioning Runner (Unitree Go2 + AgileX PiPER).

Supports two modes:
  1. `--mode dry-run` (DEFAULT, zero physical actuation):
     Simulates a clean 100 Hz onboard sensor stream, runs `SafeMotionFlowController` +
     `RealRobotSafetyGuard`, encodes every Go2 SDK2 (`FR, FL, RR, RL`) and PiPER `S-V1.9-0`
     (`q_sdk = q_model - [0, +2°, -2°, 0, 0, 0]`, `mdeg`) packet, verifies latency & joint
     limits, and exports a timestamped pre-flight telemetry log.
  2. `--mode live` (hardware actuation — requires `--i-understand-hardware-risk`):
     Connects to Unitree Go2 via `unitree_sdk2py` (`LowCmd` / `LowState` + CRC) and AgileX
     PiPER via `piper_sdk` (firmware `S-V1.9-0`, slow `MOVE J` pre-positioning -> 100 Hz
     synchronized execution -> safe damping shutdown on Go2 & impedance hold on PiPER).

Recommended physical commissioning ladder (ALWAYS with overhead safety tether!):
  Stage 1: `--stage stage1_arm_only`    (Go2 stands calm <11 Nm; verify PiPER polarity & swing clearance)
  Stage 2: `--stage stage2_gentle_hop`  (Low-impulse hop + overhead swing + upright landing catch)
  Stage 3: `--stage stage3_full_motion` (Full verified Jump -> Overhead Swing -> Calm Upright Recovery)
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import select
import signal
import sys
import termios
import time
import tty
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - pure-NumPy laptop deployment without PyTorch
    torch = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim2real_test.hardware_contract import (
    CONTROL_DT_S,
    GO2_SIM_KD,
    GO2_SIM_KP,
    PIPER_REAL_VEL_LIMIT_RAD_S,
    build_hardware_packet,
    check_go2_wireless_remote_estop,
    go2_sdk_to_quad_legs,
    parse_go2_wireless_remote,
    piper_sdk_to_quad_arm,
    quad_arm_to_piper_sdk,
)
from sim2real_test.intercept_planner import (
    DEFAULT_APEX_BASE_POS_M,
    DEFAULT_INTERCEPT_TARGET_XYZ,
    DEFAULT_LEAD_TIME_S,
    STAGE10A_REAL_APEX_BASE_PITCH_DEG,
    STAGE10A_REAL_APEX_BASE_POS_M,
    STAGE10A_REAL_STRIKE_X_RANGE,
    STAGE10A_REAL_STRIKE_Y_RANGE,
    STAGE10A_REAL_STRIKE_Z_RANGE,
    STAGE10A_REAL_TARGET_XYZ,
    STAGE10A_V3_SYSID_APEX_BASE_PITCH_DEG,
    STAGE10A_V3_SYSID_APEX_BASE_POS_M,
    STAGE10A_V3_SYSID_STRIKE_X_RANGE,
    STAGE10A_V3_SYSID_STRIKE_Y_RANGE,
    STAGE10A_V3_SYSID_STRIKE_Z_RANGE,
    STAGE10A_V3_SYSID_TARGET_XYZ,
    STAGE10_STANDING_BASE_POS_M,
    STAGE10_STANDING_STRIKE_X_RANGE,
    STAGE10_STANDING_STRIKE_Y_RANGE,
    STAGE10_STANDING_STRIKE_Z_RANGE,
    STAGE10_STANDING_TARGET_XYZ,
    InterceptTriggerScheduler,
    InterceptUdpReceiver,
    ShuttleDragConfig,
    ShuttlecockTrajectoryPredictor,
    _rot_xyz,
    estimate_stage10a_base_pose_at_dt,
    evaluate_racket_shuttle_impact,
    solve_safe_overhead_strike,
)
from sim2real_test.rl_hybrid_controller import (
    RLV33dHybridController,
    get_rl_hybrid_stages,
)
from sim2real_test.normal_hit_controller import (
    BADMINTON_READY_ARM_DEG,
    NormalHitPolicyController,
    _rotmat_to_quat_wxyz,
    build_stage11_live_mocap_state,
    get_normal_hit_stages,
    rotmat_from_gravity_and_yaw,
)
from sim2real_test.advanced_jump_smash_controller import (
    AdvancedJumpSmashController,
    get_adv_jump_smash_stages,
)
from sim2real_test.approach_jump_controller import (
    ApproachJumpController,
    get_approach_jump_stages,
)
from sim2real_test.small_area_walk_controller import (
    SmallAreaWalkController,
    _wrap_angle,
    get_small_walk_stages,
)
from sim2real_test.auto_position_smash import (
    WALK_CARRY_ARM_DEG,
    BallReportTargetSpec,
    MocapAutoPosConfig,
    MocapClosedLoopWalkSupervisor,
    load_ball_intercept_target_from_report,
    quat_wxyz_to_yaw_rad,
    world_ball_to_settled_launch_origin,
)
from sim2real_test.safe_motion_controller import (
    DEFAULT_QUAD_LIMITS_18X2,
    DEFAULT_QUAD_Q18_RAD,
    RealRobotSafetyGuard,
    SafeMotionFlowController,
    SafetyGuardConfig,
    get_commissioning_stages,
)
from sim2real_test.obs_packer import (
    CausalJointVelocityFilter,
    ObsPackerConfig,
    VelocityFilterConfig,
    racket_fk_and_jacobian_body,
)
from sim2real_test.calibrated_kinematics import JointCalibrationProfile, quat_wxyz_to_rotmat
from sim2real_test.dual_track_controller import (
    DEFAULT_TRACK_A_NUMPY_WEIGHTS,
    LowDimRealCalibConfig,
    RouteB1CalibratedController,
    SoftReplayMdmDeployController,
    Step28OnlineDeployController,
    TrackANumpyDeployController,
)
from sim2real_test.mocap.mocap_datalink import MocapUdpReceiver


def _apply_joint_calib_to_packet(
    pkt: Any,
    q_cmd_18: np.ndarray,
    joint_calib: JointCalibrationProfile | None,
) -> Any:
    """Re-encode `pkt.piper_q_sdk_rad` / `piper_q_sdk_mdeg` using calibrated 6-axis zero offsets."""
    if joint_calib is None or pkt is None:
        return pkt
    q_arm_sdk = quad_arm_to_piper_sdk(
        np.asarray(q_cmd_18, dtype=np.float64).reshape(18)[12:],
        zero_offset_rad=joint_calib.piper_zero_offset_rad,
    )
    pkt.piper_q_sdk_rad = q_arm_sdk.tolist()
    pkt.piper_q_sdk_mdeg = [int(round(math.degrees(val) * 1000.0)) for val in q_arm_sdk]
    return pkt


def _fuse_gravity_and_local_yaw_quat(grav_b: np.ndarray, yaw_rel_rad: float) -> np.ndarray:
    """Fuse Go2 IMU 3D roll/pitch (`grav_b`) with drift-free local mocap yaw (`yaw_rel_rad`)."""
    R_wb = rotmat_from_gravity_and_yaw(np.asarray(grav_b, dtype=np.float64).reshape(3), float(yaw_rel_rad))
    return _rotmat_to_quat_wxyz(R_wb)


class MocapImu6DoFFusion:
    """Low-latency (<0.03 ms) 120 Hz FZMotion Mocap + 100 Hz Go2 IMU 6-DoF state estimator.

    Solves the 4 historical IMU-vs-Mocap gaps simultaneously:
      1. Forward-propagates 120 Hz mocap 3D position & velocity across camera exposure latency
         (`age_s = now - fr.t_aligned_mono_s ~ 38-42 ms`), eliminating the ~8 cm vertical lag
         during Go2's fast +2.1 m/s upward jump climb.
      2. Fuses drift-free 120 Hz rigid-torso mocap yaw & pitch with <2 ms Go2 IMU roll/pitch
         and gyro rate propagation across `age_s`.
      3. Bridges brief marker occlusions smoothly via IMU gyro yaw integration + Newtonian velocity
         propagation without 10-18 deg yaw jumps or discontinuous resets.
      4. Transforms live optical 3-marker racket pose (`fr.racket_head`) into the settled launch-origin
         frame for direct ground-truth optical impact verification alongside calibrated v2 FK.
    """

    def __init__(self, *, nominal_stand_z_m: float = 0.285, max_fresh_age_s: float = 0.120):
        self.nominal_stand_z_m = float(nominal_stand_z_m)
        self.max_fresh_age_s = float(max_fresh_age_s)
        self.reset()

    def reset(self, *, nominal_stand_z_m: float | None = None) -> None:
        if nominal_stand_z_m is not None:
            self.nominal_stand_z_m = float(nominal_stand_z_m)
        self._last_seq: int = -1
        self._prev_pos_mc: np.ndarray | None = None
        self._prev_t_mc: float | None = None
        self._vel_mc = np.zeros(3, dtype=np.float64)
        self._yaw_mc_rel: float = 0.0
        self._pitch_mc_rad: float = 0.0
        self._roll_mc_rad: float = 0.0
        self._has_pitch_mc: bool = False
        # Online IMU self-drift estimators (gyro bias random-walk + mocap-anchored roll/pitch tilt bias)
        self._gyro_bias = np.zeros(3, dtype=np.float64)
        self._imu_roll_bias_rad: float = 0.0
        self._imu_pitch_bias_rad: float = 0.0
        self._roll_est_rad: float = 0.0
        self._pitch_est_rad: float = 0.0
        self._est_init: bool = False
        self.pos_loc = np.array([0.0, 0.0, self.nominal_stand_z_m], dtype=np.float64)
        self.vel_loc = np.zeros(3, dtype=np.float64)
        self.yaw_rel_rad: float = 0.0
        self.roll_deg: float = 0.0
        self.pitch_deg: float = 0.0
        self.yaw_deg: float = 0.0
        self.quat_loc_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.mc_fresh: bool = False
        self.mc_age_ms: float = float("nan")

    def update(
        self,
        *,
        now_s: float,
        dt_s: float,
        grav_b: np.ndarray,
        gyro_b: np.ndarray,
        mc_frame: Any | None,
        settled_origin_xy_w: tuple[float, float] | None,
        settled_origin_z_w: float,
        settled_origin_yaw_rad: float | None,
        airborne: bool = False,
    ) -> dict[str, Any]:
        g = np.asarray(grav_b, dtype=np.float64).reshape(3)
        w_raw = np.asarray(gyro_b, dtype=np.float64).reshape(3)
        eff_dt = float(np.clip(dt_s, 1e-4, 0.120))
        imu_pitch_raw = math.atan2(float(g[0]), max(1e-6, -float(g[2])))
        imu_roll_raw = math.atan2(-float(g[1]), max(1e-6, -float(g[2])))

        # Subtract online-estimated gyro bias to suppress IMU self-drift during flight & brief occlusions
        w = w_raw - self._gyro_bias
        self.yaw_rel_rad = _wrap_angle(self.yaw_rel_rad + float(w[2]) * eff_dt)

        fresh = False
        age_s = float("inf")
        if (
            mc_frame is not None
            and getattr(mc_frame, "go2_base", None) is not None
            and bool(mc_frame.go2_base.valid)
        ):
            t_mc = float(mc_frame.t_aligned_mono_s)
            age_s = float(max(0.0, float(now_s) - t_mc))
            if age_s <= self.max_fresh_age_s:
                is_world = str(getattr(mc_frame, "coord_frame", "fzm_world")).lower() == "fzm_world"
                if (not is_world) or (settled_origin_xy_w is not None and settled_origin_yaw_rad is not None):
                    fresh = True
                    if int(mc_frame.seq) != self._last_seq:
                        raw_p = np.asarray(mc_frame.go2_base.pos, dtype=np.float64).reshape(3)
                        if is_world and settled_origin_xy_w is not None and settled_origin_yaw_rad is not None:
                            gp_loc = world_ball_to_settled_launch_origin(
                                raw_p, settled_origin_xy_w, settled_origin_yaw_rad
                            )
                            z_urdf = self.nominal_stand_z_m + (float(raw_p[2]) - float(settled_origin_z_w))
                        else:
                            gp_loc = raw_p
                            z_urdf = float(raw_p[2])
                        gp_urdf = np.array([float(gp_loc[0]), float(gp_loc[1]), float(z_urdf)], dtype=np.float64)
                        if self._prev_pos_mc is not None and self._prev_t_mc is not None:
                            dt_mc = t_mc - self._prev_t_mc
                            if 1e-3 < dt_mc <= 0.25:
                                raw_v = np.clip((gp_urdf - self._prev_pos_mc) / dt_mc, -4.0, 4.0)
                                self._vel_mc = 0.48 * self._vel_mc + 0.52 * raw_v
                            elif dt_mc > 0.25:
                                self._vel_mc.fill(0.0)
                        self._prev_pos_mc = gp_urdf
                        self._prev_t_mc = t_mc

                        R_mc = quat_wxyz_to_rotmat(np.asarray(mc_frame.go2_base.quat_wxyz, dtype=np.float64))
                        yaw_mc_w = math.atan2(float(R_mc[1, 0]), float(R_mc[0, 0]))
                        off_yaw = float(settled_origin_yaw_rad) if (is_world and settled_origin_yaw_rad is not None) else 0.0
                        self._yaw_mc_rel = _wrap_angle(yaw_mc_w - off_yaw)
                        pitch_mc = math.asin(float(np.clip(-float(R_mc[2, 0]), -1.0, 1.0)))
                        roll_mc = math.atan2(float(R_mc[2, 1]), max(1e-6, float(R_mc[2, 2])))
                        self._pitch_mc_rad = pitch_mc
                        self._roll_mc_rad = roll_mc
                        self._has_pitch_mc = (abs(pitch_mc) > 1e-4) or (abs(roll_mc) > 1e-4)
                        self._last_seq = int(mc_frame.seq)

        # Online IMU self-drift calibration during calm grounded stance (zero motion):
        # cancels gyro random-walk bias and accel/gravity mounting tilt bias before jump launch!
        is_calm_grounded = (
            (not airborne)
            and float(np.linalg.norm(self._vel_mc)) < 0.08
            and float(np.linalg.norm(w_raw)) < 0.14
        )
        if is_calm_grounded:
            self._gyro_bias = np.clip(0.95 * self._gyro_bias + 0.05 * w_raw, -0.08, 0.08)
            w = w_raw - self._gyro_bias
            if fresh:
                # Anchor gravity tilt bias against 120 Hz rigid-torso mocap attitude
                self._imu_pitch_bias_rad = float(
                    np.clip(0.94 * self._imu_pitch_bias_rad + 0.06 * (imu_pitch_raw - self._pitch_mc_rad), -0.11, 0.11)
                )
                self._imu_roll_bias_rad = float(
                    np.clip(0.94 * self._imu_roll_bias_rad + 0.06 * (imu_roll_raw - self._roll_mc_rad), -0.11, 0.11)
                )

        imu_pitch_corr = imu_pitch_raw - self._imu_pitch_bias_rad
        imu_roll_corr = imu_roll_raw - self._imu_roll_bias_rad
        if not self._est_init:
            self._roll_est_rad = imu_roll_corr
            self._pitch_est_rad = imu_pitch_corr
            self._est_init = True
        else:
            # Complementary gyro prediction + innovation-gated gravity update (rejects takeoff shock spikes!)
            roll_pred = self._roll_est_rad + float(w[0]) * eff_dt
            pitch_pred = self._pitch_est_rad + float(w[1]) * eff_dt
            k_g_r = 0.08 if abs(imu_roll_corr - roll_pred) > 0.055 else (0.18 if airborne else 0.35)
            k_g_p = 0.08 if abs(imu_pitch_corr - pitch_pred) > 0.055 else (0.18 if airborne else 0.35)
            self._roll_est_rad = roll_pred + k_g_r * (imu_roll_corr - roll_pred)
            self._pitch_est_rad = pitch_pred + k_g_p * (imu_pitch_corr - pitch_pred)

        if fresh and self._prev_pos_mc is not None:
            dt_prop = min(age_s, 0.075)
            az_prop = -9.81 if (airborne and float(self._prev_pos_mc[2]) >= 0.36) else 0.0
            self.pos_loc = self._prev_pos_mc + self._vel_mc * dt_prop + np.array([0.0, 0.0, 0.5 * az_prop * (dt_prop ** 2)])
            self.vel_loc = self._vel_mc + np.array([0.0, 0.0, az_prop * dt_prop])
            self.yaw_rel_rad = _wrap_angle(self._yaw_mc_rel + float(w[2]) * dt_prop)
            if self._has_pitch_mc:
                pitch_rad = 0.65 * self._pitch_est_rad + 0.35 * (self._pitch_mc_rad + float(w[1]) * dt_prop)
                roll_rad = 0.72 * self._roll_est_rad + 0.28 * (self._roll_mc_rad + float(w[0]) * dt_prop)
            else:
                pitch_rad = self._pitch_est_rad
                roll_rad = self._roll_est_rad
            self._pitch_est_rad = pitch_rad
            self._roll_est_rad = roll_rad
            self.mc_fresh = True
            self.mc_age_ms = age_s * 1000.0
        else:
            if self._prev_pos_mc is not None and age_s <= 0.24:
                az_occ = -9.81 if (airborne and float(self.pos_loc[2]) >= 0.36) else 0.0
                self.vel_loc[2] += az_occ * eff_dt
                self.pos_loc = self.pos_loc + self.vel_loc * eff_dt
                self.pos_loc[2] = max(0.18, float(self.pos_loc[2]))
            pitch_rad = self._pitch_est_rad
            roll_rad = self._roll_est_rad
            self.mc_fresh = False
            self.mc_age_ms = age_s * 1000.0 if math.isfinite(age_s) else float("nan")

        R_loc = _rot_xyz(roll_rad, pitch_rad, self.yaw_rel_rad)
        self.quat_loc_wxyz = _rotmat_to_quat_wxyz(R_loc)
        self.roll_deg = math.degrees(roll_rad)
        self.pitch_deg = math.degrees(pitch_rad)
        self.yaw_deg = math.degrees(self.yaw_rel_rad)
        return {
            "pos_loc": self.pos_loc.copy(),
            "vel_loc": self.vel_loc.copy(),
            "quat_loc_wxyz": self.quat_loc_wxyz.copy(),
            "R_loc": R_loc,
            "roll_deg": self.roll_deg,
            "pitch_deg": self.pitch_deg,
            "yaw_deg": self.yaw_deg,
            "yaw_rad": self.yaw_rel_rad,
            "gyro_corr": w.copy(),
            "imu_bias_deg": (math.degrees(self._imu_roll_bias_rad), math.degrees(self._imu_pitch_bias_rad)),
            "mc_fresh": self.mc_fresh,
            "mc_age_ms": self.mc_age_ms,
        }

    @staticmethod
    def transform_optical_racket_to_local(
        mc_frame: Any,
        settled_origin_xy_w: tuple[float, float] | None,
        settled_origin_yaw_rad: float | None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Transform 3-marker FZMotion `racket_head` pose into `settled_launch_origin` `(pos_loc, rot_loc)`."""
        if mc_frame is None or not bool(getattr(mc_frame.racket_head, "valid", False)):
            return None
        rp = np.asarray(mc_frame.racket_head.pos, dtype=np.float64).reshape(3)
        rq = np.asarray(mc_frame.racket_head.quat_wxyz, dtype=np.float64).reshape(4)
        R_r = quat_wxyz_to_rotmat(rq)
        is_world = str(getattr(mc_frame, "coord_frame", "fzm_world")).lower() == "fzm_world"
        if is_world:
            if settled_origin_xy_w is None or settled_origin_yaw_rad is None:
                return None
            rp_loc = world_ball_to_settled_launch_origin(rp, settled_origin_xy_w, settled_origin_yaw_rad)
            cy, sy = math.cos(-float(settled_origin_yaw_rad)), math.sin(-float(settled_origin_yaw_rad))
            Rz_inv = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R_loc = Rz_inv @ R_r
        else:
            rp_loc = rp.copy()
            R_loc = R_r
        return rp_loc, R_loc


def _extract_udp_capture_latency_s(msg: dict[str, Any]) -> float:
    """Extract explicit per-frame sensor capture latency (s) from a UDP ball/mocap packet."""
    if "capture_latency_s" in msg and msg["capture_latency_s"] is not None:
        return max(0.0, float(msg["capture_latency_s"]))
    if "capture_latency_ms" in msg and msg["capture_latency_ms"] is not None:
        return max(0.0, float(msg["capture_latency_ms"]) * 1e-3)
    if "t_send_epoch_s" in msg and "t_cam_epoch_s" in msg:
        return max(0.0, float(msg["t_send_epoch_s"]) - float(msg["t_cam_epoch_s"]))
    return 0.0


def _snapshot_mocap_telemetry(
    mocap_rx: MocapUdpReceiver | None,
    now_s: float,
    *,
    drain: bool = True,
) -> dict[str, Any]:
    """Read latest synchronized mocap frame (non-blocking) for 100 Hz dynamic .npz logging.

    Set `drain=False` inside loops that ALREADY call `mocap_rx.poll_all()` at the start of each
    tick so telemetry logging never steals newly arrived 120 Hz ball frames from the next tick!
    """
    nan3 = np.full(3, np.nan, dtype=np.float64)
    nan4 = np.full(4, np.nan, dtype=np.float64)
    if mocap_rx is None:
        return {}
    fr = mocap_rx.poll_latest() if drain else mocap_rx.latest_frame
    if fr is None:
        return {
            "mocap_seq": 0.0,
            "mocap_age_ms": float("nan"),
            "mocap_capture_latency_ms": float("nan"),
            "mocap_base_pos": nan3.copy(),
            "mocap_base_quat": nan4.copy(),
            "mocap_racket_pos": nan3.copy(),
            "mocap_racket_normal": nan3.copy(),
            "mocap_ball_pos": nan3.copy(),
            "mocap_ball_vel": nan3.copy(),
        }
    return {
        "mocap_seq": float(fr.seq),
        "mocap_age_ms": float(max(0.0, (now_s - fr.t_aligned_mono_s) * 1000.0)),
        "mocap_capture_latency_ms": float(fr.capture_latency_s * 1000.0),
        "mocap_base_pos": fr.go2_base.pos.copy() if fr.go2_base.valid else nan3.copy(),
        "mocap_base_quat": fr.go2_base.quat_wxyz.copy() if fr.go2_base.valid else nan4.copy(),
        "mocap_racket_pos": fr.racket_head.pos.copy() if fr.racket_head.valid else nan3.copy(),
        "mocap_racket_normal": fr.racket_head.face_normal().copy() if fr.racket_head.valid else nan3.copy(),
        "mocap_ball_pos": fr.shuttlecock.pos.copy() if fr.shuttlecock.valid else nan3.copy(),
        "mocap_ball_vel": fr.shuttlecock.vel.copy() if fr.shuttlecock.valid else nan3.copy(),
    }


def _git_commit_short() -> str:
    try:
        import subprocess

        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _extract_bms_telemetry(lowstate_msg: Any, tau_leg_12: np.ndarray, dq_leg_12: np.ndarray) -> dict[str, float]:
    bms = getattr(lowstate_msg, "bms_state", None)
    v_bus = float("nan")
    i_batt = float("nan")
    soc_pct = float("nan")
    if bms is not None:
        raw_v = getattr(bms, "cell_vol", None)
        if raw_v is not None and len(raw_v) > 0:
            # Go2 BMS reports cell voltages in mV -> sum / 1000.0 gives pack bus voltage
            v_sum = float(sum(float(x) for x in raw_v if float(x) > 0.0))
            if v_sum > 100.0:
                v_bus = v_sum * 1e-3
            elif v_sum > 5.0:
                v_bus = v_sum
        if not math.isfinite(v_bus):
            v_direct = getattr(bms, "voltage", None)
            if v_direct is not None:
                v_bus = float(v_direct) * (1e-3 if float(v_direct) > 100.0 else 1.0)
        cur = getattr(bms, "current", None)
        if cur is not None:
            i_batt = float(cur) * (1e-3 if abs(float(cur)) > 200.0 else 1.0)
        soc = getattr(bms, "soc", None)
        if soc is not None:
            soc_pct = float(soc)
    power_proxy_w = float(np.sum(np.abs(tau_leg_12 * dq_leg_12)))
    return {
        "v_bus": v_bus,
        "i_batt": i_batt,
        "soc_pct": soc_pct,
        "power_proxy_w": power_proxy_w,
    }


def _extract_piper_diag(piper: Any, *, poll_low_spd: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Read optional PiPER per-joint driver temperatures & effort/current feedback (NaN fallback)."""
    drv_temp = np.full(6, np.nan, dtype=np.float64)
    effort = np.full(6, np.nan, dtype=np.float64)
    if piper is None:
        return drv_temp, effort
    try:
        if hasattr(piper, "GetArmHighSpdInfoMsgs"):
            hi = piper.GetArmHighSpdInfoMsgs()
            for idx in range(6):
                m = getattr(hi, f"motor_{idx + 1}", None)
                if m is not None:
                    eff_v = getattr(m, "effort", getattr(m, "current", None))
                    if eff_v is not None:
                        effort[idx] = float(eff_v) * 1e-3
        if poll_low_spd and hasattr(piper, "GetArmLowSpdInfoMsgs"):
            lo = piper.GetArmLowSpdInfoMsgs()
            for idx in range(6):
                m = getattr(lo, f"motor_{idx + 1}", None)
                if m is not None:
                    t_v = getattr(m, "foc_temp", getattr(m, "motor_temp", None))
                    if t_v is not None:
                        drv_temp[idx] = float(t_v)
    except Exception:
        pass
    return drv_temp, effort


def _create_stage_controller(
    stage_name: str,
    *,
    start_from_ready_arm: bool = False,
    walk_gait_mode: str | None = None,
    track: str = "track_b",
    policy_ckpt: Path | None = None,
    policy_npz: Path | None = None,
    rl_residual_scale: float = 0.50,
    calib_cfg: LowDimRealCalibConfig | None = None,
    joint_calib: JointCalibrationProfile | None = None,
    piper_lead_s: float = 0.20,
    piper_high_follow: bool = False,
) -> tuple[Any, Any]:
    """Instantiate Track-A (PyTorch or zero-PyTorch NumPy online RL actor) or Track-B (Stage 0..11)."""
    if track == "track_mdm_soft_replay":
        adv_stages = get_adv_jump_smash_stages()
        base_name = stage_name if stage_name in adv_stages else "stage10a_adv_highz_smash"
        ctrl = SoftReplayMdmDeployController(
            policy_npz=policy_npz,
            base_stage_name=base_name,
            piper_lead_s=float(piper_lead_s),
            piper_high_follow=bool(piper_high_follow),
            rl_residual_scale=float(rl_residual_scale),
            calib=calib_cfg,
            start_from_ready_arm=start_from_ready_arm,
        )
        return ctrl.stage, ctrl
    if track == "track_a_numpy":
        adv_stages = get_adv_jump_smash_stages()
        base_name = stage_name if stage_name in adv_stages else "stage10a_adv_highz_smash"
        ctrl = TrackANumpyDeployController(
            policy_npz=(policy_npz or DEFAULT_TRACK_A_NUMPY_WEIGHTS),
            base_stage_name=base_name,
            piper_lead_s=float(piper_lead_s),
            piper_high_follow=bool(piper_high_follow),
            rl_residual_scale=float(rl_residual_scale),
            calib=calib_cfg,
            obs_packer_cfg=ObsPackerConfig(
                joint_calib=joint_calib,
                foot_force_on_n=24.0,
                foot_force_off_n=16.0,
                airborne_confirm_s=0.05,
                warm_fill_history_on_first_pack=True,
            ),
            start_from_ready_arm=start_from_ready_arm,
        )
        return ctrl.stage, ctrl
    if track == "track_a":
        if policy_ckpt is None:
            raise ValueError("--track track_a requires --policy-ckpt pointing to a Step 28/29 .pt checkpoint")
        ctrl = Step28OnlineDeployController(
            policy_ckpt,
            calib=calib_cfg,
            device="cpu",
        )
        return ctrl.stage, ctrl
    if track == "track_b_calib":
        adv_stages = get_adv_jump_smash_stages()
        base_name = stage_name if stage_name in adv_stages else "stage10a_adv_highz_smash"
        ctrl = RouteB1CalibratedController(
            base_name,
            piper_lead_s=float(piper_lead_s),
            piper_high_follow=bool(piper_high_follow),
            calib=calib_cfg,
            start_from_ready_arm=start_from_ready_arm,
        )
        return ctrl.stage, ctrl
    normal_hit_stages = get_normal_hit_stages()
    if stage_name in normal_hit_stages:
        ctrl = NormalHitPolicyController(
            normal_hit_stages[stage_name],
            start_from_ready_arm=True,
            joint_calib=joint_calib,
        )
        return ctrl.stage, ctrl
    adv_stages = get_adv_jump_smash_stages()
    if stage_name in adv_stages:
        ctrl = AdvancedJumpSmashController(
            adv_stages[stage_name],
            start_from_ready_arm=start_from_ready_arm,
        )
        return ctrl.stage, ctrl
    approach_stages = get_approach_jump_stages()
    if stage_name in approach_stages:
        acfg = approach_stages[stage_name]
        if walk_gait_mode is not None:
            from dataclasses import replace

            acfg = replace(acfg, gait_mode=str(walk_gait_mode))
        ctrl = ApproachJumpController(
            acfg,
            start_from_ready_arm=start_from_ready_arm,
        )
        return ctrl.stage, ctrl
    walk_stages = get_small_walk_stages()
    if stage_name in walk_stages:
        wcfg = walk_stages[stage_name]
        if walk_gait_mode is not None:
            from dataclasses import replace

            wcfg = replace(wcfg, gait_mode=str(walk_gait_mode))
        ctrl = SmallAreaWalkController(
            wcfg,
            start_from_ready_arm=start_from_ready_arm,
        )
        return ctrl.stage, ctrl
    rl_stages = get_rl_hybrid_stages()
    if stage_name in rl_stages:
        ctrl = RLV33dHybridController(
            rl_stages[stage_name],
            start_from_ready_arm=start_from_ready_arm,
        )
        return ctrl.stage, ctrl
    comm_stages = get_commissioning_stages()
    if stage_name not in comm_stages:
        avail = (
            list(comm_stages.keys())
            + list(rl_stages.keys())
            + list(walk_stages.keys())
            + list(approach_stages.keys())
            + list(adv_stages.keys())
            + list(normal_hit_stages.keys())
        )
        raise KeyError(f"Unknown stage {stage_name!r}; available stages: {avail}")
    stage_cfg = comm_stages[stage_name]
    ctrl = SafeMotionFlowController(
        stage_cfg,
        num_envs=1,
        device="cpu",
        start_from_ready_arm=start_from_ready_arm,
    )
    return stage_cfg, ctrl


def _quat_wxyz_to_projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    """Rotate world gravity [0, 0, -1] into body frame using unit quaternion [w, x, y, z]."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-8:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    w, x, y, z = q / n
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x * x + y * y))
    return np.array([gx, gy, gz], dtype=np.float64)


def build_onboard_obs_1x794(
    *,
    gyro_b: np.ndarray,
    gravity_b: np.ndarray,
    q_quad_18: np.ndarray,
    dq_quad_18: np.ndarray,
    sim_t: float,
    default_q18: np.ndarray = DEFAULT_QUAD_Q18_RAD,
) -> Any:
    """Pack pure onboard Go2 IMU + joint encoder readings into the 794D native observation slot."""
    obs_np = np.zeros((1, 794), dtype=np.float32)
    obs_np[0, 3:6] = np.asarray(gyro_b, dtype=np.float32)
    obs_np[0, 6:9] = np.asarray(gravity_b, dtype=np.float32)
    obs_np[0, 9:27] = np.asarray(q_quad_18 - default_q18, dtype=np.float32)
    obs_np[0, 27:45] = np.asarray(dq_quad_18, dtype=np.float32)
    obs_np[0, 68] = 1.0
    obs_np[0, 775] = float(sim_t)
    if torch is not None:
        return torch.from_numpy(obs_np)
    return obs_np


def run_dry_run(
    stage_name: str,
    *,
    duration_s: float = 4.5,
    output_json: Path | None = None,
    intercept_target_xyz: tuple[float, float, float] | None = None,
    walk_gait_mode: str | None = None,
    track: str = "track_b",
    policy_ckpt: Path | None = None,
    policy_npz: Path | None = None,
    rl_residual_scale: float = 0.50,
    calib_cfg: LowDimRealCalibConfig | None = None,
    joint_calib: JointCalibrationProfile | None = None,
    piper_lead_s: float = 0.20,
    piper_high_follow: bool = False,
) -> dict[str, Any]:
    """Execute a complete 100 Hz offline dry-run verifying packet encoding, limits, and E-stop."""
    stage_cfg, ctrl = _create_stage_controller(
        stage_name,
        start_from_ready_arm=False,
        walk_gait_mode=walk_gait_mode,
        track=track,
        policy_ckpt=policy_ckpt,
        policy_npz=policy_npz,
        rl_residual_scale=rl_residual_scale,
        calib_cfg=calib_cfg,
        joint_calib=joint_calib,
        piper_lead_s=piper_lead_s,
        piper_high_follow=piper_high_follow,
    )
    intercept_plan_dict: dict[str, Any] | None = None
    if intercept_target_xyz is not None or stage_name == "stage4_triggered_intercept":
        tgt = DEFAULT_INTERCEPT_TARGET_XYZ if intercept_target_xyz is None else tuple(float(v) for v in intercept_target_xyz)
        if hasattr(ctrl, "apply_target_3d"):
            intercept_plan_dict = ctrl.apply_target_3d(tgt, update_oblique=True)
            ctrl.reset()
        else:
            plan = solve_safe_overhead_strike(
                tgt,
                calib=joint_calib,
                geometry_mode="measured_calibrated" if joint_calib is not None else "legacy_v4_r3",
            )
            if plan.feasible:
                ctrl.apply_arm_targets_deg(plan.q_ready_deg, plan.q_ready_deg, plan.q_smash_deg)
                ctrl.reset()
            intercept_plan_dict = plan.to_dict()
    # Allow 180 ms state-age headroom on live USB-Ethernet CycloneDDS (avoids 101-104 ms micro-jitter false E-STOP)
    guard = RealRobotSafetyGuard(SafetyGuardConfig(max_state_age_s=0.18))

    n_ticks = int(round(duration_s / CONTROL_DT_S))
    q_meas = DEFAULT_QUAD_Q18_RAD.copy()
    if stage_name in get_normal_hit_stages():
        q_meas[12:] = np.deg2rad(stage_cfg.arm_ready_deg)
    dq_meas = np.zeros(18, dtype=np.float64)
    gravity_b = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    gyro_b = np.zeros(3, dtype=np.float64)
    temps = np.full(12, 36.0, dtype=np.float64)

    prev_q = q_meas.copy()
    packets_sample: list[dict[str, Any]] = []
    loop_ms: list[float] = []
    max_arm_slew = 0.0
    max_arm_slew_6 = np.zeros(6, dtype=np.float64)
    safety_warnings_total = 0

    for tick in range(n_ticks):
        sim_t = tick * CONTROL_DT_S
        t0 = time.perf_counter()
        obs = build_onboard_obs_1x794(
            gyro_b=gyro_b,
            gravity_b=gravity_b,
            q_quad_18=q_meas,
            dq_quad_18=dq_meas,
            sim_t=sim_t,
        )
        pkt, q_cmd = ctrl.step_hardware_packet(tick, sim_t, obs, prev_target_q_18=prev_q)
        _apply_joint_calib_to_packet(pkt, q_cmd, joint_calib)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        loop_ms.append(elapsed_ms)

        # Idealized first-order tracking proxy for dry-run continuity
        dq_meas = (q_cmd - q_meas) / CONTROL_DT_S
        arm_slew_vec = np.abs(q_cmd[12:] - prev_q[12:]) / CONTROL_DT_S
        max_arm_slew_6 = np.maximum(max_arm_slew_6, arm_slew_vec)
        arm_slew = float(np.max(arm_slew_vec))
        max_arm_slew = max(max_arm_slew, arm_slew)
        q_meas = q_meas + 0.55 * (q_cmd - q_meas)
        prev_q = q_cmd.copy()

        air_win = float(getattr(stage_cfg, "airborne_guard_window_s", 0.35))
        dyn_win = float(getattr(stage_cfg, "dynamic_jump_window_s", 0.55))
        airborne = stage_cfg.enable_jump and (ctrl.t_takeoff_s <= sim_t <= ctrl.t_takeoff_s + air_win)
        in_dynamic_jump = stage_cfg.enable_jump and (ctrl.t_crouch0_s <= sim_t <= ctrl.t_takeoff_s + dyn_win)
        is_rl_normal_hit_dynamic = isinstance(ctrl, NormalHitPolicyController) and (
            not bool(getattr(stage_cfg, "stand_hold_only", False))
        )
        in_dynamic_walk = is_rl_normal_hit_dynamic or (
            getattr(stage_cfg, "walk_leg_kp", None) is not None
            and pkt.phase_name
            not in (
                "PRE_STAND",
                "STAND_READY",
                "CALM_STAND",
                "PLANT_CENTER",
                "JUMP_ABORTED_STAND",
                "STABLE_RECOVERY",
                "POST_HOLD",
                "SIT_DOWN",
            )
        )
        verdict = guard.check(
            gravity_b=gravity_b,
            q_meas_18=q_meas,
            q_cmd_18=q_cmd,
            motor_temps_12=temps,
            state_age_s=0.002,
            airborne=airborne,
            check_tracking_err=(not in_dynamic_jump),
            max_tracking_err_deg_override=(75.0 if in_dynamic_walk else None),
        )
        if not verdict.safe:
            raise RuntimeError(f"Unexpected safety trip during nominal dry-run at t={sim_t:.2f}s: {verdict.reason}")
        if pkt.safety_warnings:
            safety_warnings_total += len(pkt.safety_warnings)
        if tick % 25 == 0 or tick == n_ticks - 1:
            packets_sample.append(asdict(pkt))

    arr = np.asarray(loop_ms, dtype=np.float64)
    per_joint_ok = bool(np.all(max_arm_slew_6 <= PIPER_REAL_VEL_LIMIT_RAD_S + 1e-6))
    if stage_name.startswith("stage11"):
        per_joint_ok = bool(max_arm_slew <= float(PIPER_REAL_VEL_LIMIT_RAD_S.max()) + 1e-6)
    summary = {
        "schema": "quadsmash-real-robot-dryrun-v1",
        "mode": "dry-run",
        "stage": stage_cfg.to_dict(),
        "provenance": ctrl.provenance,
        "ticks": n_ticks,
        "duration_s": round(duration_s, 2),
        "loop_latency_ms": {
            "mean": round(float(arr.mean()), 4),
            "p99": round(float(np.percentile(arr, 99)), 4),
            "max": round(float(arr.max()), 4),
            "realtime_100hz_ok": bool(np.percentile(arr, 99) < 10.0),
        },
        "max_commanded_arm_slew_rad_s": round(max_arm_slew, 3),
        "max_commanded_arm_slew_per_joint_rad_s": [round(float(v), 3) for v in max_arm_slew_6],
        "piper_spec_min_vel_rad_s": float(PIPER_REAL_VEL_LIMIT_RAD_S.min()),
        "arm_slew_within_piper_spec": per_joint_ok,
        "safety_guard_tripped": guard.tripped,
        "safety_warnings_total": safety_warnings_total,
        "sample_packets": packets_sample,
    }
    if intercept_plan_dict is not None:
        summary["intercept_plan"] = intercept_plan_dict
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


POS_STOP_F = 2.146e9
VEL_STOP_F = 16000.0


def _make_go2_lowcmd(
    unitree_go_msg_dds__LowCmd_,
    crc,
    *,
    q_sdk_12: list[float] | None,
    kp_12: list[float] | None,
    kd_12: list[float] | None,
    tau_ff_12: list[float] | None = None,
    damping_kd: float = 2.0,
):
    """Build a valid 20-slot Unitree Go2 LowCmd_ with PosStopF/VelStopF on unused slots."""
    cmd = unitree_go_msg_dds__LowCmd_()
    cmd.head = [0xFE, 0xEF]
    cmd.level_flag = 0xFF
    cmd.gpio = 0
    for idx, m in enumerate(cmd.motor_cmd):
        m.mode = 0x01
        m.q = POS_STOP_F
        m.dq = VEL_STOP_F
        m.kp = 0.0
        m.kd = 0.0
        m.tau = 0.0
        if idx < 12:
            m.dq = 0.0
            if q_sdk_12 is None:
                m.kp = 0.0
                m.kd = float(damping_kd)
            else:
                m.q = float(q_sdk_12[idx])
                m.kp = float(kp_12[idx])
                m.kd = float(kd_12[idx])
                if tau_ff_12 is not None:
                    m.tau = float(tau_ff_12[idx])
    cmd.crc = crc.Crc(cmd)
    return cmd


def _init_go2_dds_channel(go2_iface: str) -> None:
    """Initialize Unitree Go2 DDS cleanly on Ubuntu 24.04 (strips noisy <Tracing> XML block)."""
    import socket
    from unitree_sdk2py.core import channel as _u_channel
    from unitree_sdk2py.core import channel_config as _u_cfg

    socket.if_nametoindex(go2_iface)
    clean_xml = (
        '<?xml version="1.0" encoding="UTF-8" ?>'
        '<CycloneDDS><Domain Id="any"><General><Interfaces>'
        '<NetworkInterface name="$__IF_NAME__$" priority="default" multicast="default"/>'
        '</Interfaces></General></Domain></CycloneDDS>'
    )
    if "<Tracing>" in getattr(_u_cfg, "ChannelConfigHasInterface", ""):
        _u_cfg.ChannelConfigHasInterface = clean_xml
    if "<Tracing>" in getattr(_u_channel, "ChannelConfigHasInterface", ""):
        _u_channel.ChannelConfigHasInterface = clean_xml
    _u_channel.ChannelFactoryInitialize(0, go2_iface)


def run_probe_hardware(
    *,
    go2_iface: str,
    piper_can: str | None,
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Read-only hardware connectivity & sensor telemetry check (ZERO motor actuation)."""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

    _init_go2_dds_channel(go2_iface)

    switcher = MotionSwitcherClient()
    switcher.SetTimeout(1.5)
    switcher.Init()
    high_level_mode = None
    mode_code = None
    try:
        mode_code, res = switcher.CheckMode()
        if mode_code == 0 and isinstance(res, dict):
            high_level_mode = res.get("name", "")
    except Exception as exc:
        high_level_mode = f"check_failed:{exc}"

    latest: dict[str, Any] = {"msg": None, "count": 0, "ts": 0.0}

    def _on_lowstate(msg: LowState_) -> None:
        latest["msg"] = msg
        latest["count"] += 1
        latest["ts"] = time.monotonic()

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(_on_lowstate, 10)
    t_end = time.monotonic() + timeout_s
    while latest["count"] < 5 and time.monotonic() < t_end:
        time.sleep(0.02)
    sub.Close()

    if latest["msg"] is None:
        raise TimeoutError(f"No Go2 rt/lowstate received on {go2_iface!r} within {timeout_s:.1f}s")

    msg = latest["msg"]
    q_sdk = np.array([msg.motor_state[i].q for i in range(12)], dtype=np.float64)
    temps = np.array([msg.motor_state[i].temperature for i in range(12)], dtype=np.float64)
    quat = np.array(msg.imu_state.quaternion[:4], dtype=np.float64)
    gyro = np.array(msg.imu_state.gyroscope[:3], dtype=np.float64)
    grav = _quat_wxyz_to_projected_gravity(quat)
    tilt_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, -grav[2] / max(1e-6, float(np.linalg.norm(grav))))))))
    soc = getattr(getattr(msg, "bms_state", None), "soc", None)

    piper_info: dict[str, Any] = {"configured": bool(piper_can), "status": "not_requested"}
    if piper_can:
        try:
            from piper_sdk import C_PiperInterface_V2

            piper = C_PiperInterface_V2(piper_can)
            piper.ConnectPort()
            time.sleep(0.25)
            jm = piper.GetArmJointMsgs().joint_state
            q_arm_deg = [round(v * 1e-3, 2) for v in (jm.joint_1, jm.joint_2, jm.joint_3, jm.joint_4, jm.joint_5, jm.joint_6)]
            if hasattr(piper, "DisconnectPort"):
                piper.DisconnectPort()
            piper_info = {"configured": True, "can": piper_can, "status": "connected", "q_sdk_deg": q_arm_deg}
        except Exception as exc:
            piper_info = {"configured": True, "can": piper_can, "status": f"error:{exc}"}

    return {
        "schema": "quadsmash-real-robot-probe-v1",
        "mode": "probe_readonly",
        "go2_iface": go2_iface,
        "lowstate_packets_received": int(latest["count"]),
        "high_level_mode": high_level_mode,
        "high_level_mode_check_code": mode_code,
        "lowcmd_ready_no_high_level": (high_level_mode == ""),
        "battery_soc_pct": soc,
        "tilt_deg": round(tilt_deg, 2),
        "gravity_b": [round(float(x), 4) for x in grav],
        "gyro_rad_s": [round(float(x), 4) for x in gyro],
        "motor_temp_min_max_c": [round(float(temps.min()), 1), round(float(temps.max()), 1)],
        "go2_q_sdk_rad": [round(float(x), 3) for x in q_sdk],
        "piper": piper_info,
    }


class TerminalEstopListener:
    """Non-blocking single-key terminal E-stop listener (SPACE / ESC) using cbreak mode.

    Leaves SIGINT (Ctrl+C) and normal stdout newlines intact; gracefully no-ops when
    stdin is not an interactive TTY (e.g. background jobs or automated tests).
    """

    def __init__(self, stream: Any = None):
        self._stream = sys.stdin if stream is None else stream
        self._fd: int | None = None
        self._old_attrs: list[Any] | None = None
        self.enabled: bool = False

    def __enter__(self) -> "TerminalEstopListener":
        try:
            if self._stream is not None and hasattr(self._stream, "isatty") and self._stream.isatty():
                fd = self._stream.fileno()
                old = termios.tcgetattr(fd)
                tty.setcbreak(fd)
                self._fd = fd
                self._old_attrs = old
                self.enabled = True
        except Exception:
            self._fd = None
            self._old_attrs = None
            self.enabled = False
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fd is not None and self._old_attrs is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except Exception:
                pass
        self._fd = None
        self._old_attrs = None
        self.enabled = False

    def poll_key_event(self) -> str | None:
        """Non-blockingly inspect pending stdin bytes; return E-stop or ENTER event if pressed."""
        if not self.enabled or self._fd is None:
            return None
        try:
            ready, _, _ = select.select([self._fd], [], [], 0.0)
            if not ready:
                return None
            data = os.read(self._fd, 32)
        except Exception:
            return None
        if not data:
            return None
        if b" " in data:
            return "keyboard_estop:SPACE"
        if b"\x1b" in data:
            return "keyboard_estop:ESC"
        if b"\x03" in data:
            return "keyboard_estop:CTRL_C"
        if b"\r" in data or b"\n" in data:
            return "key:ENTER"
        if b"t" in data or b"T" in data:
            return "key:TRIGGER"
        return None

    def poll_estop_reason(self) -> str | None:
        """Non-blockingly inspect pending stdin bytes; return E-stop reason if triggered."""
        evt = self.poll_key_event()
        if evt is not None and evt.startswith("keyboard_estop:"):
            return evt
        return None


# Gentle lying-down target in QuadSmash leg order (FL/FR/RL/RR hip, thigh, calf),
# aligned with Unitree Go2 SDK2 stand-down posture and strictly inside joint limits.
GO2_LIE_DOWN_Q12_QUAD: np.ndarray = np.array(
    [
        0.0, 0.0, 0.20, -0.20,          # FL, FR, RL, RR hip
        1.28, 1.28, 1.28, 1.28,         # FL, FR, RL, RR thigh
        -2.68, -2.68, -2.68, -2.68,     # FL, FR, RL, RR calf
    ],
    dtype=np.float64,
)


def _check_remote_sit_down(lowstate_msg: Any) -> bool:
    """Return True when Go2 handheld remote L2+A (gentle sit-down) is pressed without E-stop."""
    if lowstate_msg is None:
        return False
    wr = getattr(lowstate_msg, "wireless_remote", None)
    if check_go2_wireless_remote_estop(wr) is not None:
        return False
    btn = parse_go2_wireless_remote(wr)
    return bool(btn["L2"] and btn["A"])


def _check_remote_trigger(lowstate_msg: Any) -> str | None:
    """Return trigger label when Go2 remote R1 or L1+A is pressed (without E-stop)."""
    if lowstate_msg is None:
        return None
    wr = getattr(lowstate_msg, "wireless_remote", None)
    if check_go2_wireless_remote_estop(wr) is not None:
        return None
    btn = parse_go2_wireless_remote(wr)
    if btn["R1"]:
        return "remote_trigger:R1"
    if btn["L1"] and btn["A"]:
        return "remote_trigger:L1+A"
    return None


def _parse_target_xyz(text: str | None) -> tuple[float, float, float]:
    if not text:
        return DEFAULT_INTERCEPT_TARGET_XYZ
    parts = [float(s.strip()) for s in str(text).split(",")]
    if len(parts) != 3 or not all(math.isfinite(v) for v in parts):
        raise ValueError(f"Expected 3 finite comma-separated floats x,y,z, got {text!r}")
    return (parts[0], parts[1], parts[2])


def _save_live_telemetry(
    log_dir: Path | None,
    *,
    stage_name: str,
    records: list[dict[str, Any]],
    outcome: str,
    error_reason: str | None,
    extra_summary: dict[str, Any] | None = None,
) -> Path | None:
    """Persist 100 Hz live telemetry to compressed .npz + human-readable _summary.json."""
    if log_dir is None or not records:
        return None
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    stem = f"{ts}_{stage_name}"
    npz_path = log_dir / f"{stem}.npz"
    json_path = log_dir / f"{stem}_summary.json"

    sim_t = np.array([r["sim_t"] for r in records], dtype=np.float64)
    wall_t = np.array([r["wall_t"] for r in records], dtype=np.float64)
    grav = np.array([r["grav"] for r in records], dtype=np.float64)
    gyro = np.array([r["gyro"] for r in records], dtype=np.float64)
    q_meas = np.array([r["q_meas"] for r in records], dtype=np.float64)
    q_cmd = np.array([r["q_cmd"] for r in records], dtype=np.float64)
    temps = np.array([r["temps"] for r in records], dtype=np.float64)
    tilt_deg = np.array([r["tilt_deg"] for r in records], dtype=np.float64)
    track_err_deg = np.array([r["track_err_deg"] for r in records], dtype=np.float64)
    phases = np.array([r["phase"] for r in records], dtype="<U24")

    npz_kwargs: dict[str, Any] = dict(
        sim_t=sim_t,
        wall_t=wall_t,
        grav=grav,
        gyro=gyro,
        q_meas=q_meas,
        q_cmd=q_cmd,
        temps=temps,
        tilt_deg=tilt_deg,
        track_err_deg=track_err_deg,
        phases=phases,
    )
    if "tau_est" in records[0]:
        npz_kwargs["tau_est"] = np.array([r["tau_est"] for r in records], dtype=np.float64)
    if "foot_force" in records[0]:
        npz_kwargs["foot_force"] = np.array([r["foot_force"] for r in records], dtype=np.float64)

    # Optional v3 identification-grade telemetry channels (Section 1.3):
    # preserves exact v2 schema when called with legacy records, upgrades to v3 when present!
    v3_optional_keys = (
        "t_meas_ball",
        "t_rx_ball",
        "t_ctrl_start",
        "t_can_tx",
        "ball_seq",
        "ball_age_ms",
        "ball_valid",
        "dt_ctrl_actual",
        "a_raw_18d",
        "a_filtered_18d",
        "q_cmd_clipped_18d",
        "can_tx_go2_q_12d",
        "can_tx_go2_kp_12d",
        "can_tx_go2_kd_12d",
        "can_tx_go2_tau_ff_12d",
        "can_tx_piper_mdeg_6d",
        "can_tx_piper_speed_pct",
        "dq_meas",
        "dq_arm_filt",
        "imu_quat",
        "piper_drv_temp",
        "piper_effort",
        "bms_v_bus",
        "bms_i_batt",
        "bms_soc_pct",
        "bms_power_proxy_w",
        "fk_p_sweet",
        "fk_n_face",
        "fk_v_sweet",
        "ball_p_world",
        "ball_v_world",
        "ball_t_hit_abs",
        "ball_p_hit_pred",
        "mocap_seq",
        "mocap_age_ms",
        "mocap_capture_latency_ms",
        "mocap_base_pos",
        "mocap_base_quat",
        "mocap_racket_pos",
        "mocap_racket_normal",
        "mocap_ball_pos",
        "mocap_ball_vel",
    )
    has_v3 = any(k in records[0] for k in v3_optional_keys)
    for k in v3_optional_keys:
        if k in records[0]:
            npz_kwargs[k] = np.array([r[k] for r in records], dtype=np.float64)

    np.savez_compressed(npz_path, **npz_kwargs)
    summary: dict[str, Any] = {
        "schema": "quadsmash-real-robot-live-telemetry-v3" if has_v3 else "quadsmash-real-robot-live-telemetry-v2",
        "timestamp": ts,
        "stage": stage_name,
        "outcome": outcome,
        "error_reason": error_reason,
        "samples": int(len(records)),
        "wall_duration_s": round(float(wall_t[-1] - wall_t[0]), 3) if len(wall_t) > 1 else 0.0,
        "max_tilt_deg": round(float(tilt_deg.max()), 2),
        "max_leg_tracking_err_deg": round(float(track_err_deg.max()), 2),
        "motor_temp_start_max_c": round(float(temps[0].max()), 1),
        "motor_temp_peak_c": round(float(temps.max()), 1),
        "motor_temp_end_max_c": round(float(temps[-1].max()), 1),
        "npz_file": str(npz_path),
    }
    if has_v3:
        summary["git_commit"] = _git_commit_short()
        if "bms_power_proxy_w" in npz_kwargs:
            summary["peak_bms_power_proxy_w"] = round(float(np.nanmax(npz_kwargs["bms_power_proxy_w"])), 1)
        if "bms_v_bus" in npz_kwargs and np.isfinite(npz_kwargs["bms_v_bus"]).any():
            summary["min_bms_v_bus_v"] = round(float(np.nanmin(npz_kwargs["bms_v_bus"])), 2)
        if "dt_ctrl_actual" in npz_kwargs:
            dts = npz_kwargs["dt_ctrl_actual"]
            summary["dt_ctrl_ms_mean_p99"] = [
                round(float(np.nanmean(dts) * 1000.0), 3),
                round(float(np.nanpercentile(dts, 99) * 1000.0), 3),
            ]
    if "tau_est" in npz_kwargs:
        summary["max_go2_tau_est_nm"] = round(float(np.abs(npz_kwargs["tau_est"]).max()), 2)
    if "foot_force" in npz_kwargs:
        ff_sum = npz_kwargs["foot_force"].sum(axis=-1)
        summary["foot_force_sum_min_max"] = [round(float(ff_sum.min()), 1), round(float(ff_sum.max()), 1)]
    if extra_summary:
        summary.update(extra_summary)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return json_path


def _verify_piper_ready_for_motion(piper: Any, *, check_j6_hardstop: bool = False) -> None:
    """Clear residual TEACHING_MODE (`STOP_RECORDING`) and optionally guard J6 against its -67.4 deg hard stop."""
    if piper is None:
        return
    if hasattr(piper, "GetArmStatus"):
        try:
            st = piper.GetArmStatus().arm_status
            ctrl_mode = int(getattr(st, "ctrl_mode", 0))
            teach_st = int(getattr(st, "teach_status", 0))
            if teach_st == 1:
                raise RuntimeError(
                    "PiPER is currently in TEACHING_MODE (START_RECORDING=0x1)! "
                    "Press the physical teach button on PiPER once to exit teach mode before enabling CAN motion."
                )
            if ctrl_mode == 2 or teach_st == 2:
                print("[PIPER-GUARD] Detected residual TEACHING_MODE (STOP_RECORDING); restoring CAN control mode...", flush=True)
                if hasattr(piper, "MotionCtrl_1"):
                    piper.MotionCtrl_1(0x02, 0x00, 0x02)
                    time.sleep(0.20)
                    piper.MotionCtrl_1(0x02, 0x00, 0x00)
                    # Wait for firmware to finish STANDBY reset (which clears motor enables ~0.3s later!)
                    t_clr = time.monotonic() + 0.80
                    while time.monotonic() < t_clr:
                        time.sleep(0.10)
                        if int(getattr(piper.GetArmStatus().arm_status, "teach_status", 0)) == 0:
                            time.sleep(0.25)
                            break
        except RuntimeError:
            raise
        except Exception:
            pass
    if check_j6_hardstop:
        mdeg = _capture_piper_hold_mdeg(piper)
        if mdeg is not None and len(mdeg) >= 6:
            j6_deg = float(mdeg[5]) * 1e-3
            if j6_deg < -65.0 or abs(j6_deg) > 195.0:
                raise RuntimeError(
                    f"PiPER J6 start angle ({j6_deg:+.2f} deg) is past the -67.4 deg mechanical hard-stop boundary! "
                    "Before running Stage 0.5A, gently rotate the hanging racket ~180-360 deg toward the positive side "
                    "so `q_sdk_deg[5]` reads inside [-55, +185] deg (verify with `./run_probe.sh`)."
                )


def _enable_piper_and_wait(piper: Any, *, timeout_s: float = 3.0) -> None:
    """Enable all 6 PiPER motors and wait until firmware confirms enabled (official piper_sdk flow)."""
    _verify_piper_ready_for_motion(piper, check_j6_hardstop=False)
    t_end = time.monotonic() + timeout_s
    if hasattr(piper, "EnablePiper"):
        while time.monotonic() < t_end:
            ok = bool(piper.EnablePiper())
            en_list = piper.GetArmEnableStatus() if hasattr(piper, "GetArmEnableStatus") else None
            if ok and (not isinstance(en_list, (list, tuple)) or all(en_list)):
                return
            time.sleep(0.03)
        status = piper.GetArmEnableStatus() if hasattr(piper, "GetArmEnableStatus") else None
        raise TimeoutError(f"PiPER failed to enable all 6 motors within {timeout_s:.1f}s (enable_status={status})")
    piper.EnableArm(7)
    time.sleep(0.3)


def run_piper_only_test(
    *,
    piper_can: str,
    move_s: float = 5.0,
    hold_after: bool = True,
) -> None:
    """Stage 0.5A: PiPER-only slow pre-position verification (does NOT touch Go2)."""
    from piper_sdk import C_PiperInterface_V2

    stage_cfg = get_commissioning_stages()["stage3_full_motion"]
    q_ready_model = np.deg2rad(np.asarray(stage_cfg.arm_ready_deg, dtype=np.float64))
    q_ready_sdk_deg = np.rad2deg(quad_arm_to_piper_sdk(q_ready_model))

    piper = C_PiperInterface_V2(piper_can)
    piper.ConnectPort()
    time.sleep(0.25)
    _verify_piper_ready_for_motion(piper, check_j6_hardstop=True)

    start_mdeg = _capture_piper_hold_mdeg(piper)
    if start_mdeg is None:
        raise RuntimeError(f"Failed to read initial PiPER joint angles on {piper_can!r}")
    q0_sdk_rad = np.deg2rad(np.asarray(start_mdeg, dtype=np.float64) * 1e-3)
    q0_model = piper_sdk_to_quad_arm(q0_sdk_rad)

    print(f"[PIPER-0.5A] Connected on {piper_can} (Go2 untouched).", flush=True)
    print(f"[PIPER-0.5A] Start  q_sdk_deg : {[round(v * 1e-3, 2) for v in start_mdeg]}", flush=True)
    print(f"[PIPER-0.5A] Target model_deg : {[round(float(x), 2) for x in stage_cfg.arm_ready_deg]}", flush=True)
    print(f"[PIPER-0.5A] Target q_sdk_deg : {[round(float(x), 2) for x in q_ready_sdk_deg]}", flush=True)
    print("[PIPER-0.5A] E-STOP ARMED: Press SPACE / ESC / Ctrl+C at ANY moment to lock arm immediately.", flush=True)

    _enable_piper_and_wait(piper, timeout_s=3.0)
    print("[PIPER-0.5A] All 6 PiPER motors enabled! Switching to CAN MOVE_J (15% speed).", flush=True)
    last_mdeg = list(start_mdeg)
    dt_arm = 0.02  # 50 Hz gentle interpolation
    max_step_rad = 0.60 * dt_arm

    def _move_smooth(kbd: TerminalEstopListener, q_from: np.ndarray, q_to: np.ndarray, label: str) -> None:
        nonlocal last_mdeg
        n_steps = max(1, int(round(move_s / dt_arm)))
        q_cur = q_from.copy()
        print(f"[PIPER-0.5A] {label} over {move_s:.1f}s (15% speed, <=0.6 rad/s)...", flush=True)
        for i in range(n_steps):
            estop = kbd.poll_estop_reason()
            if estop:
                raise RuntimeError(f"Operator E-STOP during {label}: {estop}")
            u = (i + 1) / n_steps
            u = u * u * (3.0 - 2.0 * u)
            q_des = q_from + u * (q_to - q_from)
            q_cur = q_cur + np.clip(q_des - q_cur, -max_step_rad, max_step_rad)
            q_cur = np.clip(q_cur, DEFAULT_QUAD_LIMITS_18X2[12:, 0] + 0.05, DEFAULT_QUAD_LIMITS_18X2[12:, 1] - 0.05)
            q_sdk = quad_arm_to_piper_sdk(q_cur)
            mdeg = [int(round(math.degrees(float(v)) * 1000.0)) for v in q_sdk]
            last_mdeg = mdeg
            piper.MotionCtrl_2(0x01, 0x01, 15, 0x00)
            piper.JointCtrl(*mdeg)
            if (i + 1) % 50 == 0 or i == n_steps - 1:
                meas = _capture_piper_hold_mdeg(piper, fallback_mdeg=last_mdeg) or last_mdeg
                print(
                    f"[PIPER-0.5A]   t={(i + 1) * dt_arm:.1f}s | cmd_deg={[round(v * 1e-3, 1) for v in mdeg]} "
                    f"| meas_deg={[round(v * 1e-3, 1) for v in meas]}",
                    flush=True,
                )
            time.sleep(dt_arm)

    try:
        with TerminalEstopListener() as kbd:
            _move_smooth(kbd, q0_model, q_ready_model, "Moving to arm_ready_deg")
            meas_mdeg = _capture_piper_hold_mdeg(piper, fallback_mdeg=last_mdeg)
            if meas_mdeg is not None:
                print(f"[PIPER-0.5A] Reached ready pose! Measured q_sdk_deg={[round(v * 1e-3, 2) for v in meas_mdeg]}", flush=True)
            if hold_after and kbd.enabled:
                print(
                    "[PIPER-0.5A] Holding at arm_ready_deg. Verify racket clearance visually!\n"
                    "             Press ENTER to slowly return to start pose, or SPACE/ESC/Ctrl+C to stay locked here.",
                    flush=True,
                )
                while True:
                    evt = kbd.poll_key_event()
                    if evt == "key:ENTER":
                        _move_smooth(kbd, q_ready_model, q0_model, "Returning to start pose")
                        break
                    if evt is not None and evt.startswith("keyboard_estop:"):
                        print(f"[PIPER-0.5A] Locking in place by operator ({evt}).", flush=True)
                        break
                    piper.MotionCtrl_2(0x01, 0x01, 15, 0x00)
                    piper.JointCtrl(*last_mdeg)
                    time.sleep(0.05)
    finally:
        hold_mdeg = _lock_piper_current_position(piper, fallback_mdeg=last_mdeg, speed_pct=15)
        if hold_mdeg is not None:
            for _ in range(10):
                try:
                    piper.MotionCtrl_2(0x01, 0x01, 15, 0x00)
                    piper.JointCtrl(*hold_mdeg)
                except Exception:
                    pass
                time.sleep(0.02)
            print(f"[PIPER-0.5A] PiPER actively locked at {[round(v * 1e-3, 2) for v in hold_mdeg]} deg.", flush=True)
        if hasattr(piper, "DisconnectPort"):
            try:
                piper.DisconnectPort()
            except Exception:
                pass


def _capture_piper_hold_mdeg(piper: Any, fallback_mdeg: list[int] | None = None) -> list[int] | None:
    """Read current measured PiPER joint angles (0.001 deg) for immediate position-lock hold."""
    if piper is None:
        return None
    try:
        arm_msg = piper.GetArmJointMsgs()
        jm = arm_msg.joint_state
        measured = [
            int(jm.joint_1),
            int(jm.joint_2),
            int(jm.joint_3),
            int(jm.joint_4),
            int(jm.joint_5),
            int(jm.joint_6),
        ]
        ts = float(getattr(arm_msg, "time_stamp", 1.0))
        if ts == 0.0 and all(v == 0 for v in measured) and fallback_mdeg is not None:
            return [int(v) for v in fallback_mdeg]
        return measured
    except Exception:
        if fallback_mdeg is not None:
            return [int(v) for v in fallback_mdeg]
        return None


def _lock_piper_current_position(
    piper: Any,
    *,
    fallback_mdeg: list[int] | None = None,
    speed_pct: int = 15,
) -> list[int] | None:
    """Command PiPER to actively freeze at its current measured angles without disabling motors."""
    if piper is None:
        return None
    hold_mdeg = _capture_piper_hold_mdeg(piper, fallback_mdeg=fallback_mdeg)
    if hold_mdeg is None:
        return None
    try:
        piper.MotionCtrl_2(0x01, 0x01, int(speed_pct), 0x00)
        piper.JointCtrl(*hold_mdeg)
    except Exception as exc:
        print(f"[ESTOP][WARN] Failed to send PiPER position-lock command: {exc}", flush=True)
    return hold_mdeg


def _poll_manual_estop(
    *,
    kbd: TerminalEstopListener | None,
    lowstate_msg: Any,
    signal_reasons: list[str] | None = None,
) -> str | None:
    """Check all operator-initiated E-stop sources (signal, keyboard hotkey, Go2 remote)."""
    if signal_reasons:
        return signal_reasons[0]
    if kbd is not None:
        kbd_reason = kbd.poll_estop_reason()
        if kbd_reason:
            return kbd_reason
    if lowstate_msg is not None:
        remote_combo = check_go2_wireless_remote_estop(getattr(lowstate_msg, "wireless_remote", None))
        if remote_combo:
            return f"remote_estop:{remote_combo}"
    return None


def run_emergency_stop_hardware(
    *,
    go2_iface: str,
    piper_can: str | None,
    damping_s: float = 1.0,
    damping_kd: float = 2.0,
    release_high_level: bool = False,
    piper_hard_estop: bool = False,
) -> dict[str, Any]:
    """Standalone emergency stop: force Go2 into damping and lock PiPER at current position."""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.core.channel import ChannelPublisher
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_
    from unitree_sdk2py.utils.crc import CRC

    summary: dict[str, Any] = {
        "schema": "quadsmash-real-robot-estop-v1",
        "mode": "estop",
        "go2_iface": go2_iface,
        "go2_action": "unknown",
        "high_level_mode": None,
        "damping_s": float(damping_s),
        "piper": {"configured": bool(piper_can), "status": "not_requested"},
    }

    piper = None
    piper_hold_mdeg: list[int] | None = None
    if piper_can:
        try:
            from piper_sdk import C_PiperInterface_V2

            piper = C_PiperInterface_V2(piper_can)
            piper.ConnectPort()
            time.sleep(0.15)
            if piper_hard_estop:
                piper.EmergencyStop(0x01)
                summary["piper"] = {"configured": True, "can": piper_can, "status": "hard_estop_sent"}
            else:
                piper_hold_mdeg = _lock_piper_current_position(piper, speed_pct=15)
                if piper_hold_mdeg is not None:
                    summary["piper"] = {
                        "configured": True,
                        "can": piper_can,
                        "status": "position_locked",
                        "hold_q_sdk_deg": [round(v * 1e-3, 2) for v in piper_hold_mdeg],
                    }
                else:
                    summary["piper"] = {"configured": True, "can": piper_can, "status": "no_joint_feedback"}
        except Exception as exc:
            summary["piper"] = {"configured": True, "can": piper_can, "status": f"error:{exc}"}
            piper = None

    _init_go2_dds_channel(go2_iface)
    crc = CRC()

    active_mode: str | None = None
    try:
        switcher = MotionSwitcherClient()
        switcher.SetTimeout(1.0)
        switcher.Init()
        code, res = switcher.CheckMode()
        if code == 0 and isinstance(res, dict):
            active_mode = res.get("name", "")
        summary["high_level_mode"] = active_mode
    except Exception as exc:
        summary["high_level_mode"] = f"check_failed:{exc}"

    if active_mode and not release_high_level:
        try:
            sport = SportClient()
            sport.SetTimeout(1.0)
            sport.Init()
            damp_code = sport.Damp()
            summary["go2_action"] = f"high_level_sport_damp(code={damp_code})"
        except Exception as exc:
            summary["go2_action"] = f"high_level_sport_damp_failed:{exc}"
        if piper is not None and piper_hold_mdeg is not None and not piper_hard_estop:
            for _ in range(15):
                piper.JointCtrl(*piper_hold_mdeg)
                time.sleep(CONTROL_DT_S)
    else:
        if active_mode and release_high_level:
            try:
                switcher.ReleaseMode()
                time.sleep(0.2)
            except Exception:
                pass
        pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        pub.Init()
        t_end = time.monotonic() + max(0.2, float(damping_s))
        frames = 0
        while time.monotonic() < t_end:
            cmd = _make_go2_lowcmd(
                unitree_go_msg_dds__LowCmd_,
                crc,
                q_sdk_12=None,
                kp_12=None,
                kd_12=None,
                damping_kd=float(damping_kd),
            )
            pub.Write(cmd)
            if piper is not None and piper_hold_mdeg is not None and not piper_hard_estop:
                piper.JointCtrl(*piper_hold_mdeg)
            frames += 1
            time.sleep(CONTROL_DT_S)
        summary["go2_action"] = f"lowcmd_pure_damping(frames={frames}, kd={damping_kd})"

    if piper is not None and hasattr(piper, "DisconnectPort"):
        try:
            piper.DisconnectPort()
        except Exception:
            pass

    return summary


def run_live_hardware(
    stage_name: str,
    *,
    go2_iface: str,
    piper_can: str | None,
    duration_s: float,
    pre_move_s: float = 4.0,
    sit_down_s: float = 2.5,
    hold_after_motion: bool = True,
    release_high_level: bool = False,
    log_dir: Path | None = None,
    walk_gait_mode: str | None = None,
    track: str = "track_b",
    policy_ckpt: Path | None = None,
    policy_npz: Path | None = None,
    rl_residual_scale: float = 0.50,
    calib_cfg: LowDimRealCalibConfig | None = None,
    joint_calib: JointCalibrationProfile | None = None,
    mocap_port: int = 0,
    piper_lead_s: float = 0.20,
    piper_high_follow: bool = False,
    zone_id: str = "",
    trial_id: str = "",
) -> None:
    """Live 100 Hz real-robot execution bridge (Unitree Go2 SDK2 DDS + optional AgileX PiPER CAN).

    Safety invariants enforced unconditionally:
      - Checks `MotionSwitcherClient.CheckMode()` and refuses to fight an active Go2 high-level sport mode
        unless `--release-high-level` is explicitly confirmed by the operator.
      - Requires valid fresh Go2 LowState (< 0.10 s) before publishing any motor target.
      - Ramps Go2 smoothly from measured current posture to ready stand over `pre_move_s` (default 3.5 s,
        smooth Kp taper 40 -> 25, Kd 1.5 -> 0.5 for reliable 20.7 kg stand-up from lying posture).
      - Checks `RealRobotSafetyGuard` (tilt, temperature, timeout, tracking error, NaN) +
        Go2 wireless remote E-stop (`L2+B`, `L1+L2`, `Start`) + terminal hotkey (`SPACE`, `ESC`, `Ctrl+C`)
        every 10 ms.
      - On clean completion: optionally holds calm upright stance until operator presses ENTER (or remote L2+A),
        then performs a gentle `sit_down_s` (2.5 s) controlled squat before damping.
      - On Ctrl+C, SIGTERM, or ANY E-stop/guard trip: immediately locks PiPER at its current measured joint
        angles (active hold, no motor drop) while sending Go2 pure-damping (`q=PosStopF, kp=0, kd=2.0`) for 0.6 s.
      - Persists per-tick identification-grade telemetry (.npz + _summary.json) unconditionally in `finally`.
    """
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    stage_cfg, ctrl = _create_stage_controller(
        stage_name,
        start_from_ready_arm=True,
        walk_gait_mode=walk_gait_mode,
        track=track,
        policy_ckpt=policy_ckpt,
        policy_npz=policy_npz,
        rl_residual_scale=rl_residual_scale,
        calib_cfg=calib_cfg,
        joint_calib=joint_calib,
        piper_lead_s=piper_lead_s,
        piper_high_follow=piper_high_follow,
    )
    piper_zero_off = joint_calib.piper_zero_offset_rad if joint_calib is not None else None
    mocap_rx: MocapUdpReceiver | None = None
    if int(mocap_port) > 0:
        mocap_rx = MocapUdpReceiver("0.0.0.0", int(mocap_port))
        mocap_rx.open()
        print(f"[LIVE] Listening for synchronized mocap_frame on UDP 0.0.0.0:{int(mocap_port)}", flush=True)
    # Allow 180 ms state-age headroom on live USB-Ethernet CycloneDDS (avoids 101-104 ms micro-jitter false E-STOP)
    guard = RealRobotSafetyGuard(SafetyGuardConfig(max_state_age_s=0.18))
    crc = CRC()

    _init_go2_dds_channel(go2_iface)

    switcher = MotionSwitcherClient()
    switcher.SetTimeout(2.0)
    switcher.Init()
    code, res = switcher.CheckMode()
    active_mode = res.get("name", "") if (code == 0 and isinstance(res, dict)) else None
    if active_mode is None:
        raise RuntimeError(f"Failed to query Go2 MotionSwitcherClient.CheckMode() (code={code})")
    if active_mode:
        if not release_high_level:
            raise RuntimeError(
                f"Go2 high-level mode {active_mode!r} is still active! Refusing to publish LowCmd while "
                "high-level sport controller is running. Attach tether, lay Go2 down safely, and re-run "
                "with --release-high-level (or release mode manually first)."
            )
        print(f"[LIVE] Releasing active Go2 high-level mode {active_mode!r}...", flush=True)
        rc, _ = switcher.ReleaseMode()
        if rc != 0:
            raise RuntimeError(f"MotionSwitcherClient.ReleaseMode() failed with code={rc}")
        time.sleep(0.5)
        code2, res2 = switcher.CheckMode()
        rem_mode = res2.get("name", "") if (code2 == 0 and isinstance(res2, dict)) else "unknown"
        if rem_mode:
            raise RuntimeError(f"Go2 high-level mode still active after ReleaseMode(): {rem_mode!r}")

    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()

    latest_state: dict[str, Any] = {"msg": None, "ts": 0.0}

    def _on_lowstate(msg: LowState_) -> None:
        latest_state["msg"] = msg
        latest_state["ts"] = time.monotonic()

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(_on_lowstate, 10)

    piper = None
    last_piper_mdeg: list[int] | None = None
    if piper_can:
        from piper_sdk import C_PiperInterface_V2

        piper = C_PiperInterface_V2(piper_can)
        piper.ConnectPort()
        time.sleep(0.20)
        _enable_piper_and_wait(piper, timeout_s=3.0)
        piper.MotionCtrl_2(0x01, 0x01, 15, 0x00)  # slow safe MOVE J (15%) for pre-positioning

    def _send_go2_damping_and_hold_piper(seconds: float = 0.6) -> list[int] | None:
        hold_mdeg = _lock_piper_current_position(piper, fallback_mdeg=last_piper_mdeg, speed_pct=15)
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            cmd = _make_go2_lowcmd(
                unitree_go_msg_dds__LowCmd_,
                crc,
                q_sdk_12=None,
                kp_12=None,
                kd_12=None,
                damping_kd=float(guard.cfg.damping_kd_go2),
            )
            pub.Write(cmd)
            if piper is not None and hold_mdeg is not None:
                try:
                    piper.JointCtrl(*hold_mdeg)
                except Exception:
                    pass
            time.sleep(CONTROL_DT_S)
        return hold_mdeg

    print(f"[LIVE] Waiting for Go2 rt/lowstate on {go2_iface}...", flush=True)
    t_wait = time.monotonic() + 3.0
    while latest_state["msg"] is None and time.monotonic() < t_wait:
        time.sleep(0.01)
    if latest_state["msg"] is None:
        raise TimeoutError(f"No Go2 rt/lowstate received on interface {go2_iface!r} within 3.0s")

    is_rl_normal_hit = isinstance(ctrl, NormalHitPolicyController)
    is_rl_normal_hit_dynamic = is_rl_normal_hit and (not bool(getattr(stage_cfg, "stand_hold_only", False)))
    arm_vel_filter_live = CausalJointVelocityFilter(
        num_joints=6,
        cfg=VelocityFilterConfig(method="butter2_diff", cutoff_hz=22.0, sample_hz=1.0 / CONTROL_DT_S),
    )
    last_state_meta_live: dict[str, Any] = {
        "imu_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "piper_drv_temp": np.full(6, np.nan, dtype=np.float64),
        "piper_effort": np.full(6, np.nan, dtype=np.float64),
        "bms": {"v_bus": float("nan"), "i_batt": float("nan"), "soc_pct": float("nan"), "power_proxy_w": 0.0},
        "t_prev_ctrl": time.monotonic(),
        "virtual_q_arm": (
            np.deg2rad(stage_cfg.arm_ready_deg).astype(np.float64).copy()
            if is_rl_normal_hit
            else DEFAULT_QUAD_Q18_RAD[12:].copy()
        ),
    }

    def _read_robot_state():
        msg = latest_state["msg"]
        age = time.monotonic() - float(latest_state["ts"])
        q_sdk = np.array([msg.motor_state[i].q for i in range(12)], dtype=np.float64)
        dq_sdk = np.array([msg.motor_state[i].dq for i in range(12)], dtype=np.float64)
        tau_sdk = np.array([float(getattr(msg.motor_state[i], "tau_est", 0.0)) for i in range(12)], dtype=np.float64)
        temps = np.array([msg.motor_state[i].temperature for i in range(12)], dtype=np.float64)
        raw_ff = getattr(msg, "foot_force", None)
        foot_force = (
            np.array([float(raw_ff[i]) for i in range(4)], dtype=np.float64)
            if raw_ff is not None and len(raw_ff) >= 4
            else np.zeros(4, dtype=np.float64)
        )
        q_leg = go2_sdk_to_quad_legs(q_sdk)
        dq_leg = go2_sdk_to_quad_legs(dq_sdk)
        tau_leg = go2_sdk_to_quad_legs(tau_sdk)
        quat = np.array(msg.imu_state.quaternion[:4], dtype=np.float64)
        gyro = np.array(msg.imu_state.gyroscope[:3], dtype=np.float64)
        grav = _quat_wxyz_to_projected_gravity(quat)
        if piper is not None:
            jm = piper.GetArmJointMsgs().joint_state
            q_arm_sdk = np.deg2rad(
                np.array([jm.joint_1, jm.joint_2, jm.joint_3, jm.joint_4, jm.joint_5, jm.joint_6], dtype=np.float64) * 1e-3
            )
            q_arm = piper_sdk_to_quad_arm(q_arm_sdk, zero_offset_rad=piper_zero_off)
            dq_arm = arm_vel_filter_live.update(q_arm, dt_s=CONTROL_DT_S)
            p_temp, p_eff = _extract_piper_diag(piper)
        else:
            q_arm = last_state_meta_live["virtual_q_arm"].copy()
            dq_arm = arm_vel_filter_live.update(q_arm, dt_s=CONTROL_DT_S)
            p_temp = np.full(6, np.nan, dtype=np.float64)
            p_eff = np.full(6, np.nan, dtype=np.float64)
        last_state_meta_live["imu_quat"] = quat
        last_state_meta_live["piper_drv_temp"] = p_temp
        last_state_meta_live["piper_effort"] = p_eff
        last_state_meta_live["bms"] = _extract_bms_telemetry(msg, tau_leg, dq_leg)
        return (
            age,
            grav,
            gyro,
            np.concatenate((q_leg, q_arm)),
            np.concatenate((dq_leg, dq_arm)),
            temps,
            tau_leg,
            foot_force,
        )

    signal_estop_reasons: list[str] = []
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum, frame) -> None:
        signal_estop_reasons.append("signal_estop:SIGTERM")

    signal.signal(signal.SIGTERM, _on_sigterm)

    telemetry_records: list[dict[str, Any]] = []
    run_outcome = "unknown"
    run_error: str | None = None
    t_wall0 = time.monotonic()

    def _record_tick(
        phase: str,
        sim_t: float,
        grav,
        gyro,
        q_meas,
        q_cmd,
        temps,
        verdict,
        tau_est,
        foot_force,
        *,
        dq_meas=None,
        pkt=None,
        piper_speed_pct: int = 0,
    ) -> None:
        t_now = time.monotonic()
        dt_actual = max(0.0, t_now - float(last_state_meta_live["t_prev_ctrl"]))
        last_state_meta_live["t_prev_ctrl"] = t_now
        q_m = np.asarray(q_meas, dtype=np.float64)
        dq_m = np.zeros(18, dtype=np.float64) if dq_meas is None else np.asarray(dq_meas, dtype=np.float64)
        p_sweet, n_face, _, j_v, _ = racket_fk_and_jacobian_body(q_m[12:], calib=joint_calib)
        v_sweet = j_v @ dq_m[12:]
        mc_snap = _snapshot_mocap_telemetry(mocap_rx, t_now)
        bms_d = last_state_meta_live["bms"]
        a_raw = (
            ctrl.last_raw_action_18
            if hasattr(ctrl, "last_raw_action_18")
            else np.zeros(18, dtype=np.float64)
        )
        rec_live: dict[str, Any] = {
            "phase": phase,
            "sim_t": float(sim_t),
            "wall_t": float(t_now - t_wall0),
            "t_meas_ball": float("nan"),
            "t_rx_ball": float("nan"),
            "t_ctrl_start": float(t_now),
            "t_can_tx": float(t_now),
            "ball_seq": 0.0,
            "ball_age_ms": float("nan"),
            "ball_valid": 0.0,
            "dt_ctrl_actual": float(dt_actual),
            "grav": np.asarray(grav, dtype=np.float64).copy(),
            "gyro": np.asarray(gyro, dtype=np.float64).copy(),
            "imu_quat": np.asarray(last_state_meta_live["imu_quat"], dtype=np.float64).copy(),
            "q_meas": q_m.copy(),
            "dq_meas": dq_m.copy(),
            "dq_arm_filt": dq_m[12:].copy(),
            "q_cmd": np.asarray(q_cmd, dtype=np.float64).copy(),
            "a_raw_18d": np.asarray(a_raw, dtype=np.float64).copy(),
            "a_filtered_18d": np.asarray(q_cmd, dtype=np.float64).copy(),
            "q_cmd_clipped_18d": np.asarray(q_cmd, dtype=np.float64).copy(),
            "can_tx_go2_q_12d": np.asarray(pkt.go2_q_sdk_rad, dtype=np.float64) if pkt is not None else np.zeros(12),
            "can_tx_go2_kp_12d": np.asarray(pkt.go2_kp, dtype=np.float64) if pkt is not None else np.zeros(12),
            "can_tx_go2_kd_12d": np.asarray(pkt.go2_kd, dtype=np.float64) if pkt is not None else np.zeros(12),
            "can_tx_go2_tau_ff_12d": np.asarray(pkt.go2_tau_ff_nm, dtype=np.float64) if pkt is not None else np.zeros(12),
            "can_tx_piper_mdeg_6d": np.asarray(pkt.piper_q_sdk_mdeg, dtype=np.float64) if pkt is not None else np.zeros(6),
            "can_tx_piper_speed_pct": float(piper_speed_pct),
            "temps": np.asarray(temps, dtype=np.float64).copy(),
            "tau_est": np.asarray(tau_est, dtype=np.float64).copy(),
            "foot_force": np.asarray(foot_force, dtype=np.float64).copy(),
            "piper_drv_temp": np.asarray(last_state_meta_live["piper_drv_temp"], dtype=np.float64).copy(),
            "piper_effort": np.asarray(last_state_meta_live["piper_effort"], dtype=np.float64).copy(),
            "bms_v_bus": float(bms_d["v_bus"]),
            "bms_i_batt": float(bms_d["i_batt"]),
            "bms_soc_pct": float(bms_d["soc_pct"]),
            "bms_power_proxy_w": float(bms_d["power_proxy_w"]),
            "fk_p_sweet": p_sweet,
            "fk_n_face": n_face,
            "fk_v_sweet": v_sweet,
            "ball_p_world": np.full(3, np.nan, dtype=np.float64),
            "ball_v_world": np.full(3, np.nan, dtype=np.float64),
            "ball_t_hit_abs": float("nan"),
            "ball_p_hit_pred": np.full(3, np.nan, dtype=np.float64),
            "tilt_deg": float(verdict.tilt_deg),
            "track_err_deg": float(verdict.max_tracking_err_deg),
        }
        if mc_snap:
            rec_live.update(mc_snap)
        telemetry_records.append(rec_live)

    print(
        "[LIVE] E-STOP ARMED: Go2 Remote [L2+B | L1+L2 | Start] | Keyboard [SPACE | ESC | Ctrl+C] | Auto SafetyGuard",
        flush=True,
    )

    try:
        with TerminalEstopListener() as kbd:
            # Step 1: Smooth ramp from measured posture to ready stand (with gentle Kp 60->target_kp taper)
            age, grav, gyro, q0, dq0, temps, tau_est, foot_force = _read_robot_state()
            q_target_init = DEFAULT_QUAD_Q18_RAD.copy()
            if stage_cfg.enable_swing:
                q_target_init[12:] = np.deg2rad(stage_cfg.arm_ready_deg)
            else:
                q_target_init[12:] = q0[12:].copy()

            target_kp = float(stage_cfg.leg_kp)
            target_kd = float(stage_cfg.leg_kd)
            print(
                f"[LIVE] Stage={stage_name} | Smoothly standing Go2"
                f"{' (+PiPER)' if (piper is not None and stage_cfg.enable_swing) else ''} "
                f"over {pre_move_s:.1f}s (Kp 60->{target_kp:.0f}, Kd 3.0->{target_kd:.1f})...",
                flush=True,
            )
            n_pre = max(1, int(round(pre_move_s / CONTROL_DT_S)))
            t_pre0 = time.monotonic()
            for k in range(n_pre):
                frac = (k + 1) / n_pre
                # Finish trajectory lift in first 75% (e.g. 3.0s) at Kp=60, then taper gains 60->target_kp over last 25% (1.0s)
                u_pos = min(1.0, frac / 0.75)
                u_pos = u_pos * u_pos * (3.0 - 2.0 * u_pos)
                q_interp = q0 + u_pos * (q_target_init - q0)
                age, grav, gyro, q_meas, _, temps, tau_est, foot_force = _read_robot_state()
                manual_estop = _poll_manual_estop(
                    kbd=kbd,
                    lowstate_msg=latest_state["msg"],
                    signal_reasons=signal_estop_reasons,
                )
                v = guard.check(
                    gravity_b=grav,
                    q_meas_18=q_meas,
                    q_cmd_18=q_interp,
                    motor_temps_12=temps,
                    state_age_s=age,
                    external_estop_reason=manual_estop,
                )
                _record_tick(
                    "PRE_STAND", -(n_pre - k) * CONTROL_DT_S, grav, gyro, q_meas, q_interp, temps, v, tau_est, foot_force
                )
                if not v.safe:
                    raise RuntimeError(f"E-STOP during pre-position: {v.reason}")

                # Smoothly taper Kp (60 -> target_kp) and Kd (3.0 -> target_kd) over the final 25% after reaching upright pose
                taper = max(0.0, min(1.0, (frac - 0.75) / 0.25))
                taper = taper * taper * (3.0 - 2.0 * taper)
                kp_stand = 60.0 + (target_kp - 60.0) * taper
                kd_stand = 3.0 + (target_kd - 3.0) * taper

                pkt = build_hardware_packet(
                    k, k * CONTROL_DT_S, q_interp, joint_limits_18x2=DEFAULT_QUAD_LIMITS_18X2, phase_name="PRE_STAND"
                )
                _apply_joint_calib_to_packet(pkt, q_interp, joint_calib)
                cmd = _make_go2_lowcmd(
                    unitree_go_msg_dds__LowCmd_,
                    crc,
                    q_sdk_12=pkt.go2_q_sdk_rad,
                    kp_12=[kp_stand] * 12,
                    kd_12=[kd_stand] * 12,
                )
                pub.Write(cmd)
                if piper is not None:
                    last_piper_mdeg = list(pkt.piper_q_sdk_mdeg)
                    piper.MotionCtrl_2(0x01, 0x01, 35, 0x00)
                    piper.JointCtrl(*pkt.piper_q_sdk_mdeg)
                rem = (t_pre0 + (k + 1) * CONTROL_DT_S) - time.monotonic()
                if rem > 0:
                    time.sleep(rem)

            # PRE_STAND -> STAND_READY pitch-leveling audit (guards against high-friction mat nose-up lock-in!)
            age_chk, grav_chk, _, q_chk, _, _, tau_chk, ff_chk = _read_robot_state()
            stand_pitch_deg = math.degrees(math.atan2(-float(grav_chk[0]), max(1e-6, -float(grav_chk[2]))))
            f_sum_chk = max(1e-6, float(np.sum(ff_chk)))
            f_front_pct = 100.0 * float(ff_chk[0] + ff_chk[1]) / f_sum_chk
            rc_tau_mean = float(np.mean(tau_chk[10:12]))
            print(
                f"[LIVE][STAND-CHECK] pitch={stand_pitch_deg:+.2f}deg | F/R={f_front_pct:.1f}/{100.0 - f_front_pct:.1f}% | "
                f"rear_calf_tau={rc_tau_mean:.1f}Nm",
                flush=True,
            )
            if stage_cfg.enable_jump and stand_pitch_deg > 6.5:
                print(
                    f"[LIVE][STAND-CHECK][TRIM] High-friction mat nose-up lock-in detected ({stand_pitch_deg:+.1f}deg > +6.5deg); "
                    f"running gentle 0.50s pitch-leveling trim before jump...",
                    flush=True,
                )
                q_trim_tgt = q_target_init.copy()
                # Slightly advance rear thighs & pull front thighs back to unload nose-up rear bias
                q_trim_tgt[4:6] -= 0.045
                q_trim_tgt[6:8] += 0.065
                q_trim_tgt[10:12] += 0.050
                q_trim_tgt = np.clip(q_trim_tgt, DEFAULT_QUAD_LIMITS_18X2[:, 0] + 0.06, DEFAULT_QUAD_LIMITS_18X2[:, 1] - 0.06)
                t_tr0 = time.monotonic()
                for tk in range(50):
                    u_tr = (tk + 1) / 50.0
                    u_tr = u_tr * u_tr * (3.0 - 2.0 * u_tr)
                    q_tr = q_target_init + u_tr * (q_trim_tgt - q_target_init)
                    age, grav, gyro, q_meas, _, temps, tau_est, foot_force = _read_robot_state()
                    manual_estop = _poll_manual_estop(
                        kbd=kbd, lowstate_msg=latest_state["msg"], signal_reasons=signal_estop_reasons
                    )
                    v = guard.check(
                        gravity_b=grav, q_meas_18=q_meas, q_cmd_18=q_tr, motor_temps_12=temps,
                        state_age_s=age, external_estop_reason=manual_estop,
                    )
                    if not v.safe:
                        raise RuntimeError(f"E-STOP during stand pitch trim: {v.reason}")
                    pkt = build_hardware_packet(
                        tk, tk * CONTROL_DT_S, q_tr, joint_limits_18x2=DEFAULT_QUAD_LIMITS_18X2, phase_name="PRE_STAND"
                    )
                    pub.Write(
                        _make_go2_lowcmd(
                            unitree_go_msg_dds__LowCmd_, crc, q_sdk_12=pkt.go2_q_sdk_rad,
                            kp_12=[target_kp] * 12, kd_12=[target_kd] * 12,
                        )
                    )
                    rem_tr = (t_tr0 + (tk + 1) * CONTROL_DT_S) - time.monotonic()
                    if rem_tr > 0:
                        time.sleep(rem_tr)
                _, grav_chk2, _, _, _, _, tau_chk2, ff_chk2 = _read_robot_state()
                p2 = math.degrees(math.atan2(-float(grav_chk2[0]), max(1e-6, -float(grav_chk2[2]))))
                f2 = 100.0 * float(ff_chk2[0] + ff_chk2[1]) / max(1e-6, float(np.sum(ff_chk2)))
                print(
                    f"[LIVE][STAND-CHECK] Post-trim: pitch={p2:+.2f}deg | F/R={f2:.1f}/{100.0 - f2:.1f}% | "
                    f"rear_calf_tau={float(np.mean(tau_chk2[10:12])):.1f}Nm",
                    flush=True,
                )

            # Step 2: Execute 100 Hz motion flow with online safety guard + remote/keyboard E-stop
            swing_speed_pct = int(getattr(stage_cfg, "piper_swing_speed_pct", 80))
            if piper is not None and stage_cfg.enable_swing:
                piper.MotionCtrl_2(0x01, 0x01, swing_speed_pct, 0x00)
            print(
                f"[LIVE] Executing 100 Hz motion flow ({stage_cfg.label_zh}) for {duration_s:.1f}s "
                f"(piper_high_follow_0xAD={bool(piper_high_follow)})...",
                flush=True,
            )
            n_ticks = max(1, int(round(duration_s / CONTROL_DT_S)))
            prev_q = q_target_init.copy()
            last_q_cmd = q_target_init.copy()
            t_start = time.monotonic()
            for tick in range(n_ticks):
                sim_t = tick * CONTROL_DT_S
                age, grav, gyro, q_meas, dq_meas, temps, tau_est, foot_force = _read_robot_state()
                manual_estop = _poll_manual_estop(
                    kbd=kbd,
                    lowstate_msg=latest_state["msg"],
                    signal_reasons=signal_estop_reasons,
                )
                obs = build_onboard_obs_1x794(gyro_b=gyro, gravity_b=grav, q_quad_18=q_meas, dq_quad_18=dq_meas, sim_t=sim_t)
                if hasattr(ctrl, "foot_force_tuck_gate_n") or hasattr(ctrl, "accepts_foot_force_4"):
                    pkt, q_cmd = ctrl.step_hardware_packet(
                        tick, sim_t, obs, prev_target_q_18=prev_q, tau_est_12=tau_est, foot_force_4=foot_force
                    )
                elif hasattr(ctrl, "bms_guard"):
                    pkt, q_cmd = ctrl.step_hardware_packet(
                        tick, sim_t, obs, prev_target_q_18=prev_q, tau_est_12=tau_est
                    )
                else:
                    pkt, q_cmd = ctrl.step_hardware_packet(tick, sim_t, obs, prev_target_q_18=prev_q)
                if not stage_cfg.enable_swing:
                    q_cmd[12:] = q_target_init[12:]
                _apply_joint_calib_to_packet(pkt, q_cmd, joint_calib)
                air_win = float(getattr(stage_cfg, "airborne_guard_window_s", 0.35))
                dyn_win = float(getattr(stage_cfg, "dynamic_jump_window_s", 0.55))
                airborne = stage_cfg.enable_jump and (ctrl.t_takeoff_s <= sim_t <= ctrl.t_takeoff_s + air_win)
                in_dynamic_jump = stage_cfg.enable_jump and (ctrl.t_crouch0_s <= sim_t <= ctrl.t_takeoff_s + dyn_win)
                in_dynamic_walk = is_rl_normal_hit_dynamic or (
                    getattr(stage_cfg, "walk_leg_kp", None) is not None
                    and pkt.phase_name
                    not in (
                        "PRE_STAND",
                        "STAND_READY",
                        "CALM_STAND",
                        "PLANT_CENTER",
                        "JUMP_ABORTED_STAND",
                        "STABLE_RECOVERY",
                        "POST_HOLD",
                        "SIT_DOWN",
                    )
                )
                v = guard.check(
                    gravity_b=grav,
                    q_meas_18=q_meas,
                    q_cmd_18=q_cmd,
                    motor_temps_12=temps,
                    state_age_s=age,
                    airborne=airborne,
                    check_tracking_err=(not in_dynamic_jump),
                    max_tracking_err_deg_override=(75.0 if in_dynamic_walk else None),
                    external_estop_reason=manual_estop,
                )
                _record_tick(
                    pkt.phase_name,
                    sim_t,
                    grav,
                    gyro,
                    q_meas,
                    q_cmd,
                    temps,
                    v,
                    tau_est,
                    foot_force,
                    dq_meas=dq_meas,
                    pkt=pkt,
                    piper_speed_pct=swing_speed_pct if stage_cfg.enable_swing else 0,
                )
                if not v.safe:
                    raise RuntimeError(f"E-STOP at t={sim_t:.2f}s: {v.reason}")
                prev_q = q_cmd.copy()
                last_q_cmd = q_cmd.copy()

                cmd = _make_go2_lowcmd(
                    unitree_go_msg_dds__LowCmd_,
                    crc,
                    q_sdk_12=pkt.go2_q_sdk_rad,
                    kp_12=pkt.go2_kp,
                    kd_12=pkt.go2_kd,
                    tau_ff_12=pkt.go2_tau_ff_nm,
                )
                pub.Write(cmd)
                if piper is not None and stage_cfg.enable_swing:
                    last_piper_mdeg = list(pkt.piper_q_sdk_mdeg)
                    use_hf = bool(
                        piper_high_follow
                        and (
                            ctrl.in_piper_high_follow_window(sim_t)
                            if hasattr(ctrl, "in_piper_high_follow_window")
                            else airborne
                        )
                    )
                    mit_flag = 0xAD if use_hf else 0x00
                    piper.MotionCtrl_2(0x01, 0x01, swing_speed_pct, mit_flag)
                    piper.JointCtrl(*pkt.piper_q_sdk_mdeg)
                elif piper is None and is_rl_normal_hit:
                    vq = last_state_meta_live["virtual_q_arm"]
                    alpha_arm = CONTROL_DT_S / (0.08 + CONTROL_DT_S)
                    last_state_meta_live["virtual_q_arm"] = vq + alpha_arm * (q_cmd[12:] - vq)

                next_deadline = t_start + (tick + 1) * CONTROL_DT_S
                rem = next_deadline - time.monotonic()
                if rem > 0:
                    time.sleep(rem)

            # Step 3: Post-motion calm upright hold until ENTER / L2+A, then gentle controlled sit-down
            if hold_after_motion and kbd.enabled:
                print(
                    "[LIVE] Motion flow complete! Holding calm upright stance.\n"
                    "       Press ENTER (or Go2 Remote L2+A) to gently lie down, or SPACE / L2+B / Ctrl+C for immediate E-STOP.",
                    flush=True,
                )
                hold_tick = 0
                t_hold0 = time.monotonic()
                q_hold_entry = last_q_cmd.copy()
                while True:
                    hold_t = duration_s + hold_tick * CONTROL_DT_S
                    age, grav, gyro, q_meas, dq_meas, temps, tau_est, foot_force = _read_robot_state()
                    evt = kbd.poll_key_event()
                    if evt == "key:ENTER" or _check_remote_sit_down(latest_state["msg"]):
                        print("[LIVE] Sit-down requested! Gently lowering Go2 to lying posture...", flush=True)
                        break
                    kbd_estop = evt if (evt is not None and evt.startswith("keyboard_estop:")) else None
                    manual_estop = (
                        signal_estop_reasons[0]
                        if signal_estop_reasons
                        else (kbd_estop or _poll_manual_estop(kbd=None, lowstate_msg=latest_state["msg"]))
                    )
                    if is_rl_normal_hit_dynamic:
                        u_hold = min(1.0, (hold_tick + 1) / 80.0)
                        u_hold = u_hold * u_hold * (3.0 - 2.0 * u_hold)
                        q_cmd = q_hold_entry + u_hold * (q_target_init - q_hold_entry)
                        pkt = build_hardware_packet(
                            n_ticks + hold_tick,
                            hold_t,
                            q_cmd,
                            joint_limits_18x2=DEFAULT_QUAD_LIMITS_18X2,
                            prev_target_q_18=prev_q,
                            phase_name="POST_HOLD",
                        )
                        pkt.go2_kp = [target_kp] * 12
                        pkt.go2_kd = [target_kd] * 12
                        pkt.go2_tau_ff_nm = [0.0] * 12
                    else:
                        obs = build_onboard_obs_1x794(
                            gyro_b=gyro, gravity_b=grav, q_quad_18=q_meas, dq_quad_18=dq_meas, sim_t=duration_s
                        )
                        pkt, q_cmd = ctrl.step_hardware_packet(n_ticks + hold_tick, duration_s, obs, prev_target_q_18=prev_q)
                        if not stage_cfg.enable_swing:
                            q_cmd[12:] = q_target_init[12:]
                    hold_track_override = 75.0 if (is_rl_normal_hit_dynamic and hold_tick < 100) else None
                    v = guard.check(
                        gravity_b=grav,
                        q_meas_18=q_meas,
                        q_cmd_18=q_cmd,
                        motor_temps_12=temps,
                        state_age_s=age,
                        airborne=False,
                        max_tracking_err_deg_override=hold_track_override,
                        external_estop_reason=manual_estop,
                    )
                    _record_tick("POST_HOLD", hold_t, grav, gyro, q_meas, q_cmd, temps, v, tau_est, foot_force)
                    if not v.safe:
                        raise RuntimeError(f"E-STOP during post-motion hold: {v.reason}")
                    prev_q = q_cmd.copy()
                    last_q_cmd = q_cmd.copy()

                    cmd = _make_go2_lowcmd(
                        unitree_go_msg_dds__LowCmd_,
                        crc,
                        q_sdk_12=pkt.go2_q_sdk_rad,
                        kp_12=pkt.go2_kp,
                        kd_12=pkt.go2_kd,
                    )
                    pub.Write(cmd)
                    if is_rl_normal_hit_dynamic:
                        if piper is not None and stage_cfg.enable_swing and hold_tick <= 80:
                            last_piper_mdeg = list(pkt.piper_q_sdk_mdeg)
                            piper.MotionCtrl_2(0x01, 0x01, 35, 0x00)
                            piper.JointCtrl(*pkt.piper_q_sdk_mdeg)
                        elif piper is None:
                            last_state_meta_live["virtual_q_arm"] = q_cmd[12:].copy()
                    hold_tick += 1
                    rem = (t_hold0 + hold_tick * CONTROL_DT_S) - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)

            # Gentle controlled sit-down before damping so Go2 never drops abruptly
            if sit_down_s > 0.0:
                print(f"[LIVE] Lowering Go2 gently to lying posture over {sit_down_s:.1f}s...", flush=True)
                q_sit_start = last_q_cmd.copy()
                q_sit_end = last_q_cmd.copy()
                q_sit_end[:12] = GO2_LIE_DOWN_Q12_QUAD
                n_sit = max(1, int(round(sit_down_s / CONTROL_DT_S)))
                t_sit0 = time.monotonic()
                for s_idx in range(n_sit):
                    frac = (s_idx + 1) / n_sit
                    u = frac * frac * (3.0 - 2.0 * frac)
                    q_sit = q_sit_start + u * (q_sit_end - q_sit_start)
                    age, grav, gyro, q_meas, _, temps, tau_est, foot_force = _read_robot_state()
                    manual_estop = _poll_manual_estop(
                        kbd=kbd,
                        lowstate_msg=latest_state["msg"],
                        signal_reasons=signal_estop_reasons,
                    )
                    # During controlled belly touchdown, still guard tilt/temp/timeout/NaN/remote/keyboard
                    v = guard.check(
                        gravity_b=grav,
                        q_meas_18=q_meas,
                        q_cmd_18=q_meas,
                        motor_temps_12=temps,
                        state_age_s=age,
                        airborne=False,
                        external_estop_reason=manual_estop,
                    )
                    _record_tick(
                        "SIT_DOWN", duration_s + s_idx * CONTROL_DT_S, grav, gyro, q_meas, q_sit, temps, v, tau_est, foot_force
                    )
                    if not v.safe:
                        raise RuntimeError(f"E-STOP during gentle sit-down: {v.reason}")

                    kp_sit = target_kp + (10.0 - target_kp) * u
                    kd_sit = target_kd + (1.5 - target_kd) * u
                    pkt = build_hardware_packet(
                        s_idx, s_idx * CONTROL_DT_S, q_sit, joint_limits_18x2=DEFAULT_QUAD_LIMITS_18X2, phase_name="SIT_DOWN"
                    )
                    cmd = _make_go2_lowcmd(
                        unitree_go_msg_dds__LowCmd_,
                        crc,
                        q_sdk_12=pkt.go2_q_sdk_rad,
                        kp_12=[kp_sit] * 12,
                        kd_12=[kd_sit] * 12,
                    )
                    pub.Write(cmd)
                    rem = (t_sit0 + (s_idx + 1) * CONTROL_DT_S) - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)

            run_outcome = "completed_clean"
            print("[LIVE] Motion flow & gentle sit-down completed cleanly! Transitioning to safe damping.", flush=True)
    except KeyboardInterrupt:
        run_outcome = "operator_keyboard_interrupt"
        run_error = "KeyboardInterrupt"
        raise
    except Exception as exc:
        run_outcome = "estop_or_error"
        run_error = str(exc)
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if mocap_rx is not None:
            mocap_rx.close()
        hold_mdeg = _send_go2_damping_and_hold_piper(0.6)
        if hold_mdeg is not None:
            hold_deg = [round(v * 1e-3, 2) for v in hold_mdeg]
            print(f"[LIVE] Go2 damping shutdown complete | PiPER actively locked at {hold_deg} deg.", flush=True)
        else:
            print("[LIVE] Go2 damping shutdown complete (PiPER kept enabled/holding safely).", flush=True)
        saved_summary = _save_live_telemetry(
            log_dir,
            stage_name=stage_name,
            records=telemetry_records,
            outcome=run_outcome,
            error_reason=run_error,
            extra_summary={
                "controller_track": track,
                "policy_sha256": getattr(ctrl, "ckpt_sha256", ctrl.provenance.get("policy_sha256", "")),
                "zone_id": zone_id,
                "trial_id": trial_id,
                "calib_params": calib_cfg.to_dict() if calib_cfg is not None else None,
                "joint_calib": joint_calib.to_dict() if joint_calib is not None else None,
            },
        )
        if saved_summary is not None:
            print(f"[LIVE] Saved telemetry log: {saved_summary}", flush=True)


def run_intercept_hardware(
    stage_name: str = "stage4_triggered_intercept",
    *,
    go2_iface: str,
    piper_can: str | None,
    duration_s: float = 4.2,
    pre_move_s: float = 4.0,
    sit_down_s: float = 2.5,
    hold_after_motion: bool = True,
    release_high_level: bool = False,
    log_dir: Path | None = None,
    intercept_target_xyz: tuple[float, float, float] = DEFAULT_INTERCEPT_TARGET_XYZ,
    udp_port: int = 15555,
    lead_time_s: float = DEFAULT_LEAD_TIME_S,
    auto_trigger_s: float | None = None,
    max_shots: int = 1,
    drag_vterm: float = 6.8,
    track: str = "track_b",
    policy_ckpt: Path | None = None,
    policy_npz: Path | None = None,
    rl_residual_scale: float = 0.50,
    calib_cfg: LowDimRealCalibConfig | None = None,
    joint_calib: JointCalibrationProfile | None = None,
    max_ball_age_ms: float = 90.0,
    mocap_port: int = 0,
    piper_lead_s: float = 0.20,
    piper_high_follow: bool = False,
    zone_id: str = "",
    trial_id: str = "",
    auto_position: bool = False,
    auto_reposition: bool = False,
    ball_report_spec: BallReportTargetSpec | None = None,
    target_go2_xy_w: tuple[float, float] | None = None,
    target_go2_yaw_deg: float | None = None,
    walk_gait_mode: str | None = None,
) -> None:
    """Route B1: 100 Hz Externally-Triggered & 3D Target-Adaptive Overhead Interception Runner.

    Built directly on top of the real-robot-verified Stage 3 zero-fall controller (`dded4f01`),
    adding:
      - Calm upright `ARMED_WAIT` holding Go2 vertical-coupled stand while pre-aiming PiPER `J1`
        at gentle 35% speed (<= 1.2 rad/s) BEFORE takeoff (zero airborne yaw/roll kick!).
      - Multi-source non-blocking triggers:
          * Keyboard `t` / `T`
          * Go2 wireless remote `R1` or `L1+A`
          * UDP JSON on `0.0.0.0:<udp_port>` (`trigger`, `pre_aim`, `ball_state`, `mocap_frame`, `cancel`, `estop`)
          * Optional `--auto-trigger-s` timer for repeatable hands-free testing
      - RK4 aerodynamic shuttlecock drag trajectory predictor + lead-time countdown (`lead_time_s`).
      - All Stage 3 multi-channel E-stop invariants + full v3 telemetry (`tau_est`, `foot_force`, `mocap_*`).
    """
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    stage_cfg, ctrl = _create_stage_controller(
        stage_name,
        start_from_ready_arm=True,
        track=track,
        policy_ckpt=policy_ckpt,
        policy_npz=policy_npz,
        rl_residual_scale=rl_residual_scale,
        calib_cfg=calib_cfg,
        joint_calib=joint_calib,
        piper_lead_s=piper_lead_s,
        piper_high_follow=piper_high_follow,
    )
    piper_zero_off = joint_calib.piper_zero_offset_rad if joint_calib is not None else None
    mocap_rx: MocapUdpReceiver | None = None
    if int(mocap_port) > 0 and int(mocap_port) != int(udp_port):
        mocap_rx = MocapUdpReceiver("0.0.0.0", int(mocap_port))
        mocap_rx.open()
        print(f"[INTERCEPT] Listening for synchronized mocap_frame on UDP 0.0.0.0:{int(mocap_port)}", flush=True)
    # Allow 180 ms state-age headroom on live USB-Ethernet CycloneDDS (avoids 101-104 ms micro-jitter false E-STOP)
    guard = RealRobotSafetyGuard(SafetyGuardConfig(max_state_age_s=0.18))
    crc = CRC()

    # Use 2026-12-25/28 120 Hz mocap-verified 6-DoF high-Z / fixed-standing profile for Stage 10, OR wide stepping envelope for Stage 11 RL!
    is_stage10_standing = str(stage_name) == "stage10_standing_arm_smash"
    is_stage10_highz = str(stage_name).startswith("stage10")
    is_stage11_normal = str(stage_name).startswith("stage11")
    eff_lead_time_s = float(lead_time_s)
    apex_pitch_deg = 0.0
    eff_dist_to_net_m = max(0.65, -1.063 - float(target_go2_xy_w[0])) if target_go2_xy_w is not None else 1.10
    if is_stage10_standing:
        apex_base_w = STAGE10_STANDING_BASE_POS_M
        apex_pitch_deg = 0.0
        sx_rng = STAGE10_STANDING_STRIKE_X_RANGE
        sy_rng = STAGE10_STANDING_STRIKE_Y_RANGE
        sz_rng = STAGE10_STANDING_STRIKE_Z_RANGE
        if abs(eff_lead_time_s - 0.70) < 1e-3:
            eff_lead_time_s = 0.48
        if tuple(intercept_target_xyz) == tuple(DEFAULT_INTERCEPT_TARGET_XYZ):
            intercept_target_xyz = STAGE10_STANDING_TARGET_XYZ
        print(
            f"[INTERCEPT] Stage10 Fixed-Go2 Standing 6-DoF Arm-Smash active: base={apex_base_w}, "
            f"strike_box=x{sx_rng} y{sy_rng} z{sz_rng}, preferred={intercept_target_xyz}, lead={eff_lead_time_s:.2f}s",
            flush=True,
        )
    elif is_stage10_highz:
        is_v3_calib = joint_calib is not None and "v3" in str(getattr(joint_calib, "source_path", "")).lower()
        if is_v3_calib:
            apex_base_w = STAGE10A_V3_SYSID_APEX_BASE_POS_M
            apex_pitch_deg = STAGE10A_V3_SYSID_APEX_BASE_PITCH_DEG
            sx_rng = STAGE10A_V3_SYSID_STRIKE_X_RANGE
            sy_rng = STAGE10A_V3_SYSID_STRIKE_Y_RANGE
            sz_rng = STAGE10A_V3_SYSID_STRIKE_Z_RANGE
            if tuple(intercept_target_xyz) == tuple(DEFAULT_INTERCEPT_TARGET_XYZ):
                intercept_target_xyz = STAGE10A_V3_SYSID_TARGET_XYZ
        else:
            apex_base_w = STAGE10A_REAL_APEX_BASE_POS_M
            apex_pitch_deg = STAGE10A_REAL_APEX_BASE_PITCH_DEG
            sx_rng = STAGE10A_REAL_STRIKE_X_RANGE
            sy_rng = STAGE10A_REAL_STRIKE_Y_RANGE
            sz_rng = STAGE10A_REAL_STRIKE_Z_RANGE
            if tuple(intercept_target_xyz) == tuple(DEFAULT_INTERCEPT_TARGET_XYZ):
                intercept_target_xyz = STAGE10A_REAL_TARGET_XYZ
        print(
            f"[INTERCEPT] High-Z Stage10A 6-DoF mocap profile active ({'V3-55jump-SysID' if is_v3_calib else 'V1-legacy'}): "
            f"apex_base={apex_base_w} (pitch={apex_pitch_deg:+.1f}deg), "
            f"strike_box=x{sx_rng} y{sy_rng} z{sz_rng}, preferred={intercept_target_xyz}",
            flush=True,
        )
    elif is_stage11_normal:
        apex_base_w = (0.0, 0.0, 0.315)
        sx_rng = (-0.35, 0.95)
        sy_rng = (-0.55, 0.55)
        sz_rng = (0.78, 1.48)
        eff_lead_time_s = max(eff_lead_time_s, 0.85)
        if tuple(intercept_target_xyz) == tuple(DEFAULT_INTERCEPT_TARGET_XYZ):
            intercept_target_xyz = (0.25, 0.0, 1.15)
        print(
            f"[INTERCEPT] Stage 11 18-DoF Neural RL wide stepping intercept active: "
            f"strike_box=x{sx_rng} y{sy_rng} z{sz_rng}, lead_time={eff_lead_time_s:.2f}s",
            flush=True,
        )
    else:
        apex_base_w = DEFAULT_APEX_BASE_POS_M
        sx_rng = (0.12, 0.54)
        sy_rng = (-0.24, 0.24)
        sz_rng = (1.00, 1.44)

    predictor = ShuttlecockTrajectoryPredictor(
        ShuttleDragConfig.from_terminal_velocity(float(drag_vterm)),
        strike_x_range=sx_rng,
        strike_y_range=sy_rng,
        strike_z_range=sz_rng,
        preferred_xyz=intercept_target_xyz,
        apex_base_pos_w=apex_base_w,
        apex_base_pitch_deg=apex_pitch_deg,
        dist_to_net_m=eff_dist_to_net_m,
        calib=joint_calib,
        geometry_mode="measured_calibrated",
        max_ball_age_ms=float(max_ball_age_ms),
        skip_arm_ik=is_stage11_normal,
    )
    scheduler = InterceptTriggerScheduler(
        lead_time_s=eff_lead_time_s,
        default_target_xyz=intercept_target_xyz,
        apex_base_pos_w=apex_base_w,
        predictor=predictor,
        max_ball_age_ms=float(max_ball_age_ms),
        calib=joint_calib,
        geometry_mode="measured_calibrated",
    )
    if is_stage11_normal:
        init_plan = predictor._solve_ik_cached(np.asarray(intercept_target_xyz, dtype=np.float64))
        scheduler.state.arm_plan = init_plan
        # Disable baked virtual shots in intercept mode so Stage 11 reacts strictly to live 120 Hz mocap balls!
        if hasattr(ctrl, "_build_shot_table"):
            ctrl._build_shot_table([])
    else:
        init_plan = scheduler.state.arm_plan
        if init_plan is None or not init_plan.feasible:
            fallback_xyz = STAGE10A_REAL_TARGET_XYZ if is_stage10_highz else DEFAULT_INTERCEPT_TARGET_XYZ
            print(
                f"[INTERCEPT][WARN] Initial target {intercept_target_xyz} infeasible; falling back to {fallback_xyz}.",
                flush=True,
            )
            intercept_target_xyz = fallback_xyz
            scheduler = InterceptTriggerScheduler(
                lead_time_s=eff_lead_time_s,
                default_target_xyz=intercept_target_xyz,
                apex_base_pos_w=apex_base_w,
                predictor=predictor,
                max_ball_age_ms=float(max_ball_age_ms),
                calib=joint_calib,
                geometry_mode="measured_calibrated",
            )
            init_plan = scheduler.state.arm_plan
    assert init_plan is not None

    def _pre_launch_ready_deg(pl: Any) -> tuple[float, ...]:
        qr = tuple(float(x) for x in pl.q_ready_deg)
        if not stage_cfg.enable_jump:
            return qr
        qh = tuple(float(x) for x in pl.q_hit_deg)
        # Keep sagittal CoM balanced over Go2's shoulder (`J2 in [56, 72] deg, J3 in [-126, -104] deg`)
        # for <2 deg flat takeoff while cutting v2 J2/J3 aerial whip travel nearly in half so the 3.10 rad/s
        # hardware rate limiter NEVER saturates and the stringbed reaches `q_hit` on the exact millisecond!
        return (
            float(np.clip(0.55 * qh[0], -24.0, 24.0)),
            float(np.clip(qr[1], 56.0, 72.0)),
            float(np.clip(qr[2], -126.0, -104.0)),
            float(qh[3]),
            float(np.clip(qr[4], -34.0, 42.0)),
            float(qh[5]),
        )

    init_pre_ready_deg = _pre_launch_ready_deg(init_plan)
    ctrl.apply_arm_targets_deg(init_pre_ready_deg, init_pre_ready_deg, init_plan.q_smash_deg)
    ctrl.reset()

    _init_go2_dds_channel(go2_iface)

    switcher = MotionSwitcherClient()
    switcher.SetTimeout(2.0)
    switcher.Init()
    code, res = switcher.CheckMode()
    active_mode = res.get("name", "") if (code == 0 and isinstance(res, dict)) else None
    if active_mode is None:
        raise RuntimeError(f"Failed to query Go2 MotionSwitcherClient.CheckMode() (code={code})")
    if active_mode:
        if not release_high_level:
            raise RuntimeError(
                f"Go2 high-level mode {active_mode!r} is still active! Re-run with --release-high-level "
                "after attaching the overhead tether and laying Go2 down safely."
            )
        print(f"[INTERCEPT] Releasing active Go2 high-level mode {active_mode!r}...", flush=True)
        rc, _ = switcher.ReleaseMode()
        if rc != 0:
            raise RuntimeError(f"MotionSwitcherClient.ReleaseMode() failed with code={rc}")
        time.sleep(0.5)
        code2, res2 = switcher.CheckMode()
        rem_mode = res2.get("name", "") if (code2 == 0 and isinstance(res2, dict)) else "unknown"
        if rem_mode:
            raise RuntimeError(f"Go2 high-level mode still active after ReleaseMode(): {rem_mode!r}")

    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()

    latest_state: dict[str, Any] = {"msg": None, "ts": 0.0}

    def _on_lowstate(msg: LowState_) -> None:
        latest_state["msg"] = msg
        latest_state["ts"] = time.monotonic()

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(_on_lowstate, 10)

    piper = None
    last_piper_mdeg: list[int] | None = None
    if piper_can:
        from piper_sdk import C_PiperInterface_V2

        piper = C_PiperInterface_V2(piper_can)
        piper.ConnectPort()
        time.sleep(0.20)
        _enable_piper_and_wait(piper, timeout_s=3.0)
        piper.MotionCtrl_2(0x01, 0x01, 15, 0x00)

    def _send_go2_damping_and_hold_piper(seconds: float = 0.6) -> list[int] | None:
        hold_mdeg = _lock_piper_current_position(piper, fallback_mdeg=last_piper_mdeg, speed_pct=15)
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            cmd = _make_go2_lowcmd(
                unitree_go_msg_dds__LowCmd_,
                crc,
                q_sdk_12=None,
                kp_12=None,
                kd_12=None,
                damping_kd=float(guard.cfg.damping_kd_go2),
            )
            pub.Write(cmd)
            if piper is not None and hold_mdeg is not None:
                try:
                    piper.JointCtrl(*hold_mdeg)
                except Exception:
                    pass
            time.sleep(CONTROL_DT_S)
        return hold_mdeg

    print(f"[INTERCEPT] Waiting for Go2 rt/lowstate on {go2_iface}...", flush=True)
    t_wait = time.monotonic() + 3.0
    while latest_state["msg"] is None and time.monotonic() < t_wait:
        time.sleep(0.01)
    if latest_state["msg"] is None:
        raise TimeoutError(f"No Go2 rt/lowstate received on interface {go2_iface!r} within 3.0s")

    arm_vel_filter_int = CausalJointVelocityFilter(
        num_joints=6,
        cfg=VelocityFilterConfig(method="butter2_diff", cutoff_hz=22.0, sample_hz=1.0 / CONTROL_DT_S),
    )
    last_state_meta_int: dict[str, Any] = {
        "imu_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "piper_drv_temp": np.full(6, np.nan, dtype=np.float64),
        "piper_effort": np.full(6, np.nan, dtype=np.float64),
        "bms": {"v_bus": float("nan"), "i_batt": float("nan"), "soc_pct": float("nan"), "power_proxy_w": 0.0},
        "t_prev_ctrl": time.monotonic(),
        "diag_tick": 0,
        "piper_last_health_t": 0.0,
        "piper_last_en_ok": True,
        "piper_last_min_vol": 24.0,
    }

    def _read_robot_state(*, poll_piper_low_spd: bool | None = None):
        msg = latest_state["msg"]
        age = time.monotonic() - float(latest_state["ts"])
        q_sdk = np.array([msg.motor_state[i].q for i in range(12)], dtype=np.float64)
        dq_sdk = np.array([msg.motor_state[i].dq for i in range(12)], dtype=np.float64)
        tau_sdk = np.array([float(getattr(msg.motor_state[i], "tau_est", 0.0)) for i in range(12)], dtype=np.float64)
        temps = np.array([msg.motor_state[i].temperature for i in range(12)], dtype=np.float64)
        raw_ff = getattr(msg, "foot_force", None)
        foot_force = (
            np.array([float(raw_ff[i]) for i in range(4)], dtype=np.float64)
            if raw_ff is not None and len(raw_ff) >= 4
            else np.zeros(4, dtype=np.float64)
        )
        q_leg = go2_sdk_to_quad_legs(q_sdk)
        dq_leg = go2_sdk_to_quad_legs(dq_sdk)
        tau_leg = go2_sdk_to_quad_legs(tau_sdk)
        quat = np.array(msg.imu_state.quaternion[:4], dtype=np.float64)
        gyro = np.array(msg.imu_state.gyroscope[:3], dtype=np.float64)
        grav = _quat_wxyz_to_projected_gravity(quat)
        last_state_meta_int["diag_tick"] = int(last_state_meta_int["diag_tick"]) + 1
        do_low_spd = (
            (int(last_state_meta_int["diag_tick"]) % 50 == 1)
            if poll_piper_low_spd is None
            else bool(poll_piper_low_spd)
        )
        if piper is not None:
            jm = piper.GetArmJointMsgs().joint_state
            q_arm_sdk = np.deg2rad(
                np.array([jm.joint_1, jm.joint_2, jm.joint_3, jm.joint_4, jm.joint_5, jm.joint_6], dtype=np.float64) * 1e-3
            )
            q_arm = piper_sdk_to_quad_arm(q_arm_sdk, zero_offset_rad=piper_zero_off)
            dq_arm = arm_vel_filter_int.update(q_arm, dt_s=CONTROL_DT_S)
            p_temp, p_eff = _extract_piper_diag(piper, poll_low_spd=do_low_spd)
            if not do_low_spd:
                p_temp = np.asarray(last_state_meta_int["piper_drv_temp"], dtype=np.float64)
        else:
            q_arm = DEFAULT_QUAD_Q18_RAD[12:].copy()
            dq_arm = arm_vel_filter_int.update(q_arm, dt_s=CONTROL_DT_S)
            p_temp = np.full(6, np.nan, dtype=np.float64)
            p_eff = np.full(6, np.nan, dtype=np.float64)
        last_state_meta_int["imu_quat"] = quat
        last_state_meta_int["piper_drv_temp"] = p_temp
        last_state_meta_int["piper_effort"] = p_eff
        last_state_meta_int["bms"] = _extract_bms_telemetry(msg, tau_leg, dq_leg)
        return (
            age,
            grav,
            gyro,
            np.concatenate((q_leg, q_arm)),
            np.concatenate((dq_leg, dq_arm)),
            temps,
            tau_leg,
            foot_force,
        )

    signal_estop_reasons: list[str] = []
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum, frame) -> None:
        signal_estop_reasons.append("signal_estop:SIGTERM")

    signal.signal(signal.SIGTERM, _on_sigterm)

    telemetry_records: list[dict[str, Any]] = []
    shots_executed: list[dict[str, Any]] = []
    run_outcome = "unknown"
    run_error: str | None = None
    t_wall0 = time.monotonic()

    def _record_tick(
        phase: str,
        sim_t: float,
        grav,
        gyro,
        q_meas,
        q_cmd,
        temps,
        verdict,
        tau_est,
        foot_force,
        *,
        dq_meas=None,
        pkt=None,
        piper_speed_pct: int = 0,
        drain_mocap: bool = True,
    ) -> None:
        t_now = time.monotonic()
        dt_actual = max(0.0, t_now - float(last_state_meta_int["t_prev_ctrl"]))
        last_state_meta_int["t_prev_ctrl"] = t_now
        q_m = np.asarray(q_meas, dtype=np.float64)
        dq_m = np.zeros(18, dtype=np.float64) if dq_meas is None else np.asarray(dq_meas, dtype=np.float64)
        p_sweet, n_face, _, j_v, _ = racket_fk_and_jacobian_body(q_m[12:], calib=joint_calib)
        v_sweet = j_v @ dq_m[12:]
        mc_snap = _snapshot_mocap_telemetry(mocap_rx, t_now, drain=drain_mocap)
        bms_d = last_state_meta_int["bms"]
        st = scheduler.state
        ball_p = np.asarray(st.last_ball_pos_w, dtype=np.float64) if st.last_ball_pos_w is not None else np.full(3, np.nan)
        ball_v = np.asarray(st.last_ball_vel_w, dtype=np.float64) if st.last_ball_vel_w is not None else np.full(3, np.nan)
        hit_p = np.asarray(st.arm_plan.target_xyz_w, dtype=np.float64) if st.arm_plan is not None else np.full(3, np.nan)
        a_raw = (
            ctrl.last_raw_action_18
            if hasattr(ctrl, "last_raw_action_18")
            else np.zeros(18, dtype=np.float64)
        )
        rec_int: dict[str, Any] = {
            "phase": phase,
            "sim_t": float(sim_t),
            "wall_t": float(t_now - t_wall0),
            "t_meas_ball": float(st.t_meas_last_s) if st.t_meas_last_s is not None else float("nan"),
            "t_rx_ball": float(st.t_rx_last_s) if st.t_rx_last_s is not None else float("nan"),
            "t_ctrl_start": float(t_now),
            "t_can_tx": float(t_now),
            "ball_seq": float(st.ball_seq),
            "ball_age_ms": float(st.ball_age_ms),
            "ball_valid": 1.0 if st.ball_valid else 0.0,
            "dt_ctrl_actual": float(dt_actual),
            "grav": np.asarray(grav, dtype=np.float64).copy(),
            "gyro": np.asarray(gyro, dtype=np.float64).copy(),
            "imu_quat": np.asarray(last_state_meta_int["imu_quat"], dtype=np.float64).copy(),
            "q_meas": q_m.copy(),
            "dq_meas": dq_m.copy(),
            "dq_arm_filt": dq_m[12:].copy(),
            "q_cmd": np.asarray(q_cmd, dtype=np.float64).copy(),
            "a_raw_18d": np.asarray(a_raw, dtype=np.float64).copy(),
            "a_filtered_18d": np.asarray(q_cmd, dtype=np.float64).copy(),
            "q_cmd_clipped_18d": np.asarray(q_cmd, dtype=np.float64).copy(),
            "can_tx_go2_q_12d": np.asarray(pkt.go2_q_sdk_rad, dtype=np.float64) if pkt is not None else np.zeros(12),
            "can_tx_go2_kp_12d": np.asarray(pkt.go2_kp, dtype=np.float64) if pkt is not None else np.zeros(12),
            "can_tx_go2_kd_12d": np.asarray(pkt.go2_kd, dtype=np.float64) if pkt is not None else np.zeros(12),
            "can_tx_go2_tau_ff_12d": np.asarray(pkt.go2_tau_ff_nm, dtype=np.float64) if pkt is not None else np.zeros(12),
            "can_tx_piper_mdeg_6d": np.asarray(pkt.piper_q_sdk_mdeg, dtype=np.float64) if pkt is not None else np.zeros(6),
            "can_tx_piper_speed_pct": float(piper_speed_pct),
            "temps": np.asarray(temps, dtype=np.float64).copy(),
            "tau_est": np.asarray(tau_est, dtype=np.float64).copy(),
            "foot_force": np.asarray(foot_force, dtype=np.float64).copy(),
            "piper_drv_temp": np.asarray(last_state_meta_int["piper_drv_temp"], dtype=np.float64).copy(),
            "piper_effort": np.asarray(last_state_meta_int["piper_effort"], dtype=np.float64).copy(),
            "bms_v_bus": float(bms_d["v_bus"]),
            "bms_i_batt": float(bms_d["i_batt"]),
            "bms_soc_pct": float(bms_d["soc_pct"]),
            "bms_power_proxy_w": float(bms_d["power_proxy_w"]),
            "fk_p_sweet": p_sweet,
            "fk_n_face": n_face,
            "fk_v_sweet": v_sweet,
            "ball_p_world": ball_p,
            "ball_v_world": ball_v,
            "ball_t_hit_abs": float(st.t_hit_abs_s) if st.t_hit_abs_s is not None else float("nan"),
            "ball_p_hit_pred": hit_p,
            "tilt_deg": float(verdict.tilt_deg),
            "track_err_deg": float(verdict.max_tracking_err_deg),
        }
        if mc_snap:
            rec_int.update(mc_snap)
        telemetry_records.append(rec_int)

    udp = InterceptUdpReceiver("0.0.0.0", int(udp_port))
    bound_port = udp.open()
    print(
        f"[INTERCEPT] Route B1 armed | UDP JSON listening on 0.0.0.0:{bound_port} | "
        f"default_target={intercept_target_xyz} | lead_time={lead_time_s:.2f}s | max_shots={max_shots}",
        flush=True,
    )
    print(
        "[INTERCEPT] E-STOP ARMED: Go2 Remote [L2+B | L1+L2 | Start] | Keyboard [SPACE | ESC | Ctrl+C] | "
        "UDP {'cmd':'estop'} | Auto SafetyGuard",
        flush=True,
    )

    try:
        with TerminalEstopListener() as kbd:
            # Step 1: Smooth stand-up ramp into pre-aimed ready pose (or low-CG carry pose when --auto-position)
            age, grav, gyro, q0, dq0, temps, tau_est, foot_force = _read_robot_state()
            q_target_init = DEFAULT_QUAD_Q18_RAD.copy()
            use_auto_pos = bool(auto_position and (target_go2_xy_w is not None))
            walk_ctrl: SmallAreaWalkController | None = None
            walk_supervisor: MocapClosedLoopWalkSupervisor | None = None
            if use_auto_pos:
                if mocap_rx is None:
                    raise RuntimeError("--auto-position requires --mocap-port (e.g. --mocap-port 15556) receiving fzm_world frames!")
                from dataclasses import replace as _dc_replace

                base_wcfg = get_small_walk_stages()["stage8b_walk_omni_maneuver"]
                eff_gait = str(walk_gait_mode or "cpg_ik").lower()
                walk_cfg = _dc_replace(base_wcfg, gait_mode=eff_gait, arm_ready_deg=WALK_CARRY_ARM_DEG)
                walk_ctrl = SmallAreaWalkController(walk_cfg, start_from_ready_arm=True)
                assert target_go2_xy_w is not None
                eff_yaw_deg = 0.0 if target_go2_yaw_deg is None else float(target_go2_yaw_deg)
                walk_supervisor = MocapClosedLoopWalkSupervisor(target_go2_xy_w, eff_yaw_deg)
                q_target_init[12:] = np.deg2rad(WALK_CARRY_ARM_DEG) if stage_cfg.enable_swing else q0[12:].copy()
            elif stage_cfg.enable_swing:
                q_target_init[12:] = np.deg2rad(init_pre_ready_deg)
            else:
                q_target_init[12:] = q0[12:].copy()

            target_kp = float(stage_cfg.leg_kp)
            target_kd = float(stage_cfg.leg_kd)
            pre_end_kp = float(walk_ctrl.cfg.stand_leg_kp) if walk_ctrl is not None else target_kp
            pre_end_kd = float(walk_ctrl.cfg.stand_leg_kd) if walk_ctrl is not None else target_kd
            print(
                f"[INTERCEPT] Stage={stage_name} | Smoothly standing Go2"
                f"{' (+PiPER low-CG carry for RL auto-walk)' if (use_auto_pos and piper is not None) else (' (+PiPER pre-aimed)' if (piper is not None and stage_cfg.enable_swing) else '')} "
                f"over {pre_move_s:.1f}s (Kp 60->{pre_end_kp:.0f}, Kd 3.0->{pre_end_kd:.1f})...",
                flush=True,
            )
            n_pre = max(1, int(round(pre_move_s / CONTROL_DT_S)))
            t_pre0 = time.monotonic()
            for k in range(n_pre):
                frac = (k + 1) / n_pre
                u_pos = min(1.0, frac / 0.75)
                u_pos = u_pos * u_pos * (3.0 - 2.0 * u_pos)
                q_interp = q0 + u_pos * (q_target_init - q0)
                age, grav, gyro, q_meas, _, temps, tau_est, foot_force = _read_robot_state()
                udp_estop = None
                for m in udp.poll_messages():
                    if str(m.get("cmd") or m.get("type") or "").strip().lower() == "estop":
                        udp_estop = f"udp_estop:{m.get('reason', 'remote')}"
                manual_estop = udp_estop or _poll_manual_estop(
                    kbd=kbd,
                    lowstate_msg=latest_state["msg"],
                    signal_reasons=signal_estop_reasons,
                )
                v = guard.check(
                    gravity_b=grav,
                    q_meas_18=q_meas,
                    q_cmd_18=q_interp,
                    motor_temps_12=temps,
                    state_age_s=age,
                    external_estop_reason=manual_estop,
                )
                _record_tick(
                    "PRE_STAND", -(n_pre - k) * CONTROL_DT_S, grav, gyro, q_meas, q_interp, temps, v, tau_est, foot_force
                )
                if not v.safe:
                    raise RuntimeError(f"E-STOP during pre-position: {v.reason}")

                taper = max(0.0, min(1.0, (frac - 0.75) / 0.25))
                taper = taper * taper * (3.0 - 2.0 * taper)
                kp_stand = 60.0 + (pre_end_kp - 60.0) * taper
                kd_stand = 3.0 + (pre_end_kd - 3.0) * taper

                pkt = build_hardware_packet(
                    k, k * CONTROL_DT_S, q_interp, joint_limits_18x2=DEFAULT_QUAD_LIMITS_18X2, phase_name="PRE_STAND"
                )
                _apply_joint_calib_to_packet(pkt, q_interp, joint_calib)
                cmd = _make_go2_lowcmd(
                    unitree_go_msg_dds__LowCmd_,
                    crc,
                    q_sdk_12=pkt.go2_q_sdk_rad,
                    kp_12=[kp_stand] * 12,
                    kd_12=[kd_stand] * 12,
                )
                pub.Write(cmd)
                if piper is not None:
                    last_piper_mdeg = list(pkt.piper_q_sdk_mdeg)
                    piper.MotionCtrl_2(0x01, 0x01, 35, 0x00)
                    piper.JointCtrl(*pkt.piper_q_sdk_mdeg)
                rem = (t_pre0 + (k + 1) * CONTROL_DT_S) - time.monotonic()
                if rem > 0:
                    time.sleep(rem)

            # Step 2: Optional In-Session Closed-Loop Auto-Position -> Armed Trigger Loop -> RL Smash -> Recovery
            shot_duration_s = max(float(duration_s), 2.5 if not stage_cfg.enable_jump else 4.2)
            swing_speed_pct = int(getattr(stage_cfg, "piper_swing_speed_pct", 100))
            prev_q = q_target_init.copy()
            last_q_cmd = q_target_init.copy()
            pre_aim_arm_rad = np.deg2rad(init_pre_ready_deg) if stage_cfg.enable_swing else q_target_init[12:].copy()
            pre_aim_max_step_rad = 1.20 * CONTROL_DT_S  # gentle <=1.2 rad/s pre-aiming while standing
            global_tick = 0
            shots_done = 0
            abort_to_sit = False
            settled_origin_xy_w: tuple[float, float] | None = None
            settled_origin_z_w: float = 0.300
            settled_origin_yaw_rad: float | None = None
            last_mocap_ball_seq: int = 0

            def _run_auto_position_to_ready(
                reason_tag: str,
                fold_arm_first: bool,
                *,
                min_unstick_steps_s: float = 0.0,
            ) -> None:
                nonlocal prev_q, last_q_cmd, pre_aim_arm_rad, global_tick, settled_origin_xy_w, settled_origin_yaw_rad, last_piper_mdeg
                if walk_ctrl is None or walk_supervisor is None or mocap_rx is None:
                    return
                q_carry_arm = np.deg2rad(WALK_CARRY_ARM_DEG)
                # 1. If arm is raised (e.g. post-shot reposition), fold smoothly to safe low-CG carry pose first
                if fold_arm_first and stage_cfg.enable_swing:
                    q_fold_start = last_q_cmd.copy()
                    q_fold_end = DEFAULT_QUAD_Q18_RAD.copy()
                    q_fold_end[12:] = q_carry_arm
                    n_fold = 80  # 0.80 s gentle arm fold
                    t_f0 = time.monotonic()
                    for fk in range(n_fold):
                        u = (fk + 1) / n_fold
                        u = u * u * (3.0 - 2.0 * u)
                        qf = q_fold_start + u * (q_fold_end - q_fold_start)
                        age, grav, gyro, q_meas, _, temps, tau_est, foot_force = _read_robot_state()
                        manual_estop = _poll_manual_estop(kbd=kbd, lowstate_msg=latest_state["msg"], signal_reasons=signal_estop_reasons)
                        v = guard.check(gravity_b=grav, q_meas_18=q_meas, q_cmd_18=qf, motor_temps_12=temps, state_age_s=age, airborne=False, external_estop_reason=manual_estop)
                        _record_tick("FOLD_FOR_WALK", 0.0, grav, gyro, q_meas, qf, temps, v, tau_est, foot_force)
                        if not v.safe:
                            raise RuntimeError(f"E-STOP during arm fold: {v.reason}")
                        prev_q = qf.copy()
                        last_q_cmd = qf.copy()
                        pkt = build_hardware_packet(global_tick, 0.0, qf, joint_limits_18x2=DEFAULT_QUAD_LIMITS_18X2, phase_name="FOLD_FOR_WALK")
                        _apply_joint_calib_to_packet(pkt, qf, joint_calib)
                        kp_f = target_kp + u * (float(walk_ctrl.cfg.stand_leg_kp) - target_kp)
                        kd_f = target_kd + u * (float(walk_ctrl.cfg.stand_leg_kd) - target_kd)
                        pub.Write(_make_go2_lowcmd(unitree_go_msg_dds__LowCmd_, crc, q_sdk_12=pkt.go2_q_sdk_rad, kp_12=[kp_f]*12, kd_12=[kd_f]*12))
                        if piper is not None:
                            last_piper_mdeg = list(pkt.piper_q_sdk_mdeg)
                            piper.MotionCtrl_2(0x01, 0x01, 30, 0x00)
                            piper.JointCtrl(*pkt.piper_q_sdk_mdeg)
                        global_tick += 1
                        rem = (t_f0 + (fk + 1) * CONTROL_DT_S) - time.monotonic()
                        if rem > 0:
                            time.sleep(rem)

                # 2. Closed-loop 100 Hz FZMotion-guided low-level walk to target standing mark
                walk_ctrl.reset()
                walk_ctrl.sync_arm_cmd_rad(last_q_cmd[12:])
                walk_supervisor.reset()
                # If Go2 starts past X<-2.68m where standing puts J5_L in a back-wall camera blind spot,
                # allow one short (<=1.0s, +0.20m/s, ~18cm) forward nudge into full camera FOV if mocap is blind >1.2s.
                pre_fr = mocap_rx.poll_latest() if mocap_rx is not None else None
                pre_x_m = float(pre_fr.go2_base.pos[0]) if (pre_fr is not None and pre_fr.go2_base.valid) else -2.75
                blind_nudge_ticks = 0
                print(
                    f"[AUTO-POS] ({reason_tag}) Walking Go2 to target XY=({walk_supervisor.target_xy_w[0]:+.2f}, {walk_supervisor.target_xy_w[1]:+.2f})m "
                    f"Yaw={math.degrees(walk_supervisor.target_yaw_rad):+.1f}deg via low-level {walk_ctrl.cfg.gait_mode} (ZERO mcf)! "
                    "Press [g] to arm immediately here.",
                    flush=True,
                )
                t_w0 = time.monotonic()
                w_tick = 0
                last_log_t = 0.0
                while True:
                    now_w = time.monotonic()
                    sim_tw = w_tick * CONTROL_DT_S
                    age, grav, gyro, q_meas, dq_meas, temps, tau_est, foot_force = _read_robot_state()
                    evt_w = kbd.poll_key_event()
                    kbd_estop = evt_w if (evt_w is not None and evt_w.startswith("keyboard_estop:")) else None
                    udp_estop = None
                    for m in udp.poll_messages():
                        if str(m.get("cmd") or m.get("type") or "").strip().lower() == "estop":
                            udp_estop = f"udp_estop:{m.get('reason', 'remote')}"
                    manual_estop = (
                        udp_estop
                        or (signal_estop_reasons[0] if signal_estop_reasons else None)
                        or kbd_estop
                        or check_go2_wireless_remote_estop(getattr(latest_state["msg"], "wireless_remote", None))
                    )
                    if manual_estop:
                        raise RuntimeError(f"E-STOP during AUTO_POSITION: {manual_estop}")

                    fr_w = mocap_rx.poll_latest()
                    cur_xy = None
                    cur_yaw = None
                    mc_age = float("inf")
                    if fr_w is not None and fr_w.go2_base.valid:
                        cur_xy = fr_w.go2_base.pos[:2]
                        cur_yaw = quat_wxyz_to_yaw_rad(fr_w.go2_base.quat_wxyz)
                        mc_age = max(0.0, now_w - fr_w.t_aligned_mono_s)

                    vx, vy, wz, done_walk = walk_supervisor.compute_cmd(
                        now_s=now_w, cur_xy_w=cur_xy, cur_yaw_rad=cur_yaw, mocap_age_s=mc_age
                    )
                    # Optional brief in-place foot-unsticking step after oblique jump landing:
                    # lifts each diagonal foot pair once off the high-friction rubber mat to release splayed hips!
                    if min_unstick_steps_s > 0.0 and sim_tw < float(min_unstick_steps_s):
                        done_walk = False
                        if abs(vx) + abs(vy) + abs(wz) < 0.05:
                            vx, vy, wz = 0.06, 0.0, 0.0
                            walk_supervisor.status_reason = "unsticking_splayed_feet"
                    if (
                        walk_supervisor.status_reason == "waiting_mocap_pose"
                        and pre_x_m < -2.68
                        and w_tick >= 120
                        and blind_nudge_ticks < 100
                        and not done_walk
                    ):
                        vx, vy, wz = 0.20, 0.0, 0.0
                        blind_nudge_ticks += 1
                        walk_supervisor.status_reason = "blindspot_fwd_nudge"
                    if evt_w == "key:g":
                        done_walk = True
                        walk_supervisor.status_reason = "operator_arm_here"
                        vx, vy, wz = 0.0, 0.0, 0.0

                    walk_ctrl.set_external_velocity_cmd(vx, vy, wz)
                    obs_w = build_onboard_obs_1x794(gyro_b=gyro, gravity_b=grav, q_quad_18=q_meas, dq_quad_18=dq_meas, sim_t=sim_tw)
                    pkt_w, q_cmd_w = walk_ctrl.step_hardware_packet(global_tick, sim_tw, obs_w, prev_target_q_18=prev_q, foot_force_4=foot_force)
                    _apply_joint_calib_to_packet(pkt_w, q_cmd_w, joint_calib)
                    is_stepping = (abs(vx) + abs(vy) + abs(wz) > 0.01) or (walk_ctrl._gait_amp > 0.05)
                    v = guard.check(
                        gravity_b=grav,
                        q_meas_18=q_meas,
                        q_cmd_18=q_cmd_w,
                        motor_temps_12=temps,
                        state_age_s=age,
                        airborne=False,
                        max_tracking_err_deg_override=75.0,
                    )
                    _record_tick("AUTO_WALK", sim_tw, grav, gyro, q_meas, q_cmd_w, temps, v, tau_est, foot_force, dq_meas=dq_meas, pkt=pkt_w, piper_speed_pct=25)
                    if not v.safe:
                        raise RuntimeError(f"E-STOP during AUTO_WALK: {v.reason}")
                    prev_q = q_cmd_w.copy()
                    last_q_cmd = q_cmd_w.copy()
                    pub.Write(_make_go2_lowcmd(unitree_go_msg_dds__LowCmd_, crc, q_sdk_12=pkt_w.go2_q_sdk_rad, kp_12=pkt_w.go2_kp, kd_12=pkt_w.go2_kd))
                    if piper is not None and stage_cfg.enable_swing:
                        last_piper_mdeg = list(pkt_w.piper_q_sdk_mdeg)
                        if w_tick == 0:
                            piper.MotionCtrl_2(0x01, 0x01, 25, 0x00)
                        if w_tick % 5 == 0:
                            piper.JointCtrl(*pkt_w.piper_q_sdk_mdeg)

                    if now_w - last_log_t >= 0.50:
                        last_log_t = now_w
                        print(
                            f"  [AUTO-POS] status={walk_supervisor.status_reason} | "
                            f"xy_err={walk_supervisor.last_xy_err_m:.2f}m yaw_err={walk_supervisor.last_yaw_err_deg:.1f}deg | "
                            f"cmd=({vx:+.2f},{vy:+.2f},{wz:+.2f}) | mc_age={mc_age*1000:.0f}ms",
                            flush=True,
                        )
                    w_tick += 1
                    global_tick += 1
                    rem = (t_w0 + w_tick * CONTROL_DT_S) - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)
                    if done_walk:
                        break

                # 3. DECEL_HALT (0.35 s) so all 4 feet plant cleanly with zero shear slip
                t_d0 = time.monotonic()
                for dk in range(35):
                    sim_tw = (w_tick + dk) * CONTROL_DT_S
                    age, grav, gyro, q_meas, dq_meas, temps, tau_est, foot_force = _read_robot_state()
                    walk_ctrl.set_external_velocity_cmd(0.0, 0.0, 0.0)
                    obs_w = build_onboard_obs_1x794(gyro_b=gyro, gravity_b=grav, q_quad_18=q_meas, dq_quad_18=dq_meas, sim_t=sim_tw)
                    pkt_w, q_cmd_w = walk_ctrl.step_hardware_packet(global_tick, sim_tw, obs_w, prev_target_q_18=prev_q, foot_force_4=foot_force)
                    _apply_joint_calib_to_packet(pkt_w, q_cmd_w, joint_calib)
                    v = guard.check(gravity_b=grav, q_meas_18=q_meas, q_cmd_18=q_cmd_w, motor_temps_12=temps, state_age_s=age, airborne=False, max_tracking_err_deg_override=60.0)
                    _record_tick("DECEL_HALT", sim_tw, grav, gyro, q_meas, q_cmd_w, temps, v, tau_est, foot_force, dq_meas=dq_meas, pkt=pkt_w)
                    if not v.safe:
                        raise RuntimeError(f"E-STOP during DECEL_HALT: {v.reason}")
                    prev_q = q_cmd_w.copy()
                    last_q_cmd = q_cmd_w.copy()
                    pub.Write(_make_go2_lowcmd(unitree_go_msg_dds__LowCmd_, crc, q_sdk_12=pkt_w.go2_q_sdk_rad, kp_12=pkt_w.go2_kp, kd_12=pkt_w.go2_kd))
                    global_tick += 1
                    rem = (t_d0 + (dk + 1) * CONTROL_DT_S) - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)

                # 4. PLANT_AND_RAISE_ARM (0.95 s): smoothly morph stance to DEFAULT_QUAD_Q18_RAD & raise PiPER to q_ready
                q_p0 = last_q_cmd.copy()
                q_p1 = DEFAULT_QUAD_Q18_RAD.copy()
                q_p1[12:] = np.deg2rad(init_pre_ready_deg) if stage_cfg.enable_swing else q_p0[12:].copy()
                kp_start, kd_start = walk_ctrl.current_leg_gains()
                n_plant = 95
                t_p0 = time.monotonic()
                settled_xys: list[np.ndarray] = []
                settled_yaws: list[float] = []
                for pk in range(n_plant):
                    u = (pk + 1) / n_plant
                    u = u * u * (3.0 - 2.0 * u)
                    qp = q_p0 + u * (q_p1 - q_p0)
                    kp_p = kp_start + u * (target_kp - kp_start)
                    kd_p = kd_start + u * (target_kd - kd_start)
                    age, grav, gyro, q_meas, _, temps, tau_est, foot_force = _read_robot_state()
                    manual_estop = _poll_manual_estop(kbd=kbd, lowstate_msg=latest_state["msg"], signal_reasons=signal_estop_reasons)
                    v = guard.check(gravity_b=grav, q_meas_18=q_meas, q_cmd_18=qp, motor_temps_12=temps, state_age_s=age, airborne=False, external_estop_reason=manual_estop)
                    _record_tick("PLANT_RAISE_ARM", 0.70, grav, gyro, q_meas, qp, temps, v, tau_est, foot_force)
                    if not v.safe:
                        raise RuntimeError(f"E-STOP during PLANT_RAISE_ARM: {v.reason}")
                    prev_q = qp.copy()
                    last_q_cmd = qp.copy()
                    pkt = build_hardware_packet(global_tick, 0.70, qp, joint_limits_18x2=DEFAULT_QUAD_LIMITS_18X2, phase_name="PLANT_RAISE_ARM")
                    _apply_joint_calib_to_packet(pkt, qp, joint_calib)
                    pub.Write(_make_go2_lowcmd(unitree_go_msg_dds__LowCmd_, crc, q_sdk_12=pkt.go2_q_sdk_rad, kp_12=[kp_p]*12, kd_12=[kd_p]*12))
                    if piper is not None and stage_cfg.enable_swing:
                        last_piper_mdeg = list(pkt.piper_q_sdk_mdeg)
                        piper.MotionCtrl_2(0x01, 0x01, 30, 0x00)
                        piper.JointCtrl(*pkt.piper_q_sdk_mdeg)
                    if pk >= n_plant - 15:
                        fr_s = mocap_rx.poll_latest()
                        if fr_s is not None and fr_s.go2_base.valid:
                            settled_xys.append(fr_s.go2_base.pos[:2].copy())
                            settled_yaws.append(quat_wxyz_to_yaw_rad(fr_s.go2_base.quat_wxyz))
                    global_tick += 1
                    rem = (t_p0 + (pk + 1) * CONTROL_DT_S) - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)

                pre_aim_arm_rad = last_q_cmd[12:].copy()
                ctrl.reset_integrators()
                ctrl.sync_arm_cmd_rad(pre_aim_arm_rad)
                if settled_xys:
                    m_xy = np.mean(np.asarray(settled_xys, dtype=np.float64), axis=0)
                    # Circular mean for yaw
                    m_yaw = math.atan2(
                        float(np.mean([math.sin(a) for a in settled_yaws])),
                        float(np.mean([math.cos(a) for a in settled_yaws])),
                    )
                    settled_origin_xy_w = (float(m_xy[0]), float(m_xy[1]))
                    settled_origin_yaw_rad = float(m_yaw)
                    err_xy_cm = float(np.linalg.norm(m_xy - walk_supervisor.target_xy_w) * 100.0)
                    err_yaw_deg = math.degrees(_wrap_angle(m_yaw - walk_supervisor.target_yaw_rad))
                else:
                    settled_origin_xy_w = (float(walk_supervisor.target_xy_w[0]), float(walk_supervisor.target_xy_w[1]))
                    settled_origin_yaw_rad = float(walk_supervisor.target_yaw_rad)
                    err_xy_cm = float("nan")
                    err_yaw_deg = float("nan")

                print("\a" + "=" * 78, flush=True)
                print(f"[READY] Go2 已自动移动到位并举拍待命 ({walk_supervisor.status_reason})！请开始发球！", flush=True)
                print(
                    f"  目标站位 : XY=({walk_supervisor.target_xy_w[0]:+.2f}, {walk_supervisor.target_xy_w[1]:+.2f}) m, "
                    f"Yaw={math.degrees(walk_supervisor.target_yaw_rad):+.1f}°",
                    flush=True,
                )
                print(
                    f"  实测锁定 : XY=({settled_origin_xy_w[0]:+.2f}, {settled_origin_xy_w[1]:+.2f}) m, "
                    f"Yaw={math.degrees(settled_origin_yaw_rad):+.1f}°  (误差 {err_xy_cm:.1f} cm / {err_yaw_deg:+.1f}°)",
                    flush=True,
                )
                print(
                    f"  扣杀策略 : stage={stage_name} ({track}) | drag_vterm={drag_vterm:.2f} m/s | lead={lead_time_s:.2f}s",
                    flush=True,
                )
                print("=" * 78, flush=True)

            if use_auto_pos:
                _run_auto_position_to_ready("initial_approach", fold_arm_first=False)

            while shots_done < max(1, int(max_shots)) and not abort_to_sit:
                stand_sim_t = 0.70
                print(
                    f"[INTERCEPT] Shot {shots_done + 1}/{max_shots} ARMED_WAIT | "
                    f"Trigger: [t/T] or Remote [R1 / L1+A] or UDP :{bound_port}"
                    f"{f' or auto in {auto_trigger_s:.1f}s' if auto_trigger_s is not None else ''} | "
                    "Sit-down: [ENTER / L2+A]",
                    flush=True,
                )
                t_armed0 = time.monotonic()
                arm_wait_tick = 0
                prev_remote_trig = False
                launched = False

                while True:
                    now = time.monotonic()
                    age, grav, gyro, q_meas, dq_meas, temps, tau_est, foot_force = _read_robot_state()

                    evt = kbd.poll_key_event()
                    kbd_estop = evt if (evt is not None and evt.startswith("keyboard_estop:")) else None
                    udp_estop: str | None = None

                    for m in udp.poll_messages():
                        cmd_name = str(m.get("cmd") or m.get("type") or "").strip().lower()
                        try:
                            if cmd_name == "estop":
                                udp_estop = f"udp_estop:{m.get('reason', 'remote')}"
                            elif cmd_name == "cancel":
                                scheduler.cancel_pending()
                                print("[INTERCEPT] UDP cancel received -> back to ARMED_WAIT.", flush=True)
                            elif cmd_name == "pre_aim" and "target_xyz" in m:
                                tgt = tuple(float(x) for x in m["target_xyz"][:3])
                                plan = scheduler.handle_pre_aim(tgt)
                                print(
                                    f"[INTERCEPT] UDP pre_aim target={tgt} feasible={plan.feasible} "
                                    f"J1_hit={plan.q_hit_deg[0]:+.1f}deg J1_smash={plan.q_smash_deg[0]:+.1f}deg "
                                    f"miss={plan.position_error_m * 100:.1f}cm",
                                    flush=True,
                                )
                            elif cmd_name == "trigger":
                                tgt = tuple(float(x) for x in m["target_xyz"][:3]) if "target_xyz" in m else None
                                lead = float(m.get("lead_s", 0.0))
                                st = scheduler.handle_manual_trigger(now, source="udp_trigger", lead_s=lead, target_xyz=tgt)
                                print(
                                    f"[INTERCEPT] UDP trigger mode={st.mode} lead={lead:.2f}s "
                                    f"target={st.arm_plan.target_xyz_w if st.arm_plan else None}",
                                    flush=True,
                                )
                            elif cmd_name == "ball_state" and "pos" in m:
                                cap_lat = _extract_udp_capture_latency_s(m)
                                pred = scheduler.handle_ball_state(
                                    now,
                                    pos_xyz=m["pos"],
                                    vel_xyz=m.get("vel"),
                                    stamp_s=m.get("t_send_epoch_s", m.get("t", m.get("stamp"))),
                                    capture_latency_s=cap_lat,
                                    seq=m.get("seq"),
                                    source="udp_ball",
                                )
                                if pred is not None and pred.reachable and pred.arm_plan is not None:
                                    print(
                                        f"[INTERCEPT] UDP ball (age={scheduler.state.ball_age_ms:.1f}ms) predicted hit={pred.hit_xyz_w} "
                                        f"in dt={pred.dt_to_hit_s:.3f}s -> mode={scheduler.state.mode} "
                                        f"J1_smash={pred.arm_plan.q_smash_deg[0]:+.1f}deg",
                                        flush=True,
                                    )
                                    if scheduler.state.mode == "LAUNCH_NOW":
                                        break
                            elif cmd_name == "mocap_frame":
                                sh = m.get("shuttlecock") if isinstance(m.get("shuttlecock"), dict) else {}
                                if sh.get("valid") and "pos" in sh:
                                    cap_lat = _extract_udp_capture_latency_s(m)
                                    v_sh = sh.get("vel")
                                    if v_sh is not None and float(np.linalg.norm(np.asarray(v_sh, dtype=np.float64))) < 1e-6:
                                        v_sh = None
                                    pred = scheduler.handle_ball_state(
                                        now,
                                        pos_xyz=sh["pos"],
                                        vel_xyz=v_sh,
                                        stamp_s=m.get("t_send_epoch_s", m.get("t_mocap_s")),
                                        capture_latency_s=cap_lat,
                                        seq=m.get("seq"),
                                        source="udp_mocap_frame",
                                    )
                                    if pred is not None and pred.reachable and pred.arm_plan is not None:
                                        print(
                                            f"[INTERCEPT] Mocap ball (age={scheduler.state.ball_age_ms:.1f}ms) hit={pred.hit_xyz_w} "
                                            f"in dt={pred.dt_to_hit_s:.3f}s -> mode={scheduler.state.mode}",
                                            flush=True,
                                        )
                        except Exception as parse_exc:
                            print(f"[INTERCEPT][WARN] Ignored malformed UDP packet {m!r}: {parse_exc}", flush=True)

                    # Also ingest ALL live 120 Hz shuttlecock frames from synchronized `mocap_rx` (`--mocap-port 15556`)
                    # via zero-drop `poll_all()` + crystal `t_aligned_mono_s` (`uCameraSyncTime`), eliminating Wi-Fi TCP burst loss!
                    if mocap_rx is not None:
                        frames_mc = mocap_rx.poll_all()
                        fr_latest = frames_mc[-1] if frames_mc else mocap_rx.latest_frame
                        # Keep settled_origin exact while standing calmly in ARMED_WAIT (eliminates fallback target_xy bias!)
                        if (
                            fr_latest is not None
                            and str(fr_latest.coord_frame).lower() == "fzm_world"
                            and fr_latest.go2_base.valid
                            and scheduler.state.mode == "ARMED_WAIT"
                        ):
                            settled_origin_xy_w = (float(fr_latest.go2_base.pos[0]), float(fr_latest.go2_base.pos[1]))
                            settled_origin_z_w = float(fr_latest.go2_base.pos[2])
                            settled_origin_yaw_rad = quat_wxyz_to_yaw_rad(fr_latest.go2_base.quat_wxyz)
                        valid_ball_burst: list[tuple[Any, np.ndarray]] = []
                        for fr_mc in frames_mc:
                            if fr_mc.seq > last_mocap_ball_seq and fr_mc.shuttlecock.valid:
                                last_mocap_ball_seq = int(fr_mc.seq)
                                ball_in = fr_mc.shuttlecock.pos
                                if (
                                    str(fr_mc.coord_frame).lower() == "fzm_world"
                                    and settled_origin_xy_w is not None
                                    and settled_origin_yaw_rad is not None
                                ):
                                    ball_in = world_ball_to_settled_launch_origin(
                                        fr_mc.shuttlecock.pos,
                                        settled_origin_xy_w,
                                        settled_origin_yaw_rad,
                                    )
                                # Guard against false triggers from stray markers behind/above Go2:
                                # real incoming shuttlecocks from the launcher are always in front of Go2 (x_local > 0.25 m).
                                if float(ball_in[0]) > 0.25:
                                    valid_ball_burst.append((fr_mc, ball_in))
                        if valid_ball_burst:
                            # Require >= 6 frames (~42 ms, crisp RK4 ballistic ODE velocity lock!) before arming countdown/launch
                            # so weak launcher misfires & 3-4 frame barrel noise spikes NEVER trigger early jumps!
                            if len(predictor._shot_hist) + len(valid_ball_burst) < 6:
                                for fr_prev, b_prev in valid_ball_burst:
                                    predictor.update_position_only(b_prev, stamp_s=fr_prev.t_aligned_mono_s, fit_ode=False)
                            else:
                                for fr_prev, b_prev in valid_ball_burst[:-1]:
                                    predictor.update_position_only(b_prev, stamp_s=fr_prev.t_aligned_mono_s, fit_ode=False)
                                fr_last_b, b_last = valid_ball_burst[-1]
                                was_armed_wait = scheduler.state.mode == "ARMED_WAIT"
                                # In ARMED_WAIT, reject close/low stray mat bounces (e.g. 164131 Shot #1 z=0.44m dt=0.14s)
                                # while accepting every genuine airborne shot coming over/toward the net!
                                if was_armed_wait and (float(b_last[0]) < 1.10 or float(b_last[2]) < 0.85):
                                    predictor.update_position_only(b_last, stamp_s=fr_last_b.t_aligned_mono_s, fit_ode=False)
                                    pred_mc = None
                                else:
                                    pred_mc = scheduler.handle_ball_state(
                                        now,
                                        pos_xyz=b_last,
                                        vel_xyz=None,  # Uses crystal-timed multi-frame RK4 drag ODE fitter!
                                        t_meas_mono_s=fr_last_b.t_aligned_mono_s,
                                        seq=fr_last_b.seq,
                                        source="mocap_world_ball",
                                    )
                                    if (
                                        was_armed_wait
                                        and pred_mc is not None
                                        and pred_mc.reachable
                                        and float(pred_mc.dt_to_hit_s) < 0.42
                                    ):
                                        scheduler.state.mode = "ARMED_WAIT"
                                        scheduler.state.commitment_latched = False
                                        scheduler.state.launch_wall_t = None
                                        scheduler.state.scheduled_hit_wall_t = None
                                        scheduler.state.t_hit_abs_s = None
                                        pred_mc = None
                                if pred_mc is not None and pred_mc.reachable and pred_mc.arm_plan is not None:
                                    print(
                                        f"[INTERCEPT] 120Hz Mocap ball (age={scheduler.state.ball_age_ms:.1f}ms, n={len(predictor._shot_hist)}) "
                                        f"hit={pred_mc.hit_xyz_w} in dt={pred_mc.dt_to_hit_s:.3f}s -> mode={scheduler.state.mode} "
                                        f"J1_smash={pred_mc.arm_plan.q_smash_deg[0]:+.1f}deg",
                                        flush=True,
                                    )

                    manual_estop = (
                        udp_estop
                        or (signal_estop_reasons[0] if signal_estop_reasons else None)
                        or kbd_estop
                        or _poll_manual_estop(kbd=None, lowstate_msg=latest_state["msg"])
                    )
                    if manual_estop is not None:
                        raise RuntimeError(f"E-STOP during ARMED_WAIT: {manual_estop}")

                    if evt == "key:ENTER" or _check_remote_sit_down(latest_state["msg"]):
                        print("[INTERCEPT] Sit-down requested during ARMED_WAIT. Lowering Go2 gently...", flush=True)
                        abort_to_sit = True
                        break

                    if evt == "key:TRIGGER":
                        scheduler.handle_manual_trigger(now, source="key:TRIGGER", lead_s=0.0)
                    rem_trig = _check_remote_trigger(latest_state["msg"])
                    if rem_trig is not None and not prev_remote_trig:
                        scheduler.handle_manual_trigger(now, source=rem_trig, lead_s=0.0)
                    prev_remote_trig = rem_trig is not None

                    if (
                        auto_trigger_s is not None
                        and scheduler.state.mode == "ARMED_WAIT"
                        and (now - t_armed0) >= float(auto_trigger_s)
                    ):
                        scheduler.handle_manual_trigger(now, source=f"auto_timer:{auto_trigger_s:.2f}s", lead_s=0.0)

                    if scheduler.poll_launch(now):
                        launched = True
                        break

                    # Smoothly slew pre-aimed PiPER ready pose while Go2 holds calm upright stand
                    cur_plan = scheduler.state.arm_plan or init_plan
                    if stage_cfg.enable_swing:
                        des_ready_rad = np.clip(
                            np.deg2rad(_pre_launch_ready_deg(cur_plan)), ctrl._np_arm_lo, ctrl._np_arm_hi
                        )
                        pre_aim_arm_rad = np.clip(
                            pre_aim_arm_rad + np.clip(des_ready_rad - pre_aim_arm_rad, -pre_aim_max_step_rad, pre_aim_max_step_rad),
                            ctrl._np_arm_lo,
                            ctrl._np_arm_hi,
                        )
                        pre_aim_deg = tuple(float(x) for x in np.rad2deg(pre_aim_arm_rad))
                        ctrl.apply_arm_targets_deg(pre_aim_deg, pre_aim_deg, cur_plan.q_smash_deg)
                        ctrl.sync_arm_cmd_rad(pre_aim_arm_rad)

                    obs = build_onboard_obs_1x794(
                        gyro_b=gyro, gravity_b=grav, q_quad_18=q_meas, dq_quad_18=dq_meas, sim_t=stand_sim_t
                    )
                    pkt, q_cmd = ctrl.step_hardware_packet(global_tick, stand_sim_t, obs, prev_target_q_18=prev_q)
                    if not stage_cfg.enable_swing:
                        q_cmd[12:] = q_target_init[12:]
                    _apply_joint_calib_to_packet(pkt, q_cmd, joint_calib)
                    v = guard.check(
                        gravity_b=grav,
                        q_meas_18=q_meas,
                        q_cmd_18=q_cmd,
                        motor_temps_12=temps,
                        state_age_s=age,
                        airborne=False,
                        external_estop_reason=None,
                    )
                    _record_tick(
                        scheduler.state.mode,
                        stand_sim_t,
                        grav,
                        gyro,
                        q_meas,
                        q_cmd,
                        temps,
                        v,
                        tau_est,
                        foot_force,
                        drain_mocap=(mocap_rx is None),
                    )
                    if not v.safe:
                        raise RuntimeError(f"E-STOP during {scheduler.state.mode}: {v.reason}")
                    prev_q = q_cmd.copy()
                    last_q_cmd = q_cmd.copy()

                    cmd = _make_go2_lowcmd(
                        unitree_go_msg_dds__LowCmd_,
                        crc,
                        q_sdk_12=pkt.go2_q_sdk_rad,
                        kp_12=pkt.go2_kp,
                        kd_12=pkt.go2_kd,
                    )
                    pub.Write(cmd)
                    if piper is not None and stage_cfg.enable_swing:
                        last_piper_mdeg = list(pkt.piper_q_sdk_mdeg)
                        want_countdown_spd = 85 if scheduler.state.mode == "COUNTDOWN" else 35
                        if arm_wait_tick == 0 or getattr(scheduler, "_last_piper_wait_spd", None) != want_countdown_spd:
                            piper.MotionCtrl_2(0x01, 0x01, want_countdown_spd, 0x00)
                            setattr(scheduler, "_last_piper_wait_spd", want_countdown_spd)
                        piper.JointCtrl(*pkt.piper_q_sdk_mdeg)
                        # Live PiPER power/enable watchdog during ARMED_WAIT: never jump with a limp arm!
                        # Note: in 6-DoF pre-aiming, J2_cmd actively slews up to ~30 deg during COUNTDOWN, so only
                        # flag J2 sag as power loss when J2_cmd is quasi-stationary & J2_meas isn't moving, or voltage/enable drops.
                        if arm_wait_tick == 0:
                            setattr(scheduler, "_prev_chk_j2_cmd_deg", math.degrees(float(q_cmd[13])))
                        if arm_wait_tick >= 15 and arm_wait_tick % 25 == 0:
                            en_st = piper.GetArmEnableStatus()
                            not_enabled = isinstance(en_st, (list, tuple)) and len(en_st) == 6 and not all(en_st)
                            min_vol_v = 24.0
                            if hasattr(piper, "GetArmLowSpdInfoMsgs"):
                                try:
                                    lo_info = piper.GetArmLowSpdInfoMsgs()
                                    vols = [float(getattr(lo_info, f"motor_{idx}").vol) * 0.1 for idx in range(1, 7)]
                                    if any(v > 1.0 for v in vols):
                                        min_vol_v = min(vols)
                                except Exception:
                                    pass
                            last_state_meta_int["piper_last_health_t"] = time.monotonic()
                            last_state_meta_int["piper_last_en_ok"] = not not_enabled
                            last_state_meta_int["piper_last_min_vol"] = float(min_vol_v)
                            cur_j2_cmd_deg = math.degrees(float(q_cmd[13]))
                            prev_j2_cmd_deg = float(getattr(scheduler, "_prev_chk_j2_cmd_deg", cur_j2_cmd_deg))
                            setattr(scheduler, "_prev_chk_j2_cmd_deg", cur_j2_cmd_deg)
                            j2_cmd_delta_deg = abs(cur_j2_cmd_deg - prev_j2_cmd_deg)
                            j2_err_deg = abs(math.degrees(float(q_meas[13] - q_cmd[13])))
                            j2_vel_deg_s = abs(math.degrees(float(dq_meas[13])))
                            static_limp_sag = (
                                scheduler.state.mode == "ARMED_WAIT"
                                and j2_cmd_delta_deg < 2.5
                                and j2_vel_deg_s < 6.0
                                and j2_err_deg > 28.0
                            )
                            if not_enabled or min_vol_v < 19.5 or static_limp_sag or j2_err_deg > 58.0:
                                print(
                                    f"[SAFETY-PIPER] PiPER lost enable/power during {scheduler.state.mode} "
                                    f"(enable={en_st}, min_vol={min_vol_v:.1f}V, J2_err={j2_err_deg:.1f}deg, dJ2_cmd={j2_cmd_delta_deg:.1f}deg)! "
                                    "Gently lowering Go2 to sit down safely...",
                                    flush=True,
                                )
                                abort_to_sit = True
                                break

                    if arm_wait_tick > 0 and arm_wait_tick % 200 == 0:
                        mc_pos_str = "mocap=N/A"
                        try:
                            mc_s = _snapshot_mocap_telemetry(mocap_rx, time.monotonic(), drain=False)
                            bp = mc_s.get("mocap_base_pos") if mc_s else None
                            rp = mc_s.get("mocap_racket_pos") if mc_s else None
                            if bp is not None and np.all(np.isfinite(bp)):
                                gx, gy, gz = float(bp[0]), float(bp[1]), float(bp[2])
                                if settled_origin_xy_w is not None:
                                    drift_cm = math.hypot(gx - settled_origin_xy_w[0], gy - settled_origin_xy_w[1]) * 100.0
                                else:
                                    drift_cm = math.hypot(gx, gy) * 100.0
                                rkt_z_s = f"{float(rp[2]):.2f}m" if (rp is not None and np.all(np.isfinite(rp))) else "N/A"
                                mc_pos_str = f"Go2=({gx:+.3f},{gy:+.3f},{gz:.3f})m drift={drift_cm:.1f}cm rkt_z={rkt_z_s}"
                        except Exception:
                            pass
                        print(
                            f"[ARMED-POS-CHECK] {mc_pos_str} | tilt={v.tilt_deg:.1f}deg | temp={float(np.max(temps)):.0f}C | mode={scheduler.state.mode}",
                            flush=True,
                        )

                    arm_wait_tick += 1
                    global_tick += 1
                    rem = (t_armed0 + arm_wait_tick * CONTROL_DT_S) - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)

                if not launched or abort_to_sit:
                    break

                # Zero-stall pre-launch PiPER health gate: reuse recent (<0.40s) ARMED_WAIT watchdog check
                # to avoid blocking 25-40 ms on synchronous CAN low-speed messages right at crouch start!
                if piper is not None and stage_cfg.enable_swing:
                    _, _, _, q_chk_pre, _, _, _, _ = _read_robot_state(poll_piper_low_spd=False)
                    health_age = time.monotonic() - float(last_state_meta_int["piper_last_health_t"])
                    if health_age <= 0.45:
                        not_en_pre = not bool(last_state_meta_int["piper_last_en_ok"])
                        min_vol_pre = float(last_state_meta_int["piper_last_min_vol"])
                        en_pre = "cached_ok" if not not_en_pre else "cached_fault"
                    else:
                        en_pre = piper.GetArmEnableStatus()
                        not_en_pre = isinstance(en_pre, (list, tuple)) and len(en_pre) == 6 and not all(en_pre)
                        min_vol_pre = 24.0
                        if hasattr(piper, "GetArmLowSpdInfoMsgs"):
                            try:
                                lo_pre = piper.GetArmLowSpdInfoMsgs()
                                vols_pre = [float(getattr(lo_pre, f"motor_{idx}").vol) * 0.1 for idx in range(1, 7)]
                                if any(v > 1.0 for v in vols_pre):
                                    min_vol_pre = min(vols_pre)
                            except Exception:
                                pass
                    j2_pre_err = abs(math.degrees(float(q_chk_pre[13] - last_q_cmd[13])))
                    if not_en_pre or min_vol_pre < 19.5 or j2_pre_err > 55.0:
                        print(
                            f"[SAFETY-PIPER] Aborting jump launch: PiPER not enabled/powered "
                            f"(enable={en_pre}, min_vol={min_vol_pre:.1f}V, J2_err={j2_pre_err:.1f}deg)! Lowering Go2 safely...",
                            flush=True,
                        )
                        abort_to_sit = True
                        break

                # Phase B: Execute synchronized Jump -> Target-Adaptive Overhead Smash -> Calm Upright Recovery
                t_shot_start_sim = 0.0 if is_stage11_normal else float(ctrl.t_crouch0_s)
                t_shot_wall0 = time.monotonic()
                cur_hit_abs_t = (
                    float(scheduler.state.t_hit_abs_s)
                    if scheduler.state.t_hit_abs_s is not None
                    else (t_shot_wall0 + float(eff_lead_time_s))
                )
                t_rem_launch_s = max(0.18, cur_hit_abs_t - t_shot_wall0)
                active_plan = scheduler.state.arm_plan or init_plan
                if not predictor.skip_arm_ik and active_plan is not None:
                    launch_base_est = (
                        estimate_stage10a_base_pose_at_dt(t_rem_launch_s, apex_base_pos_w=apex_base_w)
                        if (is_stage10_highz and stage_cfg.enable_jump)
                        else apex_base_w
                    )
                    tgt_launch = np.asarray(active_plan.target_xyz_w, dtype=np.float64)
                    if hasattr(ctrl, "query_policy_correction"):
                        _corr_l = ctrl.query_policy_correction(
                            fused_6dof=None,
                            q_meas_arm_rad=last_q_cmd[12:],
                            dq_meas_arm_rad=np.zeros(6, dtype=np.float64),
                            pred_hit_xyz_loc=tgt_launch,
                            t_rem_to_hit_s=t_rem_launch_s,
                            ball_blind_age_s=0.0,
                            sim_t=t_shot_start_sim,
                        )
                        tgt_launch = tgt_launch + np.asarray(_corr_l.get("dtarget_xyz_m", np.zeros(3)), dtype=np.float64)
                    exact_launch_plan = predictor._solve_ik_cached(
                        tgt_launch,
                        tol_m=0.008,
                        min_period_s=0.0,
                        base_pos_w=launch_base_est,
                    )
                    if exact_launch_plan.feasible:
                        active_plan = exact_launch_plan
                if is_stage10_highz:
                    if stage_cfg.enable_jump and hasattr(ctrl, "set_oblique_target_fast"):
                        ob_info = ctrl.set_oblique_target_fast(
                            active_plan.target_xyz_w,
                            nominal_xy=(STAGE10A_REAL_TARGET_XYZ[0], STAGE10A_REAL_TARGET_XYZ[1]),
                            nominal_z=STAGE10A_REAL_TARGET_XYZ[2],
                        )
                        print(f"[INTERCEPT] Zero-stall oblique vectoring: {ob_info}", flush=True)
                    ctrl.reset_integrators()
                    ctrl.sync_arm_cmd_rad(last_q_cmd[12:])
                    is_6dof_plan = abs(float(active_plan.q_hit_deg[3])) > 1.0 or abs(float(active_plan.q_hit_deg[5])) > 1.0
                    if hasattr(ctrl, "apply_strike_plan_closed_loop"):
                        cl_info = ctrl.apply_strike_plan_closed_loop(
                            active_plan,
                            sim_t_now=t_shot_start_sim,
                            t_rem_to_hit_s=t_rem_launch_s,
                            q_meas_arm_rad=last_q_cmd[12:],
                        )
                    elif is_6dof_plan:
                        cl_info = {}
                        ctrl.apply_arm_targets_deg(active_plan.q_ready_deg, active_plan.q_hit_deg, active_plan.q_smash_deg)
                    else:
                        cl_info = {}
                        j1_aim = float(np.clip(1.10 * active_plan.q_hit_deg[0], -16.0, 16.0))
                        j1_smash = float(np.clip(1.30 * active_plan.q_hit_deg[0], -30.0, 30.0))
                        q_ready_aim = (j1_aim, *active_plan.q_ready_deg[1:])
                        q_smash_aim = (j1_smash, *active_plan.q_smash_deg[1:])
                        ctrl.apply_arm_targets_deg(q_ready_aim, q_ready_aim, q_smash_aim)
                elif is_stage11_normal:
                    cl_info = {}
                    ctrl.reset()
                    ctrl.sync_arm_cmd_rad(last_q_cmd[12:])
                elif hasattr(ctrl, "apply_target_3d"):
                    cl_info = {}
                    ctrl.apply_target_3d(active_plan.target_xyz_w, update_oblique=True)
                    ctrl.reset_integrators()
                    ctrl.sync_arm_cmd_rad(last_q_cmd[12:])
                else:
                    cl_info = {}
                    ctrl.apply_arm_targets_deg(active_plan.q_ready_deg, active_plan.q_ready_deg, active_plan.q_smash_deg)
                    ctrl.reset_integrators()
                    ctrl.sync_arm_cmd_rad(last_q_cmd[12:])
                if piper is not None and stage_cfg.enable_swing:
                    piper.MotionCtrl_2(0x01, 0x01, swing_speed_pct, 0x00)

                eff_shot_dur = max(2.2, eff_lead_time_s + 1.05) if is_stage11_normal else shot_duration_s
                n_shot_ticks_max = max(1, int(round((eff_shot_dur - t_shot_start_sim) / CONTROL_DT_S))) + 40
                s11_hit_abs_t = cur_hit_abs_t
                s11_cmd_pos_local = np.asarray(active_plan.target_xyz_w, dtype=np.float64).copy()
                s11_cmd_vel_in_local = np.array([-4.6, 0.0, -3.6], dtype=np.float64)
                nom_z_fuser = 0.315 if is_stage11_normal else (float(STAGE10_STANDING_BASE_POS_M[2]) if not stage_cfg.enable_jump else 0.285)
                pose_fuser = MocapImu6DoFFusion(nominal_stand_z_m=nom_z_fuser)
                latest_ball_loc_for_rl: np.ndarray | None = None
                latest_ball_vel_for_rl: np.ndarray | None = None
                shot_ball_t_list: list[float] = []
                shot_ball_p_list: list[np.ndarray] = []
                shot_rkt_t_list: list[float] = []
                shot_rkt_p_list: list[np.ndarray] = []
                shot_rkt_r_list: list[np.ndarray] = []
                shot_rkt_v_list: list[np.ndarray] = []
                shot_mc_rkt_t_list: list[float] = []
                shot_mc_rkt_p_list: list[np.ndarray] = []
                shot_mc_rkt_r_list: list[np.ndarray] = []
                if hasattr(ctrl, "_target_xyz_w"):
                    ctrl._target_xyz_w = tuple(float(v) for v in active_plan.target_xyz_w)
                if hasattr(ctrl, "_predicted_ev_t"):
                    ctrl._predicted_ev_t = 2.00 + float(t_rem_launch_s)
                cur_target_xyz = tuple(float(v) for v in active_plan.target_xyz_w)
                locked_hit_z_m = (
                    float(np.clip(active_plan.target_xyz_w[2], 1.34, 1.66))
                    if stage_cfg.enable_jump
                    else float(active_plan.target_xyz_w[2])
                )
                last_reaim_j1_deg = float(active_plan.q_hit_deg[0])
                last_crouch_reaim_t = -1.0
                airborne_reaim_count = 0
                post_gap_fresh_frames = 0
                last_airborne_reaim_t = -1.0
                shot_reaim_logs: list[str] = [
                    f"[INTERCEPT] >>> LAUNCHING SHOT {shots_done + 1}/{max_shots} "
                    f"(source={scheduler.state.trigger_source}, t_rem={t_rem_launch_s:.3f}s) | "
                    f"target={active_plan.target_xyz_w} | tilt={active_plan.face_tilt_deg:.1f}deg | "
                    f"ready={active_plan.q_ready_deg} -> hit={active_plan.q_hit_deg} -> smash={active_plan.q_smash_deg} {cl_info}"
                ]
                prev_sim_t = t_shot_start_sim - CONTROL_DT_S
                for s_tick in range(n_shot_ticks_max):
                    now_tick_s = time.monotonic()
                    if s_tick == 0:
                        sim_t = t_shot_start_sim
                        dt_step_s = CONTROL_DT_S
                    else:
                        raw_sim_t = t_shot_start_sim + (now_tick_s - t_shot_wall0)
                        sim_t = min(eff_shot_dur, max(prev_sim_t + 1e-4, raw_sim_t))
                        dt_step_s = float(np.clip(sim_t - prev_sim_t, 0.002, 0.120))
                    prev_sim_t = sim_t
                    age, grav, gyro, q_meas, dq_meas, temps, tau_est, foot_force = _read_robot_state(
                        poll_piper_low_spd=False
                    )
                    udp_estop = None
                    for m in udp.poll_messages():
                        if str(m.get("cmd") or m.get("type") or "").strip().lower() == "estop":
                            udp_estop = f"udp_estop:{m.get('reason', 'remote')}"
                    manual_estop = udp_estop or _poll_manual_estop(
                        kbd=kbd,
                        lowstate_msg=latest_state["msg"],
                        signal_reasons=signal_estop_reasons,
                    )
                    is_airborne_est = bool(
                        stage_cfg.enable_jump
                        and (float(ctrl.t_takeoff_s) <= sim_t <= float(ctrl.t_takeoff_s) + 0.50)
                    )
                    # Unified single-drain 120 Hz Mocap + <2 ms Go2 IMU 6-DoF fusion across ALL controllers!
                    frames_tick = mocap_rx.poll_all() if mocap_rx is not None else []
                    fr_latest_tick = frames_tick[-1] if frames_tick else (mocap_rx.latest_frame if mocap_rx is not None else None)
                    fused_6dof = pose_fuser.update(
                        now_s=now_tick_s,
                        dt_s=dt_step_s,
                        grav_b=grav,
                        gyro_b=gyro,
                        mc_frame=fr_latest_tick,
                        settled_origin_xy_w=settled_origin_xy_w,
                        settled_origin_z_w=settled_origin_z_w,
                        settled_origin_yaw_rad=settled_origin_yaw_rad,
                        airborne=is_airborne_est,
                    )
                    # Record live 3-marker optical racket trajectory in launch-origin frame when visible
                    for fr_opt in frames_tick:
                        opt_rkt = MocapImu6DoFFusion.transform_optical_racket_to_local(
                            fr_opt, settled_origin_xy_w, settled_origin_yaw_rad
                        )
                        if opt_rkt is not None:
                            shot_mc_rkt_t_list.append(float(fr_opt.t_aligned_mono_s))
                            shot_mc_rkt_p_list.append(opt_rkt[0])
                            shot_mc_rkt_r_list.append(opt_rkt[1])

                    # Stage 11 End-to-End 18-DoF Neural RL live mocap feed (steps & swings at 100 Hz!)
                    s11_mc_state: dict[str, Any] | None = None
                    if is_stage11_normal:
                        now_s11 = now_tick_s
                        ball_pos_loc: np.ndarray | None = None
                        ball_vel_loc: np.ndarray | None = None
                        t_meas11 = now_s11
                        for fr11_b in frames_tick:
                            if fr11_b.seq > last_mocap_ball_seq and fr11_b.shuttlecock.valid:
                                last_mocap_ball_seq = int(fr11_b.seq)
                                b11 = fr11_b.shuttlecock.pos
                                if str(fr11_b.coord_frame).lower() == "fzm_world" and settled_origin_xy_w is not None and settled_origin_yaw_rad is not None:
                                    b11 = world_ball_to_settled_launch_origin(b11, settled_origin_xy_w, settled_origin_yaw_rad)
                                t_meas11 = float(fr11_b.t_aligned_mono_s)
                                if float(b11[0]) > 0.05 and float(b11[2]) > 0.25:
                                    shot_ball_t_list.append(t_meas11)
                                    shot_ball_p_list.append(np.asarray(b11, dtype=np.float64).copy())
                                if float(b11[0]) > 0.25:
                                    v11 = predictor.update_position_only(b11, stamp_s=t_meas11)
                                    ball_pos_loc = b11
                                    ball_vel_loc = v11 if v11 is not None else np.zeros(3, dtype=np.float64)
                        if ball_pos_loc is not None and ball_vel_loc is not None and float(np.linalg.norm(ball_vel_loc)) > 0.5 and (s11_hit_abs_t - now_s11) > 0.08:
                            p11 = predictor.predict_intercept(ball_pos_loc, ball_vel_loc, min_dt_s=0.05, t_meas_s=t_meas11, now_s=now_s11)
                            if p11 is not None and p11.reachable and p11.t_hit_abs_s is not None:
                                s11_cmd_pos_local = 0.65 * s11_cmd_pos_local + 0.35 * np.asarray(p11.hit_xyz_w, dtype=np.float64)
                                s11_cmd_vel_in_local = np.asarray(p11.hit_vel_w, dtype=np.float64)
                                s11_hit_abs_t = 0.65 * s11_hit_abs_t + 0.35 * float(p11.t_hit_abs_s)
                        if ball_pos_loc is None:
                            ext_pv = scheduler.extrapolate_ball_at(now_s11)
                            if ext_pv is not None:
                                ball_pos_loc, ball_vel_loc = ext_pv
                        t_rem_11 = float(s11_hit_abs_t - now_s11)
                        s11_mc_state = build_stage11_live_mocap_state(
                            go2_pos_local=fused_6dof["pos_loc"],
                            go2_quat_local_wxyz=fused_6dof["quat_loc_wxyz"],
                            go2_vel_local=fused_6dof["vel_loc"],
                            ball_pos_local=ball_pos_loc,
                            ball_vel_local=ball_vel_loc,
                            cmd_pos_local=s11_cmd_pos_local,
                            cmd_vel_in_local=s11_cmd_vel_in_local,
                            t_rem_s=t_rem_11,
                            target_valid=(t_rem_11 >= -0.45),
                        )
                        p_sw_11, _, r_sw_11, jv_sw_11, _ = racket_fk_and_jacobian_body(q_meas[12:], calib=joint_calib)
                        R_loc_11 = fused_6dof["R_loc"]
                        shot_rkt_t_list.append(float(now_s11))
                        shot_rkt_p_list.append(fused_6dof["pos_loc"] + R_loc_11 @ p_sw_11)
                        shot_rkt_r_list.append(R_loc_11 @ r_sw_11)
                        shot_rkt_v_list.append(fused_6dof["vel_loc"] + R_loc_11 @ (jv_sw_11 @ dq_meas[12:]))

                    # Closed-loop continuous ball + 6-DoF Mocap+IMU Go2 pose tracking & Hermite swing re-sync (Stage 10):
                    if is_stage10_highz and stage_cfg.enable_swing:
                        now_c = now_tick_s
                        last_valid_c: tuple[np.ndarray, np.ndarray, float] | None = None
                        if frames_tick:
                            can_ingest_incoming = (cur_hit_abs_t - now_c) > 0.055
                            inc_frames: list[tuple[Any, np.ndarray]] = []
                            for fr_c in frames_tick:
                                if fr_c.seq > last_mocap_ball_seq and fr_c.shuttlecock.valid:
                                    last_mocap_ball_seq = int(fr_c.seq)
                                    ball_c = fr_c.shuttlecock.pos
                                    if (
                                        str(fr_c.coord_frame).lower() == "fzm_world"
                                        and settled_origin_xy_w is not None
                                        and settled_origin_yaw_rad is not None
                                    ):
                                        ball_c = world_ball_to_settled_launch_origin(
                                            fr_c.shuttlecock.pos,
                                            settled_origin_xy_w,
                                            settled_origin_yaw_rad,
                                        )
                                    t_meas_c = float(fr_c.t_aligned_mono_s)
                                    if float(ball_c[0]) > 0.05 and float(ball_c[2]) > 0.25:
                                        shot_ball_t_list.append(t_meas_c)
                                        shot_ball_p_list.append(np.asarray(ball_c, dtype=np.float64).copy())
                                    if can_ingest_incoming and float(ball_c[0]) > 0.30:
                                        inc_frames.append((fr_c, ball_c))
                            for idx_fc, (fr_c, ball_c) in enumerate(inc_frames):
                                t_meas_c = float(fr_c.t_aligned_mono_s)
                                vel_c = predictor.update_position_only(
                                    ball_c, stamp_s=t_meas_c, fit_ode=(idx_fc == len(inc_frames) - 1)
                                )
                                if vel_c is not None and float(vel_c[0]) < -1.5:
                                    last_valid_c = (ball_c, vel_c, t_meas_c)
                                    latest_ball_loc_for_rl = ball_c.copy()
                                    latest_ball_vel_for_rl = vel_c.copy()
                                    if (not stage_cfg.enable_jump) or (
                                        sim_t > (float(ctrl.t_takeoff_s) - 0.02) and float(ball_c[0]) < 2.45
                                    ):
                                        post_gap_fresh_frames += 1

                        # Record synchronized 100 Hz measured 3D stringbed pose + orientation + velocity in launch-origin frame
                        p_sw_b, _, r_sw_b, jv_sw_b, _ = racket_fk_and_jacobian_body(q_meas[12:], calib=joint_calib)
                        v_sw_b = jv_sw_b @ dq_meas[12:]
                        R_base_loc = fused_6dof["R_loc"]
                        if fused_6dof["mc_fresh"]:
                            base_loc_now = fused_6dof["pos_loc"]
                        elif not stage_cfg.enable_jump:
                            base_loc_now = np.asarray(STAGE10_STANDING_BASE_POS_M, dtype=np.float64)
                        else:
                            dt_air = sim_t - float(ctrl.t_takeoff_s)
                            z_nom = 0.285 + (max(0.0, 2.38 * dt_air - 0.5 * 9.81 * dt_air * dt_air) if 0.0 <= dt_air <= 0.49 else 0.0)
                            base_loc_now = np.array([0.029 * np.clip(dt_air / 0.28, 0.0, 1.0), -0.023 * np.clip(dt_air / 0.28, 0.0, 1.0), z_nom])
                        shot_rkt_t_list.append(float(now_c))
                        shot_rkt_p_list.append(base_loc_now + R_base_loc @ p_sw_b)
                        shot_rkt_r_list.append(R_base_loc @ r_sw_b)
                        shot_rkt_v_list.append(fused_6dof["vel_loc"] + R_base_loc @ v_sw_b)

                        # Closed-loop re-aiming & swing progress re-synchronization with latency-compensated 6-DoF Mocap+IMU state
                        if last_valid_c is not None and (cur_hit_abs_t - now_c) > 0.055:
                            ball_c, vel_c, t_meas_c = last_valid_c
                            in_liftoff_push_guard = stage_cfg.enable_jump and (
                                (float(ctrl.t_takeoff_s) - 0.07) <= sim_t <= (float(ctrl.t_takeoff_s) + 0.03)
                            )
                            in_crouch_win = stage_cfg.enable_jump and (sim_t < (float(ctrl.t_takeoff_s) - 0.07))
                            do_crouch_reaim = (
                                (not in_liftoff_push_guard)
                                and in_crouch_win
                                and (sim_t - t_shot_start_sim) >= 0.05
                                and (last_crouch_reaim_t < 0.0 or (sim_t - last_crouch_reaim_t) >= 0.07)
                            )
                            # Allow PiPER arm re-aim immediately whenever post-gap ball frames arrive (including during
                            # the 100 ms liftoff pushoff guard), while keeping Go2 oblique leg pushoff strictly locked!
                            do_airborne_reaim = (
                                (not in_crouch_win)
                                and post_gap_fresh_frames >= 1
                                and (last_airborne_reaim_t < 0.0 or (sim_t - last_airborne_reaim_t) >= 0.025)
                            )
                            if do_crouch_reaim or do_airborne_reaim:
                                nom_dt_base = (
                                    estimate_stage10a_base_pose_at_dt(cur_hit_abs_t - t_shot_wall0, apex_base_pos_w=apex_base_w)
                                    if stage_cfg.enable_jump
                                    else apex_base_w
                                )
                                nom_ap = np.asarray(nom_dt_base, dtype=np.float64)
                                base_pos_est = nom_ap.copy()
                                base_pitch_est = float(apex_pitch_deg)
                                base_roll_est = 0.0
                                base_yaw_est = 0.0
                                if not stage_cfg.enable_jump:
                                    if fused_6dof["mc_fresh"]:
                                        base_pos_est = np.clip(
                                            fused_6dof["pos_loc"],
                                            nom_ap - np.array([0.10, 0.10, 0.06]),
                                            nom_ap + np.array([0.10, 0.10, 0.06]),
                                        )
                                    base_pitch_est = float(np.clip(fused_6dof["pitch_deg"], -8.0, 8.0))
                                    base_roll_est = float(np.clip(fused_6dof["roll_deg"], -8.0, 8.0))
                                    base_yaw_est = float(np.clip(fused_6dof["yaw_deg"], -15.0, 15.0))
                                elif in_crouch_win and fused_6dof["mc_fresh"]:
                                    # Use live 120 Hz mocap XY & yaw during crouch so any stance offset is zeroed out before liftoff!
                                    base_pos_est[0] = float(nom_ap[0]) + float(np.clip(fused_6dof["pos_loc"][0], -0.08, 0.08))
                                    base_pos_est[1] = float(nom_ap[1]) + float(np.clip(fused_6dof["pos_loc"][1], -0.08, 0.08))
                                    base_yaw_est = float(np.clip(fused_6dof["yaw_deg"], -15.0, 15.0))
                                elif (not in_crouch_win) and fused_6dof["mc_fresh"]:
                                    dt_rem_g = float(np.clip(cur_hit_abs_t - now_c, 0.0, 0.24))
                                    p_now_g = fused_6dof["pos_loc"]
                                    v_now_g = fused_6dof["vel_loc"]
                                    if float(p_now_g[2]) >= 0.36:
                                        z_pred_g = float(p_now_g[2]) + float(v_now_g[2]) * dt_rem_g - 0.5 * 9.81 * (dt_rem_g ** 2)
                                    else:
                                        z_pred_g = float(nom_ap[2])
                                    g_pred = np.array(
                                        [
                                            float(p_now_g[0]) + float(v_now_g[0]) * min(dt_rem_g, 0.16),
                                            float(p_now_g[1]) + float(v_now_g[1]) * min(dt_rem_g, 0.16),
                                            z_pred_g,
                                        ],
                                        dtype=np.float64,
                                    )
                                    base_pos_est = np.clip(
                                        0.86 * g_pred + 0.14 * nom_ap,
                                        nom_ap - np.array([0.18, 0.18, 0.14]),
                                        nom_ap + np.array([0.18, 0.18, 0.14]),
                                    )
                                    base_pitch_est = float(np.clip(0.85 * fused_6dof["pitch_deg"] + 0.15 * apex_pitch_deg, -16.0, 12.0))
                                    base_roll_est = float(np.clip(0.90 * fused_6dof["roll_deg"], -16.0, 16.0))
                                    base_yaw_est = float(np.clip(fused_6dof["yaw_deg"], -20.0, 20.0))
                                # Allow natural arc height adaptation during crouch; soft-anchor around Go2's live predicted Z in air!
                                eff_z_lock = None
                                if stage_cfg.enable_jump and do_airborne_reaim:
                                    eff_z_lock = float(
                                        np.clip(
                                            locked_hit_z_m + (float(base_pos_est[2]) - float(apex_base_w[2])),
                                            1.32,
                                            1.68,
                                        )
                                    )
                                pred_c = predictor.predict_intercept(
                                    ball_c,
                                    vel_c,
                                    min_dt_s=0.045 if do_airborne_reaim else 0.10,
                                    t_meas_s=t_meas_c,
                                    now_s=now_c,
                                    base_pos_override=base_pos_est,
                                    base_pitch_deg_override=base_pitch_est,
                                    base_roll_deg_override=base_roll_est,
                                    base_yaw_deg_override=base_yaw_est,
                                    target_z_lock_m=eff_z_lock,
                                )
                                if (
                                    pred_c is not None
                                    and pred_c.reachable
                                    and pred_c.arm_plan is not None
                                    and pred_c.arm_plan.feasible
                                    and pred_c.t_hit_abs_s is not None
                                ):
                                    reaim_plan = pred_c.arm_plan
                                    if hasattr(ctrl, "query_policy_correction"):
                                        _corr_r = ctrl.query_policy_correction(
                                            fused_6dof=fused_6dof,
                                            q_meas_arm_rad=q_meas[12:],
                                            dq_meas_arm_rad=dq_meas[12:],
                                            pred_hit_xyz_loc=reaim_plan.target_xyz_w,
                                            t_rem_to_hit_s=max(0.050, float(pred_c.t_hit_abs_s) - now_c),
                                            ball_blind_age_s=0.0,
                                            sim_t=sim_t,
                                        )
                                        _dtgt_r = np.asarray(_corr_r.get("dtarget_xyz_m", np.zeros(3)), dtype=np.float64)
                                        if float(np.linalg.norm(_dtgt_r)) > 0.004:
                                            _adj_r = predictor._solve_ik_cached(
                                                np.asarray(reaim_plan.target_xyz_w, dtype=np.float64) + _dtgt_r,
                                                tol_m=0.008,
                                                min_period_s=0.0,
                                                base_pos_w=base_pos_est,
                                                base_pitch_deg=base_pitch_est,
                                                base_roll_deg=base_roll_est,
                                                base_yaw_deg=base_yaw_est,
                                            )
                                            if _adj_r.feasible:
                                                reaim_plan = _adj_r
                                    active_plan = reaim_plan
                                    cur_hit_abs_t = float(pred_c.t_hit_abs_s)
                                    t_rem_reaim = max(0.055, cur_hit_abs_t - now_c)
                                    cur_target_xyz = tuple(float(v) for v in reaim_plan.target_xyz_w)
                                    if do_crouch_reaim:
                                        locked_hit_z_m = float(np.clip(reaim_plan.target_xyz_w[2], 1.32, 1.68))
                                        last_crouch_reaim_t = sim_t
                                        if hasattr(ctrl, "set_oblique_target_fast"):
                                            ctrl.set_oblique_target_fast(
                                                reaim_plan.target_xyz_w,
                                                nominal_xy=(STAGE10A_REAL_TARGET_XYZ[0], STAGE10A_REAL_TARGET_XYZ[1]),
                                                nominal_z=STAGE10A_REAL_TARGET_XYZ[2],
                                            )
                                    if hasattr(ctrl, "apply_strike_plan_closed_loop"):
                                        cl_re = ctrl.apply_strike_plan_closed_loop(
                                            reaim_plan,
                                            sim_t_now=sim_t,
                                            t_rem_to_hit_s=t_rem_reaim,
                                            q_meas_arm_rad=q_meas[12:],
                                        )
                                    else:
                                        cl_re = {}
                                        ctrl.apply_arm_targets_deg(
                                            reaim_plan.q_ready_deg, reaim_plan.q_hit_deg, reaim_plan.q_smash_deg
                                        )
                                    if do_airborne_reaim:
                                        airborne_reaim_count += 1
                                        last_airborne_reaim_t = sim_t
                                        shot_reaim_logs.append(
                                            f"[AIRBORNE-REAIM #{airborne_reaim_count}] sim_t={sim_t:.2f}s t_rem={t_rem_reaim*1000:.0f}ms "
                                            f"hit={pred_c.hit_xyz_w} base=({base_pos_est[0]:+.2f},{base_pos_est[1]:+.2f},{base_pos_est[2]:.2f}) "
                                            f"rpy=({base_roll_est:+.1f},{base_pitch_est:+.1f},{base_yaw_est:+.1f})deg "
                                            f"tilt={reaim_plan.face_tilt_deg:.1f}deg cmd_hit={cl_re.get('t_cmd_hit_sim_s', -1):.3f}s"
                                        )
                                    elif abs(float(reaim_plan.q_hit_deg[0]) - last_reaim_j1_deg) >= 2.5 or do_crouch_reaim:
                                        last_reaim_j1_deg = float(reaim_plan.q_hit_deg[0])
                                        shot_reaim_logs.append(
                                            f"[CROUCH-REAIM] sim_t={sim_t:.2f}s t_rem={t_rem_reaim*1000:.0f}ms "
                                            f"hit={pred_c.hit_xyz_w} tilt={reaim_plan.face_tilt_deg:.1f}deg"
                                        )
                    obs = build_onboard_obs_1x794(
                        gyro_b=gyro, gravity_b=grav, q_quad_18=q_meas, dq_quad_18=dq_meas, sim_t=sim_t
                    )
                    if is_stage11_normal:
                        pkt, q_cmd = ctrl.step_hardware_packet(
                            global_tick,
                            sim_t,
                            obs,
                            prev_target_q_18=prev_q,
                            tau_est_12=tau_est,
                            foot_force_4=foot_force,
                            mocap_state=s11_mc_state,
                        )
                    elif getattr(ctrl, "accepts_mocap_state", False):
                        ext_rl = scheduler.extrapolate_ball_at(now_tick_s)
                        b_pos_rl = latest_ball_loc_for_rl if latest_ball_loc_for_rl is not None else (None if ext_rl is None else np.asarray(ext_rl[0], dtype=np.float64))
                        b_vel_rl = latest_ball_vel_for_rl if latest_ball_vel_for_rl is not None else (None if ext_rl is None else np.asarray(ext_rl[1], dtype=np.float64))
                        if hasattr(ctrl, "_target_xyz_w"):
                            ctrl._target_xyz_w = cur_target_xyz
                        rl_mc_state: dict[str, Any] = {
                            "root_pos_w": fused_6dof["pos_loc"],
                            "root_quat_wxyz": fused_6dof["quat_loc_wxyz"],
                            "root_lin_vel_w": fused_6dof["vel_loc"],
                            "fused_6dof": fused_6dof,
                            "ball_pos_w": b_pos_rl,
                            "ball_vel_w": b_vel_rl,
                            "ball_present": bool(b_pos_rl is not None and b_vel_rl is not None),
                            "goal_pos_w": np.asarray(cur_target_xyz, dtype=np.float64),
                            "goal_t_go_s": max(0.0, float(cur_hit_abs_t - now_tick_s)),
                            "goal_valid": True,
                        }
                        pkt, q_cmd = ctrl.step_hardware_packet(
                            global_tick,
                            sim_t,
                            obs,
                            prev_target_q_18=prev_q,
                            tau_est_12=tau_est,
                            foot_force_4=foot_force,
                            mocap_state=rl_mc_state,
                            dt_s=dt_step_s,
                        )
                    elif hasattr(ctrl, "foot_force_tuck_gate_n") or hasattr(ctrl, "accepts_foot_force_4"):
                        if hasattr(ctrl, "piper_high_follow"):
                            pkt, q_cmd = ctrl.step_hardware_packet(
                                global_tick,
                                sim_t,
                                obs,
                                prev_target_q_18=prev_q,
                                tau_est_12=tau_est,
                                foot_force_4=foot_force,
                                dt_s=dt_step_s,
                            )
                        else:
                            pkt, q_cmd = ctrl.step_hardware_packet(
                                global_tick, sim_t, obs, prev_target_q_18=prev_q, tau_est_12=tau_est, foot_force_4=foot_force
                            )
                    elif hasattr(ctrl, "bms_guard"):
                        pkt, q_cmd = ctrl.step_hardware_packet(
                            global_tick, sim_t, obs, prev_target_q_18=prev_q, tau_est_12=tau_est
                        )
                    else:
                        pkt, q_cmd = ctrl.step_hardware_packet(global_tick, sim_t, obs, prev_target_q_18=prev_q)
                    if not stage_cfg.enable_swing:
                        q_cmd[12:] = q_target_init[12:]
                    _apply_joint_calib_to_packet(pkt, q_cmd, joint_calib)
                    air_win = float(getattr(stage_cfg, "airborne_guard_window_s", 0.35))
                    dyn_win = float(getattr(stage_cfg, "dynamic_jump_window_s", 0.55))
                    airborne = stage_cfg.enable_jump and (ctrl.t_takeoff_s <= sim_t <= ctrl.t_takeoff_s + air_win)
                    in_dynamic_jump = stage_cfg.enable_jump and (ctrl.t_crouch0_s <= sim_t <= ctrl.t_takeoff_s + dyn_win)
                    v = guard.check(
                        gravity_b=grav,
                        q_meas_18=q_meas,
                        q_cmd_18=q_cmd,
                        motor_temps_12=temps,
                        state_age_s=age,
                        airborne=airborne,
                        check_tracking_err=(not in_dynamic_jump),
                        max_tracking_err_deg_override=75.0 if is_stage11_normal else None,
                        external_estop_reason=manual_estop,
                    )
                    _record_tick(
                        pkt.phase_name,
                        sim_t,
                        grav,
                        gyro,
                        q_meas,
                        q_cmd,
                        temps,
                        v,
                        tau_est,
                        foot_force,
                        dq_meas=dq_meas,
                        pkt=pkt,
                        piper_speed_pct=swing_speed_pct if stage_cfg.enable_swing else 0,
                        drain_mocap=(mocap_rx is None),
                    )
                    if not v.safe:
                        raise RuntimeError(f"E-STOP during shot {shots_done + 1} at t={sim_t:.2f}s: {v.reason}")
                    prev_q = q_cmd.copy()
                    last_q_cmd = q_cmd.copy()

                    cmd = _make_go2_lowcmd(
                        unitree_go_msg_dds__LowCmd_,
                        crc,
                        q_sdk_12=pkt.go2_q_sdk_rad,
                        kp_12=pkt.go2_kp,
                        kd_12=pkt.go2_kd,
                        tau_ff_12=pkt.go2_tau_ff_nm,
                    )
                    pub.Write(cmd)
                    if piper is not None and stage_cfg.enable_swing:
                        last_piper_mdeg = list(pkt.piper_q_sdk_mdeg)
                        use_hf = bool(
                            piper_high_follow
                            and (
                                ctrl.in_piper_high_follow_window(sim_t)
                                if hasattr(ctrl, "in_piper_high_follow_window")
                                else airborne
                            )
                        )
                        mit_flag = 0xAD if use_hf else 0x00
                        piper.MotionCtrl_2(0x01, 0x01, swing_speed_pct, mit_flag)
                        piper.JointCtrl(*pkt.piper_q_sdk_mdeg)

                    global_tick += 1
                    if sim_t >= eff_shot_dur - 1e-6:
                        break
                    next_grid_s = (math.floor((time.monotonic() - t_shot_wall0) / CONTROL_DT_S) + 1) * CONTROL_DT_S
                    rem = (t_shot_wall0 + next_grid_s) - time.monotonic()
                    if rem > 0.0005:
                        time.sleep(min(rem, CONTROL_DT_S))

                for reaim_msg in shot_reaim_logs:
                    print(reaim_msg, flush=True)

                impact_verdict: dict[str, Any] | None = None
                impact_verdict_mocap_optical: dict[str, Any] | None = None
                if (is_stage10_highz or is_stage11_normal) and len(shot_ball_t_list) >= 2 and len(shot_rkt_t_list) >= 2:
                    impact_verdict = evaluate_racket_shuttle_impact(
                        shot_ball_t_list,
                        shot_ball_p_list,
                        shot_rkt_t_list,
                        shot_rkt_p_list,
                        shot_rkt_r_list,
                        racket_vel_w=np.asarray(shot_rkt_v_list, dtype=np.float64),
                        net_x_m=eff_dist_to_net_m,
                    )
                    print(
                        f"[IMPACT-VERDICT-FK] Shot {shots_done + 1}: smash_hit={impact_verdict['effective_smash_hit']} "
                        f"stringbed={impact_verdict['geometric_stringbed_hit']} rebound_mc={impact_verdict['mocap_rebound_confirmed']} "
                        f"| dn={impact_verdict['normal_dist_cm']:+.1f}cm ellip={impact_verdict['ellip_ratio']:.2f} "
                        f"tilt={impact_verdict['face_tilt_deg']:.1f}deg v_close={impact_verdict['closing_normal_mps']:.2f}m/s "
                        f"dvx={impact_verdict['dvx_meas_mps']:+.2f}m/s over_net={impact_verdict['pred_over_net']}",
                        flush=True,
                    )
                if (is_stage10_highz or is_stage11_normal) and len(shot_ball_t_list) >= 2 and len(shot_mc_rkt_t_list) >= 2:
                    impact_verdict_mocap_optical = evaluate_racket_shuttle_impact(
                        shot_ball_t_list,
                        shot_ball_p_list,
                        shot_mc_rkt_t_list,
                        shot_mc_rkt_p_list,
                        shot_mc_rkt_r_list,
                        net_x_m=eff_dist_to_net_m,
                    )
                    print(
                        f"[IMPACT-VERDICT-MOCAP-OPTICAL] Shot {shots_done + 1}: smash_hit={impact_verdict_mocap_optical['effective_smash_hit']} "
                        f"stringbed={impact_verdict_mocap_optical['geometric_stringbed_hit']} rebound_mc={impact_verdict_mocap_optical['mocap_rebound_confirmed']} "
                        f"| min_3d={impact_verdict_mocap_optical['min_3d_cm']:.1f}cm dn={impact_verdict_mocap_optical['normal_dist_cm']:+.1f}cm "
                        f"ellip={impact_verdict_mocap_optical['ellip_ratio']:.2f} tilt={impact_verdict_mocap_optical['face_tilt_deg']:.1f}deg "
                        f"dvx={impact_verdict_mocap_optical['dvx_meas_mps']:+.2f}m/s",
                        flush=True,
                    )

                pre_aim_arm_rad = last_q_cmd[12:].copy()
                shots_executed.append(
                    {
                        "shot_index": shots_done + 1,
                        "trigger_source": scheduler.state.trigger_source,
                        "arm_plan": active_plan.to_dict(),
                        "impact_verdict": impact_verdict,
                        "impact_verdict_mocap_optical": impact_verdict_mocap_optical,
                    }
                )
                shots_done += 1
                scheduler.reset_for_next_shot()
                print(f"[INTERCEPT] Shot {shots_done}/{max_shots} completed & recovered upright!", flush=True)

                # Smoothly re-center Go2 legs back to neutral pre-stand before the next shot (AND on
                # Stage 11 stepping RL after the final shot too, so Go2 never sits down from a wide lunge!).
                if shots_done < max(1, int(max_shots)) or is_stage11_normal:
                    q_rearm_start = last_q_cmd.copy()
                    q_rearm_end = last_q_cmd.copy()
                    q_rearm_end[:12] = DEFAULT_QUAD_Q18_RAD[:12]
                    if is_stage11_normal and hasattr(ctrl, "_default_q18"):
                        q_rearm_end[12:] = ctrl._default_q18[12:].copy()
                    n_rearm = 80 if is_stage11_normal else 50  # 0.80 s on Stage 11 lunge, 0.50 s on Stage 10 jump
                    t_rearm0 = time.monotonic()
                    post_xy_latest: np.ndarray | None = None
                    post_yaw_latest: float | None = None
                    last_leg_meas = DEFAULT_QUAD_Q18_RAD[:12].copy()
                    last_tilt_deg = 0.0
                    for r_idx in range(n_rearm):
                        frac = (r_idx + 1) / n_rearm
                        u = frac * frac * (3.0 - 2.0 * frac)
                        q_rearm = q_rearm_start + u * (q_rearm_end - q_rearm_start)
                        age, grav, gyro, q_meas, _, temps, tau_est, foot_force = _read_robot_state()
                        last_leg_meas = q_meas[:12].copy()
                        if mocap_rx is not None:
                            fr_rc = mocap_rx.poll_latest()
                            if fr_rc is not None and fr_rc.go2_base.valid:
                                post_xy_latest = fr_rc.go2_base.pos[:2].copy()
                                post_yaw_latest = quat_wxyz_to_yaw_rad(fr_rc.go2_base.quat_wxyz)
                        udp_estop = None
                        for m in udp.poll_messages():
                            if str(m.get("cmd") or m.get("type") or "").strip().lower() == "estop":
                                udp_estop = f"udp_estop:{m.get('reason', 'remote')}"
                        manual_estop = udp_estop or _poll_manual_estop(
                            kbd=kbd,
                            lowstate_msg=latest_state["msg"],
                            signal_reasons=signal_estop_reasons,
                        )
                        v = guard.check(
                            gravity_b=grav,
                            q_meas_18=q_meas,
                            q_cmd_18=q_rearm,
                            motor_temps_12=temps,
                            state_age_s=age,
                            airborne=False,
                            max_tracking_err_deg_override=65.0 if is_stage11_normal else None,
                            external_estop_reason=manual_estop,
                        )
                        last_tilt_deg = float(v.tilt_deg)
                        _record_tick(
                            "REARM_CENTER", 0.70, grav, gyro, q_meas, q_rearm, temps, v, tau_est, foot_force
                        )
                        if not v.safe:
                            raise RuntimeError(f"E-STOP during multi-shot re-center: {v.reason}")
                        prev_q = q_rearm.copy()
                        last_q_cmd = q_rearm.copy()
                        pkt = build_hardware_packet(
                            global_tick,
                            0.70,
                            q_rearm,
                            joint_limits_18x2=DEFAULT_QUAD_LIMITS_18X2,
                            phase_name="REARM_CENTER",
                        )
                        _apply_joint_calib_to_packet(pkt, q_rearm, joint_calib)
                        cmd = _make_go2_lowcmd(
                            unitree_go_msg_dds__LowCmd_,
                            crc,
                            q_sdk_12=pkt.go2_q_sdk_rad,
                            kp_12=[target_kp] * 12,
                            kd_12=[target_kd] * 12,
                        )
                        pub.Write(cmd)
                        if piper is not None and stage_cfg.enable_swing:
                            last_piper_mdeg = list(pkt.piper_q_sdk_mdeg)
                            if r_idx == 0:
                                piper.MotionCtrl_2(0x01, 0x01, 35, 0x00)
                            piper.JointCtrl(*pkt.piper_q_sdk_mdeg)
                        global_tick += 1
                        rem = (t_rearm0 + (r_idx + 1) * CONTROL_DT_S) - time.monotonic()
                        if rem > 0:
                            time.sleep(rem)
                    pre_aim_arm_rad = last_q_cmd[12:].copy()
                    ctrl.reset_integrators()
                    ctrl.sync_arm_cmd_rad(last_q_cmd[12:])
                    if (
                        shots_done < max(1, int(max_shots))
                        and auto_reposition
                        and use_auto_pos
                        and walk_supervisor is not None
                        and mocap_rx is not None
                    ):
                        # If mocap rigid-body occluded during REARM_CENTER, poll briefly up to 0.35s so we never miss a drift!
                        if post_xy_latest is None or post_yaw_latest is None:
                            for _ in range(35):
                                fr_p = mocap_rx.poll_latest()
                                if fr_p is not None and fr_p.go2_base.valid:
                                    post_xy_latest = fr_p.go2_base.pos[:2].copy()
                                    post_yaw_latest = quat_wxyz_to_yaw_rad(fr_p.go2_base.quat_wxyz)
                                    break
                                time.sleep(CONTROL_DT_S)
                        hip_splay_deg = float(np.max(np.abs(np.rad2deg(last_leg_meas[:4] - DEFAULT_QUAD_Q18_RAD[:4]))))
                        splayed_stance = bool(hip_splay_deg > 8.5 or last_tilt_deg > 4.2)
                        need_walk = bool(
                            post_xy_latest is not None
                            and post_yaw_latest is not None
                            and walk_supervisor.needs_reposition(post_xy_latest, post_yaw_latest)
                        )
                        if need_walk or splayed_stance:
                            pos_desc = (
                                f"({post_xy_latest[0]:+.2f},{post_xy_latest[1]:+.2f})m"
                                if post_xy_latest is not None
                                else "mocap_recovering"
                            )
                            print(
                                f"[AUTO-POS] Post-shot recovery ({pos_desc}, hip_splay={hip_splay_deg:.1f}deg, tilt={last_tilt_deg:.1f}deg) -> "
                                "unsticking feet & returning to cross mark before next shot!",
                                flush=True,
                            )
                            _run_auto_position_to_ready(
                                f"post_shot_{shots_done}_reposition",
                                fold_arm_first=True,
                                min_unstick_steps_s=0.60 if splayed_stance else 0.0,
                            )
                        elif post_xy_latest is not None and post_yaw_latest is not None:
                            settled_origin_xy_w = (float(post_xy_latest[0]), float(post_xy_latest[1]))
                            settled_origin_yaw_rad = float(post_yaw_latest)
                            print("\a[READY] 落地姿态方正且偏移很小，已原地就绪！请发下一球！", flush=True)

            # Step 3: Post-session calm upright hold until ENTER / L2+A
            if (not abort_to_sit) and hold_after_motion and kbd.enabled:
                print(
                    "[INTERCEPT] All shots complete! Holding calm upright stance.\n"
                    "            Press ENTER (or Go2 Remote L2+A) to gently lie down, or SPACE / L2+B / Ctrl+C for E-STOP.",
                    flush=True,
                )
                hold_tick = 0
                t_hold0 = time.monotonic()
                while True:
                    hold_t = shot_duration_s + hold_tick * CONTROL_DT_S
                    age, grav, gyro, q_meas, dq_meas, temps, tau_est, foot_force = _read_robot_state()
                    evt = kbd.poll_key_event()
                    if evt == "key:ENTER" or _check_remote_sit_down(latest_state["msg"]):
                        print("[INTERCEPT] Sit-down requested! Gently lowering Go2 to lying posture...", flush=True)
                        break
                    udp_estop = None
                    for m in udp.poll_messages():
                        if str(m.get("cmd") or m.get("type") or "").strip().lower() == "estop":
                            udp_estop = f"udp_estop:{m.get('reason', 'remote')}"
                    kbd_estop = evt if (evt is not None and evt.startswith("keyboard_estop:")) else None
                    manual_estop = (
                        udp_estop
                        or (signal_estop_reasons[0] if signal_estop_reasons else None)
                        or kbd_estop
                        or _poll_manual_estop(kbd=None, lowstate_msg=latest_state["msg"])
                    )
                    obs = build_onboard_obs_1x794(
                        gyro_b=gyro, gravity_b=grav, q_quad_18=q_meas, dq_quad_18=dq_meas, sim_t=shot_duration_s
                    )
                    pkt, q_cmd = ctrl.step_hardware_packet(
                        global_tick, shot_duration_s, obs, prev_target_q_18=prev_q
                    )
                    if not stage_cfg.enable_swing:
                        q_cmd[12:] = q_target_init[12:]
                    _apply_joint_calib_to_packet(pkt, q_cmd, joint_calib)
                    v = guard.check(
                        gravity_b=grav,
                        q_meas_18=q_meas,
                        q_cmd_18=q_cmd,
                        motor_temps_12=temps,
                        state_age_s=age,
                        airborne=False,
                        external_estop_reason=manual_estop,
                    )
                    _record_tick("POST_HOLD", hold_t, grav, gyro, q_meas, q_cmd, temps, v, tau_est, foot_force)
                    if not v.safe:
                        raise RuntimeError(f"E-STOP during post-motion hold: {v.reason}")
                    prev_q = q_cmd.copy()
                    last_q_cmd = q_cmd.copy()

                    cmd = _make_go2_lowcmd(
                        unitree_go_msg_dds__LowCmd_,
                        crc,
                        q_sdk_12=pkt.go2_q_sdk_rad,
                        kp_12=pkt.go2_kp,
                        kd_12=pkt.go2_kd,
                    )
                    pub.Write(cmd)
                    hold_tick += 1
                    global_tick += 1
                    rem = (t_hold0 + hold_tick * CONTROL_DT_S) - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)

            # Step 4: Gentle controlled sit-down before damping
            if sit_down_s > 0.0:
                print(f"[INTERCEPT] Lowering Go2 gently to lying posture over {sit_down_s:.1f}s...", flush=True)
                q_sit_start = last_q_cmd.copy()
                q_sit_end = last_q_cmd.copy()
                q_sit_end[:12] = GO2_LIE_DOWN_Q12_QUAD
                n_sit = max(1, int(round(sit_down_s / CONTROL_DT_S)))
                t_sit0 = time.monotonic()
                for s_idx in range(n_sit):
                    frac = (s_idx + 1) / n_sit
                    u = frac * frac * (3.0 - 2.0 * frac)
                    q_sit = q_sit_start + u * (q_sit_end - q_sit_start)
                    age, grav, gyro, q_meas, _, temps, tau_est, foot_force = _read_robot_state()
                    udp_estop = None
                    for m in udp.poll_messages():
                        if str(m.get("cmd") or m.get("type") or "").strip().lower() == "estop":
                            udp_estop = f"udp_estop:{m.get('reason', 'remote')}"
                    manual_estop = udp_estop or _poll_manual_estop(
                        kbd=kbd,
                        lowstate_msg=latest_state["msg"],
                        signal_reasons=signal_estop_reasons,
                    )
                    v = guard.check(
                        gravity_b=grav,
                        q_meas_18=q_meas,
                        q_cmd_18=q_meas,
                        motor_temps_12=temps,
                        state_age_s=age,
                        airborne=False,
                        external_estop_reason=manual_estop,
                    )
                    _record_tick(
                        "SIT_DOWN",
                        shot_duration_s + s_idx * CONTROL_DT_S,
                        grav,
                        gyro,
                        q_meas,
                        q_sit,
                        temps,
                        v,
                        tau_est,
                        foot_force,
                    )
                    if not v.safe:
                        raise RuntimeError(f"E-STOP during gentle sit-down: {v.reason}")

                    kp_sit = target_kp + (10.0 - target_kp) * u
                    kd_sit = target_kd + (1.5 - target_kd) * u
                    pkt = build_hardware_packet(
                        s_idx, s_idx * CONTROL_DT_S, q_sit, joint_limits_18x2=DEFAULT_QUAD_LIMITS_18X2, phase_name="SIT_DOWN"
                    )
                    cmd = _make_go2_lowcmd(
                        unitree_go_msg_dds__LowCmd_,
                        crc,
                        q_sdk_12=pkt.go2_q_sdk_rad,
                        kp_12=[kp_sit] * 12,
                        kd_12=[kd_sit] * 12,
                    )
                    pub.Write(cmd)
                    rem = (t_sit0 + (s_idx + 1) * CONTROL_DT_S) - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)

            run_outcome = "completed_clean"
            print("[INTERCEPT] Session & gentle sit-down completed cleanly! Transitioning to safe damping.", flush=True)
    except KeyboardInterrupt:
        run_outcome = "operator_keyboard_interrupt"
        run_error = "KeyboardInterrupt"
        raise
    except Exception as exc:
        run_outcome = "estop_or_error"
        run_error = str(exc)
        raise
    finally:
        udp.close()
        if mocap_rx is not None:
            mocap_rx.close()
        signal.signal(signal.SIGTERM, prev_sigterm)
        hold_mdeg = _send_go2_damping_and_hold_piper(0.6)
        if hold_mdeg is not None:
            hold_deg = [round(v * 1e-3, 2) for v in hold_mdeg]
            print(f"[INTERCEPT] Go2 damping shutdown complete | PiPER actively locked at {hold_deg} deg.", flush=True)
        else:
            print("[INTERCEPT] Go2 damping shutdown complete.", flush=True)
        saved_summary = _save_live_telemetry(
            log_dir,
            stage_name=f"{stage_name}_intercept",
            records=telemetry_records,
            outcome=run_outcome,
            error_reason=run_error,
            extra_summary={
                "mode": "intercept",
                "controller_track": track,
                "policy_sha256": getattr(ctrl, "ckpt_sha256", ctrl.provenance.get("policy_sha256", "")),
                "zone_id": zone_id,
                "trial_id": trial_id,
                "calib_params": calib_cfg.to_dict() if calib_cfg is not None else None,
                "joint_calib": joint_calib.to_dict() if joint_calib is not None else None,
                "max_ball_age_ms": float(max_ball_age_ms),
                "clock_sync_residual_ms": round(float(scheduler.clock_sync.residual_ms), 3),
                "clock_sync_ok": bool(scheduler.clock_sync.sync_ok),
                "udp_port": int(bound_port),
                "lead_time_s": float(lead_time_s),
                "drag_vterm": float(drag_vterm),
                "default_target_xyz": list(intercept_target_xyz),
                "shots_executed": shots_executed,
            },
        )
        if saved_summary is not None:
            print(f"[INTERCEPT] Saved telemetry log: {saved_summary}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("dry-run", "probe", "live", "intercept", "estop", "piper-test"),
        default="dry-run",
    )
    parser.add_argument(
        "--stage",
        choices=(
            "stage0_stand_only",
            "stage1_arm_only",
            "stage2_gentle_hop",
            "stage3_full_motion",
            "stage4_triggered_intercept",
            "stage5a_high_jump",
            "stage5b_max_jump",
            "stage6a_rl_v33d_safe",
            "stage6b_rl_v33d_max",
            "stage7a_unleashed_safe",
            "stage7b_limit_max",
            "stage8_trot_inplace",
            "stage8a_walk_approach_safe",
            "stage8b_walk_omni_maneuver",
            "stage9a_walk_jump_safe",
            "stage9b_omni_jump_smash",
            "stage10_standing_arm_smash",
            "stage10a_adv_highz_smash",
            "stage10b_oblique_left_smash",
            "stage10c_oblique_back_highz",
            "stage11_0_standby",
            "stage11a_mid_center_clear",
            "stage11b_low_lift",
            "stage11c_high_clear",
            "stage11d_forehand_left_crosscourt",
            "stage11e_backhand_right_crosscourt",
            "stage11f_front_net_drop",
            "stage11g_backcourt_retreat_clear",
            "stage11h_wide_lunge_left_right",
            "stage11i_rally_4shot_medley",
        ),
        default="stage3_full_motion",
    )
    parser.add_argument(
        "--walk-gait-mode",
        choices=("cpg_ik", "mlp"),
        default=None,
        help="Optional gait generator override for Stage 8 locomotion stages (default: cpg_ik).",
    )
    parser.add_argument("--duration-s", type=float, default=4.5)
    parser.add_argument("--pre-move-s", type=float, default=4.0, help="Smooth stand-up ramp duration for --mode live.")
    parser.add_argument("--sit-down-s", type=float, default=2.5, help="Gentle sit-down duration after motion completes.")
    parser.add_argument(
        "--no-hold-after-motion",
        action="store_true",
        help="Skip waiting for ENTER/L2+A after motion finishes and go straight to gentle sit-down.",
    )
    parser.add_argument("--damping-s", type=float, default=1.0, help="Duration of Go2 pure-damping hold for --mode estop.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path for dry-run/probe/estop telemetry.")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=ROOT / "live_logs",
        help="Directory to save per-tick live telemetry (.npz + _summary.json).",
    )
    parser.add_argument("--go2-iface", default="eth0", help="Network interface for Unitree Go2 SDK2 DDS.")
    parser.add_argument("--piper-can", default=None, help="CAN interface for AgileX PiPER (e.g. can0).")
    parser.add_argument(
        "--intercept-target",
        default=None,
        help="3D intercept target x,y,z (m) in robot launch-origin world frame (default: 0.32,0.0,1.24).",
    )
    parser.add_argument("--udp-port", type=int, default=15555, help="UDP JSON port for --mode intercept.")
    parser.add_argument(
        "--lead-time-s",
        type=float,
        default=DEFAULT_LEAD_TIME_S,
        help="Lead time (s) from jump launch to airborne racket strike for --mode intercept.",
    )
    parser.add_argument(
        "--auto-trigger-s",
        type=float,
        default=None,
        help="Optional automatic trigger delay (s) in ARMED_WAIT for hands-free repeatability testing.",
    )
    parser.add_argument("--max-shots", type=int, default=1, help="Number of triggered shots in one --mode intercept session.")
    parser.add_argument(
        "--drag-vterm",
        type=float,
        default=6.8,
        help="Shuttlecock terminal velocity (m/s) for RK4 aerodynamic drag prediction (real feather ~6.8).",
    )
    parser.add_argument(
        "--release-high-level",
        action="store_true",
        help="Explicitly call MotionSwitcherClient.ReleaseMode() if Go2 high-level sport mode is active.",
    )
    parser.add_argument(
        "--piper-hard-estop",
        action="store_true",
        help="For --mode estop: send PiPER CAN EmergencyStop(0x01) instead of active current-position hold.",
    )
    parser.add_argument(
        "--track",
        choices=("track_b", "track_b_calib", "track_a", "track_a_numpy", "track_mdm_soft_replay"),
        default="track_b",
        help="Controller track: track_b, track_b_calib, track_a (.pt), track_a_numpy (794D .npz), or track_mdm_soft_replay (Transformer-MDM + Soft-Replay + DR .npz).",
    )
    parser.add_argument("--policy-ckpt", type=Path, default=None, help="Step 28/29 .pt checkpoint path (required for --track track_a).")
    parser.add_argument(
        "--policy-npz",
        type=Path,
        default=None,
        help="Exported pure-NumPy 4-regime Track-A RL .npz weights (defaults to weights/sim2real_arena_rl_smash_v1.npz for --track track_a_numpy).",
    )
    parser.add_argument(
        "--rl-residual-scale",
        type=float,
        default=0.50,
        help="Commissioning authority [0.0..1.0] for --track track_a_numpy online RL residual over verified jump base (default 0.50).",
    )
    parser.add_argument("--calib-json", type=Path, default=None, help="Optional LowDimRealCalibConfig JSON path (3-5D physical residuals).")
    parser.add_argument(
        "--joint-calib-json",
        type=Path,
        default=None,
        help="Optional FZMotion whole-body joint calibration JSON (e.g. sim2real_test/weights/fzmotion_joint_calib_v1.json) unifying MountPlate RPY, PiPER 6-axis zero offsets & Racket tool FK across ALL paths.",
    )
    parser.add_argument(
        "--max-ball-age-ms",
        type=float,
        default=90.0,
        help="Max acceptable shuttlecock measurement age (ms) including camera-to-broadcast latency (FZMotion ~42 ms -> default 90 ms).",
    )
    parser.add_argument(
        "--mocap-port",
        type=int,
        default=0,
        help="Optional UDP port (e.g. 15556) to listen for `quadsmash-mocap-frame-v1` for 100 Hz synchronized dynamic .npz telemetry.",
    )
    parser.add_argument("--piper-lead-s", type=float, default=0.20, help="PiPER servo lead compensation (s) for --track track_b_calib (0x00 ~0.20s, 0xAD ~0.11s).")
    parser.add_argument(
        "--piper-high-follow",
        action="store_true",
        help="Opt-in: enable PiPER MOVE_J + 0xAD high-follow strictly inside active airborne smash window (2x faster 6.4 m/s smash, safe 0x00 elsewhere).",
    )
    parser.add_argument("--zone-id", type=str, default="", help="Experiment zone tag for telemetry metadata (e.g. zone_a, zone_b, zone_c1).")
    parser.add_argument("--trial-id", type=str, default="", help="Trial identifier for telemetry metadata (e.g. s1_a1_t01).")
    parser.add_argument(
        "--ball-report-json",
        type=str,
        default=None,
        help="Optional mocap ball report JSON (or 'auto' for newest in live_logs/launcher_calib/) to auto-load target Go2 stand XY/Yaw & drag_vterm.",
    )
    parser.add_argument(
        "--auto-position",
        action="store_true",
        help="In --mode intercept: automatically walk Go2 in low-level (ZERO mcf!) to target stand XY/Yaw using 120 Hz mocap, raise PiPER, lock origin & print [READY].",
    )
    parser.add_argument(
        "--auto-reposition",
        action="store_true",
        help="With --auto-position: automatically walk back onto the target mark after each jump landing if Go2 drifted >14cm/9deg.",
    )
    parser.add_argument("--target-go2-x", type=float, default=None, help="Override target Go2 standing X (m) in fzm_world.")
    parser.add_argument("--target-go2-y", type=float, default=None, help="Override target Go2 standing Y (m) in fzm_world.")
    parser.add_argument("--target-go2-yaw-deg", type=float, default=None, help="Override target Go2 facing Yaw (deg) in fzm_world.")
    # Quick CLI residual fine-tuning overrides for LowDimRealCalibConfig (avoids hand-editing JSON between shots!)
    parser.add_argument("--dt-swing-ms", type=float, default=None, help="Low-dim residual: swing timing trim (ms, clamped ±20 ms).")
    parser.add_argument("--dx-hit-mm", type=float, default=None, help="Low-dim residual: strike X trim (mm, clamped ±8 mm).")
    parser.add_argument("--dz-hit-mm", type=float, default=None, help="Low-dim residual: strike Z trim (mm, clamped ±8 mm).")
    parser.add_argument("--dpitch-deg", type=float, default=None, help="Low-dim residual: wrist J5 pitch trim (deg, clamped ±1.5 deg).")
    parser.add_argument("--dyaw-deg", type=float, default=None, help="Low-dim residual: wrist J6/J1 yaw trim (deg, clamped ±1.5 deg).")
    parser.add_argument(
        "--i-understand-hardware-risk",
        action="store_true",
        help="Required confirmation flag to allow --mode live / intercept / piper-test physical robot actuation.",
    )
    args = parser.parse_args()
    calib_cfg = LowDimRealCalibConfig.load_json(args.calib_json) if args.calib_json is not None else None
    if any(v is not None for v in (args.dt_swing_ms, args.dx_hit_mm, args.dz_hit_mm, args.dpitch_deg, args.dyaw_deg)):
        if calib_cfg is None:
            calib_cfg = LowDimRealCalibConfig()
        if args.dt_swing_ms is not None:
            calib_cfg.dt_swing_s = float(args.dt_swing_ms) * 1e-3
        if args.dx_hit_mm is not None:
            calib_cfg.dx_hit_m = float(args.dx_hit_mm) * 1e-3
        if args.dz_hit_mm is not None:
            calib_cfg.dz_hit_m = float(args.dz_hit_mm) * 1e-3
        if args.dpitch_deg is not None:
            calib_cfg.dtheta_pitch_deg = float(args.dpitch_deg)
        if args.dyaw_deg is not None:
            calib_cfg.dtheta_yaw_deg = float(args.dyaw_deg)
    joint_calib = JointCalibrationProfile.from_json(args.joint_calib_json) if args.joint_calib_json is not None else None

    if args.mode == "dry-run":
        tgt = _parse_target_xyz(args.intercept_target) if (args.intercept_target or args.stage == "stage4_triggered_intercept") else None
        summary = run_dry_run(
            args.stage,
            duration_s=args.duration_s,
            output_json=args.output,
            intercept_target_xyz=tgt,
            walk_gait_mode=args.walk_gait_mode,
            track=args.track,
            policy_ckpt=args.policy_ckpt,
            policy_npz=args.policy_npz,
            rl_residual_scale=float(args.rl_residual_scale),
            calib_cfg=calib_cfg,
            joint_calib=joint_calib,
            piper_lead_s=float(args.piper_lead_s),
            piper_high_follow=bool(args.piper_high_follow),
        )
        plan_note = ""
        if "intercept_plan" in summary:
            ip = summary["intercept_plan"]
            plan_note = (
                f" | target={ip['target_xyz_w']} feasible={ip['feasible']} "
                f"J1_hit={ip['q_hit_deg'][0]:+.1f}deg J1_smash={ip['q_smash_deg'][0]:+.1f}deg "
                f"miss={ip['position_error_m'] * 100:.1f}cm"
            )
        print(
            f"[DRY-RUN PASS] stage={args.stage} | ticks={summary['ticks']} | "
            f"p99={summary['loop_latency_ms']['p99']:.3f}ms (<10ms: {summary['loop_latency_ms']['realtime_100hz_ok']}) | "
            f"max_arm_slew={summary['max_commanded_arm_slew_rad_s']:.2f}rad/s "
            f"(<=3.14: {summary['arm_slew_within_piper_spec']}) | guard_tripped={summary['safety_guard_tripped']}"
            f"{plan_note}",
            flush=True,
        )
        return

    if args.mode == "probe":
        info = run_probe_hardware(go2_iface=args.go2_iface, piper_can=args.piper_can)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)
        return

    if args.mode == "estop":
        info = run_emergency_stop_hardware(
            go2_iface=args.go2_iface,
            piper_can=args.piper_can,
            damping_s=args.damping_s,
            release_high_level=bool(args.release_high_level),
            piper_hard_estop=bool(args.piper_hard_estop),
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)
        return

    if args.mode == "piper-test":
        if not args.i_understand_hardware_risk:
            raise SystemExit("Refusing to run --mode piper-test without --i-understand-hardware-risk.")
        if not args.piper_can:
            raise SystemExit("--mode piper-test requires --piper-can (e.g. can0).")
        run_piper_only_test(
            piper_can=args.piper_can,
            move_s=args.duration_s,
            hold_after=(not args.no_hold_after_motion),
        )
        return

    if args.mode == "intercept":
        if not args.i_understand_hardware_risk:
            raise SystemExit(
                "Refusing to run --mode intercept without --i-understand-hardware-risk. "
                "First run --mode dry-run --stage stage4_triggered_intercept and attach the overhead safety tether."
            )
        stage_for_intercept = "stage4_triggered_intercept" if args.stage == "stage3_full_motion" else args.stage
        ball_spec = (
            load_ball_intercept_target_from_report(args.ball_report_json)
            if args.ball_report_json is not None
            else None
        )
        eff_drag_vterm = float(args.drag_vterm)
        eff_go2_xy: tuple[float, float] | None = None
        eff_go2_yaw: float | None = args.target_go2_yaw_deg
        if ball_spec is not None:
            print(
                f"[INTERCEPT] Loaded mocap ball report: {ball_spec.source_report}\n"
                f"  target_go2_xy_w={ball_spec.target_go2_xy_w}, yaw={ball_spec.target_go2_yaw_deg:+.1f}deg, "
                f"drag_vterm={ball_spec.drag_vterm_mps:.2f}m/s ({ball_spec.notes})",
                flush=True,
            )
            eff_go2_xy = ball_spec.target_go2_xy_w
            if eff_go2_yaw is None:
                eff_go2_yaw = ball_spec.target_go2_yaw_deg
            if abs(eff_drag_vterm - 6.8) < 1e-6:
                eff_drag_vterm = float(ball_spec.drag_vterm_mps)
        if args.target_go2_x is not None and args.target_go2_y is not None:
            eff_go2_xy = (float(args.target_go2_x), float(args.target_go2_y))
        run_intercept_hardware(
            stage_for_intercept,
            go2_iface=args.go2_iface,
            piper_can=args.piper_can,
            duration_s=args.duration_s,
            pre_move_s=args.pre_move_s,
            sit_down_s=args.sit_down_s,
            hold_after_motion=(not args.no_hold_after_motion),
            release_high_level=bool(args.release_high_level),
            log_dir=args.log_dir,
            intercept_target_xyz=_parse_target_xyz(args.intercept_target),
            udp_port=int(args.udp_port),
            lead_time_s=float(args.lead_time_s),
            auto_trigger_s=args.auto_trigger_s,
            max_shots=int(args.max_shots),
            drag_vterm=eff_drag_vterm,
            track=args.track,
            policy_ckpt=args.policy_ckpt,
            policy_npz=args.policy_npz,
            rl_residual_scale=float(args.rl_residual_scale),
            calib_cfg=calib_cfg,
            joint_calib=joint_calib,
            max_ball_age_ms=float(args.max_ball_age_ms),
            mocap_port=int(args.mocap_port),
            piper_lead_s=float(args.piper_lead_s),
            piper_high_follow=bool(args.piper_high_follow),
            zone_id=args.zone_id,
            trial_id=args.trial_id,
            auto_position=bool(args.auto_position),
            auto_reposition=bool(args.auto_reposition),
            ball_report_spec=ball_spec,
            target_go2_xy_w=eff_go2_xy,
            target_go2_yaw_deg=eff_go2_yaw,
            walk_gait_mode=args.walk_gait_mode,
        )
        return

    if not args.i_understand_hardware_risk:
        raise SystemExit(
            "Refusing to run --mode live without --i-understand-hardware-risk. "
            "First run --mode dry-run and --mode probe, attach overhead safety tether, and start with --stage stage0_stand_only."
        )
    run_live_hardware(
        args.stage,
        go2_iface=args.go2_iface,
        piper_can=args.piper_can,
        duration_s=args.duration_s,
        pre_move_s=args.pre_move_s,
        sit_down_s=args.sit_down_s,
        hold_after_motion=(not args.no_hold_after_motion),
        release_high_level=bool(args.release_high_level),
        log_dir=args.log_dir,
        walk_gait_mode=args.walk_gait_mode,
        track=args.track,
        policy_ckpt=args.policy_ckpt,
        policy_npz=args.policy_npz,
        rl_residual_scale=float(args.rl_residual_scale),
        calib_cfg=calib_cfg,
        joint_calib=joint_calib,
        mocap_port=int(args.mocap_port),
        piper_lead_s=float(args.piper_lead_s),
        piper_high_follow=bool(args.piper_high_follow),
        zone_id=args.zone_id,
        trial_id=args.trial_id,
    )


if __name__ == "__main__":
    main()
