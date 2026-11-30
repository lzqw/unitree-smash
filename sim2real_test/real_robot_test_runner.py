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
from pathlib import Path
import sys
import time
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
    go2_sdk_to_quad_legs,
    piper_sdk_to_quad_arm,
)
from sim2real_test.safe_motion_controller import (
    DEFAULT_QUAD_LIMITS_18X2,
    DEFAULT_QUAD_Q18_RAD,
    RealRobotSafetyGuard,
    SafeMotionFlowController,
    SafetyGuardConfig,
    get_commissioning_stages,
)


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
) -> dict[str, Any]:
    """Execute a complete 100 Hz offline dry-run verifying packet encoding, limits, and E-stop."""
    stage_cfg = get_commissioning_stages()[stage_name]
    ctrl = SafeMotionFlowController(stage_cfg, num_envs=1, device="cpu")
    guard = RealRobotSafetyGuard(SafetyGuardConfig())

    n_ticks = int(round(duration_s / CONTROL_DT_S))
    q_meas = DEFAULT_QUAD_Q18_RAD.copy()
    dq_meas = np.zeros(18, dtype=np.float64)
    gravity_b = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    gyro_b = np.zeros(3, dtype=np.float64)
    temps = np.full(12, 36.0, dtype=np.float64)

    prev_q = q_meas.copy()
    packets_sample: list[dict[str, Any]] = []
    loop_ms: list[float] = []
    max_arm_slew = 0.0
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
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        loop_ms.append(elapsed_ms)

        # Idealized first-order tracking proxy for dry-run continuity
        dq_meas = (q_cmd - q_meas) / CONTROL_DT_S
        arm_slew = float(np.max(np.abs(q_cmd[12:] - prev_q[12:]) / CONTROL_DT_S))
        max_arm_slew = max(max_arm_slew, arm_slew)
        q_meas = q_meas + 0.55 * (q_cmd - q_meas)
        prev_q = q_cmd.copy()

        airborne = stage_cfg.enable_jump and (ctrl.t_takeoff_s <= sim_t <= ctrl.t_takeoff_s + 0.30)
        verdict = guard.check(
            gravity_b=gravity_b,
            q_meas_18=q_meas,
            q_cmd_18=q_cmd,
            motor_temps_12=temps,
            state_age_s=0.002,
            airborne=airborne,
        )
        if not verdict.safe:
            raise RuntimeError(f"Unexpected safety trip during nominal dry-run at t={sim_t:.2f}s: {verdict.reason}")
        if pkt.safety_warnings:
            safety_warnings_total += len(pkt.safety_warnings)
        if tick % 25 == 0 or tick == n_ticks - 1:
            packets_sample.append(asdict(pkt))

    arr = np.asarray(loop_ms, dtype=np.float64)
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
        "piper_spec_min_vel_rad_s": float(PIPER_REAL_VEL_LIMIT_RAD_S.min()),
        "arm_slew_within_piper_spec": bool(max_arm_slew <= float(PIPER_REAL_VEL_LIMIT_RAD_S.min()) + 1e-6),
        "safety_guard_tripped": guard.tripped,
        "safety_warnings_total": safety_warnings_total,
        "sample_packets": packets_sample,
    }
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


def run_live_hardware(
    stage_name: str,
    *,
    go2_iface: str,
    piper_can: str | None,
    duration_s: float,
    pre_move_s: float = 2.0,
    release_high_level: bool = False,
) -> None:
    """Live 100 Hz real-robot execution bridge (Unitree Go2 SDK2 DDS + optional AgileX PiPER CAN).

    Safety invariants enforced unconditionally:
      - Checks `MotionSwitcherClient.CheckMode()` and refuses to fight an active Go2 high-level sport mode
        unless `--release-high-level` is explicitly confirmed by the operator.
      - Requires valid fresh Go2 LowState (< 0.10 s) before publishing any motor target.
      - Ramps Go2 smoothly from measured current posture to ready stand over `pre_move_s`.
      - Checks `RealRobotSafetyGuard` (tilt, temperature, timeout, tracking error, NaN) every 10 ms.
      - On completion, Ctrl+C, or ANY guard trip, smoothly sends Go2 pure-damping commands
        (`q=PosStopF, kp=0, kd=2.0`) for 0.6 s while holding PiPER at its current safe position.
    """
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    stage_cfg = get_commissioning_stages()[stage_name]
    ctrl = SafeMotionFlowController(stage_cfg, num_envs=1, device="cpu")
    guard = RealRobotSafetyGuard(SafetyGuardConfig())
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
    if piper_can:
        from piper_sdk import C_PiperInterface_V2

        piper = C_PiperInterface_V2(piper_can)
        piper.ConnectPort()
        piper.EnableArm(7)
        piper.MotionCtrl_2(0x01, 0x01, 15, 0x00)  # slow safe MOVE J (15%) for pre-positioning

    def _send_go2_damping(seconds: float = 0.6) -> None:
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
            time.sleep(CONTROL_DT_S)

    print(f"[LIVE] Waiting for Go2 rt/lowstate on {go2_iface}...", flush=True)
    t_wait = time.monotonic() + 3.0
    while latest_state["msg"] is None and time.monotonic() < t_wait:
        time.sleep(0.01)
    if latest_state["msg"] is None:
        raise TimeoutError(f"No Go2 rt/lowstate received on interface {go2_iface!r} within 3.0s")

    def _read_robot_state():
        msg = latest_state["msg"]
        age = time.monotonic() - float(latest_state["ts"])
        q_sdk = np.array([msg.motor_state[i].q for i in range(12)], dtype=np.float64)
        dq_sdk = np.array([msg.motor_state[i].dq for i in range(12)], dtype=np.float64)
        temps = np.array([msg.motor_state[i].temperature for i in range(12)], dtype=np.float64)
        q_leg = go2_sdk_to_quad_legs(q_sdk)
        dq_leg = go2_sdk_to_quad_legs(dq_sdk)
        quat = np.array(msg.imu_state.quaternion[:4], dtype=np.float64)
        gyro = np.array(msg.imu_state.gyroscope[:3], dtype=np.float64)
        grav = _quat_wxyz_to_projected_gravity(quat)
        if piper is not None:
            jm = piper.GetArmJointMsgs().joint_state
            q_arm_sdk = np.deg2rad(
                np.array([jm.joint_1, jm.joint_2, jm.joint_3, jm.joint_4, jm.joint_5, jm.joint_6], dtype=np.float64) * 1e-3
            )
            q_arm = piper_sdk_to_quad_arm(q_arm_sdk)
        else:
            q_arm = DEFAULT_QUAD_Q18_RAD[12:].copy()
        dq_arm = np.zeros(6, dtype=np.float64)
        return age, grav, gyro, np.concatenate((q_leg, q_arm)), np.concatenate((dq_leg, dq_arm)), temps

    try:
        # Step 1: Smooth 2.0s ramp from measured posture to ready stand
        age, grav, gyro, q0, dq0, temps = _read_robot_state()
        q_target_init = DEFAULT_QUAD_Q18_RAD.copy()
        q_target_init[12:] = np.deg2rad(stage_cfg.arm_ready_deg)
        print(f"[LIVE] Stage={stage_name} | Smoothly moving Go2 (+PiPER) to ready stance over {pre_move_s:.1f}s...", flush=True)
        n_pre = int(round(pre_move_s / CONTROL_DT_S))
        for k in range(n_pre):
            u = (k + 1) / max(1, n_pre)
            u = u * u * (3.0 - 2.0 * u)
            q_interp = q0 + u * (q_target_init - q0)
            age, grav, gyro, q_meas, _, temps = _read_robot_state()
            v = guard.check(gravity_b=grav, q_meas_18=q_meas, q_cmd_18=q_interp, motor_temps_12=temps, state_age_s=age)
            if not v.safe:
                raise RuntimeError(f"E-STOP during pre-position: {v.reason}")
            from sim2real_test.hardware_contract import build_hardware_packet

            pkt = build_hardware_packet(k, k * CONTROL_DT_S, q_interp, joint_limits_18x2=DEFAULT_QUAD_LIMITS_18X2, phase_name="PRE_STAND")
            cmd = _make_go2_lowcmd(
                unitree_go_msg_dds__LowCmd_,
                crc,
                q_sdk_12=pkt.go2_q_sdk_rad,
                kp_12=[float(x) for x in GO2_SIM_KP],
                kd_12=[float(x) for x in GO2_SIM_KD],
            )
            pub.Write(cmd)
            if piper is not None:
                piper.JointCtrl(*pkt.piper_q_sdk_mdeg)
            time.sleep(CONTROL_DT_S)

        # Step 2: Execute 100 Hz motion flow with online safety guard
        if piper is not None:
            piper.MotionCtrl_2(0x01, 0x01, 80, 0x00)
        print(f"[LIVE] Executing 100 Hz motion flow ({stage_cfg.label_zh}) for {duration_s:.1f}s...", flush=True)
        n_ticks = int(round(duration_s / CONTROL_DT_S))
        prev_q = q_target_init.copy()
        t_start = time.monotonic()
        for tick in range(n_ticks):
            sim_t = tick * CONTROL_DT_S
            age, grav, gyro, q_meas, dq_meas, temps = _read_robot_state()
            obs = build_onboard_obs_1x794(gyro_b=gyro, gravity_b=grav, q_quad_18=q_meas, dq_quad_18=dq_meas, sim_t=sim_t)
            pkt, q_cmd = ctrl.step_hardware_packet(tick, sim_t, obs, prev_target_q_18=prev_q)
            airborne = stage_cfg.enable_jump and (ctrl.t_takeoff_s <= sim_t <= ctrl.t_takeoff_s + 0.30)
            v = guard.check(gravity_b=grav, q_meas_18=q_meas, q_cmd_18=q_cmd, motor_temps_12=temps, state_age_s=age, airborne=airborne)
            if not v.safe:
                raise RuntimeError(f"E-STOP at t={sim_t:.2f}s: {v.reason}")
            prev_q = q_cmd.copy()

            cmd = _make_go2_lowcmd(
                unitree_go_msg_dds__LowCmd_,
                crc,
                q_sdk_12=pkt.go2_q_sdk_rad,
                kp_12=pkt.go2_kp,
                kd_12=pkt.go2_kd,
            )
            pub.Write(cmd)
            if piper is not None:
                piper.JointCtrl(*pkt.piper_q_sdk_mdeg)

            next_deadline = t_start + (tick + 1) * CONTROL_DT_S
            rem = next_deadline - time.monotonic()
            if rem > 0:
                time.sleep(rem)
        print("[LIVE] Motion flow completed cleanly! Transitioning to safe damping.", flush=True)
    finally:
        _send_go2_damping(0.6)
        print("[LIVE] Go2 damping shutdown complete (PiPER kept enabled/holding safely).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "probe", "live"), default="dry-run")
    parser.add_argument(
        "--stage",
        choices=("stage1_arm_only", "stage2_gentle_hop", "stage3_full_motion"),
        default="stage3_full_motion",
    )
    parser.add_argument("--duration-s", type=float, default=4.5)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path for dry-run/probe telemetry.")
    parser.add_argument("--go2-iface", default="eth0", help="Network interface for Unitree Go2 SDK2 DDS.")
    parser.add_argument("--piper-can", default=None, help="CAN interface for AgileX PiPER (e.g. can0).")
    parser.add_argument(
        "--release-high-level",
        action="store_true",
        help="Explicitly call MotionSwitcherClient.ReleaseMode() if Go2 high-level sport mode is active.",
    )
    parser.add_argument(
        "--i-understand-hardware-risk",
        action="store_true",
        help="Required confirmation flag to allow --mode live physical robot actuation.",
    )
    args = parser.parse_args()

    if args.mode == "dry-run":
        summary = run_dry_run(args.stage, duration_s=args.duration_s, output_json=args.output)
        print(
            f"[DRY-RUN PASS] stage={args.stage} | ticks={summary['ticks']} | "
            f"p99={summary['loop_latency_ms']['p99']:.3f}ms (<10ms: {summary['loop_latency_ms']['realtime_100hz_ok']}) | "
            f"max_arm_slew={summary['max_commanded_arm_slew_rad_s']:.2f}rad/s "
            f"(<=3.14: {summary['arm_slew_within_piper_spec']}) | guard_tripped={summary['safety_guard_tripped']}",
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

    if not args.i_understand_hardware_risk:
        raise SystemExit(
            "Refusing to run --mode live without --i-understand-hardware-risk. "
            "First run --mode dry-run and --mode probe, attach overhead safety tether, and start with --stage stage1_arm_only."
        )
    run_live_hardware(
        args.stage,
        go2_iface=args.go2_iface,
        piper_can=args.piper_can,
        duration_s=args.duration_s,
        release_high_level=bool(args.release_high_level),
    )


if __name__ == "__main__":
    main()
