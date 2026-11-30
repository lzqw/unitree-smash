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


def _save_live_telemetry(
    log_dir: Path | None,
    *,
    stage_name: str,
    records: list[dict[str, Any]],
    outcome: str,
    error_reason: str | None,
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

    np.savez_compressed(
        npz_path,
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
    summary = {
        "schema": "quadsmash-real-robot-live-telemetry-v1",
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
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return json_path


def _enable_piper_and_wait(piper: Any, *, timeout_s: float = 3.0) -> None:
    """Enable all 6 PiPER motors and wait until firmware confirms enabled (official piper_sdk flow)."""
    t_end = time.monotonic() + timeout_s
    if hasattr(piper, "EnablePiper"):
        while time.monotonic() < t_end:
            if piper.EnablePiper():
                return
            time.sleep(0.02)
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
      - Persists per-tick telemetry (.npz + _summary.json) unconditionally in `finally`.
    """
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    stage_cfg = get_commissioning_stages()[stage_name]
    ctrl = SafeMotionFlowController(stage_cfg, num_envs=1, device="cpu", start_from_ready_arm=True)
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

    signal_estop_reasons: list[str] = []
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum, frame) -> None:
        signal_estop_reasons.append("signal_estop:SIGTERM")

    signal.signal(signal.SIGTERM, _on_sigterm)

    telemetry_records: list[dict[str, Any]] = []
    run_outcome = "unknown"
    run_error: str | None = None
    t_wall0 = time.monotonic()

    def _record_tick(phase: str, sim_t: float, grav, gyro, q_meas, q_cmd, temps, verdict) -> None:
        telemetry_records.append(
            {
                "phase": phase,
                "sim_t": float(sim_t),
                "wall_t": float(time.monotonic() - t_wall0),
                "grav": np.asarray(grav, dtype=np.float64).copy(),
                "gyro": np.asarray(gyro, dtype=np.float64).copy(),
                "q_meas": np.asarray(q_meas, dtype=np.float64).copy(),
                "q_cmd": np.asarray(q_cmd, dtype=np.float64).copy(),
                "temps": np.asarray(temps, dtype=np.float64).copy(),
                "tilt_deg": float(verdict.tilt_deg),
                "track_err_deg": float(verdict.max_tracking_err_deg),
            }
        )

    print(
        "[LIVE] E-STOP ARMED: Go2 Remote [L2+B | L1+L2 | Start] | Keyboard [SPACE | ESC | Ctrl+C] | Auto SafetyGuard",
        flush=True,
    )

    try:
        with TerminalEstopListener() as kbd:
            # Step 1: Smooth ramp from measured posture to ready stand (with gentle Kp 40->25 taper)
            age, grav, gyro, q0, dq0, temps = _read_robot_state()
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
                age, grav, gyro, q_meas, _, temps = _read_robot_state()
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
                _record_tick("PRE_STAND", -(n_pre - k) * CONTROL_DT_S, grav, gyro, q_meas, q_interp, temps, v)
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

            # Step 2: Execute 100 Hz motion flow with online safety guard + remote/keyboard E-stop
            swing_speed_pct = int(getattr(stage_cfg, "piper_swing_speed_pct", 80))
            if piper is not None and stage_cfg.enable_swing:
                piper.MotionCtrl_2(0x01, 0x01, swing_speed_pct, 0x00)
            print(f"[LIVE] Executing 100 Hz motion flow ({stage_cfg.label_zh}) for {duration_s:.1f}s...", flush=True)
            n_ticks = max(1, int(round(duration_s / CONTROL_DT_S)))
            prev_q = q_target_init.copy()
            last_q_cmd = q_target_init.copy()
            t_start = time.monotonic()
            for tick in range(n_ticks):
                sim_t = tick * CONTROL_DT_S
                age, grav, gyro, q_meas, dq_meas, temps = _read_robot_state()
                manual_estop = _poll_manual_estop(
                    kbd=kbd,
                    lowstate_msg=latest_state["msg"],
                    signal_reasons=signal_estop_reasons,
                )
                obs = build_onboard_obs_1x794(gyro_b=gyro, gravity_b=grav, q_quad_18=q_meas, dq_quad_18=dq_meas, sim_t=sim_t)
                pkt, q_cmd = ctrl.step_hardware_packet(tick, sim_t, obs, prev_target_q_18=prev_q)
                if not stage_cfg.enable_swing:
                    q_cmd[12:] = q_target_init[12:]
                airborne = stage_cfg.enable_jump and (ctrl.t_takeoff_s <= sim_t <= ctrl.t_takeoff_s + 0.35)
                in_dynamic_jump = stage_cfg.enable_jump and (ctrl.t_crouch0_s <= sim_t <= ctrl.t_takeoff_s + 0.55)
                v = guard.check(
                    gravity_b=grav,
                    q_meas_18=q_meas,
                    q_cmd_18=q_cmd,
                    motor_temps_12=temps,
                    state_age_s=age,
                    airborne=airborne,
                    check_tracking_err=(not in_dynamic_jump),
                    external_estop_reason=manual_estop,
                )
                _record_tick(pkt.phase_name, sim_t, grav, gyro, q_meas, q_cmd, temps, v)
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
                )
                pub.Write(cmd)
                if piper is not None and stage_cfg.enable_swing:
                    last_piper_mdeg = list(pkt.piper_q_sdk_mdeg)
                    piper.MotionCtrl_2(0x01, 0x01, swing_speed_pct, 0x00)
                    piper.JointCtrl(*pkt.piper_q_sdk_mdeg)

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
                while True:
                    hold_t = duration_s + hold_tick * CONTROL_DT_S
                    age, grav, gyro, q_meas, dq_meas, temps = _read_robot_state()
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
                    obs = build_onboard_obs_1x794(
                        gyro_b=gyro, gravity_b=grav, q_quad_18=q_meas, dq_quad_18=dq_meas, sim_t=duration_s
                    )
                    pkt, q_cmd = ctrl.step_hardware_packet(n_ticks + hold_tick, duration_s, obs, prev_target_q_18=prev_q)
                    if not stage_cfg.enable_swing:
                        q_cmd[12:] = q_target_init[12:]
                    v = guard.check(
                        gravity_b=grav,
                        q_meas_18=q_meas,
                        q_cmd_18=q_cmd,
                        motor_temps_12=temps,
                        state_age_s=age,
                        airborne=False,
                        external_estop_reason=manual_estop,
                    )
                    _record_tick("POST_HOLD", hold_t, grav, gyro, q_meas, q_cmd, temps, v)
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
                    age, grav, gyro, q_meas, _, temps = _read_robot_state()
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
                    _record_tick("SIT_DOWN", duration_s + s_idx * CONTROL_DT_S, grav, gyro, q_meas, q_sit, temps, v)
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
        )
        if saved_summary is not None:
            print(f"[LIVE] Saved telemetry log: {saved_summary}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "probe", "live", "estop", "piper-test"), default="dry-run")
    parser.add_argument(
        "--stage",
        choices=("stage0_stand_only", "stage1_arm_only", "stage2_gentle_hop", "stage3_full_motion"),
        default="stage3_full_motion",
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
        "--i-understand-hardware-risk",
        action="store_true",
        help="Required confirmation flag to allow --mode live / --mode piper-test physical robot actuation.",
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
    )


if __name__ == "__main__":
    main()
