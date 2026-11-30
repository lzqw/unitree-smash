#!/usr/bin/env python3
"""UDP JSON trigger & simulated shuttlecock stream sender for Route B1 real-robot testing.

Examples:
  # 1. Fire an immediate center overhead strike
  python3 sim2real_test/send_intercept_trigger.py --mode trigger --target 0.58,0.0,1.25

  # 2. Fire a synchronized launcher shot arriving in 1.20 s at left-overhead target (y=+0.18m)
  python3 sim2real_test/send_intercept_trigger.py --mode trigger --lead-s 1.20 --target 0.54,0.18,1.28

  # 3. Pre-aim PiPER to a 3D target while Go2 holds calm stand (no jump)
  python3 sim2real_test/send_intercept_trigger.py --mode pre-aim --target 0.56,-0.16,1.26

  # 4. Stream a realistic aerodynamic badminton lob from x=3.5m toward Go2 (tests full predictor!)
  python3 sim2real_test/send_intercept_trigger.py --mode sim-ball --target 0.56,0.10,1.26 --flight-s 0.95

  # 5. Send remote software E-stop over UDP
  python3 sim2real_test/send_intercept_trigger.py --mode estop
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim2real_test.intercept_planner import ShuttleDragConfig, ShuttlecockTrajectoryPredictor


def _parse_xyz(text: str) -> list[float]:
    parts = [float(s.strip()) for s in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated floats x,y,z, got {text!r}")
    return parts


def _solve_launch_vel_for_target(
    start_xyz: np.ndarray,
    target_xyz: np.ndarray,
    flight_s: float,
    drag: ShuttleDragConfig,
) -> np.ndarray:
    """Find initial launch velocity so RK4 shuttlecock passes through `target_xyz` at `flight_s`."""
    pred = ShuttlecockTrajectoryPredictor(drag)
    # Initial ballistic guess + 8 shooting iterations
    v = (target_xyz - start_xyz) / flight_s
    v[2] -= 0.5 * drag.gravity_z * flight_s
    for _ in range(10):
        ts, ps, _ = pred.propagate(start_xyz, v, horizon_s=flight_s, dt_s=0.005)
        err = target_xyz - ps[-1]
        if float(np.linalg.norm(err)) < 0.005:
            break
        v = v + 0.85 * (err / max(0.15, float(ts[-1])))
    return v


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Target laptop IP running real_robot_test_runner --mode intercept.")
    parser.add_argument("--port", type=int, default=15555)
    parser.add_argument(
        "--mode",
        choices=("trigger", "pre-aim", "sim-ball", "cancel", "estop"),
        default="trigger",
    )
    parser.add_argument("--target", default="0.32,0.0,1.24", help="Target strike point x,y,z (m) in Go2 launch-origin world frame.")
    parser.add_argument("--lead-s", type=float, default=0.0, help="Seconds until shuttlecock arrives at target (for --mode trigger).")
    parser.add_argument("--ball-start", default="3.6,0.0,1.1", help="Start x,y,z (m) for --mode sim-ball.")
    parser.add_argument("--flight-s", type=float, default=0.95, help="Flight duration (s) for --mode sim-ball.")
    parser.add_argument("--hz", type=float, default=50.0, help="Packet rate for --mode sim-ball.")
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = (args.host, int(args.port))

    if args.mode in ("cancel", "estop"):
        payload = {"type": args.mode, "stamp": time.time()}
        sock.sendto(json.dumps(payload).encode("utf-8"), addr)
        print(f"[UDP -> {addr}] Sent {payload}")
        return

    tgt = _parse_xyz(args.target)
    if args.mode == "pre-aim":
        payload = {"type": "pre_aim", "target_xyz": tgt, "stamp": time.time()}
        sock.sendto(json.dumps(payload).encode("utf-8"), addr)
        print(f"[UDP -> {addr}] Sent {payload}")
        return

    if args.mode == "trigger":
        payload = {"type": "trigger", "lead_s": float(args.lead_s), "target_xyz": tgt, "stamp": time.time()}
        sock.sendto(json.dumps(payload).encode("utf-8"), addr)
        print(f"[UDP -> {addr}] Sent {payload}")
        return

    # Simulated aerodynamic shuttlecock stream
    drag = ShuttleDragConfig()
    p0 = np.asarray(_parse_xyz(args.ball_start), dtype=np.float64)
    pt = np.asarray(tgt, dtype=np.float64)
    v0 = _solve_launch_vel_for_target(p0, pt, float(args.flight_s), drag)
    pred = ShuttlecockTrajectoryPredictor(drag)
    ts, ps, vs = pred.propagate(p0, v0, horizon_s=float(args.flight_s) + 0.15, dt_s=1.0 / float(args.hz))
    print(f"[UDP -> {addr}] Streaming simulated shuttlecock ({len(ts)} frames @ {args.hz:.0f} Hz) toward target={tgt}, v0={np.round(v0,2).tolist()}")
    t_start = time.monotonic()
    for i in range(len(ts)):
        payload = {
            "type": "ball_state",
            "pos": [round(float(x), 4) for x in ps[i]],
            "vel": [round(float(x), 4) for x in vs[i]],
            "stamp": time.time(),
        }
        sock.sendto(json.dumps(payload).encode("utf-8"), addr)
        rem = (t_start + float(ts[i])) - time.monotonic()
        if rem > 0:
            time.sleep(rem)
    print("[UDP] Simulated shuttlecock stream complete.")


if __name__ == "__main__":
    main()
