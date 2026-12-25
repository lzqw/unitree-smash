#!/usr/bin/env python3
"""FZMotion 120 Hz Shuttlecock Launcher Angle Calibrator & 4m-Ceiling Trajectory Advisor.

Pure Python + NumPy (zero PyTorch/SciPy dependency) so it runs directly on the control laptop
or mocap PC BEFORE placing Go2 + PiPER on court.

Key capabilities:
  1. Reads FZMotion 120 Hz raw JSONL (live from stdin or offline .jsonl files), converts raw
     Y-up millimeters to QuadSmash Z-up meters via `fzm_mm_to_zup_m`, automatically masks
     static room/launcher markers, clusters multi-strip shuttlecock markers into a single
     centroid, and segments each airborne shot automatically (including ceiling-impact and
     floor-bounce trimming).
  2. Fits exact real aerodynamic parameters `(p0, v0, drag_k, v_terminal, rmse_mm)` per shot
     using RK4 quadratic drag dynamics (`a = g - k * |v| * v`) + Gauss-Newton refinement,
     with optional backward RK4 extrapolation to measured barrel exit height `--muzzle-height-m`.
  3. Under the fixed muzzle-speed constraint ("发球机只能调角度"), sweeps pitch angle `theta`
     to find the exact pitch adjustment `delta_theta_deg = theta_opt - theta_meas` that:
       - Strictly respects the arena ceiling (`z_max <= ceiling_m - ceiling_margin_m`, default `3.65 m` for `4.0 m` room),
       - Delivers clean descending arrival through the robot strike height (`z_hit = 1.24 m`
         for Stage 10A/6B jump-smash; also evaluates `1.05 m` standing hit),
       - Guarantees sufficient flight time for perception + jump lead (`T_flight >= 0.78 s` for
         jump-smash, `>= 0.55 s` for standing hit),
       - Optionally enforces net clearance (`--net-dist-m`, `--net-height-m`) and/or fixed
         launcher-to-robot distance (`--desired-range-m`),
       - Computes the exact floor standing distance `D_robot = D_cross + 0.30 m` for Go2.

Subcommands:
  - `live-stdin`    : Pipe `mocap_raw_receiver.py` JSONL directly, detect shots live, print
                      the angle adjustment prescription after `--shots N` shots (or Ctrl+C).
  - `analyze-jsonl` : Analyze one or more recorded FZMotion `.jsonl` capture files.
  - `angle-table`   : Offline pitch-sweep table for a known `(v0, z0, drag_k)`.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Default physical & Go2+PiPER strike envelope constants (Z-up meters)
GRAVITY_MPS2 = 9.81
DEFAULT_DRAG_K = 0.212  # Real feathered shuttlecock: v_terminal = sqrt(9.81 / 0.212) ~= 6.80 m/s
DEFAULT_CEILING_M = 4.00
DEFAULT_CEILING_MARGIN_M = 0.35  # Safe apex <= 3.65 m inside a 4.00 m arena ceiling / camera FOV
DEFAULT_JUMP_HIT_Z_M = 1.24      # Verified Stage 10A / 6B jump-smash sweetspot height
DEFAULT_STAND_HIT_Z_M = 1.05     # Verified Stage 11 standing-hit comfortable overhead height
DEFAULT_JUMP_MIN_FLIGHT_S = 0.78  # 0.55 s jump lead + 0.042 s FZMotion latency + 0.15 s fit + margin
DEFAULT_STAND_MIN_FLIGHT_S = 0.55
ROBOT_SWEETSPOT_AHEAD_M = 0.30   # Sweetspot sits ~0.30 m ahead of Go2 launch origin (+X_robot)
DEFAULT_WHOLEBODY_CALIB_JSON = (
    _REPO_ROOT / "sim2real_test" / "weights" / "fzmotion_wholebody_calib_v1.json"
)


# ---------------------------------------------------------------------------
# Coordinate conversion & RK4 shuttlecock aerodynamics
# ---------------------------------------------------------------------------

def fzm_mm_to_zup_m(xyz_mm: np.ndarray) -> np.ndarray:
    """Exact orthonormal right-handed mapping from FZMotion (mm, Y-up) to QuadSmash (m, Z-up)."""
    arr = np.asarray(xyz_mm, dtype=np.float64)
    if arr.ndim == 1:
        return np.array([arr[0], -arr[2], arr[1]], dtype=np.float64) * 1e-3
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    out[:, 0] = arr[:, 0] * 1e-3
    out[:, 1] = -arr[:, 2] * 1e-3
    out[:, 2] = arr[:, 1] * 1e-3
    return out


def rk4_step_shuttle(
    pos: np.ndarray,
    vel: np.ndarray,
    dt: float,
    drag_k: float = DEFAULT_DRAG_K,
    g: float = GRAVITY_MPS2,
) -> tuple[np.ndarray, np.ndarray]:
    """Single RK4 step for quadratic-drag shuttlecock `a = [0, 0, -g] - drag_k * |v| * v`."""
    g_vec = np.array([0.0, 0.0, -g], dtype=np.float64)

    def _acc(v: np.ndarray) -> np.ndarray:
        return g_vec - drag_k * float(np.linalg.norm(v)) * v

    k1_p = vel
    k1_v = _acc(vel)

    v2 = vel + 0.5 * dt * k1_v
    k2_p = v2
    k2_v = _acc(v2)

    v3 = vel + 0.5 * dt * k2_v
    k3_p = v3
    k3_v = _acc(v3)

    v4 = vel + dt * k3_v
    k4_p = v4
    k4_v = _acc(v4)

    pos_next = pos + (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
    vel_next = vel + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return pos_next, vel_next


def simulate_rk4_at_times(
    p0: np.ndarray,
    v0: np.ndarray,
    t_rel: np.ndarray,
    drag_k: float,
    g: float = GRAVITY_MPS2,
    max_substep_s: float = 0.004,
) -> np.ndarray:
    """Propagate `(p0, v0)` via RK4 onto arbitrary monotonic sample times `t_rel`."""
    t_arr = np.asarray(t_rel, dtype=np.float64)
    out = np.zeros((len(t_arr), 3), dtype=np.float64)
    p = np.asarray(p0, dtype=np.float64).copy()
    v = np.asarray(v0, dtype=np.float64).copy()
    if len(t_arr) == 0:
        return out
    out[0] = p
    t_cur = float(t_arr[0])
    for i in range(1, len(t_arr)):
        t_tgt = float(t_arr[i])
        rem = t_tgt - t_cur
        if abs(rem) < 1e-12:
            out[i] = p
            continue
        n_sub = max(1, int(math.ceil(abs(rem) / max_substep_s)))
        dt = rem / n_sub
        for _ in range(n_sub):
            p, v = rk4_step_shuttle(p, v, dt, drag_k=drag_k, g=g)
        t_cur = t_tgt
        out[i] = p
    return out


def simulate_launcher_arc_2d(
    *,
    v0_mps: float,
    pitch_deg: float,
    z0_m: float,
    drag_k: float = DEFAULT_DRAG_K,
    target_hit_z_m: float = DEFAULT_JUMP_HIT_Z_M,
    net_dist_m: float | None = None,
    dt_s: float = 0.004,
    max_time_s: float = 3.8,
    g: float = GRAVITY_MPS2,
) -> dict[str, Any]:
    """Simulate a 2D vertical-plane shuttlecock flight `(x_horiz, z)` from launcher muzzle.

    Returns exact apex, descending crossing at `target_hit_z_m`, optional `z_at_net_m`, and
    ground landing range `x_land_m`.
    """
    th = math.radians(float(pitch_deg))
    p = np.array([0.0, 0.0, float(z0_m)], dtype=np.float64)
    v = np.array([float(v0_mps) * math.cos(th), 0.0, float(v0_mps) * math.sin(th)], dtype=np.float64)

    z_max = float(p[2])
    t_apex = 0.0
    x_apex = 0.0

    hit_info: dict[str, float] | None = None
    z_at_net: float | None = None
    x_land = 0.0
    t_land = 0.0

    t = 0.0
    n_steps = int(math.ceil(max_time_s / dt_s))
    for _ in range(n_steps):
        p_prev = p
        v_prev = v
        t_prev = t
        p, v = rk4_step_shuttle(p, v, dt_s, drag_k=drag_k, g=g)
        t = t_prev + dt_s

        if p[2] > z_max:
            z_max = float(p[2])
            t_apex = t
            x_apex = float(p[0])

        # Optional net plane crossing
        if net_dist_m is not None and z_at_net is None and p_prev[0] <= net_dist_m <= p[0]:
            dx = max(1e-9, float(p[0] - p_prev[0]))
            alpha = (float(net_dist_m) - float(p_prev[0])) / dx
            z_at_net = float(p_prev[2] + alpha * (p[2] - p_prev[2]))

        # Descending crossing through `target_hit_z_m`
        if hit_info is None and v[2] < 0.0 and p_prev[2] >= target_hit_z_m >= p[2]:
            dz = float(p_prev[2] - p[2])
            alpha = (float(p_prev[2]) - target_hit_z_m) / max(1e-9, dz)
            p_hit = p_prev + alpha * (p - p_prev)
            v_hit = v_prev + alpha * (v - v_prev)
            t_hit = t_prev + alpha * dt_s
            vh_hit = float(math.hypot(v_hit[0], v_hit[1]))
            speed_hit = float(np.linalg.norm(v_hit))
            descent_deg = math.degrees(math.atan2(-float(v_hit[2]), max(1e-6, vh_hit)))
            hit_info = {
                "t_hit_s": float(t_hit),
                "x_hit_m": float(p_hit[0]),
                "z_hit_m": float(p_hit[2]),
                "vx_hit_mps": float(vh_hit),
                "vz_hit_mps": float(v_hit[2]),
                "speed_hit_mps": float(speed_hit),
                "descent_angle_deg": float(descent_deg),
            }

        # Floor landing
        if p[2] <= 0.0:
            dz = float(p_prev[2] - p[2])
            alpha = float(p_prev[2]) / max(1e-9, dz)
            x_land = float(p_prev[0] + alpha * (p[0] - p_prev[0]))
            t_land = float(t_prev + alpha * dt_s)
            break
    else:
        x_land = float(p[0])
        t_land = float(t)

    out: dict[str, Any] = {
        "pitch_deg": round(float(pitch_deg), 2),
        "v0_mps": round(float(v0_mps), 3),
        "z0_m": round(float(z0_m), 3),
        "drag_k": round(float(drag_k), 5),
        "z_max_m": round(float(z_max), 3),
        "t_apex_s": round(float(t_apex), 3),
        "x_apex_m": round(float(x_apex), 3),
        "x_land_m": round(float(x_land), 3),
        "t_land_s": round(float(t_land), 3),
        "reaches_target_descending": hit_info is not None,
    }
    if hit_info is not None:
        out.update(
            {
                "t_hit_s": round(hit_info["t_hit_s"], 3),
                "x_hit_m": round(hit_info["x_hit_m"], 3),
                "robot_stand_dist_m": round(hit_info["x_hit_m"] + ROBOT_SWEETSPOT_AHEAD_M, 3),
                "speed_hit_mps": round(hit_info["speed_hit_mps"], 2),
                "vx_hit_mps": round(hit_info["vx_hit_mps"], 2),
                "vz_hit_mps": round(hit_info["vz_hit_mps"], 2),
                "descent_angle_deg": round(hit_info["descent_angle_deg"], 1),
            }
        )
    else:
        out.update(
            {
                "t_hit_s": None,
                "x_hit_m": None,
                "robot_stand_dist_m": None,
                "speed_hit_mps": None,
                "vx_hit_mps": None,
                "vz_hit_mps": None,
                "descent_angle_deg": None,
            }
        )
    if net_dist_m is not None:
        out["z_at_net_m"] = None if z_at_net is None else round(float(z_at_net), 3)
    return out


# ---------------------------------------------------------------------------
# Pure-NumPy Gauss-Newton RK4 aerodynamic trajectory fitter
# ---------------------------------------------------------------------------

def fit_shuttle_arc_rk4(
    t_s: np.ndarray,
    p_obs: np.ndarray,
    *,
    g: float = GRAVITY_MPS2,
    fixed_drag_k: float | None = None,
    min_drag_k: float = 0.08,
    max_drag_k: float = 0.45,
) -> dict[str, Any]:
    """High-accuracy pure-NumPy RK4 fitter using coarse drag scan + Levenberg-Marquardt refinement.

    Recovers `(p0, v0, drag_k, v_terminal, rmse_mm)` to `< 0.1 deg` pitch and `< 0.05 m/s` speed
    on clean trajectories while remaining robust on noisy/short 120 Hz mocap arcs.
    """
    t_arr = np.asarray(t_s, dtype=np.float64)
    p_arr = np.asarray(p_obs, dtype=np.float64).reshape(-1, 3)
    if len(t_arr) < 8:
        raise ValueError(f"Need at least 8 samples to fit shuttlecock flight (got {len(t_arr)})")

    t_rel = t_arr - float(t_arr[0])
    # Initial (p0, v0) via quadratic polynomial over first ~0.12 s (min 6, max 16 frames)
    n_init = min(len(t_rel), max(6, int(np.searchsorted(t_rel, 0.14))))
    n_init = min(n_init, 16)
    ti = t_rel[:n_init]
    X = np.column_stack([np.ones(n_init), ti, 0.5 * ti * ti])
    coef, *_ = np.linalg.lstsq(X, p_arr[:n_init], rcond=None)
    p0_init = coef[0].copy()
    v0_init = coef[1].copy()

    # Subsample to <= 80 evenly spaced samples for fast LM iterations (preserves full span)
    if len(t_rel) > 80:
        idx_fit = np.unique(np.linspace(0, len(t_rel) - 1, 80, dtype=int))
    else:
        idx_fit = np.arange(len(t_rel), dtype=int)
    t_fit = t_rel[idx_fit]
    p_fit = p_arr[idx_fit]

    def _residual(theta_vec: np.ndarray) -> np.ndarray:
        p0_c = theta_vec[0:3]
        v0_c = theta_vec[3:6]
        dk_c = float(fixed_drag_k) if fixed_drag_k is not None else float(theta_vec[6])
        pred = simulate_rk4_at_times(p0_c, v0_c, t_fit, drag_k=dk_c, g=g)
        return (pred - p_fit).reshape(-1)

    # Coarse grid search over drag_k to avoid local minima
    if fixed_drag_k is not None:
        best_dk = float(fixed_drag_k)
    else:
        best_dk = DEFAULT_DRAG_K
        best_cost = float("inf")
        for dk_cand in np.linspace(0.12, 0.36, 17):
            r = _residual(np.concatenate([p0_init, v0_init, [float(dk_cand)]]))
            cost = float(np.dot(r, r))
            if cost < best_cost:
                best_cost = cost
                best_dk = float(dk_cand)

    if fixed_drag_k is not None:
        x = np.concatenate([p0_init, v0_init]).astype(np.float64)
        eps = np.array([1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3], dtype=np.float64)
    else:
        x = np.concatenate([p0_init, v0_init, [best_dk]]).astype(np.float64)
        eps = np.array([1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3, 5e-4], dtype=np.float64)

    r = _residual(x)
    cost = float(np.dot(r, r))
    lam = 1e-3
    n_params = len(x)

    for _ in range(18):
        J = np.empty((len(r), n_params), dtype=np.float64)
        for j in range(n_params):
            x_pert = x.copy()
            x_pert[j] += eps[j]
            J[:, j] = (_residual(x_pert) - r) / eps[j]

        JTJ = J.T @ J
        JTr = J.T @ r
        diag = np.maximum(np.diag(JTJ), 1e-6)
        try:
            dx = -np.linalg.solve(JTJ + lam * np.diag(diag), JTr)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue

        x_new = x + dx
        if fixed_drag_k is None:
            x_new[6] = float(np.clip(x_new[6], min_drag_k, max_drag_k))

        r_new = _residual(x_new)
        cost_new = float(np.dot(r_new, r_new))
        if cost_new < cost:
            rel_improv = (cost - cost_new) / max(1e-12, cost)
            x, r, cost = x_new, r_new, cost_new
            lam = max(1e-6, lam * 0.35)
            if rel_improv < 1e-7:
                break
        else:
            lam = min(1e4, lam * 5.0)

    p0_opt = x[0:3]
    v0_opt = x[3:6]
    dk_opt = float(fixed_drag_k) if fixed_drag_k is not None else float(x[6])

    pred_all = simulate_rk4_at_times(p0_opt, v0_opt, t_rel, drag_k=dk_opt, g=g)
    err_all = pred_all - p_arr
    rmse_mm = float(math.sqrt(np.mean(np.sum(err_all * err_all, axis=1))) * 1000.0)
    max_err_mm = float(np.max(np.linalg.norm(err_all, axis=1)) * 1000.0)
    v_term = math.sqrt(g / max(1e-6, dk_opt))

    return {
        "p0_m": p0_opt.tolist(),
        "v0_m_s": v0_opt.tolist(),
        "drag_k": round(float(dk_opt), 5),
        "v_terminal_m_s": round(float(v_term), 3),
        "rmse_mm": round(rmse_mm, 2),
        "max_err_mm": round(max_err_mm, 2),
        "duration_s": round(float(t_rel[-1]), 3),
        "samples": int(len(t_rel)),
    }


def back_propagate_to_muzzle_height(
    p0: np.ndarray,
    v0: np.ndarray,
    *,
    drag_k: float,
    muzzle_height_m: float,
    max_back_s: float = 0.22,
    max_speed_mps: float = 42.0,
    dt_s: float = 0.002,
    g: float = GRAVITY_MPS2,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Backward-integrate ascending flight `(p0, v0)` down to known `muzzle_height_m`.

    Because optical mocap often picks up the shuttlecock 30–100 ms after it exits the barrel,
    backward propagation recovers the true barrel exit speed `v0_muzzle` and pitch `theta_muzzle`.
    """
    p = np.asarray(p0, dtype=np.float64).copy()
    v = np.asarray(v0, dtype=np.float64).copy()
    if p[2] <= muzzle_height_m or v[2] <= 0.3:
        return p, v, 0.0, False

    t_back = 0.0
    n_steps = int(math.ceil(max_back_s / dt_s))
    for _ in range(n_steps):
        p_prev = p
        v_prev = v
        p, v = rk4_step_shuttle(p, v, -dt_s, drag_k=drag_k, g=g)
        t_back += dt_s
        if float(np.linalg.norm(v)) > max_speed_mps:
            return p_prev, v_prev, t_back - dt_s, False
        if p[2] <= muzzle_height_m:
            dz = float(p_prev[2] - p[2])
            alpha = (float(p_prev[2]) - muzzle_height_m) / max(1e-9, dz)
            p_m = p_prev + alpha * (p - p_prev)
            v_m = v_prev + alpha * (v - v_prev)
            return p_m, v_m, (t_back - dt_s) + alpha * dt_s, True
    return p, v, t_back, False


# ---------------------------------------------------------------------------
# FZMotion JSONL parsing, static masking, multi-marker clustering & shot segmentation
# ---------------------------------------------------------------------------

def load_static_mask_points(calib_json_path: Path | None) -> np.ndarray:
    """Load known static background Z-up points from `fzmotion_wholebody_calib_v1.json` if present."""
    if calib_json_path is None or not calib_json_path.exists():
        return np.zeros((0, 3), dtype=np.float64)
    try:
        data = json.loads(calib_json_path.read_text(encoding="utf-8"))
    except Exception:
        return np.zeros((0, 3), dtype=np.float64)
    pts = data.get("static_background_mask_zup_m")
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64).reshape(-1, 3)


def parse_fzm_jsonl_record(rec: dict[str, Any], frame_idx_fallback: int = 0) -> tuple[float, np.ndarray]:
    """Parse one FZMotion JSONL line into `(timestamp_s, markers_zup_m[N, 3])`."""
    if "uCameraSyncTime" in rec and rec["uCameraSyncTime"] is not None:
        t_s = float(rec["uCameraSyncTime"]) * 1e-6
    elif "t_s" in rec:
        t_s = float(rec["t_s"])
    elif "timestamp_s" in rec:
        t_s = float(rec["timestamp_s"])
    elif "FrameId" in rec:
        t_s = float(rec["FrameId"]) / 120.0
    else:
        t_s = float(frame_idx_fallback) / 120.0

    # Support standard FZMotion `markers` (mm, Y-up) and optional pre-converted `markers_zup_m`
    if "markers_zup_m" in rec:
        pts = np.asarray(rec["markers_zup_m"], dtype=np.float64).reshape(-1, 3)
        return t_s, pts

    raw_list = rec.get("markers")
    if raw_list is None:
        raw_list = rec.get("Markers", [])
    if not raw_list:
        return t_s, np.zeros((0, 3), dtype=np.float64)

    coords = []
    for mk in raw_list:
        if isinstance(mk, dict):
            x = float(mk.get("X", mk.get("x", 0.0)))
            y = float(mk.get("Y", mk.get("y", 0.0)))
            z = float(mk.get("Z", mk.get("z", 0.0)))
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                coords.append([x, y, z])
        elif isinstance(mk, (list, tuple)) and len(mk) >= 3:
            coords.append([float(mk[0]), float(mk[1]), float(mk[2])])
    if not coords:
        return t_s, np.zeros((0, 3), dtype=np.float64)
    return t_s, fzm_mm_to_zup_m(np.asarray(coords, dtype=np.float64))


def cluster_nearby_markers(pts_m: np.ndarray, radius_m: float = 0.095) -> np.ndarray:
    """Merge reflective markers within `radius_m` (one shuttlecock has length ~8.5 cm)."""
    pts = np.asarray(pts_m, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n <= 1:
        return pts
    visited = np.zeros(n, dtype=bool)
    centroids: list[np.ndarray] = []
    for i in range(n):
        if visited[i]:
            continue
        queue = [i]
        visited[i] = True
        members = [i]
        while queue:
            cur = queue.pop()
            dists = np.linalg.norm(pts - pts[cur], axis=1)
            for j in np.where((~visited) & (dists <= radius_m))[0]:
                visited[int(j)] = True
                queue.append(int(j))
                members.append(int(j))
        centroids.append(np.mean(pts[members], axis=0))
    return np.asarray(centroids, dtype=np.float64)


class OnlineShuttleShotDetector:
    """Streaming FZMotion shuttlecock shot segmenter (works identically for live-stdin & offline JSONL).

    Features:
      - Automatic static background voxel learning during idle/warmup frames (+ optional prior mask)
      - Shuttlecock multi-marker centroid clustering (handles 2–4 reflective strips cleanly)
      - Predictive nearest-neighbor track association across brief dropouts
      - Automatic shot completion on gap / landing / reset
    """

    def __init__(
        self,
        *,
        static_mask_pts: np.ndarray | None = None,
        net_mask_pts: np.ndarray | None = None,
        net_cord_segment: tuple[np.ndarray, np.ndarray] | None = None,
        static_radius_m: float = 0.09,
        net_radius_m: float = 0.16,
        net_cord_radius_m: float = 0.12,
        min_airborne_z_m: float = 0.45,
        ceiling_m: float = DEFAULT_CEILING_M,
        max_gap_s: float = 0.68,
        min_shot_samples: int = 12,
        min_shot_duration_s: float = 0.16,
        min_horizontal_travel_m: float = 0.85,
        auto_static_frames: int = 35,
    ) -> None:
        self.static_pts: list[np.ndarray] = []
        if static_mask_pts is not None and len(static_mask_pts) > 0:
            for pt in np.asarray(static_mask_pts, dtype=np.float64).reshape(-1, 3):
                self.static_pts.append(pt.copy())
        self.net_pts: list[np.ndarray] = []
        if net_mask_pts is not None and len(net_mask_pts) > 0:
            for pt in np.asarray(net_mask_pts, dtype=np.float64).reshape(-1, 3):
                self.net_pts.append(pt.copy())
        self.net_cord_segment: tuple[np.ndarray, np.ndarray] | None = None
        if net_cord_segment is not None:
            a, b = net_cord_segment
            self.net_cord_segment = (
                np.asarray(a, dtype=np.float64).reshape(3).copy(),
                np.asarray(b, dtype=np.float64).reshape(3).copy(),
            )
        self.static_radius_m = float(static_radius_m)
        self.net_radius_m = float(net_radius_m)
        self.net_cord_radius_m = float(net_cord_radius_m)
        self.min_airborne_z_m = float(min_airborne_z_m)
        # Never clip high shots prematurely so over-ceiling arcs remain visible & measurable
        self.max_airborne_z_m = float(ceiling_m) + 2.50
        self.max_gap_s = float(max_gap_s)
        self.min_shot_samples = int(min_shot_samples)
        self.min_shot_duration_s = float(min_shot_duration_s)
        self.min_horizontal_travel_m = float(min_horizontal_travel_m)

        # Auto-static voxel counter (0.10 m voxel grid)
        self._voxel_counts: dict[tuple[int, int, int], list[Any]] = {}
        self._auto_static_frames = int(auto_static_frames)

        # Active track state
        self._track_t: list[float] = []
        self._track_p: list[np.ndarray] = []
        self._last_vel: np.ndarray = np.zeros(3, dtype=np.float64)
        self._frame_count = 0
        self._recent_points: deque[tuple[float, np.ndarray]] = deque(maxlen=6)

    def _is_net_masked(self, pt: np.ndarray) -> bool:
        if self.net_pts:
            arr = np.asarray(self.net_pts, dtype=np.float64)
            if float(np.min(np.linalg.norm(arr - pt[None, :], axis=1))) <= self.net_radius_m:
                return True
        if self.net_cord_segment is not None:
            a, b = self.net_cord_segment
            ab = b - a
            ab2 = float(np.dot(ab, ab))
            if ab2 > 1e-6:
                u = float(np.clip(np.dot(pt - a, ab) / ab2, 0.0, 1.0))
                if float(np.linalg.norm(pt - (a + u * ab))) <= self.net_cord_radius_m:
                    return True
        return False

    def _is_static(self, pt: np.ndarray) -> bool:
        if self._is_net_masked(pt):
            return True
        if not self.static_pts:
            return False
        arr = np.asarray(self.static_pts, dtype=np.float64)
        return bool(np.min(np.linalg.norm(arr - pt[None, :], axis=1)) <= self.static_radius_m)

    def _update_static_voxels(self, pts: np.ndarray) -> None:
        for pt in pts:
            if self._is_static(pt):
                continue
            key = (int(round(pt[0] / 0.10)), int(round(pt[1] / 0.10)), int(round(pt[2] / 0.10)))
            entry = self._voxel_counts.get(key)
            if entry is None:
                self._voxel_counts[key] = [1, pt.copy()]
            else:
                entry[0] += 1
                entry[1] = entry[1] + (pt - entry[1]) / entry[0]
                if entry[0] == self._auto_static_frames:
                    self.static_pts.append(entry[1].copy())

    def _finalize_track(self) -> dict[str, Any] | None:
        if len(self._track_t) < self.min_shot_samples:
            self._track_t.clear()
            self._track_p.clear()
            self._last_vel[:] = 0.0
            return None

        t_arr = np.asarray(self._track_t, dtype=np.float64)
        p_arr = np.asarray(self._track_p, dtype=np.float64)
        self._track_t.clear()
        self._track_p.clear()
        self._last_vel[:] = 0.0

        dur = float(t_arr[-1] - t_arr[0])
        horiz_travel = float(np.linalg.norm(p_arr[-1, :2] - p_arr[0, :2]))
        z_max = float(np.max(p_arr[:, 2]))
        if dur < self.min_shot_duration_s or horiz_travel < self.min_horizontal_travel_m or z_max < 1.15:
            return None
        return {"t_s": t_arr, "p_m": p_arr}

    def feed_frame(self, t_s: float, pts_zup_m: np.ndarray) -> dict[str, Any] | None:
        """Process one FZMotion frame; returns a completed raw shot dict if a shot just finished."""
        self._frame_count += 1
        completed_shot: dict[str, Any] | None = None

        pts = np.asarray(pts_zup_m, dtype=np.float64).reshape(-1, 3)
        if len(pts) > 0:
            self._update_static_voxels(pts)

        # Check gap timeout on existing track
        if self._track_t and (t_s - self._track_t[-1]) > self.max_gap_s:
            completed_shot = self._finalize_track()

        # Filter to dynamic airborne candidates
        dyn_pts = [
            pt for pt in pts
            if self.min_airborne_z_m <= pt[2] <= self.max_airborne_z_m and not self._is_static(pt)
        ]
        if not dyn_pts:
            return completed_shot

        clusters = cluster_nearby_markers(np.asarray(dyn_pts, dtype=np.float64), radius_m=0.095)

        if not self._track_t:
            # Start a candidate track only when we see a point that moved significantly vs recent frame
            # (or first dynamic airborne marker if only 1 exists)
            best_pt: np.ndarray | None = None
            if len(clusters) == 1:
                best_pt = clusters[0]
            elif self._recent_points:
                # Pick cluster closest to a recent airborne motion vector (> 1.5 m/s)
                best_score = float("inf")
                for c in clusters:
                    for t_r, p_r in reversed(self._recent_points):
                        dt = t_s - t_r
                        if 0.003 <= dt <= 0.06:
                            spd = float(np.linalg.norm(c - p_r)) / dt
                            if 1.8 <= spd <= 36.0 and spd < best_score:
                                best_score = spd
                                best_pt = c
            if best_pt is None:
                # Fall back to highest non-static airborne cluster
                best_pt = clusters[int(np.argmax(clusters[:, 2]))]
            self._track_t.append(float(t_s))
            self._track_p.append(best_pt.copy())
            self._recent_points.append((float(t_s), best_pt.copy()))
            return completed_shot

        # Associate with active track
        dt = float(t_s - self._track_t[-1])
        if dt <= 1e-6:
            return completed_shot

        p_prev = self._track_p[-1]
        v_pred = self._last_vel.copy()
        if len(self._track_t) >= 2:
            if dt > 0.10:
                # Bridge upper-FOV apex blind gap (0.10..0.68 s) using dragged RK4 shuttlecock propagation!
                p_sim, v_sim = p_prev.copy(), self._last_vel.copy()
                n_sub = max(4, int(math.ceil(dt / 0.02)))
                dt_sub = dt / n_sub
                for _ in range(n_sub):
                    p_sim, v_sim = rk4_step_shuttle(p_sim, v_sim, dt_sub, drag_k=DEFAULT_DRAG_K)
                p_pred = p_sim
                v_pred = v_sim
                gate_m = min(1.60, max(0.55, 3.2 * dt))
            else:
                p_pred = p_prev + self._last_vel * dt + np.array([0.0, 0.0, -0.5 * GRAVITY_MPS2 * dt * dt])
                gate_m = min(0.85, max(0.35, 22.0 * dt))
        else:
            p_pred = p_prev
            gate_m = min(0.95, max(0.42, 30.0 * dt))

        dists = np.linalg.norm(clusters - p_pred[None, :], axis=1)
        best_i = int(np.argmin(dists))
        best_d = float(dists[best_i])
        chosen = clusters[best_i]

        if best_d <= gate_m:
            # Sanity-check instantaneous speed <= 40 m/s
            inst_vel = (chosen - p_prev) / dt
            if float(np.linalg.norm(inst_vel)) <= 40.0:
                if dt > 0.10 and len(self._track_t) >= 2:
                    # After bridging an apex blind gap, average velocity across the gap is not the
                    # current descending velocity — use dragged RK4 predicted velocity instead!
                    self._last_vel = v_pred
                elif len(self._track_t) >= 2:
                    self._last_vel = 0.65 * inst_vel + 0.35 * self._last_vel
                else:
                    self._last_vel = inst_vel
                self._track_t.append(float(t_s))
                self._track_p.append(chosen.copy())
                self._recent_points.append((float(t_s), chosen.copy()))
        else:
            # Large jump — if we already have a real shot, finalize it and start fresh
            if len(self._track_t) >= self.min_shot_samples and best_d > 0.90:
                completed_shot = self._finalize_track()
                self._track_t.append(float(t_s))
                self._track_p.append(chosen.copy())
                self._recent_points.append((float(t_s), chosen.copy()))

        return completed_shot

    def flush(self) -> dict[str, Any] | None:
        return self._finalize_track()


def load_net_calib(net_mask_json: Path | None) -> dict[str, Any] | None:
    """Load calibrated badminton net geometry & sway-tolerant mask JSON if present."""
    if net_mask_json is None or not net_mask_json.exists():
        return None
    try:
        data = json.loads(net_mask_json.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("net_markers_zup_m"):
            return data
    except Exception:
        return None
    return None


def _net_calib_mask_args(net_calib: dict[str, Any] | None) -> dict[str, Any]:
    if not net_calib:
        return {}
    pts = np.asarray(net_calib.get("net_markers_zup_m", []), dtype=np.float64).reshape(-1, 3)
    ep = net_calib.get("net_cord_endpoints_m")
    seg = None
    if isinstance(ep, list) and len(ep) == 2:
        seg = (np.asarray(ep[0], dtype=np.float64), np.asarray(ep[1], dtype=np.float64))
    return {
        "net_mask_pts": pts if len(pts) > 0 else None,
        "net_cord_segment": seg,
        "net_radius_m": float(net_calib.get("mask_radius_m", 0.16)),
    }


def calibrate_net_from_records(
    records: Iterable[dict[str, Any]],
    *,
    static_bg_pts: np.ndarray | None = None,
    z_min_m: float = 1.05,
    z_max_m: float = 1.90,
    min_presence_ratio: float = 0.35,
    mask_radius_m: float = 0.16,
) -> dict[str, Any]:
    """Identify reflective markers mounted on the badminton net top cord & fit the 3D net plane.

    Excludes pre-existing room background markers (`static_bg_pts`) and floor/L-square markers
    (`z < z_min_m`), clusters persistent stationary markers in `[z_min_m, z_max_m]`, fits the
    horizontal net cord line, and checks pairwise marker spacing (`>= 0.35 m`) so net markers
    can NEVER collide with Go2/PiPER's 15-marker topology!
    """
    rec_list = list(records)
    if not rec_list:
        raise ValueError("No FZMotion frames provided for net calibration")

    bg_arr = (
        np.asarray(static_bg_pts, dtype=np.float64).reshape(-1, 3)
        if static_bg_pts is not None and len(static_bg_pts) > 0
        else np.zeros((0, 3), dtype=np.float64)
    )

    # Accumulate points in 0.12 m voxels within net height band
    voxels: dict[tuple[int, int, int], list[np.ndarray]] = {}
    for idx, rec in enumerate(rec_list):
        _, pts = parse_fzm_jsonl_record(rec, frame_idx_fallback=idx)
        for pt in pts:
            if not (z_min_m <= pt[2] <= z_max_m):
                continue
            if len(bg_arr) > 0 and float(np.min(np.linalg.norm(bg_arr - pt[None, :], axis=1))) < 0.12:
                continue
            key = (int(round(pt[0] / 0.12)), int(round(pt[1] / 0.12)), int(round(pt[2] / 0.12)))
            voxels.setdefault(key, []).append(pt.copy())

    min_frames = max(10, int(round(len(rec_list) * min_presence_ratio)))
    raw_means: list[np.ndarray] = []
    raw_stds_mm: list[float] = []
    for samples in voxels.values():
        if len(samples) >= min_frames:
            arr = np.asarray(samples, dtype=np.float64)
            raw_means.append(np.mean(arr, axis=0))
            raw_stds_mm.append(float(np.linalg.norm(np.std(arr, axis=0)) * 1000.0))

    if not raw_means:
        raise ValueError(
            f"No persistent net markers found in z=[{z_min_m:.2f}, {z_max_m:.2f}] m "
            f"(checked {len(rec_list)} frames, min_frames={min_frames})"
        )

    # Merge any split voxel neighbors within 0.15 m
    merged = cluster_nearby_markers(np.asarray(raw_means, dtype=np.float64), radius_m=0.15)
    # Sort markers along their primary horizontal axis (PCA in XY)
    xy = merged[:, :2]
    xy_mean = np.mean(xy, axis=0)
    if len(merged) >= 2:
        centered = xy - xy_mean[None, :]
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        dir_xy = vt[0] / max(1e-9, float(np.linalg.norm(vt[0])))
        proj = centered @ dir_xy
        order = np.argsort(proj)
        merged = merged[order]
        p_left = merged[0]
        p_right = merged[-1]
        net_width_m = float(np.linalg.norm(p_right[:2] - p_left[:2]))
        normal_xy = np.array([-dir_xy[1], dir_xy[0]], dtype=np.float64)
        # Compute minimum pairwise spacing to verify zero collision with Go2/PiPER topology (< 0.30 m)
        dmat = np.linalg.norm(merged[:, None, :] - merged[None, :, :], axis=2)
        np.fill_diagonal(dmat, float("inf"))
        min_spacing_m = float(np.min(dmat))
    else:
        p_left = merged[0]
        p_right = merged[0]
        net_width_m = 0.0
        normal_xy = np.array([1.0, 0.0], dtype=np.float64)
        min_spacing_m = float("inf")

    net_height_m = float(np.median(merged[:, 2]))
    p_mid = 0.5 * (p_left + p_right)
    p_mid[2] = net_height_m

    return {
        "schema": "quadsmash-net-calib-v1",
        "timestamp": time.strftime("%Y%m%d_%H%M%S"),
        "frames_analyzed": len(rec_list),
        "num_net_markers": int(len(merged)),
        "net_markers_zup_m": [[round(float(v), 4) for v in pt] for pt in merged],
        "net_cord_endpoints_m": [
            [round(float(v), 4) for v in p_left],
            [round(float(v), 4) for v in p_right],
        ],
        "net_mid_zup_m": [round(float(v), 4) for v in p_mid],
        "net_height_m": round(net_height_m, 3),
        "net_width_m": round(net_width_m, 3),
        "net_plane_origin_xy_m": [round(float(p_mid[0]), 4), round(float(p_mid[1]), 4)],
        "net_plane_normal_xy": [round(float(normal_xy[0]), 5), round(float(normal_xy[1]), 5)],
        "mask_radius_m": round(float(mask_radius_m), 3),
        "marker_jitter_mm_median": round(float(np.median(raw_stds_mm)), 2),
        "min_pairwise_spacing_m": None if not math.isfinite(min_spacing_m) else round(min_spacing_m, 3),
        "robot_topology_safe": bool(min_spacing_m >= 0.35),
    }


def evaluate_net_crossing_3d(
    p0_ref: np.ndarray,
    v0_ref: np.ndarray,
    drag_k: float,
    net_calib: dict[str, Any],
    *,
    dt_s: float = 0.004,
    max_time_s: float = 3.0,
) -> tuple[float | None, float | None]:
    """Propagate 3D RK4 flight and return `(z_at_net_m, net_clearance_m)` at the calibrated net plane."""
    orig_xy = np.asarray(net_calib["net_plane_origin_xy_m"], dtype=np.float64)
    n_xy = np.asarray(net_calib["net_plane_normal_xy"], dtype=np.float64)
    n_xy = n_xy / max(1e-9, float(np.linalg.norm(n_xy)))
    net_h = float(net_calib["net_height_m"])

    p = np.asarray(p0_ref, dtype=np.float64).copy()
    v = np.asarray(v0_ref, dtype=np.float64).copy()
    s_prev = float(np.dot(p[:2] - orig_xy, n_xy))
    n_steps = int(math.ceil(max_time_s / dt_s))
    for _ in range(n_steps):
        p_prev = p
        p, v = rk4_step_shuttle(p, v, dt_s, drag_k=drag_k)
        s_cur = float(np.dot(p[:2] - orig_xy, n_xy))
        if (s_prev <= 0.0 <= s_cur) or (s_prev >= 0.0 >= s_cur):
            denom = s_cur - s_prev
            alpha = 0.0 if abs(denom) < 1e-9 else (-s_prev / denom)
            z_cross = float(p_prev[2] + alpha * (p[2] - p_prev[2]))
            return round(z_cross, 3), round(z_cross - net_h, 3)
        s_prev = s_cur
        if p[2] <= 0.0:
            break
    return None, None


def extract_shuttle_shots_from_records(
    records: Iterable[dict[str, Any]],
    *,
    static_mask_pts: np.ndarray | None = None,
    net_calib: dict[str, Any] | None = None,
    ceiling_m: float = DEFAULT_CEILING_M,
    min_airborne_z_m: float = 0.45,
) -> list[dict[str, Any]]:
    """Extract all valid airborne shuttlecock shots from an iterable of FZMotion JSONL records."""
    rec_list = list(records)
    # Pre-scan for static markers across the whole file so even shot #1 has clean masking
    pre_static: list[np.ndarray] = []
    if static_mask_pts is not None and len(static_mask_pts) > 0:
        for pt in np.asarray(static_mask_pts, dtype=np.float64).reshape(-1, 3):
            pre_static.append(pt.copy())

    voxel_counts: dict[tuple[int, int, int], list[Any]] = {}
    parsed: list[tuple[float, np.ndarray]] = []
    for idx, rec in enumerate(rec_list):
        t_s, pts = parse_fzm_jsonl_record(rec, frame_idx_fallback=idx)
        parsed.append((t_s, pts))
        for pt in pts:
            key = (int(round(pt[0] / 0.10)), int(round(pt[1] / 0.10)), int(round(pt[2] / 0.10)))
            entry = voxel_counts.get(key)
            if entry is None:
                voxel_counts[key] = [1, pt.copy()]
            else:
                entry[0] += 1
                entry[1] = entry[1] + (pt - entry[1]) / entry[0]

    static_thresh = max(35, int(0.18 * len(parsed)))
    for cnt, mean_pt in voxel_counts.values():
        if cnt >= static_thresh:
            pre_static.append(mean_pt)

    mask_arr = np.asarray(pre_static, dtype=np.float64) if pre_static else None
    detector = OnlineShuttleShotDetector(
        static_mask_pts=mask_arr,
        min_airborne_z_m=min_airborne_z_m,
        ceiling_m=ceiling_m,
        **_net_calib_mask_args(net_calib),
    )

    shots: list[dict[str, Any]] = []
    for t_s, pts in parsed:
        done = detector.feed_frame(t_s, pts)
        if done is not None:
            shots.append(done)
    tail = detector.flush()
    if tail is not None:
        shots.append(tail)
    return shots


# ---------------------------------------------------------------------------
# Per-shot impact trimming, aerodynamic fitting & strike-plane evaluation
# ---------------------------------------------------------------------------

def _trim_shot_impacts(
    t_s: np.ndarray,
    p_m: np.ndarray,
    *,
    ceiling_m: float = DEFAULT_CEILING_M,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Trim trailing floor bounces and detect suspected ceiling impacts.

    If a ceiling impact is detected (abrupt upward->downward `vz` reversal near `z > ceiling - 0.35 m`
    or `z_max >= ceiling - 0.12 m`), returns the clean pre-impact segment for aerodynamic fitting
    so the impact bounce does not corrupt `(v0, theta_meas)`!
    """
    t = np.asarray(t_s, dtype=np.float64)
    p = np.asarray(p_m, dtype=np.float64).reshape(-1, 3)
    n = len(t)
    flags: dict[str, Any] = {
        "ceiling_hit_suspected": False,
        "floor_bounce_trimmed": False,
        "raw_samples": n,
        "obs_z_max_m": round(float(np.max(p[:, 2])), 3),
    }
    if n < 8:
        return t, p, flags

    dt = np.maximum(1e-4, np.diff(t))
    spd_raw = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt

    # 0. Strip leading pre-launch stationary / barrel-loading / hand-holding frames (speed < 3.5 m/s)
    # Bright wrapped balls are already visible inside the launcher barrel or feeder hand BEFORE release!
    start_idx = 0
    if len(spd_raw) > 12 and float(np.min(spd_raw[: min(6, len(spd_raw))])) < 2.2:
        fast_idxs = np.where(spd_raw >= 3.5)[0]
        if len(fast_idxs) > 0:
            cand_start = int(fast_idxs[0])
            # Skip 1 barrel/hand release-acceleration frame if speed is still jumping sharply
            if cand_start + 1 < len(spd_raw) and spd_raw[cand_start + 1] > spd_raw[cand_start] * 1.15:
                cand_start += 1
            if n - cand_start >= 10:
                start_idx = cand_start
                t = t[start_idx:]
                p = p[start_idx:]
                n = len(t)
                dt = np.maximum(1e-4, np.diff(t))

    vz = np.diff(p[:, 2]) / dt
    vh = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) / dt

    # 1. Detect ceiling impact: sudden downward impulse near top of room
    end_idx = n
    for i in range(4, len(vz) - 1):
        z_cur = float(p[i + 1, 2])
        dvz = float(vz[i] - vz[i - 1])
        dt_step = max(1e-3, float(t[i + 1] - t[i - 1]) * 0.5)
        az = dvz / dt_step
        if z_cur >= ceiling_m - 0.45 and vz[i - 1] > 0.8 and vz[i] < -0.8 and az < -55.0:
            flags["ceiling_hit_suspected"] = True
            end_idx = max(8, i + 1)
            break

    # Also flag if trajectory simply touches the ceiling zone (even without sharp bounce frame)
    if float(np.max(p[:end_idx, 2])) >= ceiling_m - 0.12:
        flags["ceiling_hit_suspected"] = True
        # Fit strictly up to apex if we touched the ceiling
        apex_i = int(np.argmax(p[:end_idx, 2]))
        if apex_i >= 8:
            end_idx = min(end_idx, apex_i + 1)

    # 2. Trim floor / table / obstacle bounce or stationary tail during descent
    # Use 3-frame smoothed vertical velocity so single-frame marker jitter never triggers a false trim,
    # while any real impact bounce (even on an ~0.80 m table/bench!) is cleanly cut right at the local z-min.
    vz_smooth = np.convolve(vz, np.ones(3, dtype=np.float64) / 3.0, mode="same") if len(vz) >= 3 else vz
    has_fallen = False
    for i in range(5, min(end_idx - 1, len(vz))):
        if vz_smooth[i] < -1.5:
            has_fallen = True
        if has_fallen and i + 1 < len(vz_smooth) and vz_smooth[i] > -0.1 and vz_smooth[i + 1] > -0.1:
            j0 = max(5, i - 6)
            j_min = j0 + int(np.argmin(p[j0 : min(end_idx, i + 2), 2]))
            flags["floor_bounce_trimmed"] = True
            end_idx = min(end_idx, max(8, j_min))
            break
        if p[i, 2] < 0.70 and vz[i - 1] < -1.2 and vz[i] > 0.3:
            flags["floor_bounce_trimmed"] = True
            end_idx = min(end_idx, i + 1)
            break
        if has_fallen and p[i, 2] < 0.65 and vh[i] < 0.5 and abs(vz[i]) < 0.5:
            flags["floor_bounce_trimmed"] = True
            end_idx = min(end_idx, i + 1)
            break

    return t[:end_idx], p[:end_idx], flags


def analyze_launcher_shot(
    t_s: np.ndarray,
    p_m: np.ndarray,
    *,
    shot_id: int = 1,
    ceiling_m: float = DEFAULT_CEILING_M,
    ceiling_margin_m: float = DEFAULT_CEILING_MARGIN_M,
    target_hit_z_m: float = DEFAULT_JUMP_HIT_Z_M,
    muzzle_height_m: float | None = None,
    fixed_drag_k: float | None = None,
    net_dist_m: float | None = None,
    net_calib: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit aerodynamics, audit mocap tracking quality, and compute net/strike metrics."""
    t_clean, p_clean, flags = _trim_shot_impacts(t_s, p_m, ceiling_m=ceiling_m)
    fit = fit_shuttle_arc_rk4(t_clean, p_clean, fixed_drag_k=fixed_drag_k)

    # Mocap tracking quality audit (crucial for evaluating wrapped-cork new shuttlecocks!)
    span_s = max(1e-4, float(t_clean[-1] - t_clean[0]))
    expected_frames_120hz = max(1.0, span_s * 120.0 + 1.0)
    track_coverage_pct = min(100.0, float(len(t_clean)) / expected_frames_120hz * 100.0)
    dts = np.diff(t_clean)
    max_dropout_ms = float(np.max(dts) * 1000.0) if len(dts) > 0 else 0.0

    p0_obs = np.asarray(fit["p0_m"], dtype=np.float64)
    v0_obs = np.asarray(fit["v0_m_s"], dtype=np.float64)
    dk = float(fit["drag_k"])

    # Optional backward extrapolation to known barrel exit height
    muzzle_extrapolated = False
    t_back_s = 0.0
    if muzzle_height_m is not None and p0_obs[2] > float(muzzle_height_m) + 0.02 and v0_obs[2] > 0.5:
        p0_ref, v0_ref, t_back_s, muzzle_extrapolated = back_propagate_to_muzzle_height(
            p0_obs, v0_obs, drag_k=dk, muzzle_height_m=float(muzzle_height_m)
        )
    else:
        p0_ref, v0_ref = p0_obs.copy(), v0_obs.copy()

    vh0 = float(math.hypot(v0_ref[0], v0_ref[1]))
    v0_speed = float(np.linalg.norm(v0_ref))
    pitch_deg = float(math.degrees(math.atan2(v0_ref[2], max(1e-6, vh0))))
    yaw_deg = float(math.degrees(math.atan2(v0_ref[1], v0_ref[0])))
    e_horiz = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))], dtype=np.float64)

    # Full unobstructed RK4 projection from `(p0_ref, v0_ref)` to get true apex & descending hit point
    arc = simulate_launcher_arc_2d(
        v0_mps=v0_speed,
        pitch_deg=pitch_deg,
        z0_m=float(p0_ref[2]),
        drag_k=dk,
        target_hit_z_m=target_hit_z_m,
        net_dist_m=net_dist_m,
    )

    # Exact 3D net-plane crossing when calibrated net geometry is available
    z_at_net_m = arc.get("z_at_net_m")
    net_clearance_m: float | None = None
    if net_calib is not None:
        z_net_3d, clr_3d = evaluate_net_crossing_3d(p0_ref, v0_ref, dk, net_calib)
        if z_net_3d is not None:
            z_at_net_m = z_net_3d
            net_clearance_m = clr_3d

    hit_xyz_w: list[float] | None = None
    if arc["x_hit_m"] is not None:
        hit_xy = p0_ref[:2] + float(arc["x_hit_m"]) * e_horiz
        hit_xyz_w = [round(float(hit_xy[0]), 3), round(float(hit_xy[1]), 3), round(float(target_hit_z_m), 3)]

    # Early 0.18 s ascending-lock accuracy check (verifies blind-gap pre-lock precision!)
    early_lock: dict[str, Any] | None = None
    t_rel_c = t_clean - float(t_clean[0])
    early_mask = t_rel_c <= 0.185
    if int(np.sum(early_mask)) >= 8 and arc["x_hit_m"] is not None and arc["t_hit_s"] is not None:
        try:
            efit = fit_shuttle_arc_rk4(t_clean[early_mask], p_clean[early_mask], fixed_drag_k=dk)
            ep0 = np.asarray(efit["p0_m"], dtype=np.float64)
            ev0 = np.asarray(efit["v0_m_s"], dtype=np.float64)
            ev_spd = float(np.linalg.norm(ev0))
            ev_h = float(math.hypot(ev0[0], ev0[1]))
            e_pitch = float(math.degrees(math.atan2(ev0[2], max(1e-6, ev_h))))
            e_yaw = float(math.degrees(math.atan2(ev0[1], ev0[0])))
            e_arc = simulate_launcher_arc_2d(
                v0_mps=ev_spd,
                pitch_deg=e_pitch,
                z0_m=float(ep0[2]),
                drag_k=dk,
                target_hit_z_m=target_hit_z_m,
            )
            if e_arc["x_hit_m"] is not None and e_arc["t_hit_s"] is not None and hit_xyz_w is not None:
                e_dir = np.array([math.cos(math.radians(e_yaw)), math.sin(math.radians(e_yaw))], dtype=np.float64)
                e_hit_xy = ep0[:2] + float(e_arc["x_hit_m"]) * e_dir
                full_hit_xy = np.asarray(hit_xyz_w[:2], dtype=np.float64)
                err_xy_mm = float(np.linalg.norm(e_hit_xy - full_hit_xy) * 1000.0)
                # Adjust for any muzzle back-time so both times are relative to t_clean[0]
                t_full_obs = float(arc["t_hit_s"]) - t_back_s
                dt_ms = (float(e_arc["t_hit_s"]) - t_full_obs) * 1000.0
                early_lock = {
                    "frames": int(np.sum(early_mask)),
                    "err_xy_mm": round(err_xy_mm, 1),
                    "dt_err_ms": round(dt_ms, 1),
                    "lead_remaining_s": round(max(0.0, float(e_arc["t_hit_s"]) - 0.18), 3),
                }
        except Exception:
            early_lock = None

    z_safe_limit = ceiling_m - ceiling_margin_m
    z_max_pred = float(arc["z_max_m"])
    ceiling_status = "OK"
    if flags["ceiling_hit_suspected"] or z_max_pred >= ceiling_m - 0.05:
        ceiling_status = "CEILING_HIT"
    elif z_max_pred > z_safe_limit:
        ceiling_status = "TOO_HIGH_RISK"

    return {
        "shot_id": int(shot_id),
        "samples_used": int(len(t_clean)),
        "duration_s": float(fit["duration_s"]),
        "track_coverage_pct": round(track_coverage_pct, 1),
        "max_dropout_ms": round(max_dropout_ms, 1),
        "fit_rmse_mm": float(fit["rmse_mm"]),
        "fit_max_err_mm": float(fit["max_err_mm"]),
        "drag_k": float(fit["drag_k"]),
        "v_terminal_mps": float(fit["v_terminal_m_s"]),
        "p0_obs_m": [round(float(x), 3) for x in p0_obs],
        "p0_ref_m": [round(float(x), 3) for x in p0_ref],
        "muzzle_extrapolated": bool(muzzle_extrapolated),
        "muzzle_back_time_ms": round(t_back_s * 1000.0, 1),
        "v0_speed_mps": round(v0_speed, 3),
        "pitch_meas_deg": round(pitch_deg, 2),
        "yaw_meas_deg": round(yaw_deg, 2),
        "obs_z_max_m": float(flags["obs_z_max_m"]),
        "pred_z_max_m": round(z_max_pred, 3),
        "ceiling_clearance_m": round(ceiling_m - z_max_pred, 3),
        "ceiling_status": ceiling_status,
        "ceiling_hit_suspected": bool(flags["ceiling_hit_suspected"]),
        "floor_bounce_trimmed": bool(flags["floor_bounce_trimmed"]),
        "t_hit_s": arc["t_hit_s"],
        "x_hit_m": arc["x_hit_m"],
        "hit_xyz_w": hit_xyz_w,
        "robot_stand_dist_m": arc["robot_stand_dist_m"],
        "speed_hit_mps": arc["speed_hit_mps"],
        "descent_angle_deg": arc["descent_angle_deg"],
        "z_at_net_m": z_at_net_m,
        "net_clearance_m": net_clearance_m,
        "early_lock_0p18s": early_lock,
    }


def evaluate_manual_feed_shot(
    shot_res: dict[str, Any],
    *,
    go2_xy_w: tuple[float, float],
    go2_yaw_deg: float,
    fov_z_max_m: float = 2.25,
    min_flight_time_s: float = DEFAULT_JUMP_MIN_FLIGHT_S,
    strike_x_range: tuple[float, float] = (0.12, 0.54),
    strike_y_range: tuple[float, float] = (-0.24, 0.24),
    sweet_x_m: float = ROBOT_SWEETSPOT_AHEAD_M,
) -> dict[str, Any]:
    """Evaluate a manual toss / serve in Go2's `launch_origin` frame and generate coaching tips."""
    hit_w = shot_res.get("hit_xyz_w")
    go2_hit_xy: list[float] | None = None
    in_box = False
    tips: list[str] = []

    if hit_w is not None:
        dx_w = float(hit_w[0]) - float(go2_xy_w[0])
        dy_w = float(hit_w[1]) - float(go2_xy_w[1])
        yaw = math.radians(float(go2_yaw_deg))
        c, s = math.cos(yaw), math.sin(yaw)
        # Rotate world delta into Go2 launch_origin frame (+X forward toward feeder/net, +Y left)
        x_rob = c * dx_w + s * dy_w
        y_rob = -s * dx_w + c * dy_w
        go2_hit_xy = [round(x_rob, 3), round(y_rob, 3)]
        in_box = bool(
            strike_x_range[0] <= x_rob <= strike_x_range[1]
            and strike_y_range[0] <= y_rob <= strike_y_range[1]
        )
        err_x_cm = (x_rob - sweet_x_m) * 100.0  # >0 means ball landed too short (closer to feeder)
        err_y_cm = y_rob * 100.0                # >0 means ball landed to Go2's left
        if abs(err_x_cm) > 12.0:
            if err_x_cm > 0:
                tips.append(f"偏短 {err_x_cm:.0f}cm(再往前多送一点)")
            else:
                tips.append(f"偏深 {abs(err_x_cm):.0f}cm(稍微收一点力)")
        if abs(err_y_cm) > 12.0:
            if err_y_cm > 0:
                tips.append(f"偏狗左侧 {err_y_cm:.0f}cm(往狗右侧偏一点)")
            else:
                tips.append(f"偏狗右侧 {abs(err_y_cm):.0f}cm(往狗左侧偏一点)")
    else:
        tips.append("未下降穿过目标击球高度(抛高一点)")

    z_max = float(shot_res["pred_z_max_m"])
    t_hit = shot_res.get("t_hit_s")
    net_clr = shot_res.get("net_clearance_m")

    net_ok = True if net_clr is None else bool(net_clr >= 0.08)
    time_ok = bool(t_hit is not None and float(t_hit) >= min_flight_time_s)
    ceil_ok = shot_res["ceiling_status"] == "OK"
    fov_zero_blind = z_max <= fov_z_max_m

    if not net_ok and net_clr is not None:
        tips.append(f"过网余量不足({net_clr:+.2f}m，起手略抬高)")
    if not time_ok:
        tips.append(f"飞行偏短(T={t_hit}s < {min_flight_time_s:.2f}s，弧线再高一点)")
    if not ceil_ok:
        tips.append(f"接近4m顶棚(z_max={z_max:.2f}m，压低弧度)")

    smash_ready = bool(in_box and net_ok and time_ok and ceil_ok)
    if smash_ready:
        verdict = "★完美跳扣球(零盲区!)" if fov_zero_blind else "★可跳扣球(前0.18s早锁)"
        if not tips:
            tips.append("落点正中甜区，保持此手感!")
    else:
        verdict = "需微调"

    return {
        "smash_ready": smash_ready,
        "in_strike_box": in_box,
        "net_ok": net_ok,
        "time_ok": time_ok,
        "fov_zero_blind": fov_zero_blind,
        "go2_hit_xy_m": go2_hit_xy,
        "verdict_zh": verdict,
        "coaching_zh": "；".join(tips),
    }


# ---------------------------------------------------------------------------
# Fixed-v0 Ceiling-Constrained Pitch Angle Optimizer & Lookup Table
# ---------------------------------------------------------------------------

def build_pitch_sweep_table(
    *,
    v0_mps: float,
    z0_m: float,
    drag_k: float = DEFAULT_DRAG_K,
    ceiling_m: float = DEFAULT_CEILING_M,
    ceiling_margin_m: float = DEFAULT_CEILING_MARGIN_M,
    target_hit_z_m: float = DEFAULT_JUMP_HIT_Z_M,
    min_flight_time_s: float = DEFAULT_JUMP_MIN_FLIGHT_S,
    net_dist_m: float | None = None,
    net_height_m: float = 1.55,
    desired_range_m: float | None = None,
    pitch_min_deg: float = 10.0,
    pitch_max_deg: float = 70.0,
    pitch_step_deg: float = 0.5,
) -> list[dict[str, Any]]:
    """Sweep launcher pitch angles at fixed muzzle speed `v0_mps` and tag constraint status."""
    z_safe = ceiling_m - ceiling_margin_m
    rows: list[dict[str, Any]] = []
    n_pts = int(round((pitch_max_deg - pitch_min_deg) / pitch_step_deg)) + 1
    for i in range(n_pts):
        th = pitch_min_deg + i * pitch_step_deg
        arc = simulate_launcher_arc_2d(
            v0_mps=v0_mps,
            pitch_deg=th,
            z0_m=z0_m,
            drag_k=drag_k,
            target_hit_z_m=target_hit_z_m,
            net_dist_m=net_dist_m,
        )
        z_max = float(arc["z_max_m"])
        t_hit = arc["t_hit_s"]
        x_hit = arc["x_hit_m"]
        z_net = arc.get("z_at_net_m")

        ceiling_ok = z_max <= z_safe
        apex_ok = z_max >= target_hit_z_m + 0.30
        reach_ok = bool(arc["reaches_target_descending"] and t_hit is not None and x_hit is not None)
        time_ok = bool(reach_ok and t_hit >= min_flight_time_s)
        net_ok = True if net_dist_m is None else bool(z_net is not None and z_net >= net_height_m + 0.10)
        range_ok = True if desired_range_m is None else bool(reach_ok and abs(x_hit - desired_range_m) <= 0.40)

        feasible = bool(ceiling_ok and apex_ok and reach_ok and time_ok and net_ok and range_ok)

        # Compute soft quality score (higher = better) for feasible candidates
        score = -1e6
        if feasible and t_hit is not None:
            # Prefer apex comfortably around 3.20..3.50 m (below z_safe=3.65 m),
            # flight time ~0.95..1.15 s, and clean smash descent angle ~50..62 deg.
            t_bonus = min(1.25, float(t_hit)) * 3.0
            ceil_margin = z_safe - z_max  # >= 0
            ceil_bonus = -abs(ceil_margin - 0.25) * 1.2
            desc_deg = float(arc["descent_angle_deg"] or 55.0)
            desc_bonus = -abs(desc_deg - 56.0) * 0.04
            range_pen = 0.0 if desired_range_m is None else -abs(float(x_hit) - desired_range_m) * 4.0
            score = t_bonus + ceil_bonus + desc_bonus + range_pen

        arc.update(
            {
                "ceiling_clearance_m": round(ceiling_m - z_max, 3),
                "ceiling_ok": ceiling_ok,
                "time_ok": time_ok,
                "net_ok": net_ok,
                "range_ok": range_ok,
                "feasible": feasible,
                "score": round(float(score), 4),
            }
        )
        rows.append(arc)
    return rows


def solve_recommended_launcher_angle(
    *,
    v0_mps: float,
    z0_m: float,
    drag_k: float,
    theta_meas_deg: float | None = None,
    ceiling_m: float = DEFAULT_CEILING_M,
    ceiling_margin_m: float = DEFAULT_CEILING_MARGIN_M,
    target_hit_z_m: float = DEFAULT_JUMP_HIT_Z_M,
    min_flight_time_s: float = DEFAULT_JUMP_MIN_FLIGHT_S,
    net_dist_m: float | None = None,
    net_height_m: float = 1.55,
    desired_range_m: float | None = None,
) -> dict[str, Any]:
    """Solve optimal pitch angle `theta_opt` and adjustment `delta_theta = theta_opt - theta_meas`."""
    sweep = build_pitch_sweep_table(
        v0_mps=v0_mps,
        z0_m=z0_m,
        drag_k=drag_k,
        ceiling_m=ceiling_m,
        ceiling_margin_m=ceiling_margin_m,
        target_hit_z_m=target_hit_z_m,
        min_flight_time_s=min_flight_time_s,
        net_dist_m=net_dist_m,
        net_height_m=net_height_m,
        desired_range_m=desired_range_m,
    )
    feasible_rows = [r for r in sweep if r["feasible"]]

    if feasible_rows:
        best = max(feasible_rows, key=lambda r: r["score"])
        pitch_min_ok = float(min(r["pitch_deg"] for r in feasible_rows))
        pitch_max_ok = float(max(r["pitch_deg"] for r in feasible_rows))
        status = "FEASIBLE"
        advisory_zh = "在 4m 限高与起跳时间约束内找到最优发球仰角！"
    else:
        # Fallback: pick best ceiling-safe candidate maximizing flight time (or closest to desired range)
        safe_rows = [r for r in sweep if r["ceiling_ok"] and r["reaches_target_descending"]]
        if safe_rows:
            if desired_range_m is not None:
                best = min(safe_rows, key=lambda r: abs(float(r["x_hit_m"]) - desired_range_m))
            else:
                best = max(safe_rows, key=lambda r: float(r["t_hit_s"] or 0.0))
            status = "TIGHT_CONSTRAINTS_FALLBACK"
            t_best = float(best["t_hit_s"] or 0.0)
            if t_best < min_flight_time_s:
                advisory_zh = (
                    f"当前初速 v0={v0_mps:.2f} m/s 在限高 {ceiling_m - ceiling_margin_m:.2f}m 内"
                    f"最长飞行仅 {t_best:.2f}s (< {min_flight_time_s:.2f}s 起跳门限)；"
                    f"建议先按折中仰角测试站立击球 (Stage 11, 需 0.55s) 或垫高发球机 +0.25~0.40m！"
                )
            else:
                advisory_zh = (
                    "固定距离或球网高度与 4m 限高存在冲突，已给出满足限高前提下最接近目标的折中仰角，"
                    "建议微调发球机与狗的水平站距！"
                )
        else:
            best = min(sweep, key=lambda r: abs(float(r["z_max_m"]) - (ceiling_m - ceiling_margin_m)))
            status = "INFEASIBLE"
            advisory_zh = (
                f"当前初速 v0={v0_mps:.2f} m/s 与起点高度 z0={z0_m:.2f}m 无法在 4m 限高内干净到达 "
                f"z_hit={target_hit_z_m:.2f}m，请检查发球机位置或标定数据。"
            )
        pitch_min_ok = None
        pitch_max_ok = None

    theta_opt = float(best["pitch_deg"])
    delta_deg = None if theta_meas_deg is None else round(theta_opt - float(theta_meas_deg), 2)
    if delta_deg is None:
        action_zh = f"将发球机仰角设定至 {theta_opt:.1f}°"
    elif abs(delta_deg) <= 1.0:
        action_zh = f"当前仰角 ({theta_meas_deg:.1f}°) 已处于最优窗口，保持不动即可 (微调 {delta_deg:+.1f}°)"
    elif delta_deg > 0:
        action_zh = f"将发球机仰角【调高 +{delta_deg:.1f}°】（{theta_meas_deg:.1f}° -> {theta_opt:.1f}°）"
    else:
        action_zh = f"将发球机仰角【调低 {delta_deg:.1f}°】（{theta_meas_deg:.1f}° -> {theta_opt:.1f}°）"

    return {
        "status": status,
        "advisory_zh": advisory_zh,
        "action_zh": action_zh,
        "target_hit_z_m": round(float(target_hit_z_m), 3),
        "min_flight_time_s": round(float(min_flight_time_s), 3),
        "ceiling_m": round(float(ceiling_m), 2),
        "ceiling_safe_limit_m": round(float(ceiling_m - ceiling_margin_m), 2),
        "theta_meas_deg": None if theta_meas_deg is None else round(float(theta_meas_deg), 2),
        "theta_opt_deg": round(theta_opt, 2),
        "delta_theta_deg": delta_deg,
        "feasible_pitch_window_deg": (
            [round(pitch_min_ok, 1), round(pitch_max_ok, 1)]
            if pitch_min_ok is not None and pitch_max_ok is not None
            else None
        ),
        "recommended_trajectory": best,
        "sweep_2p5deg": [r for r in sweep if abs((r["pitch_deg"] * 2.0) % 5.0) < 1e-6],
    }


def aggregate_launcher_calibration(
    shot_results: list[dict[str, Any]],
    *,
    ceiling_m: float = DEFAULT_CEILING_M,
    ceiling_margin_m: float = DEFAULT_CEILING_MARGIN_M,
    target_hit_z_m: float = DEFAULT_JUMP_HIT_Z_M,
    min_flight_time_s: float = DEFAULT_JUMP_MIN_FLIGHT_S,
    net_dist_m: float | None = None,
    net_height_m: float = 1.55,
    desired_range_m: float | None = None,
) -> dict[str, Any]:
    """Aggregate multi-shot launcher fits, repeatability stats, and angle recommendations."""
    if not shot_results:
        raise ValueError("No valid shuttlecock shots to aggregate")

    # Prefer well-fitted shots (`rmse_mm <= 45 mm`) when computing launcher medians
    good = [s for s in shot_results if s["fit_rmse_mm"] <= 45.0]
    pool = good if good else shot_results

    v0_med = float(np.median([s["v0_speed_mps"] for s in pool]))
    v0_std = float(np.std([s["v0_speed_mps"] for s in pool]))
    pitch_med = float(np.median([s["pitch_meas_deg"] for s in pool]))
    pitch_std = float(np.std([s["pitch_meas_deg"] for s in pool]))
    yaw_med = float(np.median([s["yaw_meas_deg"] for s in pool]))
    yaw_std = float(np.std([s["yaw_meas_deg"] for s in pool]))
    dk_med = float(np.median([s["drag_k"] for s in pool]))
    vterm_med = math.sqrt(GRAVITY_MPS2 / max(1e-6, dk_med))
    p0_med = np.median(np.asarray([s["p0_ref_m"] for s in pool], dtype=np.float64), axis=0)
    z_max_med = float(np.median([s["pred_z_max_m"] for s in pool]))
    rmse_med = float(np.median([s["fit_rmse_mm"] for s in pool]))

    hit_pts = np.asarray([s["hit_xyz_w"] for s in pool if s["hit_xyz_w"] is not None], dtype=np.float64)
    if len(hit_pts) >= 2:
        hit_std_xy_mm = float(np.linalg.norm(np.std(hit_pts[:, :2], axis=0)) * 1000.0)
        hit_mean_xyz = [round(float(x), 3) for x in np.mean(hit_pts, axis=0)]
    elif len(hit_pts) == 1:
        hit_std_xy_mm = 0.0
        hit_mean_xyz = [round(float(x), 3) for x in hit_pts[0]]
    else:
        hit_std_xy_mm = None
        hit_mean_xyz = None

    jump_rec = solve_recommended_launcher_angle(
        v0_mps=v0_med,
        z0_m=float(p0_med[2]),
        drag_k=dk_med,
        theta_meas_deg=pitch_med,
        ceiling_m=ceiling_m,
        ceiling_margin_m=ceiling_margin_m,
        target_hit_z_m=target_hit_z_m,
        min_flight_time_s=min_flight_time_s,
        net_dist_m=net_dist_m,
        net_height_m=net_height_m,
        desired_range_m=desired_range_m,
    )
    stand_rec = solve_recommended_launcher_angle(
        v0_mps=v0_med,
        z0_m=float(p0_med[2]),
        drag_k=dk_med,
        theta_meas_deg=pitch_med,
        ceiling_m=ceiling_m,
        ceiling_margin_m=ceiling_margin_m,
        target_hit_z_m=DEFAULT_STAND_HIT_Z_M,
        min_flight_time_s=DEFAULT_STAND_MIN_FLIGHT_S,
        net_dist_m=net_dist_m,
        net_height_m=net_height_m,
        desired_range_m=desired_range_m,
    )

    # Also compute exact 3D world floor standing spot for Go2 along the launcher's actual yaw axis
    e_horiz = np.array([math.cos(math.radians(yaw_med)), math.sin(math.radians(yaw_med))], dtype=np.float64)
    rec_traj = jump_rec["recommended_trajectory"]
    robot_spot_xy_w = None
    hit_spot_xy_w = None
    if rec_traj.get("x_hit_m") is not None:
        hit_xy = p0_med[:2] + float(rec_traj["x_hit_m"]) * e_horiz
        rob_xy = p0_med[:2] + float(rec_traj["robot_stand_dist_m"]) * e_horiz
        hit_spot_xy_w = [round(float(hit_xy[0]), 3), round(float(hit_xy[1]), 3)]
        robot_spot_xy_w = [round(float(rob_xy[0]), 3), round(float(rob_xy[1]), 3)]

    return {
        "schema": "quadsmash-launcher-angle-calib-v1",
        "timestamp": time.strftime("%Y%m%d_%H%M%S"),
        "shots_total": len(shot_results),
        "shots_used_in_median": len(pool),
        "ceiling_hits_count": sum(1 for s in shot_results if s["ceiling_hit_suspected"]),
        "measured_launcher_profile": {
            "p0_ref_m": [round(float(x), 3) for x in p0_med],
            "v0_speed_mps_median": round(v0_med, 3),
            "v0_speed_mps_std": round(v0_std, 3),
            "pitch_meas_deg_median": round(pitch_med, 2),
            "pitch_meas_deg_std": round(pitch_std, 2),
            "yaw_meas_deg_median": round(yaw_med, 2),
            "yaw_meas_deg_std": round(yaw_std, 2),
            "drag_k_median": round(dk_med, 5),
            "v_terminal_mps_median": round(vterm_med, 3),
            "pred_z_max_m_median": round(z_max_med, 3),
            "fit_rmse_mm_median": round(rmse_med, 2),
            "current_hit_mean_xyz_w": hit_mean_xyz,
            "current_hit_spread_xy_mm": None if hit_std_xy_mm is None else round(hit_std_xy_mm, 1),
        },
        "primary_recommendation_jump_smash": jump_rec,
        "secondary_recommendation_standing_hit": stand_rec,
        "recommended_world_xy_m": {
            "expected_hit_xy_w": hit_spot_xy_w,
            "go2_stand_xy_w": robot_spot_xy_w,
            "go2_facing_yaw_deg": round(((yaw_med + 180.0 + 180.0) % 360.0) - 180.0, 1),
        },
        "shots": shot_results,
    }


# ---------------------------------------------------------------------------
# Pretty console reporting
# ---------------------------------------------------------------------------

def format_pitch_sweep_table(rows: list[dict[str, Any]], *, theta_opt: float | None = None, theta_meas: float | None = None) -> str:
    lines = [
        " Pitch |  z_max | CeilClr | T_hit | x_hit | Go2站距 | 落速  | 俯冲角 | 判定",
        "-------+--------+---------+-------+-------+---------+-------+--------+------------------",
    ]
    for r in rows:
        th = float(r["pitch_deg"])
        t_s = f"{r['t_hit_s']:5.2f}s" if r["t_hit_s"] is not None else "  N/A "
        x_s = f"{r['x_hit_m']:5.2f}m" if r["x_hit_m"] is not None else "  N/A "
        d_s = f"{r['robot_stand_dist_m']:6.2f}m" if r["robot_stand_dist_m"] is not None else "   N/A "
        v_s = f"{r['speed_hit_mps']:5.2f}" if r["speed_hit_mps"] is not None else "  N/A"
        a_s = f"{r['descent_angle_deg']:5.1f}°" if r["descent_angle_deg"] is not None else "   N/A"
        tags = []
        if r["feasible"]:
            tags.append("PASS")
        else:
            if not r["ceiling_ok"]:
                tags.append("超顶!")
            if not r["time_ok"]:
                tags.append("时间短")
            if not r["net_ok"]:
                tags.append("触网")
            if not r["range_ok"]:
                tags.append("距偏")
        if theta_opt is not None and abs(th - theta_opt) <= 1.25:
            tags.append("★推荐")
        if theta_meas is not None and abs(th - theta_meas) <= 1.25:
            tags.append("←当前")
        lines.append(
            f"{th:5.1f}° | {r['z_max_m']:5.2f}m | {r['ceiling_clearance_m']:+6.2f}m | "
            f"{t_s} | {x_s} | {d_s} | {v_s} | {a_s} | {' '.join(tags)}"
        )
    return "\n".join(lines)


def print_calibration_report(report: dict[str, Any]) -> None:
    prof = report["measured_launcher_profile"]
    rec = report["primary_recommendation_jump_smash"]
    rec_t = rec["recommended_trajectory"]
    stand = report["secondary_recommendation_standing_hit"]
    stand_t = stand["recommended_trajectory"]
    wxy = report["recommended_world_xy_m"]

    print("\n" + "=" * 84)
    print("  FZMotion 发球机角度标定 & 4m 限高击球评估报告 (quadsmash-launcher-angle-calib-v1)")
    print("=" * 84)
    print(f"有效采样球数 : {report['shots_used_in_median']} / {report['shots_total']}  "
          f"(触发顶棚告警球数: {report['ceiling_hits_count']})")
    print(f"实测出球初速 : v0 = {prof['v0_speed_mps_median']:.2f} ± {prof['v0_speed_mps_std']:.2f} m/s  "
          f"(参考起点 z0 = {prof['p0_ref_m'][2]:.2f} m)")
    print(f"实测气动阻力 : drag_k = {prof['drag_k_median']:.4f} m^-1  "
          f"(终端速度 v_term = {prof['v_terminal_mps_median']:.2f} m/s, 拟合 RMSE = {prof['fit_rmse_mm_median']:.1f} mm)")
    print(f"当前发球角度 : 仰角 = {prof['pitch_meas_deg_median']:.1f}° ± {prof['pitch_meas_deg_std']:.1f}°  |  "
          f"方位角 = {prof['yaw_meas_deg_median']:.1f}° ± {prof['yaw_meas_deg_std']:.1f}°")
    print(f"当前轨迹最高 : z_max = {prof['pred_z_max_m_median']:.2f} m  "
          f"(4.00 m 场地安全线 <= {rec['ceiling_safe_limit_m']:.2f} m)")
    if prof["current_hit_spread_xy_mm"] is not None:
        print(f"落点重复精度 : 在 z={rec['target_hit_z_m']:.2f}m 处 XY 散布标准差 = {prof['current_hit_spread_xy_mm']:.1f} mm "
              f"({'优秀' if prof['current_hit_spread_xy_mm'] <= 120 else '偏散，检查发球机固定'})")

    print("-" * 84)
    print(f"【核心调角建议 · 跳扣目标 z_hit={rec['target_hit_z_m']:.2f} m ({rec['status']})】")
    print(f"  >>> {rec['action_zh']}")
    print(f"  说明: {rec['advisory_zh']}")
    if rec["feasible_pitch_window_deg"] is not None:
        w0, w1 = rec["feasible_pitch_window_deg"]
        print(f"  安全仰角可行窗口: [{w0:.1f}°, {w1:.1f}°]  (均满足 z_max <= {rec['ceiling_safe_limit_m']:.2f}m 且 T_hit >= {rec['min_flight_time_s']:.2f}s)")
    if rec_t.get("x_hit_m") is not None:
        print(
            f"  调角后预测: z_max = {rec_t['z_max_m']:.2f} m (距顶 {rec_t['ceiling_clearance_m']:+.2f} m) | "
            f"飞行 T = {rec_t['t_hit_s']:.2f} s | 水平击球距 = {rec_t['x_hit_m']:.2f} m | "
            f"落速 = {rec_t['speed_hit_mps']:.2f} m/s (俯冲 {rec_t['descent_angle_deg']:.1f}°)"
        )
        print(
            f"  ★ Go2 站位建议: 站在发球机口前方 {rec_t['robot_stand_dist_m']:.2f} m 处 "
            f"(甜区位于机身前 +0.30 m，刚好接住 {rec_t['x_hit_m']:.2f} m 处 z={rec['target_hit_z_m']:.2f} m 下落球)"
        )
        if wxy["go2_stand_xy_w"] is not None:
            print(
                f"  ★ 动捕世界系参考站位 (Z-up): Go2 脚下 XY = ({wxy['go2_stand_xy_w'][0]:+.2f}, {wxy['go2_stand_xy_w'][1]:+.2f}) m, "
                f"朝向 Yaw ≈ {wxy['go2_facing_yaw_deg']:+.1f}°"
            )

    print("-" * 84)
    print(f"【对照 · 站立击球 Stage 11 (z_hit={stand['target_hit_z_m']:.2f} m, 需 T >= {stand['min_flight_time_s']:.2f} s)】")
    print(f"  >>> {stand['action_zh']}  ({stand['status']})")
    if stand_t.get("x_hit_m") is not None:
        print(
            f"  预测: z_max = {stand_t['z_max_m']:.2f} m | T = {stand_t['t_hit_s']:.2f} s | "
            f"Go2 站距 = {stand_t['robot_stand_dist_m']:.2f} m"
        )

    print("-" * 84)
    print(f"固定初速 v0={prof['v0_speed_mps_median']:.2f} m/s 仰角速查表 (z0={prof['p0_ref_m'][2]:.2f}m, z_hit={rec['target_hit_z_m']:.2f}m):")
    print(
        format_pitch_sweep_table(
            rec["sweep_2p5deg"],
            theta_opt=rec["theta_opt_deg"],
            theta_meas=prof["pitch_meas_deg_median"],
        )
    )
    print("=" * 84)
    print(f"实机接球参数提示: 后续运行 real_robot_test_runner.py 可使用 --drag-vterm {prof['v_terminal_mps_median']:.2f}")
    print("=" * 84 + "\n")


# ---------------------------------------------------------------------------
# CLI entrypoints
# ---------------------------------------------------------------------------

def _add_common_physics_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ceiling-m", type=float, default=DEFAULT_CEILING_M, help="Arena ceiling height in meters (default 4.0)")
    parser.add_argument("--ceiling-margin-m", type=float, default=DEFAULT_CEILING_MARGIN_M, help="Safety margin below ceiling (default 0.35 -> z_max <= 3.65m)")
    parser.add_argument("--target-hit-z", type=float, default=DEFAULT_JUMP_HIT_Z_M, help="Target descending strike height in meters (1.24 for jump-smash, 1.05 for standing)")
    parser.add_argument("--min-flight-time", type=float, default=DEFAULT_JUMP_MIN_FLIGHT_S, help="Minimum flight time (s) needed for mocap lock + jump lead (default 0.78)")
    parser.add_argument("--muzzle-height-m", type=float, default=None, help="Optional tape-measured launcher barrel exit height above floor (m) for backward muzzle extrapolation")
    parser.add_argument("--fixed-drag-k", type=float, default=None, help="Optional fixed drag_k (m^-1); if omitted, fits real drag_k from each shot")
    parser.add_argument("--net-dist-m", type=float, default=None, help="Optional horizontal distance from launcher to net (m)")
    parser.add_argument("--net-height-m", type=float, default=1.55, help="Net height (m) when --net-dist-m is set (default 1.55)")
    parser.add_argument("--net-mask-json", type=Path, default=None, help="Optional calibrated net JSON from `calibrate-net` (masks net markers & computes 3D net clearance)")
    parser.add_argument("--desired-range-m", type=float, default=None, help="Optional desired horizontal launcher-to-strike distance (m)")
    parser.add_argument(
        "--calib-json",
        type=Path,
        default=DEFAULT_WHOLEBODY_CALIB_JSON,
        help="Optional FZMotion whole-body calib JSON providing known static background mask",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save full JSON calibration report")


def cmd_analyze_jsonl(args: argparse.Namespace) -> int:
    static_mask = load_static_mask_points(args.calib_json)
    net_calib = load_net_calib(args.net_mask_json)
    all_shot_results: list[dict[str, Any]] = []
    shot_counter = 0

    for path in args.inputs:
        records: list[dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    records.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
        raw_shots = extract_shuttle_shots_from_records(
            records,
            static_mask_pts=static_mask,
            net_calib=net_calib,
            ceiling_m=args.ceiling_m,
        )
        print(f"[analyze-jsonl] {path}: {len(records)} 帧 -> 检测到 {len(raw_shots)} 个有效飞行球")
        for rs in raw_shots:
            shot_counter += 1
            res = analyze_launcher_shot(
                rs["t_s"],
                rs["p_m"],
                shot_id=shot_counter,
                ceiling_m=args.ceiling_m,
                ceiling_margin_m=args.ceiling_margin_m,
                target_hit_z_m=args.target_hit_z,
                muzzle_height_m=args.muzzle_height_m,
                fixed_drag_k=args.fixed_drag_k,
                net_dist_m=args.net_dist_m,
                net_calib=net_calib,
            )
            all_shot_results.append(res)
            net_str = "" if res["net_clearance_m"] is None else f", net_clr={res['net_clearance_m']:+.2f}m"
            print(
                f"  Shot #{shot_counter:02d}: pitch={res['pitch_meas_deg']:5.1f}°, "
                f"v0={res['v0_speed_mps']:5.2f} m/s, z_max={res['pred_z_max_m']:.2f}m "
                f"(obs {res['obs_z_max_m']:.2f}m) [{res['ceiling_status']}], T_hit={res['t_hit_s']}s, "
                f"x_hit={res['x_hit_m']}m, v_term={res['v_terminal_mps']:.2f}, "
                f"cov={res['track_coverage_pct']:.0f}%, max_drop={res['max_dropout_ms']:.0f}ms, "
                f"rmse={res['fit_rmse_mm']:.1f}mm{net_str}"
            )

    if not all_shot_results:
        print("[ERROR] 未检测到有效飞行的羽毛球轨迹，请检查反光贴条、FZMotion 流或地面阈值。", file=sys.stderr)
        return 2

    report = aggregate_launcher_calibration(
        all_shot_results,
        ceiling_m=args.ceiling_m,
        ceiling_margin_m=args.ceiling_margin_m,
        target_hit_z_m=args.target_hit_z,
        min_flight_time_s=args.min_flight_time,
        net_dist_m=args.net_dist_m,
        net_height_m=args.net_height_m,
        desired_range_m=args.desired_range_m,
    )
    print_calibration_report(report)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[saved] JSON 报告已写入: {args.out_json}")
    return 0


def cmd_live_stdin(args: argparse.Namespace) -> int:
    static_mask = load_static_mask_points(args.calib_json)
    net_calib = load_net_calib(args.net_mask_json)
    detector = OnlineShuttleShotDetector(
        static_mask_pts=static_mask,
        ceiling_m=args.ceiling_m,
        **_net_calib_mask_args(net_calib),
    )
    shot_results: list[dict[str, Any]] = []
    save_fh = None
    if args.save_jsonl is not None:
        args.save_jsonl.parent.mkdir(parents=True, exist_ok=True)
        save_fh = args.save_jsonl.open("w", encoding="utf-8")

    print(
        f"[live-stdin] 监听 FZMotion 120 Hz JSONL 流... 目标采集 {args.shots} 球 "
        f"(限高 {args.ceiling_m:.2f}m, 安全上限 {args.ceiling_m - args.ceiling_margin_m:.2f}m, "
        f"目标击球高 {args.target_hit_z:.2f}m"
        f"{', 已载入球网掩码' if net_calib else ''})。请静置 1 秒完成背景学习后开始发球 (Ctrl+C 可提前汇总)!",
        flush=True,
    )
    frame_idx = 0
    try:
        for line in sys.stdin:
            s = line.strip()
            if not s:
                continue
            if save_fh is not None:
                save_fh.write(s + "\n")
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            t_s, pts = parse_fzm_jsonl_record(rec, frame_idx_fallback=frame_idx)
            frame_idx += 1
            done = detector.feed_frame(t_s, pts)
            if done is not None:
                sid = len(shot_results) + 1
                try:
                    res = analyze_launcher_shot(
                        done["t_s"],
                        done["p_m"],
                        shot_id=sid,
                        ceiling_m=args.ceiling_m,
                        ceiling_margin_m=args.ceiling_margin_m,
                        target_hit_z_m=args.target_hit_z,
                        muzzle_height_m=args.muzzle_height_m,
                        fixed_drag_k=args.fixed_drag_k,
                        net_dist_m=args.net_dist_m,
                        net_calib=net_calib,
                    )
                    shot_results.append(res)
                    net_str = "" if res["net_clearance_m"] is None else f" | 过网={res['net_clearance_m']:+.2f}m"
                    print(
                        f"  [Shot #{sid:02d}/{args.shots}] 仰角={res['pitch_meas_deg']:5.1f}° | "
                        f"v0={res['v0_speed_mps']:5.2f} m/s | 最高={res['pred_z_max_m']:.2f}m"
                        f"(实测{res['obs_z_max_m']:.2f}m) [{res['ceiling_status']}] | "
                        f"T_hit={res['t_hit_s']}s | cov={res['track_coverage_pct']:.0f}% "
                        f"drop={res['max_dropout_ms']:.0f}ms | rmse={res['fit_rmse_mm']:.1f}mm{net_str}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  [warn] 跳过异常球轨: {exc}", flush=True)
                if len(shot_results) >= args.shots:
                    break
    except KeyboardInterrupt:
        print("\n[live-stdin] 收到 Ctrl+C，正在汇总已采集球轨...", flush=True)
    finally:
        tail = detector.flush()
        if tail is not None and len(shot_results) < args.shots:
            try:
                sid = len(shot_results) + 1
                shot_results.append(
                    analyze_launcher_shot(
                        tail["t_s"],
                        tail["p_m"],
                        shot_id=sid,
                        ceiling_m=args.ceiling_m,
                        ceiling_margin_m=args.ceiling_margin_m,
                        target_hit_z_m=args.target_hit_z,
                        muzzle_height_m=args.muzzle_height_m,
                        fixed_drag_k=args.fixed_drag_k,
                        net_dist_m=args.net_dist_m,
                        net_calib=net_calib,
                    )
                )
            except Exception:
                pass
        if save_fh is not None:
            save_fh.close()

    if not shot_results:
        print("[ERROR] 未采集到有效发球轨迹。", file=sys.stderr)
        return 2

    report = aggregate_launcher_calibration(
        shot_results,
        ceiling_m=args.ceiling_m,
        ceiling_margin_m=args.ceiling_margin_m,
        target_hit_z_m=args.target_hit_z,
        min_flight_time_s=args.min_flight_time,
        net_dist_m=args.net_dist_m,
        net_height_m=args.net_height_m,
        desired_range_m=args.desired_range_m,
    )
    print_calibration_report(report)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[saved] JSON 报告已写入: {args.out_json}")
    return 0


def cmd_calibrate_net(args: argparse.Namespace) -> int:
    static_bg = load_static_mask_points(args.calib_json)
    records: list[dict[str, Any]] = []
    if args.inputs:
        for path in args.inputs:
            with Path(path).open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        records.append(json.loads(s))
                    except json.JSONDecodeError:
                        continue
    else:
        max_frames = max(60, int(round(float(args.seconds) * 120.0)))
        print(
            f"[calibrate-net] 正在从 stdin 采集 {args.seconds:.1f}s ({max_frames} 帧) 静止球网反光球 "
            f"(高度带 z=[{args.z_min:.2f}, {args.z_max:.2f}] m，请确保场地无狗无飞球)...",
            flush=True,
        )
        for line in sys.stdin:
            s = line.strip()
            if not s:
                continue
            try:
                records.append(json.loads(s))
            except json.JSONDecodeError:
                continue
            if len(records) >= max_frames:
                break

    net_calib = calibrate_net_from_records(
        records,
        static_bg_pts=static_bg,
        z_min_m=float(args.z_min),
        z_max_m=float(args.z_max),
        mask_radius_m=float(args.mask_radius_m),
    )
    print("\n" + "=" * 78)
    print("  FZMotion 球网反光球标定与防晃动掩码报告 (quadsmash-net-calib-v1)")
    print("=" * 78)
    print(f"识别网球数   : {net_calib['num_net_markers']} 颗 (分析 {net_calib['frames_analyzed']} 帧)")
    print(f"实测球网高度 : z_net = {net_calib['net_height_m']:.3f} m  |  跨度宽度 = {net_calib['net_width_m']:.2f} m")
    print(f"网面中心 XY  : ({net_calib['net_mid_zup_m'][0]:+.3f}, {net_calib['net_mid_zup_m'][1]:+.3f}) m  "
          f"| 静态抖动中位 = {net_calib['marker_jitter_mm_median']:.2f} mm")
    print(f"网球最小间距 : {net_calib['min_pairwise_spacing_m']} m  "
          f"({'安全: 不会与Go2/PiPER 15球拓扑冲突' if net_calib['robot_topology_safe'] else '警告: 网球间距 < 0.35m，建议拉大网球间距!'})")
    print(f"防晃屏蔽半径 : {net_calib['mask_radius_m']:.2f} m (后续 track-stdin & calibrator 自动屏蔽)")
    print("=" * 78 + "\n")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(net_calib, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[saved] 球网掩码已写入: {args.out_json}")
    return 0


def cmd_manual_coach(args: argparse.Namespace) -> int:
    if args.go2_xy is not None:
        parts = [float(x.strip()) for x in str(args.go2_xy).split(",")]
        if len(parts) != 2:
            raise ValueError(f"--go2-xy must be 'x,y', got {args.go2_xy!r}")
        go2_xy = (parts[0], parts[1])
    else:
        go2_xy = (float(args.go2_x), float(args.go2_y))
    static_mask = load_static_mask_points(args.calib_json)
    net_calib = load_net_calib(args.net_mask_json)
    shot_rows: list[dict[str, Any]] = []

    def _handle_raw_shot(rs: dict[str, Any], sid: int) -> None:
        res = analyze_launcher_shot(
            rs["t_s"],
            rs["p_m"],
            shot_id=sid,
            ceiling_m=args.ceiling_m,
            ceiling_margin_m=args.ceiling_margin_m,
            target_hit_z_m=args.target_hit_z,
            fixed_drag_k=args.fixed_drag_k,
            net_dist_m=args.net_dist_m,
            net_calib=net_calib,
        )
        coach = evaluate_manual_feed_shot(
            res,
            go2_xy_w=go2_xy,
            go2_yaw_deg=float(args.go2_yaw_deg),
            fov_z_max_m=float(args.fov_z_max),
            min_flight_time_s=float(args.min_flight_time),
        )
        res["manual_coach"] = coach
        shot_rows.append(res)
        gxy = coach["go2_hit_xy_m"]
        gxy_str = f"({gxy[0]:+.2f},{gxy[1]:+.2f})m" if gxy is not None else "N/A"
        net_str = "" if res["net_clearance_m"] is None else f" | 过网{res['net_clearance_m']:+.2f}m"
        early = res.get("early_lock_0p18s")
        early_str = "" if not early else f" | 0.18s误差:{early['err_xy_mm']:.0f}mm/{early['dt_err_ms']:+.0f}ms"
        print(
            f"  [手抛 #{sid:02d}] {coach['verdict_zh']} | 狗前落点={gxy_str} | "
            f"z_max={res['pred_z_max_m']:.2f}m(实测{res['obs_z_max_m']:.2f}m) | T={res['t_hit_s']}s | "
            f"v_term={res['v_terminal_mps']:.2f} | cov={res['track_coverage_pct']:.0f}% "
            f"drop={res['max_dropout_ms']:.0f}ms{net_str}{early_str}\n"
            f"             -> 建议: {coach['coaching_zh']}",
            flush=True,
        )

    if args.inputs:
        for path in args.inputs:
            records = []
            with Path(path).open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if s:
                        try:
                            records.append(json.loads(s))
                        except json.JSONDecodeError:
                            pass
            for rs in extract_shuttle_shots_from_records(
                records, static_mask_pts=static_mask, net_calib=net_calib, ceiling_m=args.ceiling_m
            ):
                _handle_raw_shot(rs, len(shot_rows) + 1)
    else:
        detector = OnlineShuttleShotDetector(
            static_mask_pts=static_mask,
            ceiling_m=args.ceiling_m,
            **_net_calib_mask_args(net_calib),
        )
        save_fh = None
        if args.save_jsonl is not None:
            args.save_jsonl.parent.mkdir(parents=True, exist_ok=True)
            save_fh = args.save_jsonl.open("w", encoding="utf-8")
        print(
            f"[manual-coach] 手动发球实时教练启动! Go2预设站位 XY=({go2_xy[0]:+.2f},{go2_xy[1]:+.2f})m "
            f"Yaw={args.go2_yaw_deg:+.1f}° | 目标高 {args.target_hit_z:.2f}m | "
            f"推荐零盲区弧高 <= {args.fov_z_max:.2f}m。静置 1 秒后开始手抛/手发 (共 {args.shots} 球, Ctrl+C 结束)!",
            flush=True,
        )
        frame_idx = 0
        try:
            for line in sys.stdin:
                s = line.strip()
                if not s:
                    continue
                if save_fh is not None:
                    save_fh.write(s + "\n")
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                t_s, pts = parse_fzm_jsonl_record(rec, frame_idx_fallback=frame_idx)
                frame_idx += 1
                done = detector.feed_frame(t_s, pts)
                if done is not None:
                    try:
                        _handle_raw_shot(done, len(shot_rows) + 1)
                    except Exception as exc:
                        print(f"  [warn] 跳过异常球轨: {exc}", flush=True)
                    if len(shot_rows) >= args.shots:
                        break
        except KeyboardInterrupt:
            print("\n[manual-coach] 收到 Ctrl+C，汇总手动发球结果...", flush=True)
        finally:
            tail = detector.flush()
            if tail is not None and len(shot_rows) < args.shots:
                try:
                    _handle_raw_shot(tail, len(shot_rows) + 1)
                except Exception:
                    pass
            if save_fh is not None:
                save_fh.close()

    if not shot_rows:
        print("[ERROR] 未采集到有效手动发球轨迹。", file=sys.stderr)
        return 2

    n_ready = sum(1 for r in shot_rows if r["manual_coach"]["smash_ready"])
    n_zero_blind = sum(1 for r in shot_rows if r["manual_coach"]["fov_zero_blind"])
    vterm_med = float(np.median([r["v_terminal_mps"] for r in shot_rows]))
    cov_med = float(np.median([r["track_coverage_pct"] for r in shot_rows]))
    drop_med = float(np.median([r["max_dropout_ms"] for r in shot_rows]))
    z_obs_max = float(np.max([r["obs_z_max_m"] for r in shot_rows]))
    summary = {
        "schema": "quadsmash-manual-coach-v1",
        "timestamp": time.strftime("%Y%m%d_%H%M%S"),
        "go2_xy_w": list(go2_xy),
        "go2_yaw_deg": float(args.go2_yaw_deg),
        "shots_total": len(shot_rows),
        "smash_ready_count": n_ready,
        "smash_ready_rate_pct": round(100.0 * n_ready / len(shot_rows), 1),
        "fov_zero_blind_count": n_zero_blind,
        "v_terminal_mps_median": round(vterm_med, 3),
        "track_coverage_pct_median": round(cov_med, 1),
        "max_dropout_ms_median": round(drop_med, 1),
        "obs_z_max_peak_m": round(z_obs_max, 3),
        "shots": shot_rows,
    }
    print("\n" + "=" * 78)
    print(f"  手动发球 & 新反光球动捕体检汇总 ({n_ready}/{len(shot_rows)} 球可直接给 Go2 跳扣!)")
    print("=" * 78)
    print(f"新球动捕质量 : 覆盖率中位 = {cov_med:.1f}% | 最大丢帧中位 = {drop_med:.0f} ms | 实测最高可见 z = {z_obs_max:.2f} m")
    print(f"新球气动参数 : 终端速度中位 v_term = {vterm_med:.2f} m/s  (实机拦截参数: --drag-vterm {vterm_med:.2f})")
    print(f"零盲区比例   : {n_zero_blind}/{len(shot_rows)} 球全程压在视场 <= {args.fov_z_max:.2f}m 内")
    print("=" * 78 + "\n")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[saved] 手动发球报告已写入: {args.out_json}")
    return 0


def cmd_angle_table(args: argparse.Namespace) -> int:
    dk = args.drag_k
    if args.v_term is not None:
        dk = GRAVITY_MPS2 / (float(args.v_term) ** 2)
    rec = solve_recommended_launcher_angle(
        v0_mps=args.v0,
        z0_m=args.z0,
        drag_k=dk,
        theta_meas_deg=args.current_pitch,
        ceiling_m=args.ceiling_m,
        ceiling_margin_m=args.ceiling_margin_m,
        target_hit_z_m=args.target_hit_z,
        min_flight_time_s=args.min_flight_time,
        net_dist_m=args.net_dist_m,
        net_height_m=args.net_height_m,
        desired_range_m=args.desired_range_m,
    )
    print(f"\n[angle-table] v0={args.v0:.2f} m/s, z0={args.z0:.2f} m, drag_k={dk:.4f} (v_term={math.sqrt(GRAVITY_MPS2 / dk):.2f} m/s)")
    print(f">>> {rec['action_zh']}  ({rec['status']})")
    print(f"说明: {rec['advisory_zh']}")
    print(
        format_pitch_sweep_table(
            rec["sweep_2p5deg"],
            theta_opt=rec["theta_opt_deg"],
            theta_meas=args.current_pitch,
        )
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[saved] JSON 已写入: {args.out_json}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="FZMotion 120 Hz Shuttlecock Launcher Angle Calibrator (4m Ceiling Safe)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_live = sub.add_parser("live-stdin", help="Capture live FZMotion JSONL shots from stdin & prescribe angle adjustment")
    p_live.add_argument("--shots", type=int, default=5, help="Number of valid shots to collect before summary (default 5)")
    p_live.add_argument("--save-jsonl", type=Path, default=None, help="Optional path to save raw FZMotion JSONL stream")
    _add_common_physics_args(p_live)
    p_live.set_defaults(func=cmd_live_stdin)

    p_ana = sub.add_parser("analyze-jsonl", help="Analyze recorded FZMotion .jsonl shot file(s)")
    p_ana.add_argument("--inputs", type=Path, nargs="+", required=True, help="One or more FZMotion .jsonl capture files")
    _add_common_physics_args(p_ana)
    p_ana.set_defaults(func=cmd_analyze_jsonl)

    p_tab = sub.add_parser("angle-table", help="Print offline fixed-v0 pitch sweep table for a 4m ceiling")
    p_tab.add_argument("--v0", type=float, required=True, help="Muzzle launch speed (m/s)")
    p_tab.add_argument("--z0", type=float, default=1.15, help="Launcher barrel exit height above floor (m)")
    p_tab.add_argument("--drag-k", type=float, default=DEFAULT_DRAG_K, help="Quadratic drag k (m^-1, default 0.212)")
    p_tab.add_argument("--v-term", type=float, default=None, help="Optional terminal velocity (m/s), overrides --drag-k")
    p_tab.add_argument("--current-pitch", type=float, default=None, help="Optional current pitch angle (deg) to compute delta")
    _add_common_physics_args(p_tab)
    p_tab.set_defaults(func=cmd_angle_table)

    p_net = sub.add_parser("calibrate-net", help="Calibrate static reflective markers mounted on the badminton net & save sway-tolerant mask JSON")
    p_net.add_argument("--inputs", type=Path, nargs="*", default=[], help="Optional recorded idle JSONL file(s); omit to capture live from stdin")
    p_net.add_argument("--seconds", type=float, default=2.5, help="Live capture duration (s) when reading from stdin (default 2.5)")
    p_net.add_argument("--z-min", type=float, default=1.05, help="Min Z height (m) for net markers (default 1.05)")
    p_net.add_argument("--z-max", type=float, default=1.90, help="Max Z height (m) for net markers (default 1.90)")
    p_net.add_argument("--mask-radius-m", type=float, default=0.16, help="Sway-tolerant masking sphere radius around each net marker (m, default 0.16)")
    p_net.add_argument("--calib-json", type=Path, default=DEFAULT_WHOLEBODY_CALIB_JSON)
    p_net.add_argument("--out-json", type=Path, default=_REPO_ROOT / "sim2real_test" / "weights" / "net_mask_v1.json")
    p_net.set_defaults(func=cmd_calibrate_net)

    p_man = sub.add_parser("manual-coach", help="Real-time manual-feeding coach: scores each hand toss in Go2 coordinates & audits wrapped-ball tracking")
    p_man.add_argument("--inputs", type=Path, nargs="*", default=[], help="Optional recorded JSONL file(s); omit for live stdin")
    p_man.add_argument("--shots", type=int, default=10, help="Number of manual feeds to evaluate in live mode (default 10)")
    p_man.add_argument("--save-jsonl", type=Path, default=None, help="Optional path to save raw FZMotion JSONL stream")
    p_man.add_argument("--go2-x", type=float, default=-2.12, help="Go2 floor standing center X (m) in FZMotion Z-up world (default -2.12)")
    p_man.add_argument("--go2-y", type=float, default=0.13, help="Go2 floor standing center Y (m) in FZMotion Z-up world (default 0.13)")
    p_man.add_argument("--go2-xy", type=str, default=None, help="Optional shorthand '--go2-xy=-2.12,0.13' overriding --go2-x/--go2-y")
    p_man.add_argument("--go2-yaw-deg", type=float, default=3.0, help="Go2 facing yaw toward net/feeder in FZMotion Z-up world (deg, default 3.0)")
    p_man.add_argument("--fov-z-max", type=float, default=2.25, help="Camera FOV zero-blind-zone upper Z height (m, default 2.25)")
    _add_common_physics_args(p_man)
    p_man.set_defaults(func=cmd_manual_coach)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
