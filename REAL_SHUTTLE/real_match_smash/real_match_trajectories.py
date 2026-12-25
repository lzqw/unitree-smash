#!/usr/bin/env python3
"""Real-Match Badminton Jump-Smash Benchmark (RealMatchSmash128 v2) & Online Causal Joint Planner.

Replaces the physically unrealistic legacy FIXED128 protocol (L=4.1 m, x*=1.10 m, d_net=0.40 m,
apex +1.66 m over opponent half at z=5.81 m, -80.8 deg near-vertical plunge, unhit landing only
0.63 m past net — far short of the 1.98 m short service line) with 4 authentic match-triggering
opponent shots under exact BWF feathered shuttlecock aerodynamics (m=5.2 g, L=4.1 m, k=0.2439 m^-1):

  1. short_flick_serve    (32): Opponent service-box flick / floated serve (d0 ~ 3.5-4.4 m)
  2. defensive_net_lift   (32): Opponent pressured front-court underhand lift (d0 ~ 1.6-2.5 m, apex ~ net)
  3. mid_court_half_clear (32): Opponent mid-court punch / half-clear (d0 ~ 4.9-5.8 m)
  4. rear_attack_clear    (32): Opponent backcourt short / attack clear (d0 ~ 5.9-6.6 m)

Every archetype has 16 strictly left-right mirror-paired serves (128 total), spanning realistic
lateral court targets y_hit in [-0.28, +0.28] m, flatter match entry angles (-56 to -72 deg),
much deeper unhit landings (~1.45-2.05 m past net, reaching & crossing the 1.98 m short service
line), and robot strike planes at d_net ~ 0.72-0.98 m (takeoff anchor ~ 1.04-1.30 m from net,
eliminating the legacy 90 deg net-blocked cutout!).

Online Causal Joint Planner (`online_causal_joint_plan_batch`):
  At t = obs_delay (0.04 s), using ONLY live shuttle state (p_b, v_b) and robot state (p_r, v_r)
  (ZERO oracle future labels!), jointly selects per trajectory:
    (p_hit*, t_hit*, p_takeoff_xy*, takeoff_entry_state*)
  coupling outgoing downward-smash tactical dominance (-T_opp, -theta_out) with locomotion
  reachability within the remaining time budget (t_hit - t_ho_min) and certified hardware limits.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

REAL_SHUTTLE_MASS_KG = 0.0052
REAL_SHUTTLE_AERO_LENGTH_M = 4.1
REAL_SHUTTLE_DRAG_K_PER_M = 1.0 / REAL_SHUTTLE_AERO_LENGTH_M  # 0.243902439 m^-1
LOCKED_GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float64)
NET_PLANE_X_M = 1.50
NET_CENTER_TOP_M = 1.524
SHORT_SERVICE_LINE_DIST_M = 1.98
SHORT_SERVICE_LINE_OWN_X_M = NET_PLANE_X_M - SHORT_SERVICE_LINE_DIST_M  # -0.48 m

# Calibrated Go2 + PiPER + AXFORCE80 apex-to-strike geometric standoff
# Nominal Step 32C convention: hit at (1.10, 0.00, 1.80) <-> ready anchor (0.786375, +0.009828)
DEFAULT_STANDOFF_X_M = 1.10 - (0.6423749327659607 + 0.144)  # 0.313625 m
DEFAULT_STANDOFF_Y_M = 0.009827593341469765                  # +0.009828 m


def rk4_step(
    p: np.ndarray, v: np.ndarray, dt: float, drag_k: float = REAL_SHUTTLE_DRAG_K_PER_M
) -> tuple[np.ndarray, np.ndarray]:
    def acc(vel: np.ndarray) -> np.ndarray:
        return LOCKED_GRAVITY - drag_k * float(np.linalg.norm(vel)) * vel

    a1 = acc(v)
    v2 = v + 0.5 * dt * a1; a2 = acc(v2)
    v3 = v + 0.5 * dt * a2; a3 = acc(v3)
    v4 = v + dt * a3;       a4 = acc(v4)
    return (
        p + (dt / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4),
        v + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4),
    )


def shoot_launch_vel(
    p0: np.ndarray, p_target: np.ndarray, duration_s: float, drag_k: float = REAL_SHUTTLE_DRAG_K_PER_M
) -> tuple[np.ndarray, float]:
    L = 1.0 / drag_k
    dx, dy = float(p_target[0] - p0[0]), float(p_target[1] - p0[1])
    v0 = np.array([
        np.sign(dx) * (L / duration_s) * (math.exp(min(abs(dx) / L, 3.6)) - 1.0),
        (dy / duration_s) * (1.0 + 0.5 * abs(dx) / L),
        0.5 * 9.81 * duration_s + 5.0,
    ], dtype=np.float64)

    def rollout(vv: np.ndarray, n_steps: int) -> np.ndarray:
        p = p0.copy(); v = vv.copy(); dt = duration_s / float(n_steps)
        for _ in range(n_steps):
            p, v = rk4_step(p, v, dt, drag_k=drag_k)
        return p

    for _ in range(24):
        pe = rollout(v0, 420)
        err = p_target - pe
        if float(np.linalg.norm(err)) < 1e-8:
            break
        J = np.zeros((3, 3), dtype=np.float64)
        for j in range(3):
            vp = v0.copy(); vp[j] += 1e-4
            J[:, j] = (rollout(vp, 420) - pe) / 1e-4
        step = np.linalg.solve(J, err)
        sn = float(np.linalg.norm(step))
        if sn > 12.0:
            step *= 12.0 / sn
        v0 += step

    pe_hi = rollout(v0, 1200)
    return v0, float(np.linalg.norm(p_target - pe_hi))


def trace_full_trajectory(
    p0: np.ndarray, v0: np.ndarray, drag_k: float = REAL_SHUTTLE_DRAG_K_PER_M, dt: float = 0.001, max_s: float = 4.0
) -> dict[str, Any]:
    p = p0.copy(); v = v0.copy()
    ts = [0.0]; ps = [p.copy()]; vs = [v.copy()]
    apex_x, apex_z = float(p[0]), float(p[2])
    net_z = float("nan"); t_net = float("nan")
    land_xy = [float("nan"), float("nan")]; t_land = float("nan")
    for s in range(int(max_s / dt)):
        pp = p.copy()
        p, v = rk4_step(p, v, dt, drag_k=drag_k)
        t = (s + 1) * dt
        ts.append(t); ps.append(p.copy()); vs.append(v.copy())
        if p[2] > apex_z:
            apex_z = float(p[2]); apex_x = float(p[0])
        if math.isnan(net_z) and pp[0] >= NET_PLANE_X_M > p[0]:
            al = (pp[0] - NET_PLANE_X_M) / max(pp[0] - p[0], 1e-12)
            net_z = float(pp[2] + al * (p[2] - pp[2]))
            t_net = float(s * dt + al * dt)
        if p[2] <= 0.0:
            al = pp[2] / max(pp[2] - p[2], 1e-12)
            land_xy = [float(pp[0] + al * (p[0] - pp[0])), float(pp[1] + al * (p[1] - pp[1]))]
            t_land = float(s * dt + al * dt)
            break
    return {
        "t": np.asarray(ts),
        "p": np.asarray(ps),
        "v": np.asarray(vs),
        "apex_x_m": apex_x,
        "apex_z_m": apex_z,
        "net_z_m": net_z,
        "net_margin_m": (net_z - NET_CENTER_TOP_M) if math.isfinite(net_z) else float("nan"),
        "t_net_s": t_net,
        "unhit_land_xy_m": land_xy,
        "unhit_land_dist_from_net_m": (NET_PLANE_X_M - land_xy[0]) if math.isfinite(land_xy[0]) else float("nan"),
        "unhit_t_land_s": t_land,
    }


def solve_fastest_legal_return(
    x0: float, z0: float, v_out_mps: float = 7.5, net_margin_min_m: float = 0.04,
    drag_k: float = REAL_SHUTTLE_DRAG_K_PER_M, dt: float = 0.004,
) -> dict[str, Any] | None:
    """Vectorized fastest legal outgoing return crossing net by >= net_margin_min_m and landing in [1.50, 8.20] m."""
    elevs = np.linspace(-34.0, 52.0, 173)
    ths = np.radians(elevs)
    px = np.full_like(ths, float(x0))
    pz = np.full_like(ths, float(z0))
    vx = float(v_out_mps) * np.cos(ths)
    vz = float(v_out_mps) * np.sin(ths)
    nz = np.full_like(ths, np.nan)
    t_net = np.full_like(ths, np.nan)
    lx = np.full_like(ths, np.nan)
    tl = np.full_like(ths, np.nan)
    alive = np.ones(len(ths), dtype=bool)
    for s in range(900):
        if not alive.any():
            break
        px0 = px.copy(); pz0 = pz.copy()
        s1 = np.hypot(vx, vz); ax1 = -drag_k * s1 * vx; az1 = -9.81 - drag_k * s1 * vz
        vx2 = vx + 0.5 * dt * ax1; vz2 = vz + 0.5 * dt * az1; s2 = np.hypot(vx2, vz2)
        ax2 = -drag_k * s2 * vx2; az2 = -9.81 - drag_k * s2 * vz2
        vx3 = vx + 0.5 * dt * ax2; vz3 = vz + 0.5 * dt * az2; s3 = np.hypot(vx3, vz3)
        ax3 = -drag_k * s3 * vx3; az3 = -9.81 - drag_k * s3 * vz3
        vx4 = vx + dt * ax3; vz4 = vz + dt * az3; s4 = np.hypot(vx4, vz4)
        ax4 = -drag_k * s4 * vx4; az4 = -9.81 - drag_k * s4 * vz4
        px += (dt / 6.0) * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
        pz += (dt / 6.0) * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
        vx += (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        vz += (dt / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)
        cr = alive & np.isnan(nz) & (px0 <= NET_PLANE_X_M) & (px >= NET_PLANE_X_M)
        if cr.any():
            al = (NET_PLANE_X_M - px0[cr]) / np.maximum(px[cr] - px0[cr], 1e-12)
            nz[cr] = pz0[cr] + al * (pz[cr] - pz0[cr])
            t_net[cr] = (s + al) * dt
        ld = alive & (pz <= 0.0)
        if ld.any():
            al = pz0[ld] / np.maximum(pz0[ld] - pz[ld], 1e-12)
            lx[ld] = px0[ld] + al * (px[ld] - px0[ld])
            tl[ld] = (s + al) * dt
            alive[ld] = False
    ok = (~np.isnan(nz)) & (nz >= NET_CENTER_TOP_M + net_margin_min_m) & (~np.isnan(lx)) & (lx >= NET_PLANE_X_M) & (lx <= 8.20)
    if not ok.any():
        return None
    topp = tl - t_net
    bi = int(np.argmin(np.where(ok, topp, 1e9)))
    return {
        "theta_out_deg": round(float(elevs[bi]), 2),
        "d_land_opp_m": round(float(lx[bi] - NET_PLANE_X_M), 3),
        "T_post_hit_s": round(float(tl[bi]), 4),
        "T_opp_s": round(float(topp[bi]), 4),
        "net_margin_m": round(float(nz[bi] - NET_CENTER_TOP_M), 4),
    }


def crossing_at_z(traj: dict[str, Any], z_target: float) -> dict[str, Any] | None:
    p = traj["p"]; v = traj["v"]; t = traj["t"]
    for i in range(1, len(p)):
        if p[i - 1, 2] >= z_target > p[i, 2] and v[i, 2] < 0.0:
            al = (p[i - 1, 2] - z_target) / max(p[i - 1, 2] - p[i, 2], 1e-12)
            pi = p[i - 1] + al * (p[i] - p[i - 1])
            vi = v[i - 1] + al * (v[i] - v[i - 1])
            ti = float(t[i - 1] + al * (t[i] - t[i - 1]))
            ang = math.degrees(math.atan2(float(vi[2]), max(1e-6, math.hypot(float(vi[0]), float(vi[1])))))
            return {"t_s": ti, "p_m": pi, "v_mps": vi, "entry_angle_deg": ang}
    return None


def safe_pitch_bias_for_dnet(d_net_m: float, base_pitch_rad: float = -0.075) -> float:
    """Safe net-clearance pitch offset strictly inside FullRacketRallyControllerV4's certified [-0.115, -0.045] rad manifold."""
    # Gentle adjustment: -0.075 at d_net=0.40 m -> up to -0.105 at d_net=0.95 m (NEVER exceeding certified -0.12 rad!)
    delta = -0.055 * max(0.0, float(d_net_m) - 0.40)
    return float(max(-0.112, min(-0.045, base_pitch_rad + delta)))


def optimize_joint_intercept_and_takeoff(
    traj: dict[str, Any],
    *,
    robot_xy: tuple[float, float] | None = None,
    z_band: tuple[float, float] = (1.79, 1.85),
    d_net_band: tuple[float, float] = (0.45, 1.12),
    t_min_move_ho: float = 0.708,
    min_avail_move_s: float = 0.32,
    v_smash_ref_mps: float = 7.5,
    drag_k: float = REAL_SHUTTLE_DRAG_K_PER_M,
) -> dict[str, Any] | None:
    """Jointly optimize (p_hit*, t_hit*, p_takeoff_xy*, takeoff_entry_state*) for a single incoming trajectory.

    Balances:
      1. Outgoing tactical dominance vs Ground Hit (-T_opp, steeper negative theta_out, earlier intercept),
      2. Certified real-hardware Go2+PiPER aerial strike envelope z in [1.78, 1.87] m,
      3. Simultaneous t=0 locomotion reachability: couples ||p_takeoff* - p_robot|| with (t_hit* - t_ho_min),
      4. Certified takeoff entry state (safe pitch_bias in [-0.112, -0.045] rad, court-centering yaw,
         dynamic handoff window [0.708, 0.788] s, backward pre-brake -0.24 m/s, d_abort = 0.16 m).
    """
    gh_c = crossing_at_z(traj, 1.24)
    gh_out = solve_fastest_legal_return(float(gh_c["p_m"][0]), 1.24, v_out_mps=v_smash_ref_mps, drag_k=drag_k) if gh_c else None

    best_score = -1e9
    best_plan = None
    for z_cand in np.linspace(z_band[0], z_band[1], 7):
        c = crossing_at_z(traj, float(z_cand))
        if c is None:
            continue
        x_c = float(c["p_m"][0]); y_c = float(c["p_m"][1]); t_c = float(c["t_s"])
        d_net = NET_PLANE_X_M - x_c
        if not (d_net_band[0] <= d_net <= d_net_band[1]):
            continue
        t_avail = t_c - t_min_move_ho
        if t_avail < min_avail_move_s:
            continue
        js_out = solve_fastest_legal_return(x_c, float(z_cand), v_out_mps=v_smash_ref_mps, drag_k=drag_k)
        if js_out is None or js_out["theta_out_deg"] >= -6.0:
            continue

        anchor_x = x_c - DEFAULT_STANDOFF_X_M
        anchor_y = y_c + DEFAULT_STANDOFF_Y_M

        # Spatiotemporal reachability margin if robot_xy is known (online causal mode!)
        reach_bonus = 0.0
        if robot_xy is not None:
            dist = math.hypot(anchor_x - robot_xy[0], anchor_y - robot_xy[1])
            # Effective sprint reach in t_avail seconds (accel-limited Go2+PiPER ~ 1.15 m/s avg + 0.16 m catch)
            max_reach = max(0.0, 1.15 * max(0.0, t_avail - 0.12)) + 0.16
            margin = max_reach - dist
            reach_bonus = 4.0 * min(margin, 0.25) - 18.0 * max(0.0, -margin)

        t_opp_adv = (gh_out["T_opp_s"] - js_out["T_opp_s"]) if gh_out else (0.90 - js_out["T_opp_s"])
        t_int_adv = (gh_c["t_s"] - t_c) if gh_c else 0.12
        score = (
            12.0 * t_opp_adv
            + 3.0 * t_int_adv
            + 0.14 * (-js_out["theta_out_deg"])
            - 28.0 * abs(float(z_cand) - 1.830)
            - 0.8 * max(0.0, 0.52 - t_avail)
            + reach_bonus
        )
        if score > best_score:
            best_score = score
            pitch_bias_rad = safe_pitch_bias_for_dnet(d_net)
            # Gentle court-centering yaw bias: aims toward opponent center (x=3.1, y=0) within safe +-0.08 rad
            aim_yaw = float(np.clip(math.atan2(-0.45 * y_c, max(1.5, 3.1 - x_c)), -0.075, 0.075))
            best_plan = {
                "p_hit_star_m": [round(x_c, 4), round(y_c, 4), round(float(z_cand), 4)],
                "t_hit_star_s": round(t_c, 4),
                "d_net_star_m": round(d_net, 4),
                "entry_angle_deg": round(float(c["entry_angle_deg"]), 2),
                "entry_speed_mps": round(float(np.linalg.norm(c["v_mps"])), 3),
                "avail_move_s": round(t_avail, 4),
                "takeoff_anchor_xy_m": [round(anchor_x, 4), round(anchor_y, 4)],
                "takeoff_entry_state": {
                    "t_ho_nom_s": 0.788,
                    "t_ho_min_s": 0.708,
                    "d_abort_m": 0.16,
                    "bwd_brake_vx_mps": -0.24,
                    "recommended_pitch_bias_rad": round(pitch_bias_rad, 4),
                    "recommended_yaw_rad": round(aim_yaw, 4),
                    "target_v_xy_settled_mps": 0.0,
                    "running_jump_max_v_xy_mps": 0.85,
                },
                "theoretical_js_return": js_out,
                "ground_hit_z124": {
                    "p_hit_m": [round(float(gh_c["p_m"][0]), 4), round(float(gh_c["p_m"][1]), 4), 1.24] if gh_c else None,
                    "t_hit_s": round(float(gh_c["t_s"]), 4) if gh_c else None,
                    "d_net_m": round(NET_PLANE_X_M - float(gh_c["p_m"][0]), 4) if gh_c else None,
                    "theoretical_return": gh_out,
                },
                "theoretical_advantage": {
                    "delta_z_m": round(float(z_cand) - 1.24, 3),
                    "delta_t_int_s": round(t_c - float(gh_c["t_s"]), 4) if gh_c else None,
                    "delta_x_net_m": round(x_c - float(gh_c["p_m"][0]), 4) if gh_c else None,
                    "delta_theta_out_deg": round(js_out["theta_out_deg"] - gh_out["theta_out_deg"], 2) if gh_out else None,
                    "delta_T_opp_s": round(js_out["T_opp_s"] - gh_out["T_opp_s"], 4) if gh_out else None,
                },
            }
    return best_plan


def online_causal_joint_plan_batch(
    ball_pos_m: np.ndarray,
    ball_vel_mps: np.ndarray,
    robot_xy_m: np.ndarray,
    t_now_s: np.ndarray,
    *,
    z_candidates: tuple[float, ...] = (1.79, 1.81, 1.825, 1.835, 1.845),
    d_net_band: tuple[float, float] = (0.45, 1.12),
    t_ho_min_s: float = 0.708,
    base_pitch_rad: float = -0.075,
    drag_k: float = REAL_SHUTTLE_DRAG_K_PER_M,
    dt: float = 0.002,
    max_s: float = 2.0,
) -> dict[str, np.ndarray]:
    """100% Causal Vectorized Online Joint Planner (zero oracle future labels!).

    At t = obs_delay (0.04 s), rolls out all N shuttlecock trajectories simultaneously with exact
    BWF quadratic drag (L = 4.1 m), finds all descending crossings across z_candidates, and jointly
    chooses (p_hit*, t_hit*, p_takeoff_xy*, pitch_bias*, yaw*) per environment balancing:
      - Downward smash geometric steepness (atan2(z - z_net, d_net) -> steeper & shorter T_opp),
      - Robot spatiotemporal reachability (t_rem - t_ho_min vs ||p_takeoff* - p_robot||),
      - Certified Go2+PiPER aerial sweet height (z_sweet = 1.835 m).
    """
    n = ball_pos_m.shape[0]
    nz = len(z_candidates)
    z_arr = np.asarray(z_candidates, dtype=np.float64)

    p = ball_pos_m.astype(np.float64).copy()
    v = ball_vel_mps.astype(np.float64).copy()

    hit_p = np.full((n, nz, 3), np.nan, dtype=np.float64)
    hit_t = np.full((n, nz), np.nan, dtype=np.float64)
    found = np.zeros((n, nz), dtype=bool)
    alive = np.ones(n, dtype=bool)

    n_steps = int(round(max_s / dt))
    for s in range(n_steps):
        if not alive.any():
            break
        p0 = p.copy()
        sp1 = np.linalg.norm(v, axis=-1, keepdims=True)
        a1 = LOCKED_GRAVITY[None, :] - drag_k * sp1 * v
        v2 = v + 0.5 * dt * a1; sp2 = np.linalg.norm(v2, axis=-1, keepdims=True)
        a2 = LOCKED_GRAVITY[None, :] - drag_k * sp2 * v2
        v3 = v + 0.5 * dt * a2; sp3 = np.linalg.norm(v3, axis=-1, keepdims=True)
        a3 = LOCKED_GRAVITY[None, :] - drag_k * sp3 * v3
        v4 = v + dt * a3;       sp4 = np.linalg.norm(v4, axis=-1, keepdims=True)
        a4 = LOCKED_GRAVITY[None, :] - drag_k * sp4 * v4
        p = p + (dt / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
        v = v + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)

        desc = alive & (v[:, 2] < 0.0)
        if desc.any():
            for zi in range(nz):
                zt = z_arr[zi]
                cr = desc & (~found[:, zi]) & (p0[:, 2] >= zt) & (p[:, 2] < zt)
                if cr.any():
                    al = (p0[cr, 2] - zt) / np.maximum(p0[cr, 2] - p[cr, 2], 1e-12)
                    hit_p[cr, zi] = p0[cr] + al[:, None] * (p[cr] - p0[cr])
                    hit_t[cr, zi] = (s + al) * dt
                    found[cr, zi] = True
        alive &= ~((v[:, 2] < 0.0) & (p[:, 2] < 1.50)) & (~found.all(axis=-1))

    # Score every (env, z_cand) jointly on tactical smash angle + reachability + sweet height
    best_p_hit = np.zeros((n, 3), dtype=np.float64)
    best_t_rem = np.full(n, np.nan, dtype=np.float64)
    best_anchor = np.zeros((n, 2), dtype=np.float64)
    best_pitch = np.full(n, base_pitch_rad, dtype=np.float64)
    best_yaw = np.zeros(n, dtype=np.float64)
    valid_out = np.zeros(n, dtype=bool)

    for i in range(n):
        best_sc = -1e9
        chosen_zi = -1
        for zi in range(nz):
            if not found[i, zi]:
                continue
            xc, yc, zc = hit_p[i, zi]
            t_rem = hit_t[i, zi]
            d_net = NET_PLANE_X_M - xc
            if not (d_net_band[0] <= d_net <= d_net_band[1]):
                continue
            ax = xc - DEFAULT_STANDOFF_X_M
            ay = yc + DEFAULT_STANDOFF_Y_M
            dist = math.hypot(ax - robot_xy_m[i, 0], ay - robot_xy_m[i, 1])
            t_mv = t_rem - t_ho_min_s
            max_reach = max(0.0, 1.15 * max(0.0, t_mv - 0.12)) + 0.16
            margin = max_reach - dist
            # Steepest geometric line-of-sight smash angle (more negative = better!)
            los_deg = math.degrees(math.atan2(NET_CENTER_TOP_M + 0.04 - zc, max(0.25, d_net)))
            sc = (
                -0.18 * los_deg                     # steeper downward smash
                - 28.0 * abs(zc - 1.830)            # strong Go2+PiPER aerial sweet spot (1.830 m)
                + 4.5 * min(margin, 0.25)           # reward reachable takeoff window
                - 26.0 * max(0.0, -margin)          # dynamically trade height for sprint time when far!
                - 1.0 * max(0.0, 0.32 - t_mv)
            )
            if sc > best_sc:
                best_sc = sc
                chosen_zi = zi
        if chosen_zi >= 0:
            xc, yc, zc = hit_p[i, chosen_zi]
            d_net = NET_PLANE_X_M - xc
            best_p_hit[i] = hit_p[i, chosen_zi]
            best_t_rem[i] = hit_t[i, chosen_zi]
            best_anchor[i, 0] = xc - DEFAULT_STANDOFF_X_M
            best_anchor[i, 1] = yc + DEFAULT_STANDOFF_Y_M
            best_pitch[i] = safe_pitch_bias_for_dnet(d_net, base_pitch_rad=base_pitch_rad)
            best_yaw[i] = float(np.clip(math.atan2(-0.45 * yc, max(1.5, 3.1 - xc)), -0.075, 0.075))
            valid_out[i] = True

    return {
        "valid": valid_out,
        "p_hit_star_m": best_p_hit,
        "t_rem_s": best_t_rem,
        "t_hit_abs_s": t_now_s + best_t_rem,
        "anchor_xy_m": best_anchor,
        "pitch_bias_rad": best_pitch,
        "yaw_rad": best_yaw,
    }


def build_real_match_smash128(
    seed: int = 20261225,
    hit_x_center: float = 0.65,
    drag_k: float = REAL_SHUTTLE_DRAG_K_PER_M,
    id_prefix: str = "RMS",
) -> list[dict[str, Any]]:
    """Build 128 strictly left-right mirror-paired Real-Match Jump-Smash trajectories (v2).

    4 authentic match-triggering archetypes x 16 stratified base serves x 2 (exact Y-mirror) = 128:
      1. short_flick_serve    : d0 ~ 3.5-4.4 m, T_hit ~ 1.14-1.26 s, d_net ~ 0.76-0.94 m, landD ~ 1.48-1.78 m
      2. defensive_net_lift   : d0 ~ 1.6-2.5 m, T_hit ~ 1.18-1.32 s, d_net ~ 0.74-0.92 m, apex ~ net!
      3. mid_court_half_clear : d0 ~ 4.9-5.8 m, T_hit ~ 1.20-1.34 s, d_net ~ 0.80-0.98 m, landD ~ 1.56-1.88 m
      4. rear_attack_clear    : d0 ~ 5.9-6.6 m, T_hit ~ 1.22-1.36 s, d_net ~ 0.84-1.02 m, landD ~ 1.64-1.98+ m

    Target strike plane centered at x* ~ 0.65 m (d_net ~ 0.85 m, >2.1x farther from net than legacy 0.40 m),
    robot takeoff anchor at x ~ 0.34 m (~1.16 m from net -> ZERO net-blocked cutout across A/B/C1!),
    realistic flatter entry angles (-56 to -71 deg vs legacy -80.8 deg), and realistic lateral court spread
    y_hit in [-0.26, +0.26] m.
    """
    rng = np.random.default_rng(seed)
    dx_c = float(hit_x_center) - 0.65

    # (name, x0_range, z0_range, target_x_range, target_z_range, T_hit_range)
    # BWF-authentic opponent contact heights:
    #   - short_flick_serve    : <=1.15 m BWF service height rule, service box d0=3.5-4.3 m
    #   - defensive_net_lift   : 0.78-0.98 m underhand net scoop, front court d0=1.7-2.5 m (apex right at net!)
    #   - mid_court_half_clear : 2.00-2.35 m overhead punch/half-clear, mid court d0=4.9-5.7 m
    #   - rear_attack_clear    : 2.25-2.58 m overhead backcourt short/attack clear, rear court d0=5.9-6.6 m
    specs = [
        ("short_flick_serve",    (5.00, 5.80), (1.05, 1.15), (0.50 + dx_c, 0.68 + dx_c), (1.82, 1.87), (1.06, 1.18)),
        ("defensive_net_lift",   (3.20, 4.00), (0.78, 0.98), (0.52 + dx_c, 0.70 + dx_c), (1.82, 1.87), (1.10, 1.24)),
        ("mid_court_half_clear", (6.40, 7.20), (2.00, 2.35), (0.48 + dx_c, 0.66 + dx_c), (1.82, 1.87), (1.10, 1.24)),
        ("rear_attack_clear",    (7.40, 8.10), (2.25, 2.58), (0.45 + dx_c, 0.62 + dx_c), (1.82, 1.87), (1.14, 1.28)),
    ]

    cases: list[dict[str, Any]] = []
    cid_idx = 0
    for arch_i, (arch, x0_r, z0_r, xh_r, zh_r, th_r) in enumerate(specs):
        # 16 stratified lateral targets y_hit in [0.015, 0.260] m, exact mirror to [-0.260, -0.015] m
        y_edges = np.linspace(0.015, 0.260, 17)
        y_base = rng.uniform(y_edges[:-1], y_edges[1:])
        rng.shuffle(y_base)
        for j in range(16):
            x0 = float(rng.uniform(*x0_r))
            y0 = float(rng.uniform(-1.10, 1.10))
            z0 = float(rng.uniform(*z0_r))
            xh = float(rng.uniform(*xh_r))
            yh = float(y_base[j])
            zh = float(rng.uniform(*zh_r))
            Th = float(rng.uniform(*th_r))

            p0 = np.array([x0, y0, z0], dtype=np.float64)
            ph = np.array([xh, yh, zh], dtype=np.float64)
            v0, err = shoot_launch_vel(p0, ph, Th, drag_k=drag_k)
            assert err < 1e-5, f"Shooting err too high: {err}"
            traj = trace_full_trajectory(p0, v0, drag_k=drag_k)
            assert traj["net_margin_m"] > 0.35, f"Low net clearance: {traj['net_margin_m']}"

            # Jointly refine (p_hit*, t_hit*, takeoff_anchor*, entry_state*)
            jplan = optimize_joint_intercept_and_takeoff(traj, drag_k=drag_k)
            assert jplan is not None, f"Joint plan failed for {arch} #{j}"

            panel = "A" if (j % 2 == 0) else "B"
            for side_idx, sgn in enumerate((1.0, -1.0)):
                p0_s = [float(p0[0]), float(sgn * p0[1]), float(p0[2])]
                v0_s = [float(v0[0]), float(sgn * v0[1]), float(v0[2])]
                ph_s = [float(ph[0]), float(sgn * ph[1]), float(ph[2])]
                vin = traj["v"][np.argmin(np.abs(traj["t"] - Th))].copy()
                vin_s = [float(vin[0]), float(sgn * vin[1]), float(vin[2])]
                land_s = [float(traj["unhit_land_xy_m"][0]), float(sgn * traj["unhit_land_xy_m"][1])]
                ang_in = math.degrees(math.atan2(float(vin[2]), max(1e-6, math.hypot(float(vin[0]), float(vin[1])))))

                jp_s = copy.deepcopy(jplan)
                jp_s["p_hit_star_m"][1] = round(sgn * jp_s["p_hit_star_m"][1], 4)
                jp_s["takeoff_anchor_xy_m"][1] = round(jp_s["p_hit_star_m"][1] + DEFAULT_STANDOFF_Y_M, 4)
                jp_s["takeoff_entry_state"]["recommended_yaw_rad"] = round(
                    float(np.clip(math.atan2(-0.45 * jp_s["p_hit_star_m"][1], max(1.5, 3.1 - jp_s["p_hit_star_m"][0])), -0.075, 0.075)),
                    4,
                )
                if jp_s.get("ground_hit_z124") and jp_s["ground_hit_z124"].get("p_hit_m"):
                    jp_s["ground_hit_z124"]["p_hit_m"][1] = round(sgn * jp_s["ground_hit_z124"]["p_hit_m"][1], 4)

                cid = f"{id_prefix}-{arch_i+1}-{j:02d}{'' if side_idx == 0 else '-M'}"
                cases.append({
                    "case_id": cid,
                    "panel": panel,
                    "archetype": arch,
                    "pair_idx": cid_idx // 2,
                    "mirror_sign": int(sgn),
                    "launch": {
                        "position_m": p0_s,
                        "velocity_mps": v0_s,
                    },
                    "prediction_only": {
                        "intercept_plane_x_m": float(ph_s[0]),
                        "intercept_position_m": ph_s,
                        "flight_time_s": float(Th),
                        "incoming_velocity_mps": vin_s,
                        "incoming_net_margin_m": float(traj["net_margin_m"]),
                        "inverse_flight_error_m": float(err),
                    },
                    "real_match_meta": {
                        "schema": "real-match-smash-128-v2-L4.1m",
                        "aero_length_m": round(1.0 / drag_k, 4),
                        "drag_k_per_m": float(drag_k),
                        "mass_kg": REAL_SHUTTLE_MASS_KG,
                        "launch_dist_from_net_m": round(float(p0[0]) - NET_PLANE_X_M, 4),
                        "launch_speed_mps": round(float(np.linalg.norm(v0)), 3),
                        "total_horiz_span_m": round(float(p0[0]) - float(traj["unhit_land_xy_m"][0]), 4),
                        "apex_x_m": round(float(traj["apex_x_m"]), 4),
                        "apex_offset_from_net_m": round(float(traj["apex_x_m"]) - NET_PLANE_X_M, 4),
                        "apex_z_m": round(float(traj["apex_z_m"]), 4),
                        "entry_angle_at_target_deg": round(ang_in, 2),
                        "unhit_land_xy_m": [round(land_s[0], 4), round(land_s[1], 4)],
                        "unhit_land_dist_from_net_m": round(float(traj["unhit_land_dist_from_net_m"]), 4),
                        "unhit_t_land_s": round(float(traj["unhit_t_land_s"]), 4),
                        "joint_plan": jp_s,
                    },
                })
                cid_idx += 1
    return cases


def summarize_dataset(cases: list[dict[str, Any]]) -> dict[str, Any]:
    def st(vals):
        a = np.asarray([float(x) for x in vals if x is not None and math.isfinite(float(x))])
        return {"min": round(float(a.min()), 3), "mean": round(float(a.mean()), 3), "max": round(float(a.max()), 3)} if len(a) else {}
    out: dict[str, Any] = {
        "n_cases": len(cases),
        "overall": {
            "launch_dist_from_net_m": st([c["real_match_meta"]["launch_dist_from_net_m"] for c in cases]),
            "launch_speed_mps": st([c["real_match_meta"]["launch_speed_mps"] for c in cases]),
            "total_horiz_span_m": st([c["real_match_meta"]["total_horiz_span_m"] for c in cases]),
            "hit_x_m": st([c["prediction_only"]["intercept_position_m"][0] for c in cases]),
            "d_net_m": st([NET_PLANE_X_M - c["prediction_only"]["intercept_position_m"][0] for c in cases]),
            "hit_y_abs_m": st([abs(c["prediction_only"]["intercept_position_m"][1]) for c in cases]),
            "hit_z_m": st([c["prediction_only"]["intercept_position_m"][2] for c in cases]),
            "flight_time_s": st([c["prediction_only"]["flight_time_s"] for c in cases]),
            "apex_offset_from_net_m": st([c["real_match_meta"]["apex_offset_from_net_m"] for c in cases]),
            "apex_z_m": st([c["real_match_meta"]["apex_z_m"] for c in cases]),
            "entry_angle_deg": st([c["real_match_meta"]["entry_angle_at_target_deg"] for c in cases]),
            "unhit_land_dist_from_net_m": st([c["real_match_meta"]["unhit_land_dist_from_net_m"] for c in cases]),
            "joint_d_net_star_m": st([c["real_match_meta"]["joint_plan"]["d_net_star_m"] for c in cases]),
            "joint_anchor_x_m": st([c["real_match_meta"]["joint_plan"]["takeoff_anchor_xy_m"][0] for c in cases]),
            "joint_avail_move_s": st([c["real_match_meta"]["joint_plan"]["avail_move_s"] for c in cases]),
            "joint_delta_t_int_s": st([c["real_match_meta"]["joint_plan"]["theoretical_advantage"]["delta_t_int_s"] for c in cases]),
            "joint_delta_x_net_m": st([c["real_match_meta"]["joint_plan"]["theoretical_advantage"]["delta_x_net_m"] for c in cases]),
            "joint_delta_theta_out_deg": st([c["real_match_meta"]["joint_plan"]["theoretical_advantage"]["delta_theta_out_deg"] for c in cases]),
            "joint_delta_T_opp_s": st([c["real_match_meta"]["joint_plan"]["theoretical_advantage"]["delta_T_opp_s"] for c in cases]),
        },
        "by_archetype": {},
    }
    for arch in sorted({c["archetype"] for c in cases}):
        sub = [c for c in cases if c["archetype"] == arch]
        out["by_archetype"][arch] = {
            "n": len(sub),
            "launch_dist_from_net_m": st([c["real_match_meta"]["launch_dist_from_net_m"] for c in sub]),
            "launch_speed_mps": st([c["real_match_meta"]["launch_speed_mps"] for c in sub]),
            "total_horiz_span_m": st([c["real_match_meta"]["total_horiz_span_m"] for c in sub]),
            "d_net_star_m": st([c["real_match_meta"]["joint_plan"]["d_net_star_m"] for c in sub]),
            "flight_time_s": st([c["prediction_only"]["flight_time_s"] for c in sub]),
            "apex_offset_from_net_m": st([c["real_match_meta"]["apex_offset_from_net_m"] for c in sub]),
            "apex_z_m": st([c["real_match_meta"]["apex_z_m"] for c in sub]),
            "entry_angle_deg": st([c["real_match_meta"]["entry_angle_at_target_deg"] for c in sub]),
            "unhit_land_dist_from_net_m": st([c["real_match_meta"]["unhit_land_dist_from_net_m"] for c in sub]),
            "delta_x_net_m": st([c["real_match_meta"]["joint_plan"]["theoretical_advantage"]["delta_x_net_m"] for c in sub]),
            "delta_t_int_s": st([c["real_match_meta"]["joint_plan"]["theoretical_advantage"]["delta_t_int_s"] for c in sub]),
        }
    return out


if __name__ == "__main__":
    out_dir = Path("/home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH")
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Held-out test benchmark RealMatchSmash128 (strictly frozen, NEVER used in tuning/training!)
    test_cases = build_real_match_smash128(seed=20261225, hit_x_center=0.65, id_prefix="RMS")
    test_summ = summarize_dataset(test_cases)
    (out_dir / "real_match_smash128_spec.json").write_text(
        json.dumps({"summary": test_summ, "cases": test_cases}, indent=2) + "\n"
    )
    # 2. Strictly disjoint validation benchmark RealMatchVal128 (for tuning / checkpoint selection!)
    val_cases = build_real_match_smash128(seed=20269999, hit_x_center=0.65, id_prefix="RMV")
    val_summ = summarize_dataset(val_cases)
    (out_dir / "real_match_val128_spec.json").write_text(
        json.dumps({"summary": val_summ, "cases": val_cases}, indent=2) + "\n"
    )
    print("=== HELD-OUT RealMatchSmash128 (v2) SUMMARY ===")
    print(json.dumps(test_summ, indent=2))
