"""Phase 3 Full-Court Tactical Catalog, Finite-Mass Ballistic Solver, and 5-Skill Action Space.

Covers the complete 12.6 m x 5.18 m BWF singles court (`x in [-4.80, +7.80] m`, `y in [-2.59, +2.59] m`,
net at `x = 1.50 m, z = 1.524 m`) under real feather shuttlecock aerodynamics (`L = 4.1 m`, `k = 0.2439/m`,
`e = 0.584`, `alpha_t = 0.730`) with exact finite effective collision mass (`M_eff = 37 g` for QDD whip wrist).

5 Rich Low-Level Shot Families (15 distinct tactical zones x adaptive back/mid/front ready anchors):
  1. Backcourt High Clear / Defensive Lob (`back_clear_left / center / right`, `x_land = 6.3..7.4 m`, `apex = 3.2..5.2 m`)
  2. Aggressive Flat Drive (`fast_drive_left / right`, `x_land = 5.6..6.7 m`, low fast pass `net_z = 1.65..2.05 m`)
  3. Backcourt & Mid-Court Drop / Cross-Court Slice (`drop_slice_left / right`, `x_land = 2.15..2.75 m, y = +-1.65 m`)
  4. Front-Court Net Lift to Opponent Backcourt (`net_lift_left / right`, `x_hit > 0.15 m -> x_land = 6.6..7.4 m`, `apex = 4.2..5.5 m`)
  5. Overhead Power Smash & Real 794D Jump-Smash (`overhead_smash_L/C/R` + `jump_smash_L/C/R`, steep downward finishers!)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

NET_X_M = 1.50
NET_HEIGHT_M = 1.524
SHUTTLE_DRAG_K = 1.0 / 4.1  # 0.243902439 m^-1
SHUTTLE_RESTITUTION = 0.584
SHUTTLE_TANGENTIAL_RETENTION = 0.730
SHUTTLE_MASS_KG = 0.0052
QDD_WRIST_MEFF_KG = 0.0370  # From P3-A0 exact physics ledger
COURT_HALF_W_M = 2.59
COURT_BACK_X_B_M = 7.80
COURT_BACK_X_A_M = -4.80


@dataclass(frozen=True)
class Phase3Zone:
    zone_id: str
    skill_id: int        # 1=clear, 2=drive, 3=drop_slice, 4=net_lift, 5=overhead_smash, 6=jump_smash_794d
    aim_xy_m: tuple[float, float]
    target_elev_deg: float
    min_net_z_m: float
    min_hit_z_m: float
    max_hit_z_m: float
    min_hit_x_m: float
    max_hit_x_m: float
    max_v_rkt_mps: float
    category: str        # "back_clear" | "fast_drive" | "drop_slice" | "net_lift" | "overhead_smash" | "jump_smash"
    oblique_bias_y_m: float = 0.0


PHASE3_ZONES: tuple[Phase3Zone, ...] = (
    # 1. Backcourt & Mid-Court High Clears (true deep-court rally backbone!)
    Phase3Zone("back_clear_left",   1, (6.55,  1.65), 35.0, 2.05, 0.74, 1.58, -4.10, 1.15, 19.5, "back_clear"),
    Phase3Zone("back_clear_center", 1, (6.80,  0.00), 34.0, 2.05, 0.74, 1.58, -4.10, 1.15, 19.5, "back_clear"),
    Phase3Zone("back_clear_right",  1, (6.55, -1.65), 35.0, 2.05, 0.74, 1.58, -4.10, 1.15, 19.5, "back_clear"),
    # 2. Aggressive Flat Drives (fast horizontal pressure!)
    Phase3Zone("fast_drive_left",   2, (5.80,  1.78), 21.0, 1.66, 0.92, 1.58, -2.80, 1.10, 18.5, "fast_drive"),
    Phase3Zone("fast_drive_right",  2, (5.80, -1.78), 21.0, 1.66, 0.92, 1.58, -2.80, 1.10, 18.5, "fast_drive"),
    # 3. Backcourt & Mid-Court Drops / Cross-Court Slices (front-back pull!)
    Phase3Zone("drop_slice_left",   3, (2.35,  1.50), 27.0, 1.60, 0.95, 1.58, -3.60, 1.10,  7.5, "drop_slice"),
    Phase3Zone("drop_slice_right",  3, (2.35, -1.50), 27.0, 1.60, 0.95, 1.58, -3.60, 1.10,  7.5, "drop_slice"),
    # 4. Front-Court Deep Net Lifts (defensive reset to opponent baseline!)
    Phase3Zone("net_lift_left",     4, (6.75,  1.55), 52.0, 2.35, 0.72, 1.28, -0.30, 1.20, 17.5, "net_lift"),
    Phase3Zone("net_lift_right",    4, (6.75, -1.55), 52.0, 2.35, 0.72, 1.28, -0.30, 1.20, 17.5, "net_lift"),
    # 5. Standing/Lunge Overhead Power Smashes (steep aggressive finish!)
    Phase3Zone("overhead_smash_left",   5, (4.85,  1.45),  4.0, 1.60, 1.28, 1.62, -1.60, 1.15, 19.5, "overhead_smash"),
    Phase3Zone("overhead_smash_center", 5, (5.10,  0.00),  3.0, 1.60, 1.28, 1.62, -1.60, 1.15, 19.5, "overhead_smash"),
    Phase3Zone("overhead_smash_right",  5, (4.85, -1.45),  4.0, 1.60, 1.28, 1.62, -1.60, 1.15, 19.5, "overhead_smash"),
    # 6. Real 794D Aerial Jump-Smash (high-altitude putaway!)
    Phase3Zone("jump_smash_left",   6, (4.20,  1.25), -11.0, 1.58, 1.55, 2.15,  0.20, 1.20, 18.0, "jump_smash",  0.14),
    Phase3Zone("jump_smash_center", 6, (4.35,  0.00), -12.0, 1.58, 1.55, 2.15,  0.20, 1.20, 18.0, "jump_smash",  0.00),
    Phase3Zone("jump_smash_right",  6, (4.20, -1.25), -11.0, 1.58, 1.55, 2.15,  0.20, 1.20, 18.0, "jump_smash", -0.14),
)

PHASE3_ZONE_BY_ID: dict[str, Phase3Zone] = {z.zone_id: z for z in PHASE3_ZONES}
CATEGORY_LIST: tuple[str, ...] = ("back_clear", "fast_drive", "drop_slice", "net_lift", "overhead_smash", "jump_smash")
CATEGORY_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CATEGORY_LIST)}

# Full-court adaptive ready anchors (spanning backcourt defense -> mid-court base -> front pressure!)
READY_ANCHORS_P3_M: dict[str, tuple[float, float]] = {
    "back_center": (-1.55, 0.00),
    "mid_center":  (-0.55, 0.00),
    "mid_left":    (-0.45, 0.80),
    "mid_right":   (-0.45, -0.80),
    "front_press": (0.45, 0.00),
}
READY_ANCHOR_NAMES: tuple[str, ...] = tuple(READY_ANCHORS_P3_M.keys())


@dataclass(frozen=True)
class Phase3Action:
    action_idx: int
    zone: Phase3Zone
    ready_id: str
    ready_xy_m: tuple[float, float]
    is_defer: bool = False

    @property
    def skill_id(self) -> int:
        return 0 if self.is_defer else self.zone.skill_id

    @property
    def aim_xy_m(self) -> tuple[float, float]:
        return self.zone.aim_xy_m


def build_phase3_action_catalog() -> list[Phase3Action]:
    """28 compact, high-leverage full-court tactical actions for Depth-3 Neural AlphaZero MCTS."""
    actions: list[Phase3Action] = [
        Phase3Action(0, PHASE3_ZONE_BY_ID["back_clear_center"], "mid_center", READY_ANCHORS_P3_M["mid_center"], is_defer=True)
    ]
    pairs: list[tuple[str, tuple[str, ...]]] = [
        ("back_clear_left",       ("back_center", "mid_center", "mid_left")),
        ("back_clear_center",     ("back_center", "mid_center")),
        ("back_clear_right",      ("back_center", "mid_center", "mid_right")),
        ("fast_drive_left",       ("mid_center", "front_press")),
        ("fast_drive_right",      ("mid_center", "front_press")),
        ("drop_slice_left",       ("mid_center", "front_press")),
        ("drop_slice_right",      ("mid_center", "front_press")),
        ("net_lift_left",         ("back_center", "mid_center")),
        ("net_lift_right",        ("back_center", "mid_center")),
        ("overhead_smash_left",   ("mid_center", "front_press")),
        ("overhead_smash_center", ("mid_center", "front_press")),
        ("overhead_smash_right",  ("mid_center", "front_press")),
        ("jump_smash_left",       ("mid_center",)),
        ("jump_smash_center",     ("mid_center",)),
        ("jump_smash_right",      ("mid_center",)),
    ]
    idx = 1
    for zid, rids in pairs:
        z = PHASE3_ZONE_BY_ID[zid]
        for rid in rids:
            actions.append(Phase3Action(idx, z, rid, READY_ANCHORS_P3_M[rid], is_defer=False))
            idx += 1
    return actions


def finite_mass_outgoing_np(
    v_in: np.ndarray,
    n_hat: np.ndarray,
    v_rkt: np.ndarray,
    *,
    restitution: float = SHUTTLE_RESTITUTION,
    tangential_retention: float = SHUTTLE_TANGENTIAL_RETENTION,
    m_eff_kg: float = QDD_WRIST_MEFF_KG,
) -> np.ndarray:
    """Finite-mass shuttlecock collision model (`m_s / M_eff` momentum conservation)."""
    n = n_hat / max(1e-8, float(np.linalg.norm(n_hat)))
    v_rel = v_in - v_rkt
    vn = float(np.dot(v_rel, n))
    vt = v_rel - vn * n
    mass_fac = 1.0 / (1.0 + SHUTTLE_MASS_KG / max(1e-4, float(m_eff_kg)))
    v_out_n_rel = vn - (1.0 + float(restitution)) * mass_fac * vn
    return (v_rkt + v_out_n_rel * n + float(tangential_retention) * vt).astype(np.float32)


def rollout_shuttle_p3_rk4(
    p0: np.ndarray,
    v0: np.ndarray,
    *,
    drag_k: float = SHUTTLE_DRAG_K,
    dt: float = 0.01,
    max_t: float = 3.2,
) -> dict[str, Any]:
    """Exact RK4 trajectory rollout for real feather shuttlecock (`L=4.1 m`)."""
    p = np.asarray(p0, dtype=np.float64).copy()
    v = np.asarray(v0, dtype=np.float64).copy()
    net_z = -1.0
    apex_z = float(p[2])
    t = 0.0
    n_steps = int(max_t / dt)
    for _ in range(n_steps):
        def acc(vel: np.ndarray) -> np.ndarray:
            s = math.sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2])
            return np.array([-drag_k * s * vel[0], -drag_k * s * vel[1], -9.81 - drag_k * s * vel[2]], dtype=np.float64)

        k1p, k1v = v, acc(v)
        k2p, k2v = v + 0.5 * dt * k1v, acc(v + 0.5 * dt * k1v)
        k3p, k3v = v + 0.5 * dt * k2v, acc(v + 0.5 * dt * k2v)
        k4p, k4v = v + dt * k3v, acc(v + dt * k3v)
        p_new = p + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        v_new = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

        if p[0] <= NET_X_M < p_new[0]:
            a = (NET_X_M - p[0]) / max(1e-9, p_new[0] - p[0])
            net_z = float(p[2] + a * (p_new[2] - p[2]))
        if p_new[2] > apex_z:
            apex_z = float(p_new[2])
        if p_new[2] <= 0.0:
            a = p[2] / max(1e-9, p[2] - p_new[2])
            p_land = p + a * (p_new - p)
            t_land = t + a * dt
            legal = (
                net_z >= NET_HEIGHT_M + 0.02
                and NET_X_M + 0.05 <= p_land[0] <= COURT_BACK_X_B_M
                and abs(p_land[1]) <= COURT_HALF_W_M
            )
            return {
                "land_xy": p_land[:2].astype(np.float32),
                "net_z_m": float(net_z),
                "apex_z_m": float(apex_z),
                "flight_t_s": float(t_land),
                "legal": bool(legal),
            }
        p, v = p_new, v_new
        t += dt
    return {
        "land_xy": p[:2].astype(np.float32),
        "net_z_m": float(net_z),
        "apex_z_m": float(apex_z),
        "flight_t_s": float(t),
        "legal": False,
    }


def solve_p3_ballistic_command(
    hit_pos: np.ndarray,
    hit_vel: np.ndarray,
    zone: Phase3Zone,
    *,
    m_eff_kg: float = QDD_WRIST_MEFF_KG,
    fast: bool = False,
) -> dict[str, Any]:
    """Solve finite-mass optimal racket normal `n*` and normal speed `v_rkt*` for `zone`."""
    p0 = np.asarray(hit_pos, dtype=np.float64)
    vin = np.asarray(hit_vel, dtype=np.float64)
    aim_x, aim_y = float(zone.aim_xy_m[0]), float(zone.aim_xy_m[1])
    dx = max(0.30, aim_x - p0[0])
    dy = aim_y - p0[1]
    yaw = math.atan2(dy, dx)

    # Search elevation slightly around zone nominal to guarantee net clearance & carry
    el_base = float(zone.target_elev_deg)
    el_candidates = [el_base, el_base + 7.0] if fast else [el_base, el_base + 5.0, el_base - 4.0, el_base + 10.0]
    n_bisect = 7 if fast else 11
    dt_bi = 0.045 if fast else 0.02
    dt_fin = 0.025 if fast else 0.015
    best: dict[str, Any] | None = None
    best_err = 1e9

    for el_deg in el_candidates:
        el = math.radians(max(-16.0, min(62.0, el_deg)))
        n_hat = np.array([math.cos(el) * math.cos(yaw), math.cos(el) * math.sin(yaw), math.sin(el)], dtype=np.float64)
        # Binary search v_rkt in [-1.2, zone.max_v_rkt_mps] to hit target horizontal range `hypot(dx, dy)`
        lo, hi = -1.2, float(zone.max_v_rkt_mps)
        target_dist = math.hypot(dx, dy)
        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            vo = finite_mass_outgoing_np(vin, n_hat, mid * n_hat, m_eff_kg=m_eff_kg)
            ro = rollout_shuttle_p3_rk4(p0, vo, dt=dt_bi, max_t=2.6)
            got_dist = math.hypot(float(ro["land_xy"][0]) - p0[0], float(ro["land_xy"][1]) - p0[1])
            if ro["net_z_m"] < zone.min_net_z_m or got_dist < target_dist:
                lo = mid
            else:
                hi = mid
        v_sol = 0.5 * (lo + hi)
        vo = finite_mass_outgoing_np(vin, n_hat, v_sol * n_hat, m_eff_kg=m_eff_kg)
        ro = rollout_shuttle_p3_rk4(p0, vo, dt=dt_fin, max_t=2.8)
        land_err = math.hypot(float(ro["land_xy"][0]) - aim_x, float(ro["land_xy"][1]) - aim_y)
        pen = 0.0 if ro["legal"] else 8.0
        if ro["net_z_m"] < zone.min_net_z_m:
            pen += 4.0 * (zone.min_net_z_m - ro["net_z_m"])
        score = land_err + pen
        if score < best_err:
            best_err = score
            best = {
                "cmd_normal": n_hat.astype(np.float32),
                "cmd_vel": (v_sol * n_hat).astype(np.float32),
                "v_rkt_req_mps": float(v_sol),
                "v_out_mps": float(np.linalg.norm(vo)),
                "v_out_vec": vo.astype(np.float32),
                "pred_land_xy": ro["land_xy"],
                "pred_net_z_m": float(ro["net_z_m"]),
                "pred_apex_z_m": float(ro["apex_z_m"]),
                "pred_flight_t_s": float(ro["flight_t_s"]),
                "pred_legal": bool(ro["legal"]),
                "feasible": bool(ro["legal"] and land_err <= 1.85),
            }
        if fast and ro["legal"] and ro["net_z_m"] >= zone.min_net_z_m and land_err <= 0.65:
            break
    assert best is not None
    return best


def select_p3_interception_point(
    ball_pos: np.ndarray,
    ball_vel: np.ndarray,
    base_pos: np.ndarray,
    base_vel_xy: np.ndarray,
    *,
    z_min: float = 0.75,
    z_max: float = 2.08,
    max_t_s: float = 2.2,
    v_run_mps: float = 2.15,
) -> dict[str, Any]:
    """Robot-state-aware RK4 interception selector spanning full court `x in [-4.5, +1.35] m`."""
    p = np.asarray(ball_pos, dtype=np.float64).copy()
    v = np.asarray(ball_vel, dtype=np.float64).copy()
    dt = 0.015
    best_cand: dict[str, Any] | None = None
    best_score = 1e9
    t = 0.0
    for _ in range(int(max_t_s / dt)):
        # Advance RK4
        def acc(vel: np.ndarray) -> np.ndarray:
            s = math.sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2])
            return np.array([-SHUTTLE_DRAG_K * s * vel[0], -SHUTTLE_DRAG_K * s * vel[1], -9.81 - SHUTTLE_DRAG_K * s * vel[2]])

        k1p, k1v = v, acc(v)
        k2p, k2v = v + 0.5 * dt * k1v, acc(v + 0.5 * dt * k1v)
        k3p, k3v = v + 0.5 * dt * k2v, acc(v + 0.5 * dt * k2v)
        k4p, k4v = v + dt * k3v, acc(v + dt * k3v)
        p = p + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        v = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        t += dt
        if p[2] <= 0.15:
            break
        # Only intercept in the high airborne jump-smash band (`z > 1.50`) when in the attacking jump zone (`x >= +0.10 m`);
        # everywhere in backcourt/midcourt (`x < +0.10 m`), let the shuttle drop into the standing sweet-spot `z <= 1.48 m`!
        eff_z_max = z_max if (z_max > 1.56 and p[0] >= 0.10) else min(z_max, 1.48)
        if -4.40 <= p[0] <= NET_X_M - 0.15 and abs(p[1]) <= COURT_HALF_W_M + 0.15 and z_min <= p[2] <= eff_z_max and t >= 0.14:
            # Reachability margin from robot's current state (including 0.12 s braking lookahead)
            p_pred_dog = base_pos[:2] + base_vel_xy * 0.12
            # Stand ~0.35 m behind interception point
            dist = math.hypot((p[0] - 0.35) - float(p_pred_dog[0]), p[1] - float(p_pred_dog[1]))
            t_need = dist / v_run_mps + 0.16
            reach_pen = 6.0 * max(0.0, t_need - t) ** 2
            # Prefer high sweet-spot height (1.28 m for ground/overhead, or 1.78 m if airborne jump-smash in front zone)
            z_pref = 1.78 if (p[2] >= 1.56 and p[0] >= 0.10) else 1.28
            z_pen = 1.6 * (p[2] - z_pref) ** 2
            # Prefer taking the ball slightly earlier on descent (not scraping the floor!)
            late_pen = 0.25 * t
            score = reach_pen + z_pen + late_pen
            if score < best_score:
                best_score = score
                best_cand = {
                    "hit_pos_m": p.astype(np.float32).copy(),
                    "hit_vel_mps": v.astype(np.float32).copy(),
                    "t_hit_s": float(t),
                    "dist_to_dog_m": float(dist),
                    "feasible": bool(t >= t_need - 0.15),
                }
    if best_cand is None:
        return {
            "hit_pos_m": np.array([max(-3.8, min(1.1, float(p[0]))), max(-2.2, min(2.2, float(p[1]))), 1.15], dtype=np.float32),
            "hit_vel_mps": v.astype(np.float32),
            "t_hit_s": max(0.25, float(t)),
            "dist_to_dog_m": 2.0,
            "feasible": False,
        }
    return best_cand
