"""Optimal takeoff point planner for small-range move-to-takeoff + jump-spike.

Maps either:
  1) An expected/predicted 3D shuttle intercept point (x_ball, y_ball, z_ball), or
  2) A causal aerodynamic shuttle launch state (pos0, vel0) via RK4 drag integration, or
  3) Standard FIXED128 / INDEPENDENT512 court sweet-spot coordinates
to:
  - Virtual jump-spike anchor shift ``(delta_x, delta_y)`` (net-safety clamped!)
  - Optimal jump-entry / takeoff point ``(x_entry*, y_entry*, yaw*)``
  - Pre-handoff locomotion target ``(x_move_target*, y_move_target*, yaw*)``
    parameterized by ``t_handoff_init`` along the frozen policy's measured
    nominal approach curve.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


# Measured nominal geometry of the frozen V33d / G07 jump-spike policy on FIXED128:
#   t=0.00s: robot at (0.000, 0.000, 0.323), yaw=0.0 deg
#   t=1.00s: robot at (0.217, -0.001, 0.181), vx=+0.46 m/s
#   t=1.60s: robot at (0.485, 0.008, 0.194), vx=+0.41 m/s
#   t=1.80s: robot at (0.560, 0.013, 0.193), vx=+0.36 m/s
#   t=1.90s: robot at (0.595, 0.016, 0.191), vx=+0.32 m/s
#   t=2.00s: robot at (0.625, 0.013, 0.192), vx=+0.29 m/s  (shuttle launches!)
#   t=2.08s: robot at (0.647, 0.012, 0.191), vx=+0.20 m/s  (crouch starts!)
#   t=2.50s: takeoff at (0.677, -0.036, 0.427)
#   t=2.75s: airborne string strike at (1.123, 0.006, 1.816)
NOMINAL_GOAL_ANCHOR_M = (1.10, 0.0, 1.80)
NOMINAL_STRIKE_CENTER_M = (1.123, 0.006, 1.816)
NOMINAL_ENTRY_XY_M = (0.625, 0.013)
NOMINAL_TAKEOFF_XY_M = (0.677, -0.036)
NET_PLANE_X_M = 1.50

# Measured nominal (t_jump_s -> x_nom_m, y_nom_m, yaw_nom_rad) lookup table from
# real GPU PhysX rollout so any handoff time t_handoff_init maps cleanly to the
# optimal pre-jump target pose.
_NOMINAL_CURVE_T = np.array([0.00, 0.50, 1.00, 1.40, 1.60, 1.80, 1.90, 2.00], dtype=np.float64)
_NOMINAL_CURVE_X = np.array([0.000, 0.057, 0.217, 0.398, 0.485, 0.560, 0.595, 0.625], dtype=np.float64)
_NOMINAL_CURVE_Y = np.array([0.000, -0.023, -0.001, 0.006, 0.008, 0.013, 0.016, 0.013], dtype=np.float64)
_NOMINAL_CURVE_YAW = np.deg2rad(
    np.array([0.0, -1.76, -2.12, -3.90, -4.80, -5.30, -5.87, -6.44], dtype=np.float64)
)


@dataclass(frozen=True)
class TakeoffPlan:
    """Per-lane planned optimal takeoff & handoff coordinates (in env-local frame)."""

    delta_x_m: float
    delta_y_m: float
    virtual_goal_xyz_m: tuple[float, float, float]
    optimal_takeoff_xy_m: tuple[float, float]
    move_target_xy_m: tuple[float, float]
    move_target_yaw_rad: float
    t_handoff_init_s: float
    predicted_intercept_xyz_m: tuple[float, float, float]
    predicted_flight_time_s: float | None = None


def nominal_pose_at_clock(t_jump_s: float, *, align_yaw_to_zero: bool = True) -> tuple[float, float, float]:
    """Return nominal (x, y, yaw_rad) along the frozen jump-spike trajectory."""
    t_clamped = float(np.clip(t_jump_s, _NOMINAL_CURVE_T[0], _NOMINAL_CURVE_T[-1]))
    x = float(np.interp(t_clamped, _NOMINAL_CURVE_T, _NOMINAL_CURVE_X))
    y = float(np.interp(t_clamped, _NOMINAL_CURVE_T, _NOMINAL_CURVE_Y))
    yaw = 0.0 if align_yaw_to_zero else float(np.interp(t_clamped, _NOMINAL_CURVE_T, _NOMINAL_CURVE_YAW))
    return x, y, yaw


def predict_shuttle_intercept_rk4(
    pos0_m: Sequence[float],
    vel0_mps: Sequence[float],
    *,
    drag_k_per_m: float = 0.025442307692307695,
    gravity_mps2: float = 9.81,
    wind_mps: Sequence[float] = (0.0, 0.0, 0.0),
    target_z_m: float = 1.80,
    x_bounds_m: tuple[float, float] = (-1.50, 1.25),
    dt_s: float = 0.002,
    max_time_s: float = 2.0,
) -> tuple[np.ndarray, float, bool]:
    """Causal RK4 aerodynamic shuttle flight predictor matching PhysX drag_force.

    PhysX applies F_drag = -m * k * ||v_rel|| * v_rel, so:
        a = [0, 0, -g] - k * ||v - w|| * (v - w).
    Returns the descending (or closest-to-target_z) intercept point inside the
    own-court strike window ``x in x_bounds_m`` and its flight time.
    """
    p = np.asarray(pos0_m, dtype=np.float64).copy()
    v = np.asarray(vel0_mps, dtype=np.float64).copy()
    w = np.asarray(wind_mps, dtype=np.float64)
    g = np.array([0.0, 0.0, -gravity_mps2], dtype=np.float64)

    def accel(vel: np.ndarray) -> np.ndarray:
        vr = vel - w
        speed = math.sqrt(float(np.dot(vr, vr)))
        return g - drag_k_per_m * speed * vr

    best_p = p.copy()
    best_t = 0.0
    best_cost = float("inf")
    found_crossing = False

    steps = int(round(max_time_s / dt_s))
    prev_p = p.copy()
    prev_t = 0.0
    for s in range(1, steps + 1):
        # Classic RK4 integration
        k1_p, k1_v = v, accel(v)
        v2 = v + 0.5 * dt_s * k1_v
        k2_p, k2_v = v2, accel(v2)
        v3 = v + 0.5 * dt_s * k2_v
        k3_p, k3_v = v3, accel(v3)
        v4 = v + dt_s * k3_v
        k4_p, k4_v = v4, accel(v4)

        p = p + (dt_s / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        v = v + (dt_s / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        t = s * dt_s

        # Check descending crossing through target_z_m in own court
        if (
            x_bounds_m[0] <= p[0] <= x_bounds_m[1]
            and prev_p[2] >= target_z_m >= p[2]
            and v[2] <= 0.0
        ):
            denom = max(prev_p[2] - p[2], 1e-9)
            alpha = (prev_p[2] - target_z_m) / denom
            p_cross = prev_p + alpha * (p - prev_p)
            t_cross = prev_t + alpha * dt_s
            return p_cross, float(t_cross), True

        # Fallback: track closest point to target_z_m inside own court
        if x_bounds_m[0] <= p[0] <= x_bounds_m[1]:
            cost = abs(p[2] - target_z_m) + 0.05 * max(0.0, v[2])
            if cost < best_cost:
                best_cost = cost
                best_p = p.copy()
                best_t = t

        if p[2] <= 0.05:
            break
        prev_p = p.copy()
        prev_t = t

    return best_p, float(best_t), found_crossing


class OptimalTakeoffPlanner:
    """Computes net-safe optimal takeoff coordinates for arbitrary small-range targets."""

    def __init__(
        self,
        *,
        t_handoff_init_s: float = 1.65,
        align_yaw_to_zero: bool = True,
        delta_x_bounds_m: tuple[float, float] = (-0.80, 0.02),
        delta_y_bounds_m: tuple[float, float] = (-1.10, 1.10),
        max_takeoff_x_m: float = 0.68,
        physics_config_path: Path | None = None,
    ):
        self.t_handoff_init_s = float(t_handoff_init_s)
        self.align_yaw_to_zero = bool(align_yaw_to_zero)
        self.delta_x_bounds_m = (float(delta_x_bounds_m[0]), float(delta_x_bounds_m[1]))
        self.delta_y_bounds_m = (float(delta_y_bounds_m[0]), float(delta_y_bounds_m[1]))
        self.max_takeoff_x_m = float(max_takeoff_x_m)
        self.drag_k_per_m = 0.025442307692307695
        self.wind_mps = (0.0, 0.0, 0.0)
        if physics_config_path is not None and Path(physics_config_path).is_file():
            phys = json.loads(Path(physics_config_path).read_text())
            self.drag_k_per_m = float(phys.get("quadratic_drag_k_per_m", self.drag_k_per_m))
            self.wind_mps = tuple(float(x) for x in phys.get("wind_m_s", self.wind_mps))

    def plan_from_shift(
        self,
        delta_x_m: float = 0.0,
        delta_y_m: float = 0.0,
        *,
        t_handoff_init_s: float | None = None,
    ) -> TakeoffPlan:
        """Compute optimal takeoff and move-target pose for a court frame shift."""
        t_h = self.t_handoff_init_s if t_handoff_init_s is None else float(t_handoff_init_s)
        dx = float(np.clip(delta_x_m, self.delta_x_bounds_m[0], self.delta_x_bounds_m[1]))
        dy = float(np.clip(delta_y_m, self.delta_y_bounds_m[0], self.delta_y_bounds_m[1]))

        # Hard net-safety guard: optimal takeoff point must stay safely on own side of net.
        max_dx_net = self.max_takeoff_x_m - NOMINAL_TAKEOFF_XY_M[0]
        dx = min(dx, max_dx_net)

        x_nom, y_nom, yaw_nom = nominal_pose_at_clock(t_h, align_yaw_to_zero=self.align_yaw_to_zero)
        virtual_goal = (
            NOMINAL_GOAL_ANCHOR_M[0] + dx,
            NOMINAL_GOAL_ANCHOR_M[1] + dy,
            NOMINAL_GOAL_ANCHOR_M[2],
        )
        optimal_takeoff = (NOMINAL_TAKEOFF_XY_M[0] + dx, NOMINAL_TAKEOFF_XY_M[1] + dy)
        move_target = (x_nom + dx, y_nom + dy)
        strike_est = (
            NOMINAL_STRIKE_CENTER_M[0] + dx,
            NOMINAL_STRIKE_CENTER_M[1] + dy,
            NOMINAL_STRIKE_CENTER_M[2],
        )
        return TakeoffPlan(
            delta_x_m=dx,
            delta_y_m=dy,
            virtual_goal_xyz_m=virtual_goal,
            optimal_takeoff_xy_m=optimal_takeoff,
            move_target_xy_m=move_target,
            move_target_yaw_rad=yaw_nom,
            t_handoff_init_s=t_h,
            predicted_intercept_xyz_m=strike_est,
        )

    def plan_from_intercept_point(
        self,
        intercept_xyz_m: Sequence[float],
        *,
        t_handoff_init_s: float | None = None,
    ) -> TakeoffPlan:
        """Compute optimal takeoff point directly from a desired 3D ball intercept point."""
        dx = float(intercept_xyz_m[0]) - NOMINAL_STRIKE_CENTER_M[0]
        dy = float(intercept_xyz_m[1]) - NOMINAL_STRIKE_CENTER_M[1]
        plan = self.plan_from_shift(dx, dy, t_handoff_init_s=t_handoff_init_s)
        return TakeoffPlan(
            delta_x_m=plan.delta_x_m,
            delta_y_m=plan.delta_y_m,
            virtual_goal_xyz_m=plan.virtual_goal_xyz_m,
            optimal_takeoff_xy_m=plan.optimal_takeoff_xy_m,
            move_target_xy_m=plan.move_target_xy_m,
            move_target_yaw_rad=plan.move_target_yaw_rad,
            t_handoff_init_s=plan.t_handoff_init_s,
            predicted_intercept_xyz_m=(
                float(intercept_xyz_m[0]),
                float(intercept_xyz_m[1]),
                float(intercept_xyz_m[2]),
            ),
        )

    def plan_from_shuttle_launch(
        self,
        pos0_m: Sequence[float],
        vel0_mps: Sequence[float],
        *,
        t_handoff_init_s: float | None = None,
    ) -> TakeoffPlan:
        """Causally predict shuttle intercept via RK4 drag model and plan optimal takeoff."""
        p_int, t_int, _ = predict_shuttle_intercept_rk4(
            pos0_m,
            vel0_mps,
            drag_k_per_m=self.drag_k_per_m,
            wind_mps=self.wind_mps,
            target_z_m=NOMINAL_STRIKE_CENTER_M[2],
        )
        plan = self.plan_from_intercept_point(p_int, t_handoff_init_s=t_handoff_init_s)
        return TakeoffPlan(
            delta_x_m=plan.delta_x_m,
            delta_y_m=plan.delta_y_m,
            virtual_goal_xyz_m=plan.virtual_goal_xyz_m,
            optimal_takeoff_xy_m=plan.optimal_takeoff_xy_m,
            move_target_xy_m=plan.move_target_xy_m,
            move_target_yaw_rad=plan.move_target_yaw_rad,
            t_handoff_init_s=plan.t_handoff_init_s,
            predicted_intercept_xyz_m=(float(p_int[0]), float(p_int[1]), float(p_int[2])),
            predicted_flight_time_s=float(t_int),
        )


def pack_plans_to_tensors(plans: Sequence[TakeoffPlan], device: torch.device) -> dict[str, torch.Tensor]:
    """Batch a list of per-lane TakeoffPlans into GPU/CPU tensors."""
    return {
        "delta_xy": torch.tensor(
            [[p.delta_x_m, p.delta_y_m] for p in plans], dtype=torch.float32, device=device
        ),
        "virtual_goal": torch.tensor(
            [list(p.virtual_goal_xyz_m) for p in plans], dtype=torch.float32, device=device
        ),
        "optimal_takeoff_xy": torch.tensor(
            [list(p.optimal_takeoff_xy_m) for p in plans], dtype=torch.float32, device=device
        ),
        "move_target_xy": torch.tensor(
            [list(p.move_target_xy_m) for p in plans], dtype=torch.float32, device=device
        ),
        "move_target_yaw": torch.tensor(
            [p.move_target_yaw_rad for p in plans], dtype=torch.float32, device=device
        ),
        "t_handoff_init": torch.tensor(
            [p.t_handoff_init_s for p in plans], dtype=torch.float32, device=device
        ),
    }
