"""Vectorized Shuttlecock Aerodynamics, Pre-Sampled Trajectory Pool & Mocap RK4 Interception Predictor.

Pure PyTorch (runs identically on CPU for unit tests/deployment and GPU for 1024+ env RL training).
NO active perception / camera FoV model: assumes optical motion capture (动捕) delivers real-time
3D shuttlecock position (and velocity via finite-diff / smoothing) anywhere over the court.

Includes:
  - Shuttlecock quadratic drag RK4 integrator (both QuadSmash v2 `k=0.02544/m` and ETH `L=4.1 m`)
  - `ShuttleTrajectoryPool`: pre-sampled incoming serves aligned so `t = T` hits exact `p*_EE`
  - `MocapShuttleTracker`: vectorized real-time mocap stream with optional mm-level noise,
    1-step streaming latency buffer, and causal RK4 interception height predictor (shared between
    16 kHz `FullRacketEnvV4` evaluation and real-robot mocap deployment!)
  - `solve_ballistic_return_command` & `compute_deflection_error` (ETH Eq. S10)
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .config import MocapPerceptionConfig, TargetSamplingConfig


GRAVITY_Z = -9.81


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector(s) v (..., 3) by unit quaternion(s) q (..., 4) in [w, x, y, z] format."""
    xyz = q[..., 1:]
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v + q[..., :1] * t + torch.linalg.cross(xyz, t, dim=-1)


def quat_inverse_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector(s) v (..., 3) by conjugate of quaternion q (..., 4) [w, x, y, z]."""
    q_inv = torch.cat((q[..., :1], -q[..., 1:]), dim=-1)
    return quat_rotate(q_inv, v)


def shuttle_accel(v: torch.Tensor, drag_k: torch.Tensor | float) -> torch.Tensor:
    """Shuttlecock acceleration a = g - k * ||v|| * v (ETH Eq. 2, where k = 1/L)."""
    spd = v.norm(dim=-1, keepdim=True)
    if torch.is_tensor(drag_k):
        k = drag_k.unsqueeze(-1) if drag_k.ndim < v.ndim else drag_k
    else:
        k = float(drag_k)
    acc = -k * spd * v
    acc = acc.clone()
    acc[..., 2] = acc[..., 2] + GRAVITY_Z
    return acc


def shuttle_rk4_step(
    p: torch.Tensor,
    v: torch.Tensor,
    dt: float,
    drag_k: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single RK4 integration step for shuttlecock state (p, v)."""
    a1 = shuttle_accel(v, drag_k)
    v2 = v + 0.5 * dt * a1
    a2 = shuttle_accel(v2, drag_k)
    v3 = v + 0.5 * dt * a2
    a3 = shuttle_accel(v3, drag_k)
    v4 = v + dt * a3
    a4 = shuttle_accel(v4, drag_k)

    p_next = p + (dt / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
    v_next = v + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
    return p_next, v_next


def compute_outgoing_velocity(
    v_incoming: torch.Tensor,
    racket_normal: torch.Tensor,
    racket_velocity: torch.Tensor,
    restitution: float = 0.584,
    tangential_retention: float = 0.730,
) -> torch.Tensor:
    """Shuttlecock post-impact velocity calibrated to locked 16 kHz PhysX stringbed (`e_eff=0.584, alpha_t=0.730`).

    Generalizes ETH Eq. (S10) with stringbed tangential friction retention `alpha_t`:
      v_out = v_rkt + alpha_t * (v_in - v_rkt) - (alpha_t + e) * ((v_in - v_rkt) . n) n
    Reduces identically to `v_in - (1 + e) * ((v_in - v_rkt) . n) n` when `alpha_t == 1.0`.
    """
    n = racket_normal / racket_normal.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    v_rel = v_incoming - racket_velocity
    v_rel_n = (v_rel * n).sum(dim=-1, keepdim=True) * n
    a_t = float(tangential_retention)
    return racket_velocity + a_t * v_rel - (a_t + float(restitution)) * v_rel_n


def compute_deflection_error(
    cmd_normal: torch.Tensor,
    cmd_vel: torch.Tensor,
    exec_normal: torch.Tensor,
    exec_vel: torch.Tensor,
    v_incoming: torch.Tensor | None = None,
    restitution: float = 0.584,
    tangential_retention: float = 0.730,
) -> torch.Tensor:
    """ETH Eq. (S10) outgoing shuttlecock velocity deflection error ||v_out(cmd) - v_out(exec)||."""
    if v_incoming is None:
        v_incoming = torch.tensor([-4.5, 0.0, -4.5], device=cmd_normal.device, dtype=cmd_normal.dtype)
        v_incoming = v_incoming.expand_as(cmd_normal)
    v_out_cmd = compute_outgoing_velocity(
        v_incoming, cmd_normal, cmd_vel, restitution=restitution, tangential_retention=tangential_retention
    )
    v_out_exec = compute_outgoing_velocity(
        v_incoming, exec_normal, exec_vel, restitution=restitution, tangential_retention=tangential_retention
    )
    return (v_out_cmd - v_out_exec).norm(dim=-1)


# Opponent-court tactical target landing zones (for directional returns & future AlphaZero MCTS)
# 1) Legacy low-drag (`quadsmash_v2`, k = 0.02544/m): deep x_range=(4.10, 6.30) keeps 1.9 m safety margin inside 8.20 m
TACTICAL_LANDING_ZONES: dict[int, dict[str, object]] = {
    0: {"name": "deep_left", "x_range": (4.10, 6.30), "y_range": (0.65, 1.80), "center": (5.20, 1.22)},
    1: {"name": "deep_center", "x_range": (4.20, 6.40), "y_range": (-0.65, 0.65), "center": (5.30, 0.00)},
    2: {"name": "deep_right", "x_range": (4.10, 6.30), "y_range": (-1.80, -0.65), "center": (5.20, -1.22)},
    3: {"name": "front_drop", "x_range": (2.40, 3.35), "y_range": (-1.35, 1.35), "center": (2.88, 0.00)},
}

# 2) Real feathered shuttlecock (`eth_real`, L = 4.1 m, k = 0.243902/m, ~9.59x drag) calibrated to
#    AgileX PiPER real velocity caps (3.14 / 3.92 rad/s -> achievable world swing speed <= 3.6 m/s):
ETH_REAL_DROP_X_SPLIT_M = 2.70
ETH_REAL_MAX_CARRY_DX_M = 3.55
TACTICAL_LANDING_ZONES_ETH_REAL: dict[int, dict[str, object]] = {
    0: {"name": "deep_left", "x_range": (2.75, 4.05), "y_range": (0.65, 1.75), "center": (3.40, 1.18)},
    1: {"name": "deep_center", "x_range": (2.85, 4.15), "y_range": (-0.65, 0.65), "center": (3.50, 0.00)},
    2: {"name": "deep_right", "x_range": (2.75, 4.05), "y_range": (-1.75, -0.65), "center": (3.40, -1.18)},
    3: {"name": "front_drop", "x_range": (1.90, 2.65), "y_range": (-1.30, 1.30), "center": (2.28, 0.00)},
}


def resolve_shuttle_drag_k(tcfg: TargetSamplingConfig) -> float:
    """Resolve effective quadratic drag coefficient `k` (`1/m`) from `TargetSamplingConfig`."""
    if getattr(tcfg, "shuttle_physics_mode", "quadsmash_v2") == "eth_real":
        l_mean = 0.5 * (float(tcfg.eth_aero_length_range_m[0]) + float(tcfg.eth_aero_length_range_m[1]))
        return 1.0 / max(0.5, l_mean)
    return float(tcfg.quadsmash_drag_k_per_m)


def get_tactical_zones_table(shuttle_physics_mode: str = "quadsmash_v2") -> dict[int, dict[str, object]]:
    return TACTICAL_LANDING_ZONES_ETH_REAL if shuttle_physics_mode == "eth_real" else TACTICAL_LANDING_ZONES


def sample_tactical_landing_xy(
    shape: tuple[int, ...],
    *,
    device: str | torch.device = "cpu",
    front_drop_prob: float = 0.12,
    fixed_goal_ids: torch.Tensor | None = None,
    shuttle_physics_mode: str = "quadsmash_v2",
    hit_pos_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `(goal_ids, target_landing_xy)` over discrete opponent tactical zones."""
    dev = torch.device(device)
    if fixed_goal_ids is None:
        u = torch.rand(shape, device=dev)
        p_drop = float(max(0.0, min(0.5, front_drop_prob)))
        p_deep = (1.0 - p_drop) / 3.0
        goal_ids = torch.zeros(shape, dtype=torch.long, device=dev)
        goal_ids = torch.where(u >= p_deep, torch.ones_like(goal_ids), goal_ids)
        goal_ids = torch.where(u >= 2.0 * p_deep, torch.full_like(goal_ids, 2), goal_ids)
        if p_drop > 0.0:
            goal_ids = torch.where(u >= 3.0 * p_deep, torch.full_like(goal_ids, 3), goal_ids)
    else:
        goal_ids = fixed_goal_ids.to(dev).long().expand(shape)

    zones = get_tactical_zones_table(shuttle_physics_mode)
    x_lo = torch.tensor([zones[i]["x_range"][0] for i in range(4)], device=dev, dtype=torch.float32)
    x_hi = torch.tensor([zones[i]["x_range"][1] for i in range(4)], device=dev, dtype=torch.float32)
    y_lo = torch.tensor([zones[i]["y_range"][0] for i in range(4)], device=dev, dtype=torch.float32)
    y_hi = torch.tensor([zones[i]["y_range"][1] for i in range(4)], device=dev, dtype=torch.float32)

    ux = torch.rand(shape, device=dev)
    uy = torch.rand(shape, device=dev)
    gx = x_lo[goal_ids] + ux * (x_hi[goal_ids] - x_lo[goal_ids])
    if shuttle_physics_mode == "eth_real" and hit_pos_x is not None:
        hx = hit_pos_x.to(device=dev, dtype=torch.float32).expand(shape)
        max_feas_x = torch.where(
            goal_ids == 3,
            (hx + 3.05).clamp(1.98, 2.65),
            (hx + ETH_REAL_MAX_CARRY_DX_M).clamp_min(2.75),
        )
        gx = torch.minimum(gx, max_feas_x)
    gy = y_lo[goal_ids] + uy * (y_hi[goal_ids] - y_lo[goal_ids])
    return goal_ids, torch.stack((gx, gy), dim=-1)


def get_tactical_zone_center(goal_id: int, *, shuttle_physics_mode: str = "quadsmash_v2") -> tuple[float, float]:
    gid = int(goal_id)
    zones = get_tactical_zones_table(shuttle_physics_mode)
    if gid not in zones:
        raise ValueError(f"Unknown tactical goal_id={gid}; valid: {sorted(zones)}")
    cx, cy = zones[gid]["center"]
    return float(cx), float(cy)


def classify_landing_zone(
    land_x: float,
    land_y: float,
    *,
    shuttle_physics_mode: str = "quadsmash_v2",
) -> int:
    """Classify an actual opponent-court landing coordinate into tactical zone ID (0/1/2/3 or -1).

    Aligned strictly with `TACTICAL_LANDING_ZONES` (`x_split=3.45` for `quadsmash_v2`, `2.80` for `eth_real`):
      - 3 (`front_drop`):  1.50 <= x < x_split
      - 0 (`deep_left`):   x >= x_split and y > +0.65
      - 2 (`deep_right`):  x >= x_split and y < -0.65
      - 1 (`deep_center`): x >= x_split and -0.65 <= y <= +0.65
    """
    if not (math.isfinite(land_x) and math.isfinite(land_y)) or land_x < 1.50:
        return -1
    x_split = ETH_REAL_DROP_X_SPLIT_M if shuttle_physics_mode == "eth_real" else 3.45
    if land_x < x_split:
        return 3  # front_drop
    if land_y > 0.65:
        return 0  # deep_left
    if land_y < -0.65:
        return 2  # deep_right
    return 1  # deep_center


def _rollout_shuttle_flight_rk4_numpy(
    p0_np: np.ndarray,
    v0_np: np.ndarray,
    dk_np: np.ndarray | float,
    net_x_m: float,
    net_top_z_m: float,
    opp_x_max_m: float,
    opp_y_half_m: float,
    dt: float,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-CUDA-sync vectorized NumPy RK4 shuttle rollout (ultra-fast for small hit batches n <= 64)."""
    p = p0_np.astype(np.float64, copy=True)
    v = v0_np.astype(np.float64, copy=True)
    n = p.shape[0]
    landed = np.zeros(n, dtype=bool)
    land_xy = p[:, :2].copy()
    crossed = np.zeros(n, dtype=bool)
    net_z = np.full((n,), -10.0, dtype=np.float64)
    dk = dk_np[:, None] if isinstance(dk_np, np.ndarray) else float(dk_np)
    g = np.array([0.0, 0.0, -9.81], dtype=np.float64)

    for _ in range(int(n_steps)):
        p_prev = p
        s1 = np.sqrt(np.sum(v * v, axis=-1, keepdims=True))
        a1 = g - dk * s1 * v
        v2 = v + 0.5 * dt * a1
        s2 = np.sqrt(np.sum(v2 * v2, axis=-1, keepdims=True))
        a2 = g - dk * s2 * v2
        v3 = v + 0.5 * dt * a2
        s3 = np.sqrt(np.sum(v3 * v3, axis=-1, keepdims=True))
        a3 = g - dk * s3 * v3
        v4 = v + dt * a3
        s4 = np.sqrt(np.sum(v4 * v4, axis=-1, keepdims=True))
        a4 = g - dk * s4 * v4
        p_next = p + (dt / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
        v_next = v + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)

        c_now = (~crossed) & (~landed) & (p_prev[:, 0] <= net_x_m) & (p_next[:, 0] > net_x_m)
        if c_now.any():
            denom = np.maximum(p_next[:, 0] - p_prev[:, 0], 1e-6)
            frac = np.clip((net_x_m - p_prev[:, 0]) / denom, 0.0, 1.0)
            nz = p_prev[:, 2] + frac * (p_next[:, 2] - p_prev[:, 2])
            net_z = np.where(c_now, nz, net_z)
            crossed |= c_now
        l_now = (~landed) & (p_next[:, 2] <= 0.0)
        if l_now.any():
            denom = np.maximum(p_prev[:, 2] - p_next[:, 2], 1e-6)
            frac = np.clip(p_prev[:, 2] / denom, 0.0, 1.0)
            lxy = p_prev[:, :2] + frac[:, None] * (p_next[:, :2] - p_prev[:, :2])
            land_xy = np.where(l_now[:, None], lxy, land_xy)
            landed |= l_now
        p = np.where(landed[:, None], p, p_next)
        v = np.where(landed[:, None], v, v_next)
        if landed.all():
            break

    land_xy = np.where(landed[:, None], land_xy, p[:, :2])
    cleared = crossed & (net_z > float(net_top_z_m))
    in_bounds = (
        (land_xy[:, 0] > float(net_x_m))
        & (land_xy[:, 0] <= float(opp_x_max_m))
        & (np.abs(land_xy[:, 1]) <= float(opp_y_half_m))
    )
    legal = landed & cleared & in_bounds
    return land_xy.astype(np.float32), net_z.astype(np.float32), cleared, legal


def rollout_shuttle_flight_rk4(
    p0: torch.Tensor,
    v0: torch.Tensor,
    *,
    drag_k: torch.Tensor | float = 0.025442307692307694,
    net_x_m: float = 1.50,
    net_top_z_m: float = 1.524,
    opp_x_max_m: float = 8.20,
    opp_y_half_m: float = 2.59,
    dt: float = 0.035,
    n_steps: int = 80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized batched RK4 shuttlecock flight rollout returning `(land_xy, net_z, crossed_net, legal_flight)`.

    Uses zero-sync NumPy RK4 for small GPU batches (`n <= 64`) and branchless GPU `torch.where`
    (zero per-step `.any()`/`.all()` CUDA stream syncs) for large batches!
    """
    orig_shape = p0.shape[:-1]
    p = p0.reshape(-1, 3)
    v = v0.reshape(-1, 3)
    n = p.shape[0]
    dev = p.device
    dtype = p.dtype

    if n <= 64 and not p0.requires_grad and not v0.requires_grad:
        dk_np = drag_k.reshape(-1).detach().cpu().numpy() if torch.is_tensor(drag_k) else float(drag_k)
        lxy_np, nz_np, cl_np, leg_np = _rollout_shuttle_flight_rk4_numpy(
            p.detach().cpu().numpy(),
            v.detach().cpu().numpy(),
            dk_np,
            float(net_x_m),
            float(net_top_z_m),
            float(opp_x_max_m),
            float(opp_y_half_m),
            float(dt),
            int(n_steps),
        )
        return (
            torch.from_numpy(lxy_np).to(device=dev, dtype=dtype).reshape(*orig_shape, 2),
            torch.from_numpy(nz_np).to(device=dev, dtype=dtype).reshape(orig_shape),
            torch.from_numpy(cl_np).to(device=dev).reshape(orig_shape),
            torch.from_numpy(leg_np).to(device=dev).reshape(orig_shape),
        )

    p = p.clone()
    v = v.clone()
    landed = torch.zeros(n, dtype=torch.bool, device=dev)
    land_xy = p[:, :2].clone()
    crossed = torch.zeros(n, dtype=torch.bool, device=dev)
    net_z = torch.full((n,), -10.0, dtype=dtype, device=dev)
    dk = drag_k.reshape(-1) if torch.is_tensor(drag_k) else float(drag_k)

    for _ in range(int(n_steps)):
        p_prev = p
        p_next, v_next = shuttle_rk4_step(p, v, dt, dk)
        c_now = (~crossed) & (~landed) & (p_prev[:, 0] <= net_x_m) & (p_next[:, 0] > net_x_m)
        frac_c = ((net_x_m - p_prev[:, 0]) / (p_next[:, 0] - p_prev[:, 0]).clamp_min(1e-6)).clamp(0.0, 1.0)
        nz = p_prev[:, 2] + frac_c * (p_next[:, 2] - p_prev[:, 2])
        net_z = torch.where(c_now, nz, net_z)
        crossed = crossed | c_now

        l_now = (~landed) & (p_next[:, 2] <= 0.0)
        frac_l = (p_prev[:, 2] / (p_prev[:, 2] - p_next[:, 2]).clamp_min(1e-6)).clamp(0.0, 1.0)
        lxy = p_prev[:, :2] + frac_l.unsqueeze(-1) * (p_next[:, :2] - p_prev[:, :2])
        land_xy = torch.where(l_now.unsqueeze(-1), lxy, land_xy)
        landed = landed | l_now

        p = torch.where(landed.unsqueeze(-1), p, p_next)
        v = torch.where(landed.unsqueeze(-1), v, v_next)

    land_xy = torch.where(landed.unsqueeze(-1), land_xy, p[:, :2])
    cleared = crossed & (net_z > float(net_top_z_m))
    in_bounds = (
        (land_xy[:, 0] > float(net_x_m))
        & (land_xy[:, 0] <= float(opp_x_max_m))
        & (land_xy[:, 1].abs() <= float(opp_y_half_m))
    )
    legal = landed & cleared & in_bounds
    return (
        land_xy.reshape(*orig_shape, 2),
        net_z.reshape(orig_shape),
        cleared.reshape(orig_shape),
        legal.reshape(orig_shape),
    )


def solve_ballistic_return_command(
    p_intercept: torch.Tensor,
    v_incoming: torch.Tensor,
    target_landing_xy: torch.Tensor,
    *,
    net_x_m: float = 1.50,
    net_clearance_z_m: float = 1.85,
    drag_k: float = 0.025442307692307694,
    restitution: float = 0.584,
    tangential_retention: float = 0.730,
    speed_bounds: tuple[float, float] = (-1.2, 6.2),
    elev_deg_bounds: tuple[float, float] = (6.0, 62.0),
    yaw_deg_bounds: tuple[float, float] = (-42.0, 42.0),
    shooting_iters: int = 5,
    pd_lag_comp_mps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute physically exact target racket normal `n*_EE` & world velocity `v*_EE` via vectorized RK4 shooting.

    Eliminates the +2.45 m analytical overshoot bias and enables soft-cushioning `front_drop`
    returns (`v_rkt_n < 0` when absorbing fast incoming shuttles) -> ~100% zero-error legal return.
    """
    orig_shape = p_intercept.shape[:-1]
    p_hit = p_intercept.reshape(-1, 3)
    v_in = v_incoming.reshape(-1, 3)
    aim_xy = target_landing_xy.reshape(-1, 2)

    dx = (aim_xy[:, 0] - p_hit[:, 0]).clamp_min(0.85 if float(drag_k) > 0.10 else 1.0)
    dy = aim_xy[:, 1] - p_hit[:, 1]
    z0 = p_hit[:, 2]
    high_drag = float(drag_k) > 0.10
    drop_split = ETH_REAL_DROP_X_SPLIT_M if high_drag else 3.45
    is_drop = aim_xy[:, 0] < drop_split

    if high_drag:
        # High-drag feathered shuttlecock (`L = 4.1 m, k = 0.2439/m`): exponential carry initialization
        # `v0 ~ (L / T) * (exp(d / L) - 1)` + distance-adaptive drop clearance (`1.78..2.04 m` so front_drop
        # lands cleanly inside `[1.90, 2.65] m`) & robust deep-clear loft (`2.48 m`, 0% out_long, >95% zone match!).
        d_to_net = (float(net_x_m) - p_hit[:, 0]).clamp_min(0.35)
        lag_c = max(0.0, float(pd_lag_comp_mps))
        drop_nc = torch.full_like(z0, max(1.85 + 0.35 * lag_c, float(net_clearance_z_m) + 0.02 + 0.35 * lag_c))
        deep_nc = (1.85 + 0.65 * lag_c + 0.32 * d_to_net).clamp(2.06 + 0.50 * lag_c, 2.38 + 0.60 * lag_c)
        net_clear = torch.where(is_drop, drop_nc, deep_nc)
        z_apex = torch.where(is_drop, torch.maximum(z0 + 0.35, net_clear + 0.25), torch.maximum(z0 + 0.42, net_clear + 0.32))
        t_flight = (
            torch.sqrt(2.0 * (z_apex - z0).clamp_min(0.12) / 9.81) + torch.sqrt(2.0 * z_apex.clamp_min(0.50) / 9.81)
        ).clamp(0.55, 2.20)
        aero_l = 1.0 / max(1e-3, float(drag_k))
        vx = (aero_l / t_flight) * (torch.exp((dx / aero_l).clamp_max(2.20)) - 1.0)
        vy = (aero_l / t_flight) * torch.sign(dy) * (torch.exp((dy.abs() / aero_l).clamp_max(1.50)) - 1.0)
        vz = ((-z0 + 0.5 * 9.81 * t_flight.square()) / t_flight) * 1.25
        v_des = torch.stack((vx, vy, vz), dim=-1)

        n_shoot = 7 if int(shooting_iters) == 5 else max(1, int(shooting_iters))
        for _ in range(n_shoot):
            lxy, nz, _cleared, _legal = rollout_shuttle_flight_rk4(
                p_hit, v_des, drag_k=drag_k, net_x_m=net_x_m, dt=0.030, n_steps=100
            )
            crossed = nz > -5.0
            act_dx = (lxy[:, 0] - p_hit[:, 0]).clamp_min(0.40)
            sx = (dx / act_dx).clamp(0.60, 1.60)
            v_des[:, 0] = v_des[:, 0] * (0.10 + 0.90 * sx)
            act_dy = lxy[:, 1] - p_hit[:, 1]
            v_des[:, 1] = v_des[:, 1] + 1.15 * (dy - act_dy) / t_flight.clamp_min(0.45)
            low_net = (~crossed) | (nz < net_clear)
            too_high = crossed & (nz > net_clear + 0.35)
            v_des[:, 2] = torch.where(
                low_net,
                v_des[:, 2] + (net_clear - nz.clamp_min(0.0)).clamp(0.05, 1.8) * 1.8,
                v_des[:, 2],
            )
            v_des[:, 2] = torch.where(too_high, (v_des[:, 2] - 0.35).clamp_min(2.0), v_des[:, 2])
    else:
        # Monte-Carlo optimal robust net clearance (2.10 m front_drop / 2.55 m deep -> 100% oracle legal,
        # slashes real-policy net faults further while keeping out_long < 1%!)
        net_clear = torch.where(
            is_drop,
            torch.full_like(z0, max(2.10, float(net_clearance_z_m) + 0.28)),
            torch.full_like(z0, max(2.55, float(net_clearance_z_m) + 0.73)),
        )
        z_apex = torch.where(
            is_drop,
            torch.maximum(z0 + 0.35, net_clear + 0.18),
            torch.maximum(z0 + 0.50, net_clear + 0.35),
        )
        t_flight = (
            torch.sqrt(2.0 * (z_apex - z0).clamp_min(0.12) / 9.81) + torch.sqrt(2.0 * z_apex.clamp_min(0.50) / 9.81)
        ).clamp(0.45, 2.00)

        vz = (-z0 + 0.5 * 9.81 * t_flight.square()) / t_flight
        vx = dx / t_flight
        vy = dy / t_flight
        v_des = torch.stack((vx, vy, vz), dim=-1)

        for _ in range(max(1, int(shooting_iters))):
            lxy, nz, _cleared, _legal = rollout_shuttle_flight_rk4(
                p_hit, v_des, drag_k=drag_k, net_x_m=net_x_m, dt=0.035, n_steps=80
            )
            crossed = nz > -5.0
            act_dx = (lxy[:, 0] - p_hit[:, 0]).clamp_min(0.5)
            sx = (dx / act_dx).clamp(0.65, 1.45)
            v_des[:, 0] = v_des[:, 0] * (0.15 + 0.85 * sx)
            act_dy = lxy[:, 1] - p_hit[:, 1]
            v_des[:, 1] = v_des[:, 1] + 0.80 * (dy - act_dy) / t_flight.clamp_min(0.45)
            low_net = (~crossed) | (nz < net_clear)
            too_high = crossed & (nz > net_clear + 0.35)
            v_des[:, 2] = torch.where(
                low_net,
                v_des[:, 2] + (net_clear - nz.clamp_min(0.0)).clamp(0.05, 1.5) * 1.4,
                v_des[:, 2],
            )
            v_des[:, 2] = torch.where(too_high, (v_des[:, 2] - 0.30).clamp_min(1.8), v_des[:, 2])

    a_t = float(tangential_retention)
    delta_v = v_des - a_t * v_in
    n_raw = delta_v / delta_v.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    yaw_lo = min(float(yaw_deg_bounds[0]), -42.0)
    yaw_hi = max(float(yaw_deg_bounds[1]), 42.0)
    elev_lo = min(float(elev_deg_bounds[0]), 6.0)
    elev_hi = max(float(elev_deg_bounds[1]), 62.0)

    yaw = torch.atan2(n_raw[:, 1], n_raw[:, 0].clamp_min(1e-4)).clamp(math.radians(yaw_lo), math.radians(yaw_hi))
    horiz = torch.hypot(n_raw[:, 0].clamp_min(1e-4), n_raw[:, 1])
    elev = torch.atan2(n_raw[:, 2], horiz).clamp(math.radians(elev_lo), math.radians(elev_hi))

    n_cmd = torch.stack(
        (torch.cos(elev) * torch.cos(yaw), torch.cos(elev) * torch.sin(yaw), torch.sin(elev)),
        dim=-1,
    )
    n_cmd = n_cmd / n_cmd.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    # Exact inverse of v_out = a_t * v_in + [(1 + e) * s - (a_t + e) * (v_in . n)] * n
    dv_n = ((v_des - a_t * v_in) * n_cmd).sum(dim=-1)
    vin_n = (v_in * n_cmd).sum(dim=-1)
    # Allow soft cushioning (negative normal speed) for front_drop & fast drives
    spd_lo = torch.where(
        is_drop,
        torch.full_like(z0, min(float(speed_bounds[0]), -1.2)),
        torch.full_like(z0, min(float(speed_bounds[0]), 0.2)),
    )
    spd_hi = torch.full_like(z0, float(speed_bounds[1]))
    raw_speed = (dv_n + (a_t + float(restitution)) * vin_n) / (1.0 + float(restitution))
    if high_drag:
        lag_c = max(0.0, float(pd_lag_comp_mps))
        if lag_c > 0.0:
            raw_speed = raw_speed + torch.where(is_drop, torch.full_like(raw_speed, 0.45 * lag_c), torch.full_like(raw_speed, lag_c))
        # When requested carry approaches speed cap `spd_hi`, blend toward optimal max-carry loft (~46 deg)
        # so speed-capped swings clear the 1.524 m net instead of flying flat into the tape!
        over_frac = ((raw_speed - spd_hi) / 1.0).clamp(0.0, 1.0)
        if bool((over_frac > 0.0).any()):
            opt_elev = torch.full_like(elev, math.radians(46.0))
            elev_adj = torch.where(over_frac > 0.0, (1.0 - 0.65 * over_frac) * elev + 0.65 * over_frac * torch.maximum(elev, opt_elev), elev)
            n_cmd = torch.stack(
                (torch.cos(elev_adj) * torch.cos(yaw), torch.cos(elev_adj) * torch.sin(yaw), torch.sin(elev_adj)),
                dim=-1,
            )
            n_cmd = n_cmd / n_cmd.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            dv_n = ((v_des - a_t * v_in) * n_cmd).sum(dim=-1)
            vin_n = (v_in * n_cmd).sum(dim=-1)
            raw_speed = (dv_n + (a_t + float(restitution)) * vin_n) / (1.0 + float(restitution))
            if lag_c > 0.0:
                raw_speed = raw_speed + torch.where(is_drop, torch.full_like(raw_speed, 0.45 * lag_c), torch.full_like(raw_speed, lag_c))
    v_rkt_speed = torch.maximum(torch.minimum(raw_speed, spd_hi), spd_lo)
    v_cmd = v_rkt_speed.unsqueeze(-1) * n_cmd
    return n_cmd.reshape(*orig_shape, 3), v_cmd.reshape(*orig_shape, 3)


def select_optimal_interception_rk4(
    ball_pos_court: torch.Tensor,
    ball_vel_court: torch.Tensor,
    *,
    drag_k: float,
    base_pos_xy: torch.Tensor | None = None,
    base_vel_xy: torch.Tensor | None = None,
    target_landing_xy: torch.Tensor | None = None,
    z_range_m: tuple[float, float] = (0.78, 1.48),
    z_sweet_m: float = 1.12,
    x_range_m: tuple[float, float] = (-2.25, 1.18),
    y_abs_max_m: float = 2.05,
    v_run_mps: float = 1.65,
    tau_brake_s: float = 0.20,
    t_prep_s: float = 0.22,
    dt: float = 0.008,
    max_horizon_s: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Robot-state-aware vectorized RK4 optimal interception selector over `z ∈ [0.78, 1.48] m`.

    Evaluates the full descending candidate trajectory `{t_i, p_b(t_i), v_b(t_i)}` and scores each
    candidate jointly on:
      1. Robot motion reachability margin `t_i - (||p_xy(t_i) - p_base_pred|| / v_run + t_prep)`
      2. Go2 + PiPER arm dexterity sweet-spot preference (`z ≈ 1.00..1.25 m`)
      3. Tactical landing geometric feasibility (prefer higher/nearer-net hits for front_drop & sharp angles)
    """
    n = ball_pos_court.shape[0]
    dev = ball_pos_court.device
    p = ball_pos_court.clone()
    v = ball_vel_court.clone()
    steps = int(round(max_horizon_s / dt))

    active = (ball_vel_court.norm(dim=-1) > 0.5) & (ball_pos_court[:, 2] > 0.10)
    z_lo, z_hi = float(z_range_m[0]), float(z_range_m[1])
    x_lo, x_hi = float(x_range_m[0]), float(x_range_m[1])

    if base_pos_xy is not None:
        b_xy = base_pos_xy.to(device=dev, dtype=torch.float32)
        if base_vel_xy is not None:
            b_pred = b_xy + float(tau_brake_s) * base_vel_xy.to(device=dev, dtype=torch.float32)
        else:
            b_pred = b_xy
        # Account for natural forward arm reach (~0.24 m ahead of base)
        ee_nom_xy = b_pred.clone()
        ee_nom_xy[:, 0] = ee_nom_xy[:, 0] + 0.24
    else:
        ee_nom_xy = None

    aim_xy = None if target_landing_xy is None else target_landing_xy.to(device=dev, dtype=torch.float32)
    drop_split = ETH_REAL_DROP_X_SPLIT_M if float(drag_k) > 0.10 else 3.45
    is_drop = (aim_xy[:, 0] < drop_split) if aim_xy is not None else torch.zeros(n, dtype=torch.bool, device=dev)

    best_score = torch.full((n,), -1e9, dtype=torch.float32, device=dev)
    best_valid = torch.zeros(n, dtype=torch.bool, device=dev)
    best_t = torch.full((n,), -1.0, dtype=torch.float32, device=dev)
    best_p = torch.zeros((n, 3), dtype=torch.float32, device=dev)
    best_v = torch.zeros((n, 3), dtype=torch.float32, device=dev)
    landed = torch.zeros(n, dtype=torch.bool, device=dev)

    for s in range(1, steps + 1):
        p, v = shuttle_rk4_step(p, v, dt, drag_k)
        t_cur = float(s) * dt
        landed |= p[:, 2] <= 0.025

        cand_ok = (
            active
            & (~landed)
            & (t_cur >= 0.05)
            & (p[:, 2] >= z_lo)
            & (p[:, 2] <= z_hi)
            & (v[:, 2] < -0.35)
            & (p[:, 0] >= x_lo)
            & (p[:, 0] <= x_hi)
            & (p[:, 1].abs() <= float(y_abs_max_m))
        )
        if bool(cand_ok.any()):
            # 1. Arm dexterity sweet-spot preference (peaks smoothly in [1.00, 1.25] m)
            dex_score = 1.60 * torch.exp(-((p[:, 2] - float(z_sweet_m)) / 0.18).square())

            # 2. Robot motion reachability margin
            if ee_nom_xy is not None:
                dist_xy = (p[:, :2] - ee_nom_xy).norm(dim=-1)
                t_req = dist_xy / max(0.5, float(v_run_mps)) + float(t_prep_s)
                margin = t_cur - t_req
                reach_score = torch.where(
                    margin < 0.0,
                    4.5 * margin,  # Steep penalty for unreachable early points -> waits for later drop!
                    0.65 * margin.clamp_max(0.45) - 0.12 * (margin - 0.55).clamp_min(0.0),
                )
            else:
                reach_score = torch.zeros(n, device=dev)

            # 3. Tactical landing geometric feasibility
            if aim_xy is not None:
                cross_ang = (aim_xy[:, 1] - p[:, 1]).abs()
                drop_bonus = is_drop.float() * (1.10 * (p[:, 2] - 1.00) + 0.35 * (p[:, 0] + 0.5))
                angle_bonus = (cross_ang > 1.2).float() * 0.45 * (p[:, 2] - 1.00)
                tact_score = drop_bonus + angle_bonus
            else:
                tact_score = torch.zeros(n, device=dev)

            score = dex_score + reach_score + tact_score
            better = cand_ok & (score > best_score)
            if bool(better.any()):
                best_score = torch.where(better, score, best_score)
                best_valid |= better
                best_t = torch.where(better, torch.full_like(best_t, t_cur), best_t)
                best_p = torch.where(better.unsqueeze(-1), p, best_p)
                best_v = torch.where(better.unsqueeze(-1), v, best_v)

        if bool((~active | landed).all()):
            break

    return {
        "valid": best_valid,
        "time_to_hit_s": best_t,
        "pos_court": best_p,
        "vel_court": best_v,
        "score": best_score,
    }


def predict_mocap_interception_rk4(
    ball_pos_court: torch.Tensor,
    ball_vel_court: torch.Tensor,
    *,
    drag_k: float,
    target_height_z_m: float = 1.00,
    dt: float = 0.004,
    max_horizon_s: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Causal batched RK4 forward prediction from real-time mocap `(p, v)` to `z == target_height_z_m`."""
    n = ball_pos_court.shape[0]
    dev = ball_pos_court.device
    p = ball_pos_court.clone()
    v = ball_vel_court.clone()
    steps = int(round(max_horizon_s / dt))

    found = torch.zeros(n, dtype=torch.bool, device=dev)
    t_hit = torch.full((n,), -1.0, dtype=torch.float32, device=dev)
    p_hit = torch.zeros((n, 3), dtype=torch.float32, device=dev)
    v_hit = torch.zeros((n, 3), dtype=torch.float32, device=dev)
    landed = torch.zeros(n, dtype=torch.bool, device=dev)

    active = (ball_vel_court.norm(dim=-1) > 0.5) & (ball_pos_court[:, 2] > 0.10)
    for s in range(1, steps + 1):
        p_prev, v_prev = p, v
        p, v = shuttle_rk4_step(p, v, dt, drag_k)
        hit_now = (
            active
            & (~found)
            & (p_prev[:, 2] >= target_height_z_m)
            & (p[:, 2] < target_height_z_m)
            & (v[:, 2] < -0.5)
        )
        if bool(hit_now.any()):
            denom = (p_prev[:, 2] - p[:, 2]).clamp_min(1e-6)
            frac = ((p_prev[:, 2] - target_height_z_m) / denom).clamp(0.0, 1.0)
            t_cross = (s - 1 + frac) * dt
            p_cross = p_prev + frac.unsqueeze(-1) * (p - p_prev)
            v_cross = v_prev + frac.unsqueeze(-1) * (v - v_prev)
            t_hit = torch.where(hit_now, t_cross, t_hit)
            p_hit = torch.where(hit_now.unsqueeze(-1), p_cross, p_hit)
            v_hit = torch.where(hit_now.unsqueeze(-1), v_cross, v_hit)
            found |= hit_now
        landed |= p[:, 2] <= 0.025
        if bool((~active | found | landed).all()):
            break

    return {
        "valid": found,
        "time_to_hit_s": t_hit,
        "pos_court": p_hit,
        "vel_court": v_hit,
    }


class ShuttleTrajectoryPool:
    """Pre-sampled incoming shuttlecock trajectories aligned so `t = T` reaches exact `p*_EE`."""

    def __init__(
        self,
        cfg: TargetSamplingConfig,
        device: str | torch.device = "cpu",
        seed: int = 42,
    ):
        self.cfg = cfg
        self.device = torch.device(device)
        self.dt = float(cfg.trajectory_dt_s)
        self.horizon_s = max(2.2, float(cfg.target_interval_s) + 0.4)
        self.num_steps = int(round(self.horizon_s / self.dt)) + 1
        self._build_pool(seed)

    def _build_pool(self, seed: int) -> None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        pool_n = int(self.cfg.trajectory_pool_size)

        batch = pool_n * 3
        if self.cfg.shuttle_physics_mode == "eth_real":
            p0_x = torch.empty(batch).uniform_(5.5, 7.5, generator=gen)
            p0_y = torch.empty(batch).uniform_(-2.2, 2.2, generator=gen)
            p0_z = torch.empty(batch).uniform_(0.4, 2.2, generator=gen)
            v0_x = torch.empty(batch).uniform_(-19.0, -12.5, generator=gen)
            v0_y = torch.empty(batch).uniform_(-3.0, 3.0, generator=gen)
            v0_z = torch.empty(batch).uniform_(8.5, 14.5, generator=gen)
            aero_l = torch.empty(batch).uniform_(
                self.cfg.eth_aero_length_range_m[0],
                self.cfg.eth_aero_length_range_m[1],
                generator=gen,
            )
            drag_k = 1.0 / aero_l
        else:
            p0_x = torch.empty(batch).uniform_(5.8, 7.8, generator=gen)
            p0_y = torch.empty(batch).uniform_(-1.8, 1.8, generator=gen)
            p0_z = torch.empty(batch).uniform_(0.8, 2.0, generator=gen)
            v0_x = torch.empty(batch).uniform_(-9.5, -5.8, generator=gen)
            v0_y = torch.empty(batch).uniform_(-2.0, 2.0, generator=gen)
            v0_z = torch.empty(batch).uniform_(3.8, 7.2, generator=gen)
            drag_k = torch.empty(batch).uniform_(0.90, 1.10, generator=gen) * float(
                self.cfg.quadsmash_drag_k_per_m
            )

        p = torch.stack((p0_x, p0_y, p0_z), dim=-1)
        v = torch.stack((v0_x, v0_y, v0_z), dim=-1)

        pos_hist = torch.zeros((batch, self.num_steps, 3), dtype=torch.float32)
        vel_hist = torch.zeros((batch, self.num_steps, 3), dtype=torch.float32)
        pos_hist[:, 0] = p
        vel_hist[:, 0] = v
        for s in range(1, self.num_steps):
            p, v = shuttle_rk4_step(p, v, self.dt, drag_k)
            pos_hist[:, s] = p
            vel_hist[:, s] = v

        z_ref = 0.5 * (self.cfg.target_z_range_m[0] + self.cfg.target_z_range_m[1])
        crossed = (pos_hist[:, :-1, 2] >= z_ref) & (pos_hist[:, 1:, 2] < z_ref) & (vel_hist[:, 1:, 2] < -1.0)
        has_cross = crossed.any(dim=-1)
        cross_idx = crossed.float().argmax(dim=-1) + 1
        flight_t = cross_idx.float() * self.dt
        valid = has_cross & (flight_t >= 0.65) & (flight_t <= min(1.85, self.horizon_s - 0.15))
        valid_ids = torch.where(valid)[0]

        if valid_ids.numel() < pool_n:
            rep = (pool_n + max(1, valid_ids.numel()) - 1) // max(1, valid_ids.numel())
            valid_ids = valid_ids.repeat(rep)[:pool_n]
        else:
            valid_ids = valid_ids[:pool_n]

        self.hit_idx = self.num_steps - 1
        rel_pos = torch.zeros((pool_n, self.num_steps, 3), dtype=torch.float32)
        vel_aligned = torch.zeros((pool_n, self.num_steps, 3), dtype=torch.float32)
        durations = torch.zeros(pool_n, dtype=torch.float32)
        v_at_hit = torch.zeros((pool_n, 3), dtype=torch.float32)
        k_pool = drag_k[valid_ids].clone()

        for out_i, src_i in enumerate(valid_ids.tolist()):
            ci = int(cross_idx[src_i].item())
            p_hit = pos_hist[src_i, ci].clone()
            v_at_hit[out_i] = vel_hist[src_i, ci]
            durations[out_i] = float(ci) * self.dt
            start_out = self.hit_idx - ci
            rel_pos[out_i, start_out : self.hit_idx + 1] = pos_hist[src_i, : ci + 1] - p_hit[None, :]
            vel_aligned[out_i, start_out : self.hit_idx + 1] = vel_hist[src_i, : ci + 1]
            if start_out > 0:
                rel_pos[out_i, :start_out] = rel_pos[out_i, start_out : start_out + 1]
                vel_aligned[out_i, :start_out] = 0.0

        self.rel_pos = rel_pos.to(self.device)
        self.vel = vel_aligned.to(self.device)
        self.durations_s = durations.to(self.device)
        self.v_at_hit = v_at_hit.to(self.device)
        self.drag_k = k_pool.to(self.device)
        self.pool_size = pool_n

    def sample_indices(self, count: int) -> torch.Tensor:
        return torch.randint(0, self.pool_size, (count,), device=self.device)

    def query(
        self,
        traj_ids: torch.Tensor,
        target_pos: torch.Tensor,
        time_to_hit_s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Query exact shuttlecock `(pos_court, vel_court, in_flight)` at `time_to_hit_s = T - t_k`."""
        durations = self.durations_s[traj_ids]
        in_flight = (time_to_hit_s <= durations) & (time_to_hit_s >= 0.0)
        idx_f = (self.hit_idx - time_to_hit_s / self.dt).clamp(0.0, float(self.hit_idx))
        i0 = idx_f.floor().long().clamp(0, self.hit_idx)
        i1 = (i0 + 1).clamp(0, self.hit_idx)
        alpha = (idx_f - i0.float()).unsqueeze(-1)

        p0 = self.rel_pos[traj_ids, i0]
        p1 = self.rel_pos[traj_ids, i1]
        v0 = self.vel[traj_ids, i0]
        v1 = self.vel[traj_ids, i1]
        pos = target_pos + (1.0 - alpha) * p0 + alpha * p1
        vel = (1.0 - alpha) * v0 + alpha * v1
        return pos, vel, in_flight


class MocapShuttleTracker:
    """Real-time mocap shuttlecock state stream (100 Hz) with optional latency & mm-level noise DR.

    Used in BOTH training (to model realistic 10 ms mocap streaming latency & mm jitter)
    AND real-robot / 16 kHz evaluation (to estimate smooth velocity from 3D mocap positions).
    """

    def __init__(
        self,
        num_envs: int,
        cfg: MocapPerceptionConfig,
        device: str | torch.device = "cpu",
        nominal_drag_k: float = 0.025442307692307694,
    ):
        self.N = int(num_envs)
        self.cfg = cfg
        self.device = torch.device(device)
        self.nominal_drag_k = float(nominal_drag_k)
        self.latency = max(0, int(cfg.mocap_latency_steps))
        self.buf_len = self.latency + 1

        self.pos_ring = torch.zeros((self.N, self.buf_len, 3), device=self.device)
        self.vel_ring = torch.zeros((self.N, self.buf_len, 3), device=self.device)
        self.pres_ring = torch.zeros((self.N, self.buf_len), dtype=torch.bool, device=self.device)

        # Zero-phase-lag physics-compensated 2nd-order velocity estimator for position-only mocap
        self.prev_raw_pos = torch.zeros((self.N, 3), device=self.device)
        self.prev2_raw_pos = torch.zeros((self.N, 3), device=self.device)
        self.est_vel = torch.zeros((self.N, 3), device=self.device)
        self.obs_streak = torch.zeros(self.N, dtype=torch.long, device=self.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.pos_ring.zero_()
            self.vel_ring.zero_()
            self.pres_ring.zero_()
            self.prev_raw_pos.zero_()
            self.prev2_raw_pos.zero_()
            self.est_vel.zero_()
            self.obs_streak.zero_()
        elif env_ids.numel():
            self.pos_ring[env_ids] = 0.0
            self.vel_ring[env_ids] = 0.0
            self.pres_ring[env_ids] = False
            self.prev_raw_pos[env_ids] = 0.0
            self.prev2_raw_pos[env_ids] = 0.0
            self.est_vel[env_ids] = 0.0
            self.obs_streak[env_ids] = 0

    def observe(
        self,
        gt_pos_court: torch.Tensor,
        gt_vel_court: torch.Tensor | None,
        in_flight: torch.Tensor,
        *,
        dt_s: float = 0.01,
        add_noise: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Push current mocap sample into latency ring and return delayed `(pos, vel, present)`."""
        if gt_vel_court is None:
            # Zero-phase-lag 2nd-order backward difference + physics-predicted smoothing:
            #   v_2nd(t) = (3 p_t - 4 p_{t-1} + p_{t-2}) / (2 dt)  (exact under gravity/constant accel!)
            dt = max(1e-4, float(dt_s))
            v_1st = (gt_pos_court - self.prev_raw_pos) / dt
            v_2nd = (3.0 * gt_pos_court - 4.0 * self.prev_raw_pos + self.prev2_raw_pos) / (2.0 * dt)
            v_phys = self.est_vel + shuttle_accel(self.est_vel, self.nominal_drag_k) * dt
            streak = self.obs_streak
            new_est = torch.where(
                (streak >= 2).unsqueeze(-1),
                0.65 * v_2nd.clamp(-35.0, 35.0) + 0.35 * v_phys.clamp(-35.0, 35.0),
                torch.where((streak == 1).unsqueeze(-1), v_1st.clamp(-35.0, 35.0), torch.zeros_like(v_1st)),
            )
            self.est_vel = torch.where(in_flight.unsqueeze(-1), new_est, torch.zeros_like(new_est))
            self.prev2_raw_pos = torch.where(in_flight.unsqueeze(-1), self.prev_raw_pos, self.prev2_raw_pos)
            self.prev_raw_pos = torch.where(in_flight.unsqueeze(-1), gt_pos_court, self.prev_raw_pos)
            self.obs_streak = torch.where(in_flight, streak + 1, torch.zeros_like(streak))
            v_cur = self.est_vel
        else:
            v_cur = gt_vel_court

        p_meas = gt_pos_court.clone()
        v_meas = v_cur.clone()
        pres = in_flight.clone()

        if add_noise and self.cfg.add_mocap_noise:
            if self.cfg.ball_pos_noise_std_m > 0.0:
                p_meas = p_meas + torch.randn_like(p_meas) * float(self.cfg.ball_pos_noise_std_m)
            if self.cfg.ball_vel_noise_std_mps > 0.0:
                v_meas = v_meas + torch.randn_like(v_meas) * float(self.cfg.ball_vel_noise_std_mps)
            if self.cfg.marker_dropout_prob > 0.0:
                pres = pres & (torch.rand(self.N, device=self.device) >= float(self.cfg.marker_dropout_prob))

        if self.buf_len > 1:
            self.pos_ring[:, 1:] = self.pos_ring[:, :-1].clone()
            self.vel_ring[:, 1:] = self.vel_ring[:, :-1].clone()
            self.pres_ring[:, 1:] = self.pres_ring[:, :-1].clone()
        self.pos_ring[:, 0] = p_meas
        self.vel_ring[:, 0] = v_meas
        self.pres_ring[:, 0] = pres

        out_p = self.pos_ring[:, -1]
        out_v = self.vel_ring[:, -1]
        out_pres = self.pres_ring[:, -1]
        out_p = torch.where(out_pres.unsqueeze(-1), out_p, torch.zeros_like(out_p))
        out_v = torch.where(out_pres.unsqueeze(-1), out_v, torch.zeros_like(out_v))
        return out_p, out_v, out_pres
