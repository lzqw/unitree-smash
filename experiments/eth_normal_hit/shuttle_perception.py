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
    restitution: float = 0.72,
) -> torch.Tensor:
    """Shuttlecock post-impact velocity under elastic/restitution collision (ETH Eq. S10)."""
    n = racket_normal / racket_normal.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    v_rel = v_incoming - racket_velocity
    v_rel_n = (v_rel * n).sum(dim=-1, keepdim=True) * n
    return v_incoming - (1.0 + float(restitution)) * v_rel_n


def compute_deflection_error(
    cmd_normal: torch.Tensor,
    cmd_vel: torch.Tensor,
    exec_normal: torch.Tensor,
    exec_vel: torch.Tensor,
    v_incoming: torch.Tensor | None = None,
    restitution: float = 0.72,
) -> torch.Tensor:
    """ETH Eq. (S10) outgoing shuttlecock velocity deflection error ||v_out(cmd) - v_out(exec)||."""
    if v_incoming is None:
        v_incoming = torch.tensor([-4.5, 0.0, -4.5], device=cmd_normal.device, dtype=cmd_normal.dtype)
        v_incoming = v_incoming.expand_as(cmd_normal)
    v_out_cmd = compute_outgoing_velocity(v_incoming, cmd_normal, cmd_vel, restitution=restitution)
    v_out_exec = compute_outgoing_velocity(v_incoming, exec_normal, exec_vel, restitution=restitution)
    return (v_out_cmd - v_out_exec).norm(dim=-1)


# Opponent-court tactical target landing zones (for directional returns & future AlphaZero MCTS)
TACTICAL_LANDING_ZONES: dict[int, dict[str, object]] = {
    0: {"name": "deep_left", "x_range": (3.60, 5.80), "y_range": (0.65, 1.80), "center": (4.70, 1.22)},
    1: {"name": "deep_center", "x_range": (3.80, 5.90), "y_range": (-0.65, 0.65), "center": (4.85, 0.00)},
    2: {"name": "deep_right", "x_range": (3.60, 5.80), "y_range": (-1.80, -0.65), "center": (4.70, -1.22)},
    3: {"name": "front_drop", "x_range": (2.25, 3.35), "y_range": (-1.35, 1.35), "center": (2.80, 0.00)},
}


def sample_tactical_landing_xy(
    shape: tuple[int, ...],
    *,
    device: str | torch.device = "cpu",
    front_drop_prob: float = 0.12,
    fixed_goal_ids: torch.Tensor | None = None,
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

    x_lo = torch.tensor([TACTICAL_LANDING_ZONES[i]["x_range"][0] for i in range(4)], device=dev, dtype=torch.float32)
    x_hi = torch.tensor([TACTICAL_LANDING_ZONES[i]["x_range"][1] for i in range(4)], device=dev, dtype=torch.float32)
    y_lo = torch.tensor([TACTICAL_LANDING_ZONES[i]["y_range"][0] for i in range(4)], device=dev, dtype=torch.float32)
    y_hi = torch.tensor([TACTICAL_LANDING_ZONES[i]["y_range"][1] for i in range(4)], device=dev, dtype=torch.float32)

    ux = torch.rand(shape, device=dev)
    uy = torch.rand(shape, device=dev)
    gx = x_lo[goal_ids] + ux * (x_hi[goal_ids] - x_lo[goal_ids])
    gy = y_lo[goal_ids] + uy * (y_hi[goal_ids] - y_lo[goal_ids])
    return goal_ids, torch.stack((gx, gy), dim=-1)


def get_tactical_zone_center(goal_id: int) -> tuple[float, float]:
    gid = int(goal_id)
    if gid not in TACTICAL_LANDING_ZONES:
        raise ValueError(f"Unknown tactical goal_id={gid}; valid: {sorted(TACTICAL_LANDING_ZONES)}")
    cx, cy = TACTICAL_LANDING_ZONES[gid]["center"]
    return float(cx), float(cy)


def classify_landing_zone(land_x: float, land_y: float) -> int:
    """Classify an actual opponent-court landing coordinate into tactical zone ID (0/1/2/3 or -1)."""
    if not (math.isfinite(land_x) and math.isfinite(land_y)) or land_x < 1.50:
        return -1
    if land_x < 3.45:
        return 3  # front_drop
    if land_y >= 0.50:
        return 0  # deep_left
    if land_y <= -0.50:
        return 2  # deep_right
    return 1  # deep_center


def solve_ballistic_return_command(
    p_intercept: torch.Tensor,
    v_incoming: torch.Tensor,
    target_landing_xy: torch.Tensor,
    *,
    net_x_m: float = 1.50,
    net_clearance_z_m: float = 1.85,
    drag_k: float = 0.025442307692307694,
    restitution: float = 0.72,
    speed_bounds: tuple[float, float] = (1.8, 6.2),
    elev_deg_bounds: tuple[float, float] = (10.0, 46.0),
    yaw_deg_bounds: tuple[float, float] = (-30.0, 30.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute physically consistent target racket normal `n*_EE` and velocity `v*_EE` to clear the net."""
    dx = (target_landing_xy[..., 0] - p_intercept[..., 0]).clamp_min(1.2)
    dy = target_landing_xy[..., 1] - p_intercept[..., 1]
    horiz_dist = torch.hypot(dx, dy).clamp_min(1.2)

    z0 = p_intercept[..., 2]
    frac_net = ((net_x_m - p_intercept[..., 0]) / dx).clamp(0.15, 0.85)
    drag_boost = 1.0 + 0.55 * float(drag_k) * horiz_dist
    apex_margin = torch.where(target_landing_xy[..., 0] < 3.45, torch.full_like(z0, 0.25), torch.full_like(z0, 0.45))
    z_apex = torch.maximum(z0 + 0.45, net_clearance_z_m + apex_margin)
    t_up = torch.sqrt((2.0 * (z_apex - z0).clamp_min(0.20)) / 9.81)
    t_down = torch.sqrt((2.0 * z_apex.clamp_min(0.5)) / 9.81)
    t_flight = (t_up + t_down).clamp(0.65, 2.20)

    vz_out_base = (0.025 - z0 + 0.5 * 9.81 * t_flight.square()) / t_flight
    z_at_net = z0 + vz_out_base * (frac_net * t_flight) - 0.5 * 9.81 * (frac_net * t_flight).square()
    vz_extra = ((net_clearance_z_m - z_at_net).clamp_min(0.0)) / (frac_net * t_flight).clamp_min(0.15)
    vz_out = (vz_out_base + vz_extra) * (1.0 + 0.25 * float(drag_k) * horiz_dist)

    vx_out = (dx / t_flight) * drag_boost
    vy_out = (dy / t_flight) * drag_boost
    v_out_des = torch.stack((vx_out, vy_out, vz_out), dim=-1)

    delta_v = v_out_des - v_incoming
    n_raw = delta_v / delta_v.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    yaw = torch.atan2(n_raw[..., 1], n_raw[..., 0].clamp_min(1e-4))
    yaw = yaw.clamp(math.radians(yaw_deg_bounds[0]), math.radians(yaw_deg_bounds[1]))
    horiz = torch.hypot(n_raw[..., 0].clamp_min(1e-4), n_raw[..., 1])
    elev = torch.atan2(n_raw[..., 2], horiz)
    elev = elev.clamp(math.radians(elev_deg_bounds[0]), math.radians(elev_deg_bounds[1]))

    n_cmd = torch.stack(
        (torch.cos(elev) * torch.cos(yaw), torch.cos(elev) * torch.sin(yaw), torch.sin(elev)),
        dim=-1,
    )
    n_cmd = n_cmd / n_cmd.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    dv_n = ((v_out_des - v_incoming) * n_cmd).sum(dim=-1)
    vin_n = (v_incoming * n_cmd).sum(dim=-1)
    v_rkt_speed = (vin_n + dv_n / (1.0 + float(restitution))).clamp(speed_bounds[0], speed_bounds[1])
    v_cmd = v_rkt_speed.unsqueeze(-1) * n_cmd
    return n_cmd, v_cmd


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
