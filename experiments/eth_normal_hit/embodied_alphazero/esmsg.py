"""Embodied Semi-Markov Stochastic Game (ESMSG) State, Action, Trajectory Cluster & S_hub Definitions.

Corresponds to Section 2 & Section 4.1 of the Embodied AlphaZero Technical Report:
  - Self macro physical state `s_self` in R^29:
      [p_base(3), v_base(3), omega_base(3), g_proj(3), psi_yaw(1), f_contact(4), q_arm(6), qd_arm(6)]
  - Opponent state `s_opp` in R^5: [p_opp_xy(2), v_opp_xy(2), a_opp_prev(1)]
  - Online opponent capability belief `theta_opp` in R^3: [v_opp_max, a_opp_max, tau_opp]
  - Causal RK4 incoming shuttle trajectory cluster `T_ball = ({(t_i, p_b(t_i), v_b(t_i))}, Sigma_ball)`
  - Pure discrete triplet action space `A_H = {DEFER} U {(k, z, r)}` extensible to arbitrary K skills
  - Common handover steady-state hub `S_hub` reducing K-skill transition complexity O(K^2) -> O(K).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import torch

from ..shuttle_perception import (
    TACTICAL_LANDING_ZONES,
    TACTICAL_LANDING_ZONES_ETH_REAL,
    shuttle_rk4_step,
    solve_ballistic_return_command,
)

SELF_STATE_DIM = 29
INIT_MANIFOLD_DIM = 15  # x_init = [v_base(3), omega_base(3), g_proj(3), q_arm(6)]
OPP_STATE_DIM = 5
OPP_BELIEF_DIM = 3
REAL_FEATHERED_AERO_L_M = 4.1
REAL_FEATHERED_DRAG_K = 1.0 / REAL_FEATHERED_AERO_L_M  # 0.24390243902439024 m^-1


@dataclass
class ESMSGConfig:
    """Configuration for the Physics-Grounded Embodied AlphaZero ESMSG environment & MCTS."""

    shuttle_physics_mode: str = "eth_real"  # "eth_real" (L=4.1 m) or "quadsmash_v2" (k=0.02544/m)
    aero_length_m: float = REAL_FEATHERED_AERO_L_M
    quadsmash_drag_k_per_m: float = 0.025442307692307694
    restitution: float = 0.584
    tangential_retention: float = 0.730
    net_x_m: float = 1.50
    net_top_z_m: float = 1.524
    opp_backline_x_m: float = 8.20
    court_half_width_y_m: float = 2.59

    # Rally & MCTS parameters (Eq. 1, 12-15)
    gamma: float = 0.985  # Slightly < 1 to reward finishing the rally decisively
    max_rally_shots: int = 8
    c_puct: float = 1.35
    n_mcts_sims: int = 40
    beta_fall: float = 1.50
    lambda_style: float = 0.18
    lambda_prior_nat: float = 0.35
    hysteresis_delta_q: float = 0.045
    defer_cov_trace_min: float = 0.018
    defer_min_time_to_hit_s: float = 0.52

    # S_hub steady-state specification (Section 4.1.3)
    s_hub_max_tilt_deg: float = 10.0
    s_hub_max_vxy_mps: float = 0.35
    s_hub_max_qd_leg_rad_s: float = 0.70
    s_hub_min_contacts: int = 3

    @property
    def drag_k(self) -> float:
        if self.shuttle_physics_mode == "eth_real":
            return 1.0 / max(0.5, float(self.aero_length_m))
        return float(self.quadsmash_drag_k_per_m)


@dataclass(frozen=True)
class SkillSpec:
    """Metadata and physical envelope for a registered frozen low-level 18-DoF skill `k`."""

    skill_id: int
    name: str
    z_range_m: tuple[float, float]
    z_sweet_m: float
    x_range_m: tuple[float, float]
    y_abs_max_m: float
    x_safe_net_m: float
    t_approach_s: float
    dx_drift_m: float
    min_time_to_hit_s: float
    landing_zones: dict[int, tuple[str, tuple[float, float]]]  # zone_id -> (zone_name, target_aim_xy)
    allowed_recovery_ids: tuple[int, ...] = (0, 1, 2)
    ood_threshold_eta: float = 5.2


@dataclass(frozen=True)
class RecoveryZoneSpec:
    """Post-hit active defensive pre-positioning target `r` in own court."""

    recovery_id: int
    name: str
    ready_xy_m: tuple[float, float]


@dataclass(frozen=True)
class TacticalAction:
    """Pure discrete tactical action `a` in `A_H = {DEFER} U {(k, z, r)}`."""

    action_id: int
    is_defer: bool
    skill_id: int  # 0 for DEFER, >=1 for physical skills
    zone_id: int  # -1 for DEFER
    recovery_id: int  # -1 for DEFER
    skill_name: str
    zone_name: str
    recovery_name: str
    aim_xy_m: tuple[float, float]
    ready_xy_m: tuple[float, float]


class ActionCatalog:
    """Extensible registry of skills, tactical landing zones, recovery spots, and discrete actions `A_H`."""

    def __init__(self, cfg: ESMSGConfig | None = None, *, compact_smash_branch: bool = True):
        self.cfg = cfg or ESMSGConfig()
        self.skills: dict[int, SkillSpec] = {}
        self.recovery_zones: dict[int, RecoveryZoneSpec] = {}
        self.actions: list[TacticalAction] = []

        hx = 0.42 if self.cfg.shuttle_physics_mode == "eth_real" else -0.50
        self.register_recovery_zone(RecoveryZoneSpec(0, "center_ready", (hx, 0.00)))
        self.register_recovery_zone(RecoveryZoneSpec(1, "left_cover", (hx + 0.08, +0.58)))
        self.register_recovery_zone(RecoveryZoneSpec(2, "right_cover", (hx + 0.08, -0.58)))

        zones_tbl = (
            TACTICAL_LANDING_ZONES_ETH_REAL
            if self.cfg.shuttle_physics_mode == "eth_real"
            else TACTICAL_LANDING_ZONES
        )
        nh_zones = {
            zid: (str(spec["name"]), (float(spec["center"][0]), float(spec["center"][1])))
            for zid, spec in zones_tbl.items()
        }
        nh_x_lo = -0.20 if self.cfg.shuttle_physics_mode == "eth_real" else -2.15
        nh_y_max = 1.50 if self.cfg.shuttle_physics_mode == "eth_real" else 1.90
        nh_z_hi = 1.35 if self.cfg.shuttle_physics_mode == "eth_real" else 1.48
        self.register_skill(
            SkillSpec(
                skill_id=1,
                name="eth_normal_hit",
                z_range_m=(0.78, nh_z_hi),
                z_sweet_m=1.10,
                x_range_m=(nh_x_lo, 1.08),
                y_abs_max_m=nh_y_max,
                x_safe_net_m=1.08,
                t_approach_s=0.22,
                dx_drift_m=0.04,
                min_time_to_hit_s=0.24,
                landing_zones=nh_zones,
                allowed_recovery_ids=(0, 1, 2),
                ood_threshold_eta=6.8,
            )
        )

        # Jump-Smash (`step32b_real_shuttle_L41_champion` / `step22b_grand_champion`)
        # Steep downward finisher (`theta_out ~ -22 deg`, `d_land ~ 1.94 m -> x_land ~ 3.44 m`)
        if compact_smash_branch:
            # Matches Section 2.2: 1 (DEFER) + 4*3 (Normal-Hit) + 2*1 or 1*2 = 15 / 14 compact branches!
            js_zones = {
                4: ("smash_left", (3.35, +0.55)),
                5: ("smash_right", (3.35, -0.55)),
            }
            js_recs = (0,)  # Jump-smash settles via wm_settle into central front-mid S_hub
        else:
            js_zones = {
                4: ("smash_left", (3.35, +0.65)),
                5: ("smash_center", (3.30, 0.00)),
                6: ("smash_right", (3.35, -0.65)),
            }
            js_recs = (0, 1, 2)

        js_z_lo = 1.26 if self.cfg.shuttle_physics_mode == "eth_real" else 1.42
        self.register_skill(
            SkillSpec(
                skill_id=2,
                name="jump_smash",
                z_range_m=(js_z_lo, 1.98),
                z_sweet_m=1.78,
                x_range_m=(0.55, 1.35),
                y_abs_max_m=0.68,
                x_safe_net_m=1.28,
                t_approach_s=0.42,
                dx_drift_m=0.18,
                min_time_to_hit_s=0.52,
                landing_zones=js_zones,
                allowed_recovery_ids=js_recs,
                ood_threshold_eta=3.8,
            )
        )

    def register_recovery_zone(self, spec: RecoveryZoneSpec) -> None:
        self.recovery_zones[int(spec.recovery_id)] = spec
        self._rebuild_actions()

    def register_skill(self, spec: SkillSpec) -> None:
        """Dynamically register a new low-level skill without altering Dual-Tower network architecture."""
        self.skills[int(spec.skill_id)] = spec
        self._rebuild_actions()

    def _rebuild_actions(self) -> None:
        acts: list[TacticalAction] = [
            TacticalAction(
                action_id=0,
                is_defer=True,
                skill_id=0,
                zone_id=-1,
                recovery_id=-1,
                skill_name="DEFER",
                zone_name="defer",
                recovery_name="hold",
                aim_xy_m=(0.0, 0.0),
                ready_xy_m=(0.0, 0.0),
            )
        ]
        aid = 1
        for sid in sorted(self.skills):
            sk = self.skills[sid]
            for zid in sorted(sk.landing_zones):
                zname, aim_xy = sk.landing_zones[zid]
                for rid in sk.allowed_recovery_ids:
                    if rid not in self.recovery_zones:
                        continue
                    rspec = self.recovery_zones[rid]
                    acts.append(
                        TacticalAction(
                            action_id=aid,
                            is_defer=False,
                            skill_id=sid,
                            zone_id=zid,
                            recovery_id=rid,
                            skill_name=sk.name,
                            zone_name=zname,
                            recovery_name=rspec.name,
                            aim_xy_m=aim_xy,
                            ready_xy_m=rspec.ready_xy_m,
                        )
                    )
                    aid += 1
        self.actions = acts

    def __len__(self) -> int:
        return len(self.actions)

    def __getitem__(self, action_id: int) -> TacticalAction:
        return self.actions[int(action_id)]


@dataclass
class ShuttleTrajectoryCluster:
    """Causal RK4 incoming shuttlecock trajectory sequence & prediction covariance `T_ball` (Eq. 4)."""

    times_s: np.ndarray  # (N_T,) relative time from now [s]
    positions_m: np.ndarray  # (N_T, 3) predicted shuttle court coordinates [m]
    velocities_mps: np.ndarray  # (N_T, 3) predicted shuttle court velocities [m/s]
    cov_pos_m2: np.ndarray  # (3, 3) position prediction covariance Sigma_ball
    obs_frames: int = 8

    @property
    def cov_trace(self) -> float:
        return float(np.trace(self.cov_pos_m2))


@dataclass
class MacroGameState:
    """Global ESMSG game state `S_t = (s_self, s_opp, T_ball, k_prev, theta_opp)` (Eq. 2)."""

    s_self: np.ndarray  # (29,)
    s_opp: np.ndarray  # (5,) [p_opp_x, p_opp_y, v_opp_x, v_opp_y, prev_opp_shot_type]
    traj_ball: ShuttleTrajectoryCluster
    k_prev: int = 0
    theta_opp: np.ndarray = field(
        default_factory=lambda: np.array([4.30, 7.50, 0.21], dtype=np.float32)
    )  # [v_max, a_max, tau_react]
    shot_index: int = 0
    allow_defer: bool = True

    def extract_init_manifold_features(self) -> np.ndarray:
        """Extract `x_init = [v_base(3), omega_base(3), g_proj(3), q_arm(6)]` in R^15 (Section 2.2)."""
        s = np.asarray(self.s_self, dtype=np.float32).reshape(SELF_STATE_DIM)
        return np.concatenate((s[3:6], s[6:9], s[9:12], s[17:23]), axis=0)


class OpponentBeliefTracker:
    """Online sliding estimator for opponent athletic capability belief `theta_opp = [v_max, a_max, tau]`."""

    def __init__(
        self,
        init_v_max: float = 4.30,
        init_a_max: float = 7.50,
        init_tau_s: float = 0.21,
        ema_alpha: float = 0.20,
    ):
        self.belief = np.array([init_v_max, init_a_max, init_tau_s], dtype=np.float32)
        self.ema_alpha = float(ema_alpha)

    def update_from_observation(
        self,
        observed_peak_speed_mps: float | None = None,
        observed_peak_accel_mps2: float | None = None,
        observed_reaction_delay_s: float | None = None,
    ) -> np.ndarray:
        a = self.ema_alpha
        if observed_peak_speed_mps is not None and math.isfinite(observed_peak_speed_mps):
            target_v = float(np.clip(max(observed_peak_speed_mps * 1.05, self.belief[0] * 0.96), 2.4, 6.5))
            self.belief[0] = (1.0 - a) * self.belief[0] + a * target_v
        if observed_peak_accel_mps2 is not None and math.isfinite(observed_peak_accel_mps2):
            target_acc = float(np.clip(max(observed_peak_accel_mps2 * 1.05, self.belief[1] * 0.96), 4.0, 12.0))
            self.belief[1] = (1.0 - a) * self.belief[1] + a * target_acc
        if observed_reaction_delay_s is not None and math.isfinite(observed_reaction_delay_s):
            target_tau = float(np.clip(observed_reaction_delay_s, 0.12, 0.42))
            self.belief[2] = (1.0 - a) * self.belief[2] + a * target_tau
        return self.belief.copy()


def _rk4_step_np(p: np.ndarray, v: np.ndarray, dt: float, drag_k: float) -> tuple[np.ndarray, np.ndarray]:
    """Ultra-fast pure-NumPy float64 RK4 step for single or batched shuttlecock states."""
    g = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    s1 = np.linalg.norm(v, axis=-1, keepdims=True)
    a1 = g - drag_k * s1 * v
    v2 = v + 0.5 * dt * a1
    s2 = np.linalg.norm(v2, axis=-1, keepdims=True)
    a2 = g - drag_k * s2 * v2
    v3 = v + 0.5 * dt * a2
    s3 = np.linalg.norm(v3, axis=-1, keepdims=True)
    a3 = g - drag_k * s3 * v3
    v4 = v + dt * a3
    s4 = np.linalg.norm(v4, axis=-1, keepdims=True)
    a4 = g - drag_k * s4 * v4
    p_next = p + (dt / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
    v_next = v + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
    return p_next, v_next


def build_causal_trajectory_cluster_rk4(
    ball_pos_court: np.ndarray,
    ball_vel_court: np.ndarray,
    *,
    drag_k: float = REAL_FEATHERED_DRAG_K,
    horizon_s: float = 1.55,
    dt_s: float = 0.035,
    obs_frames: int = 8,
    pos_noise_std_m: float = 0.006,
) -> ShuttleTrajectoryCluster:
    """Forward-integrate causal RK4 shuttlecock trajectory sequence `{t_i, p_b(t_i), v_b(t_i)}` & `Sigma_ball`."""
    n_steps = max(4, int(round(float(horizon_s) / max(1e-3, float(dt_s)))))
    p = np.asarray(ball_pos_court, dtype=np.float64).reshape(3)
    v = np.asarray(ball_vel_court, dtype=np.float64).reshape(3)
    dt_f = float(dt_s)
    dk_f = float(drag_k)

    ts = np.zeros(n_steps, dtype=np.float32)
    ps = np.zeros((n_steps, 3), dtype=np.float32)
    vs = np.zeros((n_steps, 3), dtype=np.float32)
    for i in range(n_steps):
        p, v = _rk4_step_np(p, v, dt_f, dk_f)
        ts[i] = (i + 1) * dt_f
        ps[i] = p
        vs[i] = v
        if p[2] <= 0.02:
            if i + 1 < n_steps:
                ts[i + 1 :] = ts[i]
                ps[i + 1 :] = ps[i]
                vs[i + 1 :] = 0.0
            break

    # Uncertainty shrinks inversely with mocap observation frames (high early -> triggers DEFER if needed)
    frame_scale = max(1.0, 12.0 / max(1, int(obs_frames)))
    sigma2 = (float(pos_noise_std_m) * frame_scale) ** 2 * 18.0
    cov = np.diag([sigma2, sigma2, 1.3 * sigma2]).astype(np.float32)
    return ShuttleTrajectoryCluster(
        times_s=ts,
        positions_m=ps,
        velocities_mps=vs,
        cov_pos_m2=cov,
        obs_frames=int(obs_frames),
    )


def compute_action_interception_features(
    state: MacroGameState,
    action: TacticalAction,
    catalog: ActionCatalog,
    cfg: ESMSGConfig,
    *,
    v_run_mps: float = 1.65,
    tau_brake_s: float = 0.20,
    t_prep_s: float = 0.22,
) -> dict[str, Any]:
    """Robot-state-aware interception point & aerodynamic-collision inverse solver (Section 4.1 Eq. 18-19).

    Returns dict with:
      - `feasible`: bool
      - `c_a`: np.ndarray (10,) `[p*_EE(3), n*_EE(3), v*_EE(3), T*(1)]`
      - `p_hit`, `v_in`, `n_cmd`, `v_cmd`, `t_hit`, `reach_margin_s`
    """
    if action.is_defer:
        return {
            "feasible": bool(
                state.allow_defer
                and state.traj_ball.cov_trace >= cfg.defer_cov_trace_min
                and float(state.traj_ball.times_s[-1]) >= cfg.defer_min_time_to_hit_s
            ),
            "c_a": np.zeros(10, dtype=np.float32),
            "p_hit": np.zeros(3, dtype=np.float32),
            "v_in": np.zeros(3, dtype=np.float32),
            "n_cmd": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "v_cmd": np.zeros(3, dtype=np.float32),
            "t_hit": 0.10,
            "reach_margin_s": 0.50,
        }

    sk = catalog.skills[action.skill_id]
    ts = state.traj_ball.times_s
    ps = state.traj_ball.positions_m
    vs = state.traj_ball.velocities_mps

    # Descending candidates inside skill height & court window W_{k*}
    mask = (
        (ts >= sk.min_time_to_hit_s)
        & (ps[:, 2] >= sk.z_range_m[0])
        & (ps[:, 2] <= sk.z_range_m[1])
        & (vs[:, 2] < -0.35)
        & (ps[:, 0] >= sk.x_range_m[0])
        & (ps[:, 0] <= sk.x_range_m[1])
        & (np.abs(ps[:, 1]) <= sk.y_abs_max_m)
    )
    if not np.any(mask):
        return {
            "feasible": False,
            "c_a": np.zeros(10, dtype=np.float32),
            "p_hit": np.zeros(3, dtype=np.float32),
            "v_in": np.zeros(3, dtype=np.float32),
            "n_cmd": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "v_cmd": np.zeros(3, dtype=np.float32),
            "t_hit": -1.0,
            "reach_margin_s": -1.0,
        }

    idxs = np.where(mask)[0]
    p_base_xy = state.s_self[0:2]
    v_base_xy = state.s_self[3:5]
    ee_nom_xy = p_base_xy + tau_brake_s * v_base_xy + np.array([0.24, 0.0], dtype=np.float32)

    cand_p = ps[idxs]
    cand_t = ts[idxs]
    cand_v = vs[idxs]
    dist_xy = np.linalg.norm(cand_p[:, :2] - ee_nom_xy[None, :], axis=-1)
    denom = np.maximum(0.10, v_run_mps * np.maximum(0.08, cand_t - t_prep_s))
    cost = 1.0 * np.square(dist_xy / denom) + 2.2 * np.square(cand_p[:, 2] - sk.z_sweet_m)
    best_local = int(np.argmin(cost))

    p_hit = cand_p[best_local].astype(np.float32)
    v_in = cand_v[best_local].astype(np.float32)
    t_hit = float(cand_t[best_local])
    t_req = float(dist_xy[best_local]) / max(0.5, v_run_mps) + t_prep_s
    reach_margin = t_hit - t_req

    aim_xy = np.array(action.aim_xy_m, dtype=np.float32)
    if cfg.shuttle_physics_mode == "eth_real" and sk.name == "eth_normal_hit":
        is_drop = aim_xy[0] < 2.70
        max_x = min(2.65, max(1.98, float(p_hit[0]) + 3.05)) if is_drop else max(2.75, float(p_hit[0]) + 3.55)
        aim_xy[0] = min(float(aim_xy[0]), max_x)

    if sk.name == "jump_smash":
        # Downward jump-smash geometry (`theta_out ~ -22 deg` toward `aim_xy`)
        dx = max(1.0, float(aim_xy[0] - p_hit[0]))
        dy = float(aim_xy[1] - p_hit[1])
        dz = -float(p_hit[2]) * 0.85
        d_vec = np.array([dx, dy, dz], dtype=np.float32)
        n_cmd = d_vec / max(1e-6, float(np.linalg.norm(d_vec)))
        v_cmd = (4.60 * n_cmd).astype(np.float32)
    else:
        spd_hi = 4.35 if cfg.shuttle_physics_mode == "eth_real" else 6.20
        n_t, v_t = solve_ballistic_return_command(
            torch.from_numpy(p_hit).unsqueeze(0),
            torch.from_numpy(v_in).unsqueeze(0),
            torch.from_numpy(aim_xy).unsqueeze(0),
            net_x_m=cfg.net_x_m,
            net_clearance_z_m=cfg.net_top_z_m + 0.30,
            drag_k=cfg.drag_k,
            restitution=cfg.restitution,
            tangential_retention=cfg.tangential_retention,
            speed_bounds=(-0.8, spd_hi),
        )
        n_cmd = n_t[0].numpy().astype(np.float32)
        v_cmd = v_t[0].numpy().astype(np.float32)

    c_a = np.concatenate((p_hit, n_cmd, v_cmd, np.array([t_hit], dtype=np.float32)), axis=0)
    return {
        "feasible": bool(reach_margin >= -0.22),
        "c_a": c_a,
        "p_hit": p_hit,
        "v_in": v_in,
        "n_cmd": n_cmd,
        "v_cmd": v_cmd,
        "t_hit": t_hit,
        "reach_margin_s": float(reach_margin),
    }


def check_in_s_hub(
    s_self: np.ndarray,
    qd_leg12: np.ndarray | None = None,
    cfg: ESMSGConfig | None = None,
) -> bool:
    """Verify whether robot physical state satisfies common handover steady-state hub `S_hub`."""
    c = cfg or ESMSGConfig()
    s = np.asarray(s_self, dtype=np.float32).reshape(SELF_STATE_DIM)
    v_xy = float(np.linalg.norm(s[3:5]))
    g_proj = s[9:12]
    gz_up = float(np.clip(-g_proj[2], -1.0, 1.0))
    tilt_deg = math.degrees(math.acos(gz_up))
    n_contacts = int(np.sum(s[13:17] > 0.5))
    qd_leg_ok = True if qd_leg12 is None else (float(np.max(np.abs(qd_leg12))) <= c.s_hub_max_qd_leg_rad_s)
    return (
        tilt_deg <= c.s_hub_max_tilt_deg
        and v_xy <= c.s_hub_max_vxy_mps
        and n_contacts >= c.s_hub_min_contacts
        and qd_leg_ok
    )


def sample_s_hub_self_state(
    rng: np.random.Generator,
    *,
    ready_xy_m: tuple[float, float] = (-0.15, 0.00),
    ready_arm_rad: tuple[float, ...] = (0.078686, 1.201023, -2.585356, -0.156470, -1.056915, 0.135330),
) -> np.ndarray:
    """Sample a realistic 29D macro self-state inside the common handover hub `S_hub`."""
    s = np.zeros(SELF_STATE_DIM, dtype=np.float32)
    s[0] = float(ready_xy_m[0]) + float(rng.uniform(-0.22, 0.22))
    s[1] = float(ready_xy_m[1]) + float(rng.uniform(-0.28, 0.28))
    s[2] = 0.315 + float(rng.uniform(-0.015, 0.015))

    spd = float(rng.uniform(0.0, 0.28))
    ang = float(rng.uniform(-math.pi, math.pi))
    s[3] = spd * math.cos(ang)
    s[4] = spd * math.sin(ang)
    s[5] = float(rng.uniform(-0.04, 0.04))
    s[6:9] = rng.uniform(-0.25, 0.25, size=3).astype(np.float32)

    tilt = math.radians(float(rng.uniform(0.0, 8.5)))
    t_az = float(rng.uniform(-math.pi, math.pi))
    s[9] = math.sin(tilt) * math.cos(t_az)
    s[10] = math.sin(tilt) * math.sin(t_az)
    s[11] = -math.cos(tilt)
    s[12] = float(rng.uniform(-0.22, 0.22))

    # >= 3 grounded feet in S_hub
    fc = np.ones(4, dtype=np.float32)
    if rng.random() < 0.25:
        fc[int(rng.integers(0, 4))] = 0.0
    s[13:17] = fc
    s[17:23] = np.asarray(ready_arm_rad, dtype=np.float32) + rng.uniform(-0.25, 0.25, size=6).astype(np.float32)
    s[23:29] = rng.uniform(-0.35, 0.35, size=6).astype(np.float32)
    return s
