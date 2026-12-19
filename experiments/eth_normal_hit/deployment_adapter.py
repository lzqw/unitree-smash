"""Mocap Online RK4 Command Planner, Sim2Real Deployment Adapter & Dual-Skill Router.

Provides:
  1. `MocapNormalHitCommandPlanner`:
       Strictly causal real-time mocap stream -> velocity estimator -> RK4 interception predictor
       -> ballistic normal-hit target `(p*_EE, n*_EE, v*_EE, T)`.
       Shared identically between 16 kHz `FullRacketEnvV4` evaluation and real-robot mocap deployment!
  2. `EthNormalHitDeploymentRuntime`:
       100 Hz causal runtime loading either `.pt` or pure-NumPy `.npz`, assembling the exact
       104D mocap actor observation, and optionally formatting Go2 SDK2 + PiPER S-V1.9-0 packets
       via `unitree_smash_sim2real_test/sim2real_test/hardware_contract.py`.
  3. `BadmintonSkillRouter`:
       Clean arbitration between existing Jump-Smash policy (high front-court smashes) and the
       ETH Normal-Hit policy (standing reachable court returns).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch

from .config import DEFAULT_SIM2REAL_ROOT, EthNormalHitConfig, build_preset_config
from .models import (
    ACT_DIM,
    ACTOR_OBS_DIM,
    EthBadmintonActor,
    NumpyEthNormalHitPolicy,
)
from .shuttle_perception import (
    TACTICAL_LANDING_ZONES,
    MocapShuttleTracker,
    classify_landing_zone,
    get_tactical_zone_center,
    predict_mocap_interception_rk4,
    quat_inverse_rotate,
    quat_rotate,
    select_optimal_interception_rk4,
    solve_ballistic_return_command,
)


@dataclass
class LowLevelCommand:
    """Unified physical low-level command contract shared across skills (Normal-Hit & Jump-Smash)."""

    q_des: np.ndarray  # (18,) physical target joint angles [rad] in QuadSmash order
    kp: np.ndarray  # (18,) desired joint stiffness
    kd: np.ndarray  # (18,) desired joint damping
    tau_limit: np.ndarray  # (18,) desired joint torque limits [Nm]


def inverse_map_prev_action(
    q_des_prev: np.ndarray,
    default_q18: np.ndarray,
    leg_scale: float,
    arm_scale: float,
    action_clip: float = 1.0,
) -> np.ndarray:
    """Inverse-map the actually executed physical `q_des_prev` into a policy's normalized `prev_action`."""
    scales = np.concatenate(
        (np.full(12, max(1e-6, float(leg_scale)), dtype=np.float32), np.full(6, max(1e-6, float(arm_scale)), dtype=np.float32))
    )
    raw = (np.asarray(q_des_prev, dtype=np.float32).reshape(18) - np.asarray(default_q18, dtype=np.float32).reshape(18)) / scales
    return np.clip(raw, -float(action_clip), float(action_clip)).astype(np.float32)


class PDGainRampMixer:
    """Linearly ramps `(kp, kd, tau_limit)` over `ramp_duration_s` (60-100 ms) on skill switches."""

    def __init__(self, ramp_duration_s: float = 0.08, dt_s: float = 0.01):
        self.ramp_steps = max(1, int(round(float(ramp_duration_s) / max(1e-4, float(dt_s)))))
        self._active_skill: str | None = None
        self._step_in_ramp: int = self.ramp_steps
        self._start_kp: np.ndarray | None = None
        self._start_kd: np.ndarray | None = None
        self._start_tau: np.ndarray | None = None
        self._last_cmd: LowLevelCommand | None = None

    def reset(self) -> None:
        self._active_skill = None
        self._step_in_ramp = self.ramp_steps
        self._start_kp = None
        self._start_kd = None
        self._start_tau = None
        self._last_cmd = None

    def mix(self, skill_name: str, cmd: LowLevelCommand) -> LowLevelCommand:
        if self._active_skill is not None and skill_name != self._active_skill and self._last_cmd is not None:
            self._start_kp = self._last_cmd.kp.copy()
            self._start_kd = self._last_cmd.kd.copy()
            self._start_tau = self._last_cmd.tau_limit.copy()
            self._step_in_ramp = 0
        self._active_skill = skill_name

        if self._step_in_ramp < self.ramp_steps and self._start_kp is not None:
            self._step_in_ramp += 1
            alpha = min(1.0, self._step_in_ramp / float(self.ramp_steps))
            out = LowLevelCommand(
                q_des=cmd.q_des.copy(),
                kp=((1.0 - alpha) * self._start_kp + alpha * cmd.kp).astype(np.float32),
                kd=((1.0 - alpha) * self._start_kd + alpha * cmd.kd).astype(np.float32),
                tau_limit=((1.0 - alpha) * self._start_tau + alpha * cmd.tau_limit).astype(np.float32),
            )
        else:
            out = LowLevelCommand(
                q_des=cmd.q_des.copy(),
                kp=cmd.kp.copy(),
                kd=cmd.kd.copy(),
                tau_limit=cmd.tau_limit.copy(),
            )
        self._last_cmd = out
        return out


def make_m_phys_record(
    *,
    legal_return: bool,
    net_clearance: float | None,
    p_land_xy: tuple[float, float] | None,
    v_out_xyz: tuple[float, float, float] | None,
    fall: bool,
    bms_violation: bool,
    peak_sum12_tau: float,
    t_recovery: float,
    post_robot_state: dict[str, Any],
    transition_jerk: float = 0.0,
    tactical_goal_id: int | None = None,
    zone_hit: bool | None = None,
) -> dict[str, Any]:
    """Standardized physical outcome schema for downstream AlphaZero M_phys chance-node training."""
    return {
        "legal_return": bool(legal_return),
        "net_clearance": None if net_clearance is None else round(float(net_clearance), 4),
        "p_land_xy": None if p_land_xy is None else [round(float(p_land_xy[0]), 4), round(float(p_land_xy[1]), 4)],
        "v_out_xyz": None
        if v_out_xyz is None
        else [round(float(v_out_xyz[0]), 4), round(float(v_out_xyz[1]), 4), round(float(v_out_xyz[2]), 4)],
        "fall": bool(fall),
        "bms_violation": bool(bms_violation),
        "peak_sum12_tau": round(float(peak_sum12_tau), 2),
        "T_recovery": round(float(t_recovery), 3),
        "post_robot_state": post_robot_state,
        "transition_jerk": round(float(transition_jerk), 4),
        "tactical_goal_id": tactical_goal_id,
        "zone_hit": zone_hit,
    }


@dataclass
class SkillRoutingDecision:
    skill: str  # "jump_smash" | "eth_normal_hit" | "stand_ready"
    reason: str
    predicted_hit_pos_m: tuple[float, float, float] | None
    time_to_hit_s: float | None
    tactical_goal_id: int | None = None


class PolicyRouter(ABC):
    """Pluggable high-level skill router interface (HeightFSM / Bandit / AlphaZero MCTS)."""

    @abstractmethod
    def route(
        self,
        *,
        high_intercept_pos_m: tuple[float, float, float] | None,
        high_time_to_hit_s: float | None,
        normal_intercept_pos_m: tuple[float, float, float] | None,
        normal_time_to_hit_s: float | None,
        robot_state: dict[str, Any] | None = None,
    ) -> SkillRoutingDecision:
        raise NotImplementedError


class HeightFSMRouter(PolicyRouter):
    """Rule-based baseline router (with explicit 1.42-1.48 m overlap & net-approach safety guard)."""

    def __init__(
        self,
        *,
        jump_smash_x_range_m: tuple[float, float] = (0.75, 1.35),
        jump_smash_y_abs_max_m: float = 0.65,
        jump_smash_z_min_m: float = 1.42,
        jump_smash_max_entry_base_x_m: float = 0.90,
        normal_hit_x_range_m: tuple[float, float] = (-2.40, 1.15),
        normal_hit_y_abs_max_m: float = 2.15,
        normal_hit_z_range_m: tuple[float, float] = (0.70, 1.48),
    ):
        self.jump_smash_x_range_m = jump_smash_x_range_m
        self.jump_smash_y_abs_max_m = float(jump_smash_y_abs_max_m)
        self.jump_smash_z_min_m = float(jump_smash_z_min_m)
        self.jump_smash_max_entry_base_x_m = float(jump_smash_max_entry_base_x_m)
        self.normal_hit_x_range_m = normal_hit_x_range_m
        self.normal_hit_y_abs_max_m = float(normal_hit_y_abs_max_m)
        self.normal_hit_z_range_m = normal_hit_z_range_m

    def route(
        self,
        *,
        high_intercept_pos_m: tuple[float, float, float] | None,
        high_time_to_hit_s: float | None,
        normal_intercept_pos_m: tuple[float, float, float] | None,
        normal_time_to_hit_s: float | None,
        robot_state: dict[str, Any] | None = None,
    ) -> SkillRoutingDecision:
        base_x = None
        if robot_state is not None and "base_pos_court" in robot_state:
            base_x = float(robot_state["base_pos_court"][0])
        jump_net_safe = base_x is None or (base_x <= self.jump_smash_max_entry_base_x_m)

        if (
            jump_net_safe
            and high_intercept_pos_m is not None
            and high_time_to_hit_s is not None
            and high_time_to_hit_s >= 0.55
            and self.jump_smash_x_range_m[0] <= high_intercept_pos_m[0] <= self.jump_smash_x_range_m[1]
            and abs(high_intercept_pos_m[1]) <= self.jump_smash_y_abs_max_m
            and high_intercept_pos_m[2] >= self.jump_smash_z_min_m
        ):
            return SkillRoutingDecision(
                skill="jump_smash",
                reason="High front-court ball qualifies for Jump-Smash policy with net run-up margin",
                predicted_hit_pos_m=high_intercept_pos_m,
                time_to_hit_s=high_time_to_hit_s,
            )

        if (
            normal_intercept_pos_m is not None
            and normal_time_to_hit_s is not None
            and normal_time_to_hit_s >= 0.25
            and self.normal_hit_x_range_m[0] <= normal_intercept_pos_m[0] <= self.normal_hit_x_range_m[1]
            and abs(normal_intercept_pos_m[1]) <= self.normal_hit_y_abs_max_m
            and self.normal_hit_z_range_m[0] <= normal_intercept_pos_m[2] <= self.normal_hit_z_range_m[1]
        ):
            return SkillRoutingDecision(
                skill="eth_normal_hit",
                reason="Ball falls within ETH whole-body normal-hit standing service envelope",
                predicted_hit_pos_m=normal_intercept_pos_m,
                time_to_hit_s=normal_time_to_hit_s,
                tactical_goal_id=1,
            )

        return SkillRoutingDecision(
            skill="stand_ready",
            reason="No qualified incoming shuttle trajectory",
            predicted_hit_pos_m=None,
            time_to_hit_s=None,
        )


# Backward-compatible alias for Height-FSM baseline
BadmintonSkillRouter = HeightFSMRouter


@runtime_checkable
class SkillProtocol(Protocol):
    """Standard SMDP skill protocol for high-level SkillExecutor / AlphaZero orchestration."""

    def can_start(self, robot_state: dict[str, Any], ball_traj: dict[str, Any]) -> tuple[bool, float]: ...
    def is_committed(self) -> bool: ...
    def is_terminated(self) -> bool: ...
    def set_tactical_goal(
        self, goal_id: int | None, external_target_landing_xy: np.ndarray | None = None
    ) -> None: ...


class MocapNormalHitCommandPlanner:
    """Online 100 Hz mocap shuttle tracker + RK4 interceptor + ballistic normal-hit target solver."""

    def __init__(
        self,
        num_envs: int,
        cfg: EthNormalHitConfig,
        *,
        target_height_z_m: float = 1.05,
        aim_opponent_xy_m: tuple[float, float] = (3.40, 0.00),
        device: str | torch.device = "cpu",
    ):
        self.N = int(num_envs)
        self.cfg = cfg
        self.device = torch.device(device)
        self.target_height_z_m = float(target_height_z_m)
        self.aim_xy = torch.tensor(aim_opponent_xy_m, dtype=torch.float32, device=self.device).unsqueeze(0).expand(self.N, 2).clone()
        self.tactical_goal_id = torch.ones(self.N, dtype=torch.long, device=self.device)
        self.drag_k = (
            1.0 / (0.5 * sum(cfg.targets.eth_aero_length_range_m))
            if cfg.targets.shuttle_physics_mode == "eth_real"
            else float(cfg.targets.quadsmash_drag_k_per_m)
        )
        self.tracker = MocapShuttleTracker(
            self.N, cfg.mocap, device=self.device, nominal_drag_k=self.drag_k
        )
        self.obs_count = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.has_cmd = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self.cmd_pos_court = torch.zeros((self.N, 3), device=self.device)
        self.cmd_normal_court = torch.tensor([0.85, 0.0, 0.52], device=self.device).expand(self.N, -1).clone()
        self.cmd_vel_court = torch.zeros((self.N, 3), device=self.device)
        self.cmd_hit_time_s = torch.zeros(self.N, device=self.device)
        self.cmd_score = torch.full((self.N,), -1e9, device=self.device)
        self.lock_horizon_s = 0.30
        self.score_hysteresis = 0.25
        self.use_robot_state_aware_selection = True
        self.ready_pos_xy = (
            torch.tensor(cfg.targets.court_home_xy_m, dtype=torch.float32, device=self.device)
            .unsqueeze(0)
            .repeat(self.N, 1)
        )

    def set_ready_pos_xy(self, ready_xy: tuple[float, float] | np.ndarray | torch.Tensor) -> None:
        """Configure defensive recovery pre-positioning target XY (for multi-rally agility)."""
        r_xy = torch.as_tensor(ready_xy, dtype=torch.float32, device=self.device)
        if r_xy.ndim == 1:
            r_xy = r_xy.view(1, 2).expand(self.N, 2)
        self.ready_pos_xy.copy_(r_xy)

    def set_tactical_goal(
        self,
        goal_id: int | torch.Tensor | None = None,
        external_target_landing_xy: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        """Assign discrete tactical landing zone ID or explicit `(x, y)` opponent target."""
        if external_target_landing_xy is not None:
            t_xy = torch.as_tensor(external_target_landing_xy, dtype=torch.float32, device=self.device)
            if t_xy.ndim == 1:
                t_xy = t_xy.view(1, 2).expand(self.N, 2)
            self.aim_xy.copy_(t_xy)
            if goal_id is not None:
                g = torch.as_tensor(goal_id, dtype=torch.long, device=self.device)
                self.tactical_goal_id.copy_(g.expand(self.N) if g.ndim == 0 else g)
            return
        if goal_id is not None:
            mode = self.cfg.targets.shuttle_physics_mode
            if isinstance(goal_id, (int, np.integer)):
                cx, cy = get_tactical_zone_center(int(goal_id), shuttle_physics_mode=mode)
                self.aim_xy[:, 0] = cx
                self.aim_xy[:, 1] = cy
                self.tactical_goal_id.fill_(int(goal_id))
            else:
                g = torch.as_tensor(goal_id, dtype=torch.long, device=self.device).view(self.N)
                centers = torch.tensor(
                    [get_tactical_zone_center(i, shuttle_physics_mode=mode) for i in range(len(TACTICAL_LANDING_ZONES))],
                    dtype=torch.float32,
                    device=self.device,
                )
                self.aim_xy.copy_(centers[g])
                self.tactical_goal_id.copy_(g)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.tracker.reset(env_ids)
        if env_ids is None:
            self.obs_count.zero_()
            self.has_cmd.zero_()
            self.cmd_pos_court.zero_()
            self.cmd_vel_court.zero_()
            self.cmd_hit_time_s.zero_()
            self.cmd_score.fill_(-1e9)
        elif env_ids.numel():
            self.obs_count[env_ids] = 0
            self.has_cmd[env_ids] = False
            self.cmd_pos_court[env_ids] = 0.0
            self.cmd_vel_court[env_ids] = 0.0
            self.cmd_hit_time_s[env_ids] = 0.0
            self.cmd_score[env_ids] = -1e9

    def step(
        self,
        *,
        dt_s: float,
        now_s: torch.Tensor,
        ball_pos_court: torch.Tensor,
        ball_present: torch.Tensor,
        ball_vel_court: torch.Tensor | None = None,
        base_pos_court: torch.Tensor | None = None,
        base_vel_xy: torch.Tensor | None = None,
        external_target_landing_xy: np.ndarray | torch.Tensor | None = None,
        add_noise: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Update mocap tracker and refresh robot-state-aware RK4 interception target command."""
        if external_target_landing_xy is not None:
            self.set_tactical_goal(external_target_landing_xy=external_target_landing_xy)
        m_pos, m_vel, m_pres = self.tracker.observe(
            ball_pos_court, ball_vel_court, ball_present, dt_s=dt_s, add_noise=add_noise
        )
        self.obs_count = torch.where(m_pres, self.obs_count + 1, torch.zeros_like(self.obs_count))

        # Hard target lock once t_to_hit <= 0.30 s to prevent mid-swing target drift!
        cur_t_rem = self.cmd_hit_time_s - now_s
        locked = self.has_cmd & (cur_t_rem <= float(self.lock_horizon_s)) & (cur_t_rem >= -0.45)

        # Replan once >= 4 mocap frames give clean incoming velocity and target is not locked
        replan = m_pres & (~locked) & (self.obs_count >= 4) & (m_vel[:, 0] < -1.0)
        if bool(replan.any()):
            tcfg = self.cfg.targets
            if self.use_robot_state_aware_selection:
                bp_xy = None if base_pos_court is None else base_pos_court[:, :2]
                pred = select_optimal_interception_rk4(
                    m_pos,
                    m_vel,
                    drag_k=self.drag_k,
                    base_pos_xy=bp_xy,
                    base_vel_xy=base_vel_xy,
                    target_landing_xy=self.aim_xy,
                    z_range_m=tcfg.target_z_range_m,
                    z_sweet_m=float(self.target_height_z_m),
                    x_range_m=(tcfg.target_x_range_m[0] - 0.25, tcfg.net_plane_x_m - 0.30),
                    y_abs_max_m=tcfg.target_y_range_m[1] + 0.25,
                )
                cand_score = pred["score"]
            else:
                pred = predict_mocap_interception_rk4(
                    m_pos,
                    m_vel,
                    drag_k=self.drag_k,
                    target_height_z_m=self.target_height_z_m,
                )
                cand_score = torch.zeros(self.N, device=self.device)

            p_hit = pred["pos_court"]
            v_in = pred["vel_court"]
            t_rem = pred["time_to_hit_s"]
            in_box = (
                pred["valid"]
                & (p_hit[:, 0] >= tcfg.target_x_range_m[0] - 0.35)
                & (p_hit[:, 0] <= tcfg.net_plane_x_m - 0.25)
                & (p_hit[:, 1].abs() <= tcfg.target_y_range_m[1] + 0.35)
                & (t_rem >= 0.03)
                & (t_rem <= 2.2)
            )
            # Compensate for mocap ring latency (`m_pos, m_vel` were measured at `now_s - latency_s`)!
            latency_s = float(self.tracker.latency) * float(dt_s)
            cand_hit_t = now_s - latency_s + t_rem
            # Anti-chatter hysteresis: accept smoothly refined same-T updates (<35 ms shift) OR
            # genuinely better candidate score exceeding hysteresis threshold
            same_phase = (cand_hit_t - self.cmd_hit_time_s).abs() < 0.035
            hyst_ok = (~self.has_cmd) | same_phase | (cand_score > (self.cmd_score + float(self.score_hysteresis)))
            upd = replan & in_box & hyst_ok
            if bool(upd.any()):
                aim = self.aim_xy
                n_cmd, v_cmd = solve_ballistic_return_command(
                    p_hit,
                    v_in,
                    aim,
                    net_x_m=tcfg.net_plane_x_m,
                    net_clearance_z_m=tcfg.net_center_top_m + 0.30,
                    drag_k=self.drag_k,
                    restitution=tcfg.shuttle_restitution,
                    tangential_retention=tcfg.shuttle_tangential_retention,
                    speed_bounds=tcfg.swing_speed_range_mps,
                    elev_deg_bounds=tcfg.normal_elev_deg_range,
                    yaw_deg_bounds=tcfg.normal_yaw_deg_range,
                    pd_lag_comp_mps=float(getattr(tcfg, "high_drag_pd_lag_comp_mps", 0.0)),
                )
                self.cmd_pos_court = torch.where(upd.unsqueeze(-1), p_hit, self.cmd_pos_court)
                self.cmd_normal_court = torch.where(upd.unsqueeze(-1), n_cmd, self.cmd_normal_court)
                self.cmd_vel_court = torch.where(upd.unsqueeze(-1), v_cmd, self.cmd_vel_court)
                self.cmd_hit_time_s = torch.where(upd, cand_hit_t, self.cmd_hit_time_s)
                self.cmd_score = torch.where(upd, cand_score, self.cmd_score)
                self.has_cmd |= upd

        t_to_hit = self.cmd_hit_time_s - now_s
        expired = t_to_hit < -0.45
        self.has_cmd &= ~expired
        self.cmd_score = torch.where(expired, torch.full_like(self.cmd_score, -1e9), self.cmd_score)

        return {
            "mocap_pos_court": m_pos,
            "mocap_vel_court": m_vel,
            "mocap_present": m_pres,
            "has_cmd": self.has_cmd,
            "cmd_pos_court": self.cmd_pos_court,
            "cmd_normal_court": self.cmd_normal_court,
            "cmd_vel_court": self.cmd_vel_court,
            "time_to_hit_s": torch.where(self.has_cmd, t_to_hit, torch.zeros_like(t_to_hit)),
            "target_aim_xy": self.aim_xy,
            "tactical_goal_id": self.tactical_goal_id,
            "ready_pos_xy": self.ready_pos_xy,
        }


def assemble_single_actor_obs(
    *,
    base_pos_court: np.ndarray,
    base_quat_wxyz: np.ndarray,
    base_lin_vel_w: np.ndarray,
    base_ang_vel_w: np.ndarray,
    projected_gravity_b: np.ndarray,
    q18: np.ndarray,
    default_q18: np.ndarray,
    qd18: np.ndarray,
    prev_act18: np.ndarray,
    foot_contact4: np.ndarray,
    ee_pos_court: np.ndarray,
    ee_normal_court: np.ndarray,
    ee_vel_court: np.ndarray,
    ball_pos_court: np.ndarray,
    ball_vel_court: np.ndarray,
    ball_present: bool,
    cmd_pos_court: np.ndarray,
    cmd_normal_court: np.ndarray,
    cmd_vel_court: np.ndarray,
    time_to_hit_s: float,
    target_valid: bool,
) -> np.ndarray:
    """Assemble a single 104D causal Mocap actor observation for single-env / real-robot deployment."""
    q_t = torch.tensor(base_quat_wxyz, dtype=torch.float32).view(1, 4)
    bp = np.asarray(base_pos_court, dtype=np.float32).reshape(3)
    bv_w = np.asarray(base_lin_vel_w, dtype=np.float32).reshape(3)
    bw_w = np.asarray(base_ang_vel_w, dtype=np.float32).reshape(3)
    ee_p = np.asarray(ee_pos_court, dtype=np.float32).reshape(3)
    ee_n = np.asarray(ee_normal_court, dtype=np.float32).reshape(3)
    ee_v = np.asarray(ee_vel_court, dtype=np.float32).reshape(3)
    ball_p = np.asarray(ball_pos_court, dtype=np.float32).reshape(3)
    ball_v = np.asarray(ball_vel_court, dtype=np.float32).reshape(3)

    v_b = quat_inverse_rotate(q_t, torch.from_numpy(bv_w).view(1, 3))[0].numpy()
    w_b = quat_inverse_rotate(q_t, torch.from_numpy(bw_w).view(1, 3))[0].numpy()
    fwd_w = quat_rotate(q_t, torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32))[0]
    h_xy = (fwd_w[:2] / max(1e-6, float(fwd_w[:2].norm().item()))).numpy()

    # WORLD-ABSOLUTE velocities rotated into base orientation frame (matches `cmd_v` & `eth_normal_hit_env.py`!)
    rkt_p_b = quat_inverse_rotate(q_t, torch.from_numpy(ee_p - bp).view(1, 3))[0].numpy()
    rkt_n_b = quat_inverse_rotate(q_t, torch.from_numpy(ee_n).view(1, 3))[0].numpy()
    rkt_v_b = quat_inverse_rotate(q_t, torch.from_numpy(ee_v).view(1, 3))[0].numpy()

    bp_f = 1.0 if ball_present else 0.0
    ball_p_b = quat_inverse_rotate(q_t, torch.from_numpy(ball_p - bp).view(1, 3))[0].numpy() * bp_f
    ball_v_b = quat_inverse_rotate(q_t, torch.from_numpy(ball_v).view(1, 3))[0].numpy() * bp_f
    rel_bp = (ball_p_b - rkt_p_b) * bp_f
    rel_bv = (ball_v_b - rkt_v_b) * bp_f

    vis = 1.0 if target_valid else 0.0
    rel_cmd_p = (
        quat_inverse_rotate(q_t, torch.from_numpy(np.asarray(cmd_pos_court, dtype=np.float32) - ee_p).view(1, 3))[0].numpy()
        * vis
    )
    cmd_n = quat_inverse_rotate(q_t, torch.from_numpy(np.asarray(cmd_normal_court, dtype=np.float32)).view(1, 3))[0].numpy() * vis
    cmd_v = quat_inverse_rotate(q_t, torch.from_numpy(np.asarray(cmd_vel_court, dtype=np.float32)).view(1, 3))[0].numpy() * vis
    t_rem = float(np.clip(time_to_hit_s, -0.6, 2.5)) * vis

    obs = np.concatenate(
        [
            v_b.reshape(3),
            w_b.reshape(3),
            np.asarray(projected_gravity_b, dtype=np.float32).reshape(3),
            h_xy.astype(np.float32).reshape(2),
            bp[:2].reshape(2),
            (np.asarray(q18, dtype=np.float32) - np.asarray(default_q18, dtype=np.float32)).reshape(18),
            np.asarray(qd18, dtype=np.float32).reshape(18),
            np.asarray(prev_act18, dtype=np.float32).reshape(18),
            np.asarray(foot_contact4, dtype=np.float32).reshape(4),
            rkt_p_b.reshape(3),
            rkt_n_b.reshape(3),
            rkt_v_b.reshape(3),
            ball_p_b.reshape(3),
            ball_v_b.reshape(3),
            np.array([bp_f], dtype=np.float32),
            rel_bp.reshape(3),
            rel_bv.reshape(3),
            rel_cmd_p.reshape(3),
            cmd_n.reshape(3),
            cmd_v.reshape(3),
            np.array([t_rem, vis], dtype=np.float32),
        ],
        axis=0,
    )
    assert obs.shape == (ACTOR_OBS_DIM,)
    return np.nan_to_num(obs, nan=0.0, posinf=15.0, neginf=-15.0)


class EthNormalHitDeploymentRuntime:
    """100 Hz deployment runtime bridging trained policy to Go2 SDK2 + PiPER S-V1.9-0."""

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        device: str = "cpu",
        sim2real_root: Path = DEFAULT_SIM2REAL_ROOT,
    ):
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.sim2real_root = Path(sim2real_root).resolve()
        self.prev_act18 = np.zeros(ACT_DIM, dtype=np.float32)
        self.prev_target_q18: np.ndarray | None = None

        if self.checkpoint_path.suffix == ".npz":
            self.backend = "numpy"
            self.np_policy = NumpyEthNormalHitPolicy(self.checkpoint_path)
            self.torch_actor = None
            self.default_q18 = self.np_policy.default_q18.copy()
            self.leg_scale = self.np_policy.leg_action_scale_rad
            self.arm_scale = self.np_policy.arm_action_scale_rad
            self.action_clip = self.np_policy.action_clip
            self.control_dt_s = self.np_policy.control_dt_s
            self.cfg = build_preset_config("go2_mocap_ppo_wm")
        else:
            self.backend = "torch"
            self.np_policy = None
            ckpt = torch.load(self.checkpoint_path, map_location=device, weights_only=False)
            self.cfg = EthNormalHitConfig.from_dict(ckpt["config"])
            self.device = torch.device(device)
            self.torch_actor = EthBadmintonActor(
                obs_dim=int(ckpt.get("actor_obs_dim", ACTOR_OBS_DIM)),
                act_dim=int(ckpt.get("act_dim", ACT_DIM)),
                hidden_dims=self.cfg.np3o.actor_hidden_dims,
                activation=self.cfg.np3o.activation,
                use_layer_norm=self.cfg.np3o.use_layer_norm,
                decoupled_leg_arm_heads=self.cfg.np3o.decoupled_leg_arm_heads,
                use_tanh_action_bound=self.cfg.robot.use_tanh_action_bound,
                state_dependent_std=self.cfg.np3o.state_dependent_std,
                init_leg_noise_std=self.cfg.np3o.init_leg_noise_std,
                init_arm_noise_std=self.cfg.np3o.init_arm_noise_std,
                min_log_std=self.cfg.np3o.min_log_std,
                max_log_std=self.cfg.np3o.max_log_std,
            ).to(self.device)
            self.torch_actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
            self.torch_actor.eval()
            self.default_q18 = np.asarray(ckpt["default_q18"], dtype=np.float32).reshape(18)
            self.leg_scale = float(self.cfg.robot.leg_action_scale_rad)
            self.arm_scale = float(self.cfg.robot.arm_action_scale_rad)
            self.action_clip = float(self.cfg.robot.action_clip)
            self.control_dt_s = float(self.cfg.robot.control_dt_s)

    def reset(self) -> None:
        self.prev_act18[:] = 0.0
        self.prev_target_q18 = None

    def infer_joint_targets(self, actor_obs_104: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        obs = np.asarray(actor_obs_104, dtype=np.float32).reshape(ACTOR_OBS_DIM)
        if self.backend == "numpy":
            assert self.np_policy is not None
            raw = self.np_policy.act(obs)
        else:
            assert self.torch_actor is not None
            with torch.inference_mode():
                t_obs = torch.from_numpy(obs).to(self.device).unsqueeze(0)
                raw = self.torch_actor.mean_action(t_obs)[0].detach().cpu().numpy().astype(np.float32)

        raw_clipped = np.clip(raw, -self.action_clip, self.action_clip)
        scales = np.concatenate(
            (np.full(12, self.leg_scale, dtype=np.float32), np.full(6, self.arm_scale, dtype=np.float32))
        )
        target_q18 = self.default_q18 + scales * raw_clipped
        self.prev_act18 = raw_clipped.copy()
        return raw_clipped, target_q18

    def infer_low_level_command(self, actor_obs_104: np.ndarray) -> LowLevelCommand:
        """Return unified `LowLevelCommand` (q_des, kp, kd, tau_limit) for SkillExecutor / PDGainRampMixer."""
        _raw, target_q18 = self.infer_joint_targets(actor_obs_104)
        rc = self.cfg.robot
        kp = np.concatenate(
            (np.full(12, rc.go2_kp, dtype=np.float32), np.full(6, rc.piper_kp, dtype=np.float32))
        )
        kd = np.concatenate(
            (np.full(12, rc.go2_kd, dtype=np.float32), np.full(6, rc.piper_kd, dtype=np.float32))
        )
        tau_limit = np.concatenate(
            (
                np.full(8, rc.go2_hip_thigh_effort_nm, dtype=np.float32),
                np.full(4, rc.go2_calf_effort_nm, dtype=np.float32),
                np.asarray(rc.piper_effort_nm, dtype=np.float32),
            )
        )
        return LowLevelCommand(q_des=target_q18.astype(np.float32), kp=kp, kd=kd, tau_limit=tau_limit)

    def build_real_robot_packet(
        self,
        *,
        tick: int,
        time_s: float,
        actor_obs_104: np.ndarray,
        joint_limits_18x2: np.ndarray,
        phase_name: str = "ETH_NORMAL_HIT",
        arm_max_slew_rad_s: float = 6.0,
    ) -> Any:
        if str(self.sim2real_root) not in sys.path:
            sys.path.insert(0, str(self.sim2real_root))
        from sim2real_test.hardware_contract import build_hardware_packet

        _raw, target_q18 = self.infer_joint_targets(actor_obs_104)
        pkt = build_hardware_packet(
            tick=tick,
            time_s=time_s,
            target_q_18=target_q18,
            joint_limits_18x2=joint_limits_18x2,
            prev_target_q_18=self.prev_target_q18,
            phase_name=phase_name,
            recovery_gate_active=False,
            dt_s=self.control_dt_s,
            arm_max_slew_rad_s=arm_max_slew_rad_s,
        )
        self.prev_target_q18 = np.clip(
            target_q18,
            np.asarray(joint_limits_18x2)[:, 0],
            np.asarray(joint_limits_18x2)[:, 1],
        )
        return pkt


class NormalHitObsAdapter:
    """Dual-stream 100 Hz observation adapter kept hot even when another skill is active."""

    def __init__(
        self,
        runtime: EthNormalHitDeploymentRuntime,
        *,
        target_height_z_m: float = 1.05,
        device: str = "cpu",
    ):
        self.runtime = runtime
        self.planner = MocapNormalHitCommandPlanner(
            1, runtime.cfg, target_height_z_m=target_height_z_m, device=device
        )
        self.device = torch.device(device)
        self.latest_obs104 = np.zeros(ACTOR_OBS_DIM, dtype=np.float32)
        self.latest_plan: dict[str, Any] = {}
        self.prev_act18 = np.zeros(ACT_DIM, dtype=np.float32)

    def reset(self) -> None:
        self.planner.reset()
        self.latest_obs104[:] = 0.0
        self.latest_plan = {}
        self.prev_act18[:] = 0.0

    def update(
        self,
        *,
        time_s: float,
        raw_mocap: dict[str, Any],
        raw_imu: dict[str, Any],
        raw_joints: dict[str, Any],
        q_des_prev: np.ndarray | None = None,
        external_target_landing_xy: np.ndarray | None = None,
    ) -> np.ndarray:
        """Refresh causal RK4 tracker & 104D observation (invoked every 100 Hz tick unconditionally)."""
        if q_des_prev is not None:
            self.prev_act18 = inverse_map_prev_action(
                q_des_prev,
                self.runtime.default_q18,
                self.runtime.leg_scale,
                self.runtime.arm_scale,
                self.runtime.action_clip,
            )

        ball_p = torch.as_tensor(raw_mocap["ball_pos_court"], dtype=torch.float32, device=self.device).view(1, 3)
        ball_pres = torch.tensor([bool(raw_mocap.get("ball_present", False))], dtype=torch.bool, device=self.device)
        ball_v = raw_mocap.get("ball_vel_court")
        ball_v_t = None if ball_v is None else torch.as_tensor(ball_v, dtype=torch.float32, device=self.device).view(1, 3)

        base_p_t = torch.as_tensor(raw_mocap["base_pos_court"], dtype=torch.float32, device=self.device).view(1, 3)
        base_v_xy_t = torch.as_tensor(raw_mocap["base_lin_vel_w"][:2], dtype=torch.float32, device=self.device).view(1, 2)
        plan = self.planner.step(
            dt_s=self.runtime.control_dt_s,
            now_s=torch.tensor([float(time_s)], dtype=torch.float32, device=self.device),
            ball_pos_court=ball_p,
            ball_present=ball_pres,
            ball_vel_court=ball_v_t,
            base_pos_court=base_p_t,
            base_vel_xy=base_v_xy_t,
            external_target_landing_xy=external_target_landing_xy,
            add_noise=False,
        )
        self.latest_plan = {
            "has_cmd": bool(plan["has_cmd"][0].item()),
            "cmd_pos_court": plan["cmd_pos_court"][0].detach().cpu().numpy(),
            "cmd_normal_court": plan["cmd_normal_court"][0].detach().cpu().numpy(),
            "cmd_vel_court": plan["cmd_vel_court"][0].detach().cpu().numpy(),
            "time_to_hit_s": float(plan["time_to_hit_s"][0].item()),
            "mocap_pos_court": plan["mocap_pos_court"][0].detach().cpu().numpy(),
            "mocap_vel_court": plan["mocap_vel_court"][0].detach().cpu().numpy(),
            "mocap_present": bool(plan["mocap_present"][0].item()),
            "tactical_goal_id": int(plan["tactical_goal_id"][0].item()),
        }
        self.latest_obs104 = assemble_single_actor_obs(
            base_pos_court=np.asarray(raw_mocap["base_pos_court"], dtype=np.float32),
            base_quat_wxyz=np.asarray(raw_imu["base_quat_wxyz"], dtype=np.float32),
            base_lin_vel_w=np.asarray(raw_mocap["base_lin_vel_w"], dtype=np.float32),
            base_ang_vel_w=np.asarray(raw_imu["base_ang_vel_w"], dtype=np.float32),
            projected_gravity_b=np.asarray(raw_imu["projected_gravity_b"], dtype=np.float32),
            q18=np.asarray(raw_joints["q18"], dtype=np.float32),
            default_q18=self.runtime.default_q18,
            qd18=np.asarray(raw_joints["qd18"], dtype=np.float32),
            prev_act18=self.prev_act18,
            foot_contact4=np.asarray(raw_joints["foot_contact4"], dtype=np.float32),
            ee_pos_court=np.asarray(raw_mocap["ee_pos_court"], dtype=np.float32),
            ee_normal_court=np.asarray(raw_mocap["ee_normal_court"], dtype=np.float32),
            ee_vel_court=np.asarray(raw_mocap["ee_vel_court"], dtype=np.float32),
            ball_pos_court=self.latest_plan["mocap_pos_court"],
            ball_vel_court=self.latest_plan["mocap_vel_court"],
            ball_present=self.latest_plan["mocap_present"],
            cmd_pos_court=self.latest_plan["cmd_pos_court"],
            cmd_normal_court=self.latest_plan["cmd_normal_court"],
            cmd_vel_court=self.latest_plan["cmd_vel_court"],
            time_to_hit_s=self.latest_plan["time_to_hit_s"],
            target_valid=self.latest_plan["has_cmd"],
        )
        return self.latest_obs104


class EthNormalHitSkill:
    """SMDP-compliant wrapper implementing `SkillProtocol` for SkillExecutor / AlphaZero."""

    def __init__(self, runtime: EthNormalHitDeploymentRuntime, obs_adapter: NormalHitObsAdapter):
        self.runtime = runtime
        self.obs_adapter = obs_adapter
        self._committed_window_s = 0.25
        self._followthrough_done_s = -0.35

    def can_start(self, robot_state: dict[str, Any], ball_traj: dict[str, Any]) -> tuple[bool, float]:
        tcfg = self.runtime.cfg.targets
        ccfg = self.runtime.cfg.constraints
        net_x_lim = float(tcfg.net_plane_x_m - ccfg.net_safety_margin_m)
        base_pos = np.asarray(robot_state.get("base_pos_court", [-0.5, 0.0, 0.315]), dtype=np.float32)
        if float(base_pos[0]) > net_x_lim + 0.05:
            return False, 1.0
        tilt_deg = float(robot_state.get("tilt_deg", 0.0))
        if tilt_deg > 30.0:
            return False, 1.0

        p_hit = ball_traj.get("normal_intercept_pos_m")
        t_rem = ball_traj.get("normal_time_to_hit_s")
        if p_hit is None or t_rem is None or float(t_rem) < 0.20:
            return False, 1.0
        px, py, pz = float(p_hit[0]), float(p_hit[1]), float(p_hit[2])
        in_env = (
            (tcfg.target_x_range_m[0] - 0.30) <= px <= (tcfg.target_x_range_m[1] + 0.15)
            and abs(py) <= (tcfg.target_y_range_m[1] + 0.30)
            and 0.70 <= pz <= 1.48
        )
        if not in_env:
            return False, 1.0

        # Smooth OOD score in [0, 1] combining entry speed, tilt, and reach distance
        v_xy = float(np.linalg.norm(robot_state.get("base_lin_vel_xy", [0.0, 0.0])))
        dist = float(np.hypot(px - float(base_pos[0]), py - float(base_pos[1])))
        req_spd = dist / max(0.25, float(t_rem))
        ood = float(np.clip(0.25 * (tilt_deg / 20.0) + 0.25 * (v_xy / 1.5) + 0.50 * max(0.0, (req_spd - 1.8) / 1.5), 0.0, 1.0))
        return True, ood

    def is_committed(self) -> bool:
        plan = self.obs_adapter.latest_plan
        if not plan or not plan.get("has_cmd", False):
            return False
        t_rem = float(plan.get("time_to_hit_s", 1.0))
        return 0.0 <= t_rem <= self._committed_window_s

    def is_terminated(self) -> bool:
        plan = self.obs_adapter.latest_plan
        if not plan or not plan.get("has_cmd", False):
            return True
        return float(plan.get("time_to_hit_s", -1.0)) <= self._followthrough_done_s

    def set_tactical_goal(
        self, goal_id: int | None, external_target_landing_xy: np.ndarray | None = None
    ) -> None:
        self.obs_adapter.planner.set_tactical_goal(
            goal_id=goal_id, external_target_landing_xy=external_target_landing_xy
        )

    def act(self) -> LowLevelCommand:
        return self.runtime.infer_low_level_command(self.obs_adapter.latest_obs104)


# Backward-compatible alias
CausalNormalHitCommandPlanner = MocapNormalHitCommandPlanner
