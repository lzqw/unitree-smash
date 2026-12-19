"""10 Hz Embodied AlphaZero MCTS Router & 100 Hz Dual-Skill Cerebellum Executor Bridge.

Implements Section 4 of the Embodied AlphaZero Technical Report:
  - `AlphaZeroMCTSRouter`: Pluggable `PolicyRouter` driving 10 Hz Stochastic MCTS (`<8 ms`)
    with root `DEFER` observation gating and pre-commitment value hysteresis `delta_hyst`.
  - `DualSkillExecutor`: 100 Hz real-time skill orchestrator uniting `eth_normal_hit` (104D)
    and `jump_smash` (794D) with:
      1. Unconditional 100 Hz background dual-stream observation refresh (`ObsAdapter.update`)
      2. Physical `q_des_prev` inverse-mapping (`inverse_map_prev_action`) on skill handover
      3. `80 ms` linear PD gain & torque limit ramp (`PDGainRampMixer`)
      4. Active post-hit defensive pre-positioning (`set_ready_pos_xy(r*)`) toward `S_hub`.
"""
from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..deployment_adapter import (
    EthNormalHitSkill,
    LowLevelCommand,
    PDGainRampMixer,
    PolicyRouter,
    SkillRoutingDecision,
)
from .esmsg import (
    SELF_STATE_DIM,
    ActionCatalog,
    ESMSGConfig,
    MacroGameState,
    OpponentBeliefTracker,
    TacticalAction,
    build_causal_trajectory_cluster_rk4,
    check_in_s_hub,
)
from .models_and_mcts import EmbodiedStochasticMCTS


@runtime_checkable
class JumpSmashAdapterProtocol(Protocol):
    """Protocol for 794D Jump-Smash (`step32b` / `step22b`) 100 Hz observation & control adapter."""

    def update(
        self,
        *,
        time_s: float,
        raw_mocap: dict[str, Any],
        raw_imu: dict[str, Any],
        raw_joints: dict[str, Any],
        q_des_prev: np.ndarray | None = None,
    ) -> None: ...

    def is_committed(self) -> bool: ...
    def is_terminated(self) -> bool: ...
    def set_tactical_goal(self, goal_id: int | None, external_target_landing_xy: np.ndarray | None = None) -> None: ...
    def act(self) -> LowLevelCommand: ...


class AlphaZeroMCTSRouter(PolicyRouter):
    """10 Hz Physics-Grounded Embodied AlphaZero Router implementing `PolicyRouter`."""

    def __init__(
        self,
        mcts: EmbodiedStochasticMCTS,
        *,
        n_sims: int = 36,
        decision_interval_s: float = 0.10,
    ):
        self.mcts = mcts
        self.catalog: ActionCatalog = mcts.catalog
        self.cfg: ESMSGConfig = mcts.cfg
        self.n_sims = int(n_sims)
        self.decision_interval_s = float(decision_interval_s)
        self.belief_tracker = OpponentBeliefTracker()

        self.current_action_id: int | None = None
        self.last_skill_id: int = 0
        self.last_search_result: dict[str, Any] | None = None
        self._last_route_time_s: float = -1e9

    def reset(self) -> None:
        self.current_action_id = None
        self.last_skill_id = 0
        self.last_search_result = None
        self._last_route_time_s = -1e9

    def route_macro_state(self, state: MacroGameState) -> tuple[TacticalAction, dict[str, Any]]:
        """Execute 10 Hz Stochastic MCTS with value hysteresis gate and return `(TacticalAction, info)`."""
        res = self.mcts.search(
            state,
            n_sims=self.n_sims,
            temperature=0.0,
            current_committed_action_id=self.current_action_id,
        )
        act: TacticalAction = res["action"]
        if not act.is_defer:
            self.current_action_id = act.action_id
        self.last_search_result = res
        return act, res

    def route(
        self,
        *,
        high_intercept_pos_m: tuple[float, float, float] | None,
        high_time_to_hit_s: float | None,
        normal_intercept_pos_m: tuple[float, float, float] | None,
        normal_time_to_hit_s: float | None,
        robot_state: dict[str, Any] | None = None,
    ) -> SkillRoutingDecision:
        """Standard `PolicyRouter.route(...)` entrypoint compatible with `deployment_adapter.py`."""
        rs = robot_state or {}
        if "macro_game_state" in rs and isinstance(rs["macro_game_state"], MacroGameState):
            st = rs["macro_game_state"]
        else:
            s_self = np.zeros(SELF_STATE_DIM, dtype=np.float32)
            bp = np.asarray(rs.get("base_pos_court", [-0.15, 0.0, 0.315]), dtype=np.float32)
            bv = np.asarray(rs.get("base_lin_vel_w", [0.0, 0.0, 0.0]), dtype=np.float32)
            bw = np.asarray(rs.get("base_ang_vel_w", [0.0, 0.0, 0.0]), dtype=np.float32)
            gp = np.asarray(rs.get("projected_gravity_b", [0.0, 0.0, -1.0]), dtype=np.float32)
            fc = np.asarray(rs.get("foot_contact4", [1.0, 1.0, 1.0, 1.0]), dtype=np.float32)
            qa = np.asarray(rs.get("q_arm6", [0.08, 1.20, -2.58, -0.16, -1.06, 0.14]), dtype=np.float32)
            qda = np.asarray(rs.get("qd_arm6", np.zeros(6)), dtype=np.float32)
            s_self[0:3] = bp[:3]
            s_self[3:6] = bv[:3]
            s_self[6:9] = bw[:3]
            s_self[9:12] = gp[:3]
            s_self[12] = float(rs.get("yaw_rad", 0.0))
            s_self[13:17] = fc[:4]
            s_self[17:23] = qa[:6]
            s_self[23:29] = qda[:6]

            if "ball_pos_court" in rs and "ball_vel_court" in rs:
                traj = build_causal_trajectory_cluster_rk4(
                    np.asarray(rs["ball_pos_court"], dtype=np.float32),
                    np.asarray(rs["ball_vel_court"], dtype=np.float32),
                    drag_k=self.cfg.drag_k,
                    obs_frames=int(rs.get("obs_frames", 8)),
                )
            elif high_intercept_pos_m is not None and high_time_to_hit_s is not None:
                p_ref = np.asarray(high_intercept_pos_m, dtype=np.float32)
                v_ref = np.array([-2.2, 0.0, -4.5], dtype=np.float32)
                p_back = p_ref - v_ref * float(high_time_to_hit_s)
                traj = build_causal_trajectory_cluster_rk4(p_back, v_ref, drag_k=self.cfg.drag_k)
            elif normal_intercept_pos_m is not None and normal_time_to_hit_s is not None:
                p_ref = np.asarray(normal_intercept_pos_m, dtype=np.float32)
                v_ref = np.array([-2.2, 0.0, -4.8], dtype=np.float32)
                p_back = p_ref - v_ref * float(normal_time_to_hit_s)
                traj = build_causal_trajectory_cluster_rk4(p_back, v_ref, drag_k=self.cfg.drag_k)
            else:
                return SkillRoutingDecision("stand_ready", "No incoming shuttle trajectory", None, None)

            s_opp = np.asarray(rs.get("s_opp", [4.5, 0.0, 0.0, 0.0, 0.0]), dtype=np.float32)
            st = MacroGameState(
                s_self=s_self,
                s_opp=s_opp,
                traj_ball=traj,
                k_prev=self.last_skill_id,
                theta_opp=self.belief_tracker.belief.copy(),
                allow_defer=bool(rs.get("allow_defer", True)),
            )

        act, res = self.route_macro_state(st)
        if act.is_defer:
            return SkillRoutingDecision(
                skill="stand_ready",
                reason=f"EmbodiedAlphaZero DEFER (+100ms obs refinement, cov_tr={st.traj_ball.cov_trace:.4f})",
                predicted_hit_pos_m=normal_intercept_pos_m,
                time_to_hit_s=normal_time_to_hit_s,
                tactical_goal_id=None,
            )

        self.last_skill_id = act.skill_id
        c_a = res["c_a"]
        p_hit_tuple = (float(c_a[0]), float(c_a[1]), float(c_a[2]))
        t_hit_val = float(c_a[9])
        return SkillRoutingDecision(
            skill=act.skill_name,
            reason=f"EmbodiedAlphaZero MCTS -> ({act.skill_name}, {act.zone_name}, {act.recovery_name}) V={res['root_value']:+.3f} ({res['latency_ms']:.1f}ms)",
            predicted_hit_pos_m=p_hit_tuple,
            time_to_hit_s=t_hit_val,
            tactical_goal_id=act.zone_id,
        )


class DualSkillExecutor:
    """100 Hz Low-Level Skill Executor orchestrating `eth_normal_hit` + `jump_smash` seamlessly."""

    def __init__(
        self,
        router: AlphaZeroMCTSRouter,
        normal_hit_skill: EthNormalHitSkill,
        jump_smash_skill: JumpSmashAdapterProtocol | None = None,
        *,
        ramp_duration_s: float = 0.08,
        control_dt_s: float = 0.01,
    ):
        self.router = router
        self.normal_skill = normal_hit_skill
        self.jump_skill = jump_smash_skill
        self.mixer = PDGainRampMixer(ramp_duration_s=ramp_duration_s, dt_s=control_dt_s)
        self.control_dt_s = float(control_dt_s)

        self.active_skill_name: str = "eth_normal_hit"
        self.locked_action: TacticalAction | None = None
        self.q_des_prev: np.ndarray | None = None
        self._last_mcts_time_s: float = -1e9

    def reset(self) -> None:
        self.router.reset()
        self.mixer.reset()
        self.normal_skill.obs_adapter.reset()
        self.normal_skill.runtime.reset()
        self.active_skill_name = "eth_normal_hit"
        self.locked_action = None
        self.q_des_prev = None
        self._last_mcts_time_s = -1e9

    def step_100hz(
        self,
        *,
        time_s: float,
        raw_mocap: dict[str, Any],
        raw_imu: dict[str, Any],
        raw_joints: dict[str, Any],
        s_opp: np.ndarray | None = None,
    ) -> tuple[LowLevelCommand, dict[str, Any]]:
        """Execute one 100 Hz tick: dual-stream update -> 10 Hz MCTS (if uncommitted) -> 80ms PD ramp."""
        # 1. Unconditional dual-stream background observation update + q_des_prev inverse mapping!
        aim_override = None if (self.locked_action is None or self.locked_action.is_defer) else np.asarray(self.locked_action.aim_xy_m, dtype=np.float32)
        self.normal_skill.obs_adapter.update(
            time_s=time_s,
            raw_mocap=raw_mocap,
            raw_imu=raw_imu,
            raw_joints=raw_joints,
            q_des_prev=self.q_des_prev,
            external_target_landing_xy=aim_override,
        )
        if self.jump_skill is not None:
            self.jump_skill.update(
                time_s=time_s,
                raw_mocap=raw_mocap,
                raw_imu=raw_imu,
                raw_joints=raw_joints,
                q_des_prev=self.q_des_prev,
            )

        # 2. Check SMDP commitment & termination status
        committed = False
        if self.active_skill_name == "jump_smash" and self.jump_skill is not None:
            committed = self.jump_skill.is_committed() and (not self.jump_skill.is_terminated())
        elif self.active_skill_name == "eth_normal_hit":
            committed = self.normal_skill.is_committed()

        # 3. Run 10 Hz tactical Stochastic MCTS when uncommitted and ball is in flight
        ball_pres = bool(raw_mocap.get("ball_present", False))
        mcts_ran = False
        if (not committed) and ball_pres and ((time_s - self._last_mcts_time_s) >= self.router.decision_interval_s - 1e-6):
            self._last_mcts_time_s = float(time_s)
            mcts_ran = True
            q18 = np.asarray(raw_joints["q18"], dtype=np.float32)
            qd18 = np.asarray(raw_joints["qd18"], dtype=np.float32)
            rs = {
                "base_pos_court": raw_mocap["base_pos_court"],
                "base_lin_vel_w": raw_mocap["base_lin_vel_w"],
                "base_ang_vel_w": raw_imu["base_ang_vel_w"],
                "projected_gravity_b": raw_imu["projected_gravity_b"],
                "foot_contact4": raw_joints["foot_contact4"],
                "q_arm6": q18[12:18],
                "qd_arm6": qd18[12:18],
                "ball_pos_court": self.normal_skill.obs_adapter.latest_plan["mocap_pos_court"],
                "ball_vel_court": self.normal_skill.obs_adapter.latest_plan["mocap_vel_court"],
                "obs_frames": int(self.normal_skill.obs_adapter.planner.obs_count[0].item()),
                "s_opp": np.array([4.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32) if s_opp is None else s_opp,
                "allow_defer": self.locked_action is None,
            }
            _decision = self.router.route(
                high_intercept_pos_m=None,
                high_time_to_hit_s=None,
                normal_intercept_pos_m=None,
                normal_time_to_hit_s=None,
                robot_state=rs,
            )
            if self.router.last_search_result is not None:
                act_sel: TacticalAction = self.router.last_search_result["action"]
                if not act_sel.is_defer:
                    self.locked_action = act_sel
                    if act_sel.skill_name == "jump_smash" and self.jump_skill is not None:
                        self.active_skill_name = "jump_smash"
                        self.jump_skill.set_tactical_goal(act_sel.zone_id, np.asarray(act_sel.aim_xy_m, dtype=np.float32))
                    else:
                        self.active_skill_name = "eth_normal_hit"
                        self.normal_skill.set_tactical_goal(act_sel.zone_id, np.asarray(act_sel.aim_xy_m, dtype=np.float32))
                        self.normal_skill.obs_adapter.planner.set_ready_pos_xy(act_sel.ready_xy_m)

        # 4. Auto-handover back to eth_normal_hit once jump_smash settles into S_hub (`wm_settle` terminated)
        if self.active_skill_name == "jump_smash" and self.jump_skill is not None and self.jump_skill.is_terminated():
            self.active_skill_name = "eth_normal_hit"
            if self.locked_action is not None:
                self.normal_skill.obs_adapter.planner.set_ready_pos_xy(self.locked_action.ready_xy_m)

        # 5. Compute active low-level command & pass through 80 ms PDGainRampMixer
        if self.active_skill_name == "jump_smash" and self.jump_skill is not None:
            raw_cmd = self.jump_skill.act()
        else:
            raw_cmd = self.normal_skill.act()
        mixed_cmd = self.mixer.mix(self.active_skill_name, raw_cmd)
        self.q_des_prev = mixed_cmd.q_des.copy()

        # Check S_hub status
        q18_now = np.asarray(raw_joints["q18"], dtype=np.float32)
        qd18_now = np.asarray(raw_joints["qd18"], dtype=np.float32)
        s_check = np.zeros(SELF_STATE_DIM, dtype=np.float32)
        s_check[0:3] = np.asarray(raw_mocap["base_pos_court"], dtype=np.float32)[:3]
        s_check[3:6] = np.asarray(raw_mocap["base_lin_vel_w"], dtype=np.float32)[:3]
        s_check[9:12] = np.asarray(raw_imu["projected_gravity_b"], dtype=np.float32)[:3]
        s_check[13:17] = np.asarray(raw_joints["foot_contact4"], dtype=np.float32)[:4]
        s_check[17:23] = q18_now[12:18]
        in_hub = check_in_s_hub(s_check, qd_leg12=qd18_now[:12], cfg=self.router.cfg)

        return mixed_cmd, {
            "active_skill": self.active_skill_name,
            "committed": committed,
            "mcts_ran": mcts_ran,
            "locked_action": None if self.locked_action is None else f"{self.locked_action.skill_name}:{self.locked_action.zone_name}:{self.locked_action.recovery_name}",
            "in_s_hub": in_hub,
            "ramp_active": self.mixer._step_in_ramp < self.mixer.ramp_steps,
        }
