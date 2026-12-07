"""Two-stage Move-to-Takeoff -> Frozen Jump-Spike PhysX environment & controller.

Architecture:
  - Phase 0 (MOVE_TO_TAKEOFF): ``BasicLocomotionPolicy`` moves the loaded Go2 +
    PiPER + Racket robot across a small range from any perturbed initial pose
    ``(x0, y0, yaw0)`` to the planned optimal takeoff / handoff point
    ``(x_move_target*, y_move_target*, yaw*)`` while keeping the arm safely
    rate-limited (5.0 rad/s).
  - Handoff (per-lane causal latch): Once settled within ``(tol_pos, tol_yaw,
    tol_vel)`` for ``settle_ticks`` (or move timeout fallback), the lane hands
    off continuously (ZERO teleportation, ZERO velocity reset) into Phase 1,
    aligning the local jump clock to ``t_handoff_init`` and setting the virtual
    goal anchor to ``(1.10 + delta_x, 0.0 + delta_y, 1.80)``.
  - Phase 1 (JUMP_SPIKE): Executes the 100% FROZEN champion jump-spike policy
    (``final_joint_complete5_optimal.pt``: frozen ``Approach``, ``Recovery``,
    ``Base``, ``Normalizer``, and ``G07`` mixer) through takeoff, airborne
    string strike, net clearance, target landing, and upright landing recovery.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Sequence

import torch

from basic_locomotion_policy import BasicLocomotionPolicy, yaw_from_quat_wxyz
from champion_registry import FrozenJumpSpikeGuard
from takeoff_planner import TakeoffPlan, pack_plans_to_tensors


PHASE_MOVE = 0
PHASE_JUMP_SPIKE = 1


def make_clock_aligned_jump_obs(
    public_obs: torch.Tensor,
    jump_clock_s: torch.Tensor,
    phase_mode: torch.Tensor,
    goal_time_s: torch.Tensor | float = 2.75,
) -> torch.Tensor:
    """Align the 794D public observation's clock fields to the local jump-spike clock.

    - For ``phase_mode == PHASE_JUMP_SPIKE`` lanes:
        * ``obs[:, 775] = jump_clock_s`` (elapsed since virtual jump-spike start)
        * ``obs[:, 759] = goal_time_s - jump_clock_s`` (time-to-goal)
    - For ``phase_mode == PHASE_MOVE`` lanes:
        * ``obs[:, 775] = 0.0`` and ``obs[:, 67] = 0.0`` so ``FullRacketRallyControllerV4``
          never prematurely triggers its ``t >= 2.0 & ball_present`` planning latch.
    """
    out = public_obs.clone()
    in_jump = phase_mode == PHASE_JUMP_SPIKE
    if isinstance(goal_time_s, (int, float)):
        gt = torch.full_like(jump_clock_s, float(goal_time_s))
    else:
        gt = goal_time_s.to(dtype=jump_clock_s.dtype, device=jump_clock_s.device)
    out[:, 775] = torch.where(in_jump, jump_clock_s, torch.zeros_like(jump_clock_s))
    out[:, 759] = torch.where(in_jump, gt - jump_clock_s, gt)
    # Mask ball_present on MOVE lanes so the G07 planner ignores them until Phase 1.
    out[:, 67] = torch.where(in_jump, out[:, 67], torch.zeros_like(out[:, 67]))
    return out


def shift_cases_xy(
    cases: Sequence[dict[str, Any]],
    plans: Sequence[TakeoffPlan],
) -> list[dict[str, Any]]:
    """Return a deep-copied case list with launch XY translated by each plan's delta_xy."""
    shifted: list[dict[str, Any]] = []
    for case, plan in zip(cases, plans):
        c = copy.deepcopy(case)
        if plan.delta_x_m != 0.0 or plan.delta_y_m != 0.0:
            pos = list(c["launch"]["position_m"])
            pos[0] = float(pos[0]) + float(plan.delta_x_m)
            pos[1] = float(pos[1]) + float(plan.delta_y_m)
            c["launch"]["position_m"] = pos
            c["shifted_delta_xy_m"] = [float(plan.delta_x_m), float(plan.delta_y_m)]
        shifted.append(c)
    return shifted


def build_move_and_jumpspike_env_class():
    """Dynamically construct MoveAndJumpSpikeEnv after Isaac AppLauncher initializes."""
    from quadsmash.tasks.stand import jump_metrics
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1

    class MoveAndJumpSpikeEnv(SuperMimicEnvV1, FrozenPanelEnv):
        """PhysX full-racket environment with per-lane Move -> Jump-Spike FSM.

        Unlike ``SuperMimicEnvV1`` where actions are 18D residuals decoded by
        ``_sm_residual_controller``, this environment accepts the final
        18D normalized full-range joint target ``[-1, 1]`` computed by
        ``TwoStageMoveAndJumpSpikeController`` (so Phase 0 uses
        ``BasicLocomotionPolicy`` directly and Phase 1 uses the exact frozen
        ``actor`` + ``_sm_residual_controller``).
        """

        def __init__(
            self,
            *args,
            takeoff_plans: Sequence[TakeoffPlan],
            skip_move_phase: bool = False,
            jump_episode_length_s: float = 8.0,
            goal_anchor_on_handoff: bool = False,
            goal_anchor_max_m: float = 0.08,
            reset_history_on_handoff: bool = False,
            **kwargs,
        ):
            self._takeoff_plans = list(takeoff_plans)
            self._skip_move_phase = bool(skip_move_phase)
            self.jump_episode_length_s = float(jump_episode_length_s)
            self.goal_anchor_on_handoff = bool(goal_anchor_on_handoff)
            self.goal_anchor_max_m = float(goal_anchor_max_m)
            self.reset_history_on_handoff = bool(reset_history_on_handoff)
            self._on_reset_callback = None
            self._fsm_ready = False
            super().__init__(*args, **kwargs)

            n = self.num_envs
            dev = self.device
            packed = pack_plans_to_tensors(self._takeoff_plans, dev)
            self._plan_delta_xy = packed["delta_xy"]
            self._plan_virtual_goal = packed["virtual_goal"]
            self._plan_optimal_takeoff_xy = packed["optimal_takeoff_xy"]
            self._plan_move_target_xy = packed["move_target_xy"]
            self._plan_move_target_yaw = packed["move_target_yaw"]
            self._plan_t_handoff_init = packed["t_handoff_init"]

            self.phase_mode = torch.full((n,), PHASE_MOVE, dtype=torch.long, device=dev)
            self.handoff_step = torch.full((n,), -1, dtype=torch.long, device=dev)
            self.move_arrived = torch.zeros(n, dtype=torch.bool, device=dev)
            self.move_timed_out = torch.zeros(n, dtype=torch.bool, device=dev)
            self.move_fall = torch.zeros(n, dtype=torch.bool, device=dev)
            self.move_duration_s = torch.zeros(n, device=dev)
            self.handoff_pos_err_m = torch.full((n,), float("nan"), device=dev)
            self.handoff_yaw_err_deg = torch.full((n,), float("nan"), device=dev)
            self.handoff_vel_mps = torch.full((n,), float("nan"), device=dev)
            self.handoff_root_xy = torch.full((n, 2), float("nan"), device=dev)
            self.handoff_root_z = torch.full((n,), float("nan"), device=dev)
            self.start_root_xy = torch.zeros((n, 2), device=dev)
            self.start_root_yaw_deg = torch.zeros(n, device=dev)
            self._fsm_ready = True

        def update_takeoff_plans(self, takeoff_plans: Sequence[TakeoffPlan]) -> None:
            self._takeoff_plans = list(takeoff_plans)
            packed = pack_plans_to_tensors(self._takeoff_plans, self.device)
            self._plan_delta_xy.copy_(packed["delta_xy"])
            self._plan_virtual_goal.copy_(packed["virtual_goal"])
            self._plan_optimal_takeoff_xy.copy_(packed["optimal_takeoff_xy"])
            self._plan_move_target_xy.copy_(packed["move_target_xy"])
            self._plan_move_target_yaw.copy_(packed["move_target_yaw"])
            self._plan_t_handoff_init.copy_(packed["t_handoff_init"])

        def current_jump_clock_s(self) -> torch.Tensor:
            in_jump = self.phase_mode == PHASE_JUMP_SPIKE
            elapsed_since = (self.episode_length_buf - self.handoff_step).clamp_min(0).float() * self.step_dt
            return torch.where(in_jump, self._plan_t_handoff_init + elapsed_since, torch.zeros_like(elapsed_since))

        @torch.inference_mode()
        def trigger_handoff(
            self,
            ids: torch.Tensor,
            *,
            arrived: torch.Tensor,
            timed_out: torch.Tensor,
            pos_err_m: torch.Tensor,
            yaw_err_rad: torch.Tensor,
            horiz_speed_mps: torch.Tensor,
        ) -> None:
            """Continuously transition lanes ``ids`` from MOVE_TO_TAKEOFF to JUMP_SPIKE.

            Zero teleportation: preserves exact PhysX root pose, velocity, and joints.
            Only resets jump-phase latches (keeping honest ``body_ground_seen``!) and
            resets the G07 base/mixer state for ``ids`` so Phase 1 starts cleanly.
            """
            if ids.numel() == 0:
                return
            root_local = self.robot.data.root_link_pos_w[ids] - self.scene.env_origins[ids]
            self.phase_mode[ids] = PHASE_JUMP_SPIKE
            self.handoff_step[ids] = self.episode_length_buf[ids]
            self.move_arrived[ids] = arrived
            self.move_timed_out[ids] = timed_out
            self.move_fall[ids] = self.body_ground_seen[ids]
            self.move_duration_s[ids] = self.episode_length_buf[ids].float() * self.step_dt
            self.handoff_pos_err_m[ids] = pos_err_m
            self.handoff_yaw_err_deg[ids] = torch.rad2deg(yaw_err_rad)
            self.handoff_vel_mps[ids] = horiz_speed_mps
            self.handoff_root_xy[ids] = root_local[:, :2]
            self.handoff_root_z[ids] = root_local[:, 2]

            # Prevent any brief trot flight tick during Phase 0 from falsely marking
            # phase=4 (post-jump landed) before the robot actually jumps.
            self.observed_airborne[ids] = False
            self.observed_airborne_seen[ids] = False
            self._observed_air_time[ids] = 0.0

            # Reset jump metrics & one-shot event latches for the upcoming jump while
            # strictly preserving honest body_ground_seen from Phase 0!
            had_bg = self.body_ground_seen[ids].clone()
            max_bg_f = self.maximum_body_ground_force[ids].clone()
            jump_metrics.reset(self, ids)
            self.body_ground_seen[ids] = had_bg
            self.maximum_body_ground_force[ids] = max_bg_f
            self._sm_reset_events(ids)
            self._sm_body[ids] = had_bg

            # Anchor virtual goal XY to absorb tiny (<= goal_anchor_max_m) handoff
            # residual so the frozen jump-spike policy sees the exact nominal
            # relative (goal - root) geometry while Approach handles the ball residual.
            if self.goal_anchor_on_handoff:
                residual_xy = (root_local[:, :2] - self._plan_move_target_xy[ids]).clamp(
                    -self.goal_anchor_max_m, self.goal_anchor_max_m
                )
                self.goal_position_w[ids, :2] = (
                    self.scene.env_origins[ids, :2] + self._plan_virtual_goal[ids, :2] + residual_xy
                )

            if self.reset_history_on_handoff:
                self.policy_history.reset(ids)
                self.last_action[ids] = 0.0

            if self._sm_residual_controller is not None:
                self._sm_residual_controller.reset(ids)

        def _pre_physics_step(self, final_actions: torch.Tensor):
            """Apply full-range normalized 18D joint targets directly and launch only in Phase 1."""
            self._sm_final_action = final_actions.detach().clone()
            self.action_delta.copy_((final_actions.clamp(-1.0, 1.0) - self.last_action).square().sum(1))
            self._record_action(final_actions)
            self.action_clip_count += (final_actions.abs() > 1.0).sum(1)
            limits = self.robot.data.joint_pos_limits[:, self.joint_ids]
            targets = limits[..., 0] + 0.5 * (self.last_action + 1.0) * (limits[..., 1] - limits[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = targets
            self._sm_joint_targets = self.targets[:, self.joint_ids].detach().clone()
            self._contact_bonus.zero_()

            if self._v4_ready and self.cases is not None and self._fsm_ready:
                j_clock = self.current_jump_clock_s()
                ids = torch.where(
                    (self.phase_mode == PHASE_JUMP_SPIKE)
                    & (~self.launch_done)
                    & (j_clock >= self.court_config["rally_preparation_seconds"] - 1e-6)
                )[0]
                if len(ids):
                    self.initialize_rally_launch(ids)

        def _get_dones(self):
            terminated, timeout = super()._get_dones()
            if self._fsm_ready:
                jump_timeout = (self.phase_mode == PHASE_JUMP_SPIKE) & (
                    self.current_jump_clock_s() >= self.jump_episode_length_s - 1e-6
                )
                timeout = timeout | jump_timeout
            return terminated, timeout

        @torch.inference_mode()
        def _reset_idx(self, ids: torch.Tensor):
            # Snapshot move-phase telemetry before parent resets buffers
            move_meta: dict[tuple[int, int], dict[str, Any]] = {}
            if self._inside_step and self._v4_ready and self._fsm_ready and ids.numel():
                for i in ids[self._episode_has_stepped[ids]].cpu().tolist():
                    move_meta[(i, int(self.episode_index[i]))] = {
                        "phase_at_end": int(self.phase_mode[i]),
                        "move_arrived": bool(self.move_arrived[i]),
                        "move_timed_out": bool(self.move_timed_out[i]),
                        "move_fall": bool(self.move_fall[i] or (int(self.phase_mode[i]) == PHASE_MOVE and bool(self.body_ground_seen[i]))),
                        "move_duration_s": float(
                            self.move_duration_s[i]
                            if int(self.phase_mode[i]) == PHASE_JUMP_SPIKE
                            else float(self.episode_length_buf[i]) * self.step_dt
                        ),
                        "handoff_pos_err_m": float(self.handoff_pos_err_m[i]),
                        "handoff_yaw_err_deg": float(self.handoff_yaw_err_deg[i]),
                        "handoff_vel_mps": float(self.handoff_vel_mps[i]),
                        "handoff_root_xy_m": [float(self.handoff_root_xy[i, 0]), float(self.handoff_root_xy[i, 1])],
                        "handoff_root_z_m": float(self.handoff_root_z[i]),
                        "start_root_xy_m": [float(self.start_root_xy[i, 0]), float(self.start_root_xy[i, 1])],
                        "start_root_yaw_deg": float(self.start_root_yaw_deg[i]),
                        "move_target_xy_m": [float(self._plan_move_target_xy[i, 0]), float(self._plan_move_target_xy[i, 1])],
                        "optimal_takeoff_xy_m": [float(self._plan_optimal_takeoff_xy[i, 0]), float(self._plan_optimal_takeoff_xy[i, 1])],
                        "delta_xy_m": [float(self._plan_delta_xy[i, 0]), float(self._plan_delta_xy[i, 1])],
                        "t_handoff_init_s": float(self._plan_t_handoff_init[i]),
                    }

            record_start = len(self.rally_records) if self._v4_ready else 0
            super()._reset_idx(ids)

            if self._v4_ready and move_meta:
                for row in self.rally_records[record_start:]:
                    key = (row["env_id"], row["episode_index"])
                    if key in move_meta:
                        row["move_stage"] = move_meta[key]

            if not self._fsm_ready or ids.numel() == 0:
                return

            if self._on_reset_callback is not None:
                self._on_reset_callback(ids)

            # Apply per-lane virtual goal anchor for the planned optimal takeoff frame
            self.goal_position_w[ids] = self.scene.env_origins[ids] + self._plan_virtual_goal[ids]

            root_local = self.robot.data.root_link_pos_w[ids] - self.scene.env_origins[ids]
            yaw_rad = yaw_from_quat_wxyz(self.robot.data.root_link_quat_w[ids])
            self.start_root_xy[ids] = root_local[:, :2]
            self.start_root_yaw_deg[ids] = torch.rad2deg(yaw_rad)

            if self._skip_move_phase:
                self.phase_mode[ids] = PHASE_JUMP_SPIKE
                self.handoff_step[ids] = 0
                self.move_arrived[ids] = True
                self.move_timed_out[ids] = False
                self.move_fall[ids] = False
                self.move_duration_s[ids] = 0.0
                self.handoff_pos_err_m[ids] = 0.0
                self.handoff_yaw_err_deg[ids] = 0.0
                self.handoff_vel_mps[ids] = 0.0
                self.handoff_root_xy[ids] = root_local[:, :2]
                self.handoff_root_z[ids] = root_local[:, 2]
            else:
                self.phase_mode[ids] = PHASE_MOVE
                self.handoff_step[ids] = -1
                self.move_arrived[ids] = False
                self.move_timed_out[ids] = False
                self.move_fall[ids] = False
                self.move_duration_s[ids] = 0.0
                self.handoff_pos_err_m[ids] = float("nan")
                self.handoff_yaw_err_deg[ids] = float("nan")
                self.handoff_vel_mps[ids] = float("nan")
                self.handoff_root_xy[ids] = float("nan")
                self.handoff_root_z[ids] = float("nan")

    return MoveAndJumpSpikeEnv


class TwoStageMoveAndJumpSpikeController:
    """Orchestrates Phase 0 (BasicLocomotionPolicy) -> Phase 1 (100% Frozen Jump-Spike)."""

    def __init__(
        self,
        *,
        locomotion_policy: BasicLocomotionPolicy,
        frozen_actor: torch.nn.Module,
        frozen_guard: FrozenJumpSpikeGuard,
        recovery_gate_mode: str = "causal-contact-release-recovery-v1",
        shadow_warmup_walk: bool = True,
    ):
        self.locomotion_policy = locomotion_policy
        self.frozen_actor = frozen_actor
        self.frozen_guard = frozen_guard
        self.recovery_gate_mode = recovery_gate_mode
        self.shadow_warmup_walk = bool(shadow_warmup_walk)
        self._shadow_walk_raw = torch.zeros(
            (locomotion_policy.num_envs, 12), device=locomotion_policy.device
        )

    def reset(self, ids: torch.Tensor | None = None) -> None:
        self.locomotion_policy.reset(ids)
        if ids is None:
            self._shadow_walk_raw.zero_()
        else:
            self._shadow_walk_raw[ids] = 0.0

    @torch.inference_mode()
    def _update_shadow_walk_observer(self, env, public_obs: torch.Tensor, in_move: torch.Tensor) -> None:
        """Causally warm up Go2WalkTransfer's autoregressive last_raw state during Subphase 0B.

        Runs the frozen G07 walk actor strictly in observer mode on real public
        observations during the 0.00..2.00 s closed-loop bridge so handing off
        at t = 2.00 s produces a bumpless transition (zero jump in last_raw)
        without modifying a single parameter of the frozen policy.
        """
        if not self.shadow_warmup_walk or self.locomotion_policy.run_in_bridge is None:
            return
        if env._sm_residual_controller is None:
            return
        from quadsmash.control.full_racket_walk_heading_v4 import walk_heading_arguments

        b_idx = self.locomotion_policy.bridge_idx
        in_sub_b = in_move & (self.locomotion_policy.subphase == 1)
        # Guarantee clean zero initialization at the exact start of Subphase 0B
        at_start = in_sub_b & (b_idx == 0)
        if bool(at_start.any()):
            self._shadow_walk_raw[at_start] = 0.0

        upd = in_sub_b & (b_idx < 200) & ((b_idx % 2) == 0)
        if not bool(upd.any()):
            return
        sh_ids = torch.where(upd)[0]
        rc = env._sm_residual_controller.reference_controller
        teacher = rc.teacher
        walk_mod = teacher.walk

        sh_obs = public_obs[sh_ids].clone()
        t_sh = b_idx[sh_ids].float() * 0.01
        sh_obs[:, 775] = t_sh
        forward, up = sh_obs[:, 763:766], -sh_obs[:, 6:9]
        sh_obs[:, 760:763] -= (1.10 - rc.parameters[sh_ids, 1:2]) * forward + 1.50 * up

        wp = teacher.walk_seed[None].repeat(len(sh_ids), 1)
        wp[:, 0] = rc.parameters[sh_ids, 0]
        wp[:, 7] *= rc.parameters[sh_ids, 17]
        if rc.parameters.shape[1] >= 22:
            wp[:, 3] += rc.parameters[sh_ids, 20]
            wp[:, 5] += rc.parameters[sh_ids, 21]
        speed, kp, kd = wp[:, :3].unbind(1)
        delay = wp[:, 14] if wp.shape[1] == 15 else wp[:, 10]
        ramp = ((t_sh - delay) / 0.35).clamp(0.0, 1.0)
        cmds = torch.zeros((len(sh_ids), 3), device=public_obs.device, dtype=public_obs.dtype)
        cmds[:, 0] = (speed * torch.tanh(kp * sh_obs[:, 760] - kd * sh_obs[:, 0])).clamp(-0.4, 1.0) * ramp
        cmds[:, 1] = (1.5 * sh_obs[:, 761] - 0.3 * sh_obs[:, 1]).clamp(-0.3, 0.3) * ramp
        h_args = walk_heading_arguments(sh_obs, teacher.walk_heading_gain)
        if h_args.get("heading_error") is not None:
            cmds[:, 2] = (h_args["heading_kp"] * h_args["heading_error"]).clamp(-0.6, 0.6) * ramp
        src = torch.cat(
            (sh_obs[:, :9], cmds, sh_obs[:, 9:21], sh_obs[:, 27:39], self._shadow_walk_raw[sh_ids]),
            dim=1,
        )
        self._shadow_walk_raw[sh_ids] = walk_mod.actor(src)

    @torch.inference_mode()
    def compute_action(self, env, public_obs: torch.Tensor) -> torch.Tensor:
        """Return final 18D normalized full-range joint targets in ``[-1, 1]`` for all lanes."""
        from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate

        default_q = env._sm_residual_default
        limits = env._sm_residual_limits
        in_move = env.phase_mode == PHASE_MOVE

        # 1) Phase 0: Basic Locomotion Policy on active MOVE lanes
        move_action = torch.zeros((env.num_envs, 18), device=env.device, dtype=public_obs.dtype)
        if bool(in_move.any()):
            self._update_shadow_walk_observer(env, public_obs, in_move)
            root_local = env.robot.data.root_link_pos_w - env.scene.env_origins
            root_xy = root_local[:, :2]
            root_yaw = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
            move_action, move_info = self.locomotion_policy.act(
                public_obs=public_obs,
                root_xy=root_xy,
                root_yaw=root_yaw,
                target_xy=env._plan_move_target_xy,
                target_yaw=env._plan_move_target_yaw,
                default_joint_pos=default_q,
                joint_limits=limits,
                active_mask=in_move,
            )
            # Check causal handoff trigger: arrived & settled (on 50 Hz even parity) OR safety move timeout
            walk_even = True
            if env._sm_residual_controller is not None:
                walk_tick = env._sm_residual_controller.reference_controller.teacher.walk.tick
                if isinstance(walk_tick, int):
                    walk_even = (walk_tick % 2) == 0
                else:
                    walk_even = (walk_tick % 2) == 0
            handoff_mask = in_move & ((move_info["settled_ready"] & walk_even) | move_info["timed_out"])
            if bool(handoff_mask.any()):
                handoff_ids = torch.where(handoff_mask)[0]
                env.trigger_handoff(
                    handoff_ids,
                    arrived=move_info["settled_ready"][handoff_ids],
                    timed_out=move_info["timed_out"][handoff_ids] & ~move_info["settled_ready"][handoff_ids],
                    pos_err_m=move_info["pos_err_m"][handoff_ids],
                    yaw_err_rad=move_info["yaw_err_rad"][handoff_ids],
                    horiz_speed_mps=move_info["horiz_speed_mps"][handoff_ids],
                )
                if (
                    self.shadow_warmup_walk
                    and self.locomotion_policy.run_in_bridge is not None
                    and env._sm_residual_controller is not None
                ):
                    walk_mod = env._sm_residual_controller.reference_controller.teacher.walk
                    walk_mod.last_raw[handoff_ids] = self._shadow_walk_raw[handoff_ids]
                if getattr(env, "reset_history_on_handoff", False):
                    fresh_obs = env._get_observations()["policy"]
                    public_obs = public_obs.clone()
                    public_obs[handoff_ids] = fresh_obs[handoff_ids]

        # 2) Phase 1: 100% Frozen Jump-Spike Policy on JUMP_SPIKE lanes
        in_jump = env.phase_mode == PHASE_JUMP_SPIKE
        if not bool(in_jump.any()):
            return move_action

        jump_clock_s = env.current_jump_clock_s()
        jump_obs = make_clock_aligned_jump_obs(
            public_obs, jump_clock_s, env.phase_mode, goal_time_s=env.goal_time_s
        )
        # Ensure lanes freshly entering Phase 1 before ball launch report grounded phase=0
        # even if a brief Phase 0 trot micro-flight had set phase=4 on the previous tick.
        pre_launch_jump = in_jump & (~env.launch_done) & (~env.observed_airborne)
        if bool(pre_launch_jump.any()):
            jump_obs[pre_launch_jump, 770:775] = torch.tensor(
                [1.0, 0.0, 0.0, 0.0, 0.0], device=jump_obs.device, dtype=jump_obs.dtype
            )
        rg = recovery_gate(env.rally, jump_obs, mode=self.recovery_gate_mode).reshape(-1, 1)
        rg = torch.where(in_jump[:, None], rg, torch.zeros_like(rg))
        # Convert global sim release_time to local jump clock so delayed-arm recovery
        # (obs[:, 775] - release_time >= 0.04) fires identically to native single-stage!
        clock_offset = torch.where(
            in_jump,
            env.handoff_step.float() * env.step_dt - env._plan_t_handoff_init,
            torch.zeros_like(env._plan_t_handoff_init),
        )
        local_release_time = env.rally.release_time - clock_offset
        residual = (
            self.frozen_actor._gated_distribution(
                jump_obs, rg, release_time=local_release_time
            )
            .loc.clamp(-1.0, 1.0)
        )
        residual = torch.where(in_jump[:, None], residual, torch.zeros_like(residual))
        jump_action = env._sm_residual_controller.apply_residual(
            {"policy": jump_obs}, residual, default_q, limits
        ).detach()

        return torch.where(in_jump[:, None], jump_action, move_action)
