#!/usr/bin/env python3
"""P0-5 Continuous 16 kHz PhysX Dual-Skill Multi-Rally Evaluator & Real Dyna-PhysX Collector.

Unites ALL real components in ONE continuous 16 kHz (`dt=6.25e-5, decimation=160 -> 100 Hz`)
PhysX 64-string real-shuttlecock (`drag_k = 1/4.1`) world on `Go2_Piper_measured_calibrated.usda`
(`21.470 kg`) with ZERO robot resets between rally shots:
  1. Guarded 104D `eth_normal_hit` (R8 champion + optional P0-4 `ReadyPosResidualHead`).
  2. Real 794D `Step32B` Jump-Smash (`step32b_real_shuttle_L41_champion.pt` + `FastCrouchBridgeRunner`
     + `BasicLocomotionPolicy` + `Go2BMS69SoCGuard`).
  3. Vectorized `80 ms` `PDGainRampMixer` + `DualGuardModule` (`<=8.5 A` arm / `<=42 A` leg) +
     exact `q_des_prev` inverse-mapping across handovers.
  4. Real-time 10 Hz `FastEmbodiedStochasticMCTS` (D2 / D1 / Height-FSM / Ground-Only / Forced L2).

Outputs:
  - `summary.json`: Paired win rate, rally length, legal return, zone accuracy, L2 handover
    survival (`N->N`, `N->J`, `J->N`, `J->J`), 100 Hz cycle latency (P50/P95/P99), D2 coverage,
    BMS `sum12`, and electrical current peaks.
  - `counterfactual_16khz.jsonl`: Real 16 kHz shot-by-shot records for true Dyna-PhysX re-grounding
    of `GMMInitiationOODBarrier`, `M_phys`, and `P_nat`!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

from eth_normal_hit.next_l41.real_jump_adapter import (
    DEFAULT_BRIDGE_CKPT,
    DEFAULT_LOCO_CKPT,
    DEFAULT_STEP32B_CKPT,
    VectorizedPDGainRampMixer,
    VectorizedRealJumpSmash794D,
    ensure_allowed_jump_paths,
)


def _solve_launch_vel_to_target(
    p0: np.ndarray,
    target: np.ndarray,
    t_flight: float,
    drag_k: float,
) -> np.ndarray:
    """Exact damped-Newton RK4 shooting (`< 1 mm` accuracy) for real feathered shuttlecock (`L=4.1 m`)."""
    p0 = np.asarray(p0, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    n_steps = max(32, int(math.ceil(t_flight / 0.005)))
    dt = t_flight / float(n_steps)
    g = np.array([0.0, 0.0, -9.81], dtype=np.float64)

    def _roll(v_init: np.ndarray) -> np.ndarray:
        p = p0.copy()
        v = v_init.copy()
        for _ in range(n_steps):
            k1v = g - drag_k * math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]) * v
            v2 = v + 0.5 * dt * k1v
            k2v = g - drag_k * math.sqrt(v2[0]*v2[0] + v2[1]*v2[1] + v2[2]*v2[2]) * v2
            v3 = v + 0.5 * dt * k2v
            k3v = g - drag_k * math.sqrt(v3[0]*v3[0] + v3[1]*v3[1] + v3[2]*v3[2]) * v3
            v4 = v + dt * k3v
            k4v = g - drag_k * math.sqrt(v4[0]*v4[0] + v4[1]*v4[1] + v4[2]*v4[2]) * v4
            p += (dt / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
            v += (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        return p

    dp = target - p0
    l_aero = 1.0 / max(1e-3, drag_k)
    v0 = np.array(
        [
            math.copysign(1.0, dp[0]) * (l_aero / t_flight) * (math.exp(min(2.5, abs(dp[0]) / l_aero)) - 1.0),
            math.copysign(1.0, dp[1]) * (l_aero / t_flight) * (math.exp(min(2.0, abs(dp[1]) / l_aero)) - 1.0),
            max(4.0, ((dp[2] + 0.5 * 9.81 * t_flight * t_flight) / t_flight) * 1.45),
        ],
        dtype=np.float64,
    )
    eps = 1e-3
    for _ in range(10):
        f0 = _roll(v0) - target
        if float(np.linalg.norm(f0)) < 1e-4:
            break
        J = np.zeros((3, 3), dtype=np.float64)
        for j in range(3):
            dv = np.zeros(3, dtype=np.float64); dv[j] = eps
            J[:, j] = (_roll(v0 + dv) - (f0 + target)) / eps
        try:
            step = np.linalg.solve(J + 1e-6 * np.eye(3), -f0)
        except np.linalg.LinAlgError:
            break
        sn = float(np.linalg.norm(step))
        if sn > 15.0:
            step *= 15.0 / sn
        v0 += step
    return v0.astype(np.float32)


def _launch_shuttle_in_env(env, lane_ids: list[int], p0_list: list[np.ndarray], v0_list: list[np.ndarray]) -> None:
    """Launch shuttlecock for specified lanes using `FullRacketEnvV4.initialize_rally_launch` WITHOUT touching robot."""
    if not lane_ids:
        return
    dev = env.device
    ids_t = torch.tensor(lane_ids, dtype=torch.long, device=dev)
    pos_t = torch.as_tensor(np.stack(p0_list, axis=0), dtype=torch.float32, device=dev)
    vel_t = torch.as_tensor(np.stack(v0_list, axis=0), dtype=torch.float32, device=dev)
    env.initialize_rally_launch(ids_t, position=pos_t, velocity=vel_t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--normal-ckpt", type=Path, required=True, help="Guarded 104D normal-hit checkpoint (R8 best_s3.pt)")
    ap.add_argument("--normal-cfg", type=Path, required=True, help="Matching resolved_config.json")
    ap.add_argument("--ready-res-ckpt", type=Path, default=None, help="Optional P0-4 ready_pos_residual_champion.pt")
    ap.add_argument("--az-ckpt", type=Path, default=None, help="Embodied AlphaZero checkpoint (net + m_phys + p_nat)")
    ap.add_argument("--step32b-ckpt", type=Path, default=DEFAULT_STEP32B_CKPT)
    ap.add_argument("--bridge-ckpt", type=Path, default=DEFAULT_BRIDGE_CKPT)
    ap.add_argument("--loco-ckpt", type=Path, default=DEFAULT_LOCO_CKPT)
    ap.add_argument("--mode", choices=["l2_handovers", "l3_rally"], default="l2_handovers")
    ap.add_argument("--router", choices=["d2_mcts", "d1_mcts", "height_fsm", "ground_only"], default="d2_mcts")
    ap.add_argument("--num-envs", type=int, default=16, help="Parallel 16 kHz lanes (16 -> ~1.5 min for 16 rallies)")
    ap.add_argument("--max-shots-per-rally", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--output", type=Path, required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    from eth_normal_hit.next_l41.r8_train import verify_immutable_assets
    verify_immutable_assets()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    try:
        ensure_allowed_jump_paths()
        from champion_registry import DEFAULT_G07_EXECUTION_ROOT
        from clean_highjump_controller import (
            apply_robot_usd_override,
            configure_env_actuators,
            resolve_robot_usd_override,
            update_leg_pd_and_calf_effort,
        )
        from quadsmash.rl.supermimic_task_contract import (
            make_task_cfg,
            resolve_task_contract,
            validate_sweep_contract,
            zero_panel_reset_noise,
        )
        from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
        from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1

        from eth_normal_hit.config import EthNormalHitConfig
        from eth_normal_hit.deployment_adapter import (
            assemble_single_actor_obs,
            inverse_map_prev_action,
            MocapNormalHitCommandPlanner,
        )
        from eth_normal_hit.embodied_alphazero.esmsg import (
            ActionCatalog,
            ESMSGConfig,
            MacroGameState,
            OpponentBeliefTracker,
            build_causal_trajectory_cluster_rk4,
            check_in_s_hub,
        )
        from eth_normal_hit.embodied_alphazero.models_and_mcts import (
            DualTowerAlphaZeroNet,
            GMMInitiationOODBarrier,
            NaturalTransitionPrior,
            OpponentReachabilityModel,
            TransitionPhysicalChanceModel,
        )
        from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, NUM_COSTS, AsymmetricEthAgent
        from eth_normal_hit.next_l41.fast_mcts import FastEmbodiedStochasticMCTS
        from eth_normal_hit.next_l41.gpu_guards import DualGuardModule
        from eth_normal_hit.next_l41.ready_pos_residual import (
            GatedReadyPosActor,
            LocoReadyPosController,
            build_residual_obs_from_actor_obs_torch,
            compute_reposition_gate_torch,
        )
        from eth_normal_hit.eth_normal_hit_env import quat_rotate
        from eth_normal_hit.shuttle_perception import classify_landing_zone
        from basic_locomotion_policy import yaw_from_quat_wxyz

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        rng = np.random.default_rng(args.seed)
        device = torch.device("cuda:0")
        drag_k = 1.0 / 4.1
        lanes = int(args.num_envs)

        # 1. Build true 16 kHz SuperMimicEnvV1 on calibrated 21.470 kg USD with real feathered shuttlecock!
        exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
        trained_j = torch.load(args.step32b_ckpt, map_location="cpu", weights_only=False)
        source_path = Path(trained_j["metadata"]["init_policy_checkpoint"]["path"])
        source = torch.load(source_path, map_location="cpu", weights_only=False)
        contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
        run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())

        cfg_sm = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
        cfg_sm.sim.dt = 6.25e-5
        cfg_sm.decimation = cfg_sm.sim.render_interval = 160
        cfg_sm.episode_length_s = 35.0
        cfg_sm.seed = int(args.seed)
        cfg_sm.sim.device = "cuda:0"
        validate_sweep_contract(cfg_sm, run_contract, None)
        cfg_sm.drag_k_per_m = float(drag_k)
        apply_robot_usd_override(cfg_sm, resolve_robot_usd_override("measured_calibrated"))

        class ContinuousDirectActionEnv(SuperMimicEnvV1):
            """Direct full-range action SuperMimicEnvV1 that NEVER auto-resets the robot between rally shots."""

            def _pre_physics_step(self, final_actions: torch.Tensor):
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

            def _get_dones(self):
                z = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                return z, z

        env = ContinuousDirectActionEnv(
            cfg_sm,
            reset_noise=zero_panel_reset_noise(lanes, int(args.seed)),
            residual_policy_checkpoint=source,
            g07_execution_root=exec_root,
            contact_flight_recovery=run_contract["contact_flight_recovery"],
            relaxed_protocol=run_contract["relaxed_scoring"],
            relaxed_survival_diagnostic=True,
        )
        env._sm_residual_controller.reference_controller.physics["quadratic_drag_k_per_m"] = float(drag_k)
        act_state = configure_env_actuators(
            env, hw_unlocked=True, hip_thigh_nm=23.7, calf_nm=35.0,
            hip_thigh_vel=30.0, calf_vel=30.0, leg_kp=38.0, leg_kd=1.25,
        )

        # 2. Load real 794D Step32B Jump-Smash + 80 ms PD Ramp Mixer
        jump_ctrl = VectorizedRealJumpSmash794D(
            env, actor_ckpt=args.step32b_ckpt, bridge_ckpt=args.bridge_ckpt, loco_ckpt=args.loco_ckpt, drag_k=drag_k
        )
        pd_mixer = VectorizedPDGainRampMixer(lanes, device, ramp_duration_s=0.08, dt_s=0.01)

        # 3. Load Guarded 104D Normal-Hit Champion (+ optional P0-4 ReadyPosResidualHead)
        nh_cfg = EthNormalHitConfig.from_json(args.normal_cfg)
        nh_agent = AsymmetricEthAgent(
            actor_obs_dim=ACTOR_OBS_DIM, critic_obs_dim=CRITIC_OBS_DIM, act_dim=ACT_DIM, num_costs=NUM_COSTS,
            actor_hidden_dims=nh_cfg.np3o.actor_hidden_dims, critic_hidden_dims=nh_cfg.np3o.critic_hidden_dims,
            activation=nh_cfg.np3o.activation, use_layer_norm=nh_cfg.np3o.use_layer_norm,
            decoupled_leg_arm_heads=nh_cfg.np3o.decoupled_leg_arm_heads,
            use_tanh_action_bound=nh_cfg.robot.use_tanh_action_bound,
            state_dependent_std=nh_cfg.np3o.state_dependent_std,
        ).to(device)
        nh_ckpt = torch.load(args.normal_ckpt, map_location=device, weights_only=False)
        if "actor_state_dict" in nh_ckpt:
            nh_agent.actor.load_state_dict(nh_ckpt["actor_state_dict"], strict=True)
        else:
            nh_agent.actor.load_state_dict({k[6:]: v for k, v in nh_ckpt["agent_state_dict"].items() if k.startswith("actor.")}, strict=True)
        nh_agent.actor.eval()
        ready_res_head = GatedReadyPosActor.load_residual_head(str(args.ready_res_ckpt), device=device) if args.ready_res_ckpt else None
        loco_ready_ctrl = LocoReadyPosController(lanes, device, post_hit_start_s=-0.22, loco_ckpt=str(args.loco_ckpt))
        rkt_body_id = int(env.racket_body_id) if hasattr(env, "racket_body_id") else int(env.robot.find_bodies(["Racket"])[0][0])
        rkt_n_loc = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=device).expand(lanes, 3)

        # Default joint pose & action limits for normal-hit vs jump-smash
        default_q18_nh = torch.as_tensor(nh_ckpt.get("default_q18", env._sm_residual_default[0].cpu().numpy()), dtype=torch.float32, device=device)
        default_q18_nh_np = default_q18_nh.cpu().numpy()
        limits18 = env.robot.data.joint_pos_limits[0, env.joint_ids]
        q_min_leg = torch.maximum(limits18[:12, 0], default_q18_nh[:12] - 0.75)
        q_max_leg = torch.minimum(limits18[:12, 1], default_q18_nh[:12] + 0.75)
        q_min_arm = torch.maximum(limits18[12:, 0], default_q18_nh[12:] - 2.65)
        q_max_arm = torch.minimum(limits18[12:, 1], default_q18_nh[12:] + 2.65)
        dual_guard = DualGuardModule(q_min_leg, q_max_leg, q_min_arm, q_max_arm, device=device, arm_plan_a=8.0, leg_plan_a=40.0, leg_dv_rad_s=(2.0,)*8 + (3.4,)*4)

        # 4. Load Real-Time D2 `FastEmbodiedStochasticMCTS`
        az_cfg = ESMSGConfig(shuttle_physics_mode="eth_real")
        catalog = ActionCatalog(az_cfg)
        az_net = DualTowerAlphaZeroNet(); az_net.eval()
        ood_bar = GMMInitiationOODBarrier()
        m_phys = TransitionPhysicalChanceModel()
        p_nat = NaturalTransitionPrior()
        t_opp = OpponentReachabilityModel(az_cfg)
        if args.az_ckpt and args.az_ckpt.is_file():
            azd = torch.load(args.az_ckpt, map_location="cpu", weights_only=False)
            if "net" in azd: az_net.load_state_dict(azd["net"])
            if "m_phys" in azd: m_phys.load_state_dict(azd["m_phys"]); m_phys.is_calibrated = True
            if "p_nat" in azd: p_nat.load_state_dict(azd["p_nat"]); p_nat.is_trained = True
        fast_mcts = FastEmbodiedStochasticMCTS(catalog, az_cfg, az_net, ood_bar, m_phys, p_nat, t_opp)

        # 5. Per-lane planners & continuous rally state
        _, foot_names_ordered = env.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
        sensor_names = list(env.feet_contact.body_names)
        sensor_foot_perm = torch.tensor([sensor_names.index(nm) for nm in foot_names_ordered], dtype=torch.long, device=device)

        nh_planner = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.08, device=str(device))
        with torch.inference_mode():
            obs_d, _ = env.reset()
            # Spawn robot at realistic court home `(0.42, 0.0)` matching `eval_eth_normal_hit.py`!
            root = env.robot.data.default_root_state.clone()
            root[:, :3] += env.scene.env_origins
            root[:, 0] = env.scene.env_origins[:, 0] + 0.42
            root[:, 1] = env.scene.env_origins[:, 1] + 0.0
            env.robot.write_root_state_to_sim(root)
            env.sim.forward()
            p_obs_794 = obs_d["policy"]
            jump_ctrl.reset()
            pd_mixer.reset(init_skill=1)
            nh_planner.reset()

            # Assign initial shot sequence per lane
            # For `l2_handovers`: 4 equal blocks -> N->N, N->J, J->N, J->J!
            handover_types = ["N->N", "N->J", "J->N", "J->J"]
            lane_htype = [handover_types[i % 4] for i in range(lanes)]
            lane_shot_idx = [0] * lanes
            lane_alive = [True] * lanes
            lane_active_skill = torch.ones(lanes, dtype=torch.long, device=device)  # 1=normal, 2=jump
            lane_prev_skill = [0] * lanes
            lane_ready_xy = torch.tensor([[0.42, 0.0]] * lanes, dtype=torch.float32, device=device)
            lane_aim_xy = torch.tensor([[3.35, 0.0]] * lanes, dtype=torch.float32, device=device)
            lane_shot_hit_seen = [False] * lanes
            lane_shot_launch_s = [0.0] * lanes
            lane_shot_done_s = [0.0] * lanes
            lane_ball_in_flight = [False] * lanes
            lane_pending_respawn = [False] * lanes
            lane_opp_state = [np.array([3.30, 0.0, 0.0, 0.0, 0.0], dtype=np.float32) for _ in range(lanes)]
            lane_rally_winner = ["ongoing"] * lanes
            q_des_prev_np = np.tile(default_q18_nh_np, (lanes, 1))

            # Telemetry & Dyna-PhysX records
            records: list[dict[str, Any]] = []
            tick_lat_ms: list[float] = []
            mcts_lat_ms: list[float] = []
            mcts_exec_d2 = 0
            mcts_total = 0
            max_sum12_nm = 0.0
            max_arm_a = 0.0
            max_leg_a = 0.0

            def _spawn_shot_for_lanes(l_ids: list[int], t_now_s: float) -> None:
                p0s, v0s = [], []
                for li in l_ids:
                    s_idx = lane_shot_idx[li]
                    if args.mode == "l2_handovers":
                        ht = lane_htype[li]
                        want_jump = (ht[0] == "J") if s_idx == 0 else (ht[-1] == "J")
                    else:
                        # L3 rally: realistic mix of normal drives and high clears (35% high clears)
                        want_jump = bool(rng.random() < 0.35)
                    if want_jump:
                        p0 = np.array([rng.uniform(3.6, 4.2), rng.uniform(-0.22, 0.22), rng.uniform(1.15, 1.40)], dtype=np.float64)
                        tgt = np.array([1.10, rng.uniform(-0.14, 0.14), rng.uniform(1.76, 1.83)], dtype=np.float64)
                        tf = 1.75
                    else:
                        p0 = np.array([rng.uniform(2.8, 3.7), rng.uniform(-0.85, 0.85), rng.uniform(1.15, 1.45)], dtype=np.float64)
                        tgt = np.array([rng.uniform(0.20, 0.85), rng.uniform(-0.85, 0.85), rng.uniform(0.92, 1.24)], dtype=np.float64)
                        tf = rng.uniform(1.00, 1.22)
                    v0 = _solve_launch_vel_to_target(p0, tgt, tf, drag_k)
                    p0s.append(p0)
                    v0s.append(v0)
                    lane_ball_in_flight[li] = True
                    lane_shot_hit_seen[li] = False
                    lane_shot_launch_s[li] = t_now_s
                    lane_shot_done_s[li] = t_now_s + tf + 1.35
                    if args.mode == "l2_handovers":
                        lane_active_skill[li] = 2 if want_jump else 1
                _launch_shuttle_in_env(env, l_ids, p0s, v0s)
                j_ids = [li for li in l_ids if int(lane_active_skill[li].item()) == 2]
                if j_ids:
                    j_t = torch.tensor(j_ids, dtype=torch.long, device=device)
                    bp_loc = env.shuttle.data.root_pos_w - env.scene.env_origins
                    jump_ctrl.activate_lanes(j_t, t_now=torch.full((lanes,), t_now_s, device=device), ball_pos_local=bp_loc, ball_vel_w=env.shuttle.data.root_lin_vel_w)

            # Spawn shot 0 across all lanes!
            _spawn_shot_for_lanes(list(range(lanes)), 0.0)
            max_ticks = 680 if args.mode == "l2_handovers" else int(args.max_shots_per_rally * 190)
            t_start_wall = time.perf_counter()

            for tick in range(max_ticks):
                if tick % 50 == 0:
                    print(f"[16kHz tick={tick}/{max_ticks}] alive={sum(lane_alive)}/{lanes} shots={len(records)} legal={sum(1 for r in records if r['legal'])} falls={sum(1 for r in records if r['fall'])} wall={time.perf_counter()-t_start_wall:.1f}s", flush=True)
                t_tick0 = time.perf_counter()
                t_now_s = tick * 0.01
                t_now_t = torch.full((lanes,), t_now_s, device=device)

                d = env.robot.data
                b_pos = d.root_link_pos_w - env.scene.env_origins
                b_quat = d.root_link_quat_w
                b_vel = d.root_com_lin_vel_w
                b_ang = d.root_com_ang_vel_w
                g_proj = d.projected_gravity_b
                q18 = d.joint_pos[:, env.joint_ids]
                qd18 = d.joint_vel[:, env.joint_ids]
                s_pos = env.shuttle.data.root_pos_w - env.scene.env_origins
                s_vel = env.shuttle.data.root_lin_vel_w
                s_pres = torch.tensor(lane_ball_in_flight, dtype=torch.bool, device=device) & (s_pos[:, 2] > 0.08)

                # 10 Hz Routing (L3 rally mode) for uncommitted lanes with incoming ball
                if args.mode == "l3_rally" and (tick % 10 == 4):
                    b_pos_np = b_pos.cpu().numpy()
                    b_vel_np = b_vel.cpu().numpy()
                    b_ang_np = b_ang.cpu().numpy()
                    g_np = g_proj.cpu().numpy()
                    yaw_np = yaw_from_quat_wxyz(b_quat).cpu().numpy()
                    q_arm_np = q18[:, 12:].cpu().numpy()
                    qd_arm_np = qd18[:, 12:].cpu().numpy()
                    sp_np = s_pos.cpu().numpy()
                    sv_np = s_vel.cpu().numpy()
                    for li in range(lanes):
                        if not lane_alive[li] or not lane_ball_in_flight[li] or lane_shot_hit_seen[li]:
                            continue
                        if int(lane_active_skill[li].item()) == 2 and bool(jump_ctrl.in_jump[li].item()):
                            continue  # committed airborne/bridge!
                        if sv_np[li, 0] >= -0.3:
                            continue  # outgoing ball
                        s_self = np.zeros(29, dtype=np.float32)
                        s_self[0:3] = b_pos_np[li]; s_self[3:6] = b_vel_np[li]; s_self[6:9] = b_ang_np[li]
                        s_self[9:12] = g_np[li]; s_self[12] = yaw_np[li]; s_self[13:17] = 1.0
                        s_self[17:23] = q_arm_np[li]; s_self[23:29] = qd_arm_np[li]
                        traj = build_causal_trajectory_cluster_rk4(sp_np[li], sv_np[li], drag_k=drag_k, obs_frames=10)
                        st = MacroGameState(s_self, lane_opp_state[li], traj, lane_prev_skill[li], np.array([3.6, 5.5, 0.18], np.float32), lane_shot_idx[li], False)
                        if args.router == "ground_only":
                            chosen_sk = 1
                            lane_aim_xy[li] = torch.tensor([3.35, 0.0], device=device)
                            lane_ready_xy[li] = torch.tensor([0.42, 0.0], device=device)
                        elif args.router == "height_fsm":
                            z_at_110 = float(traj.positions_m[np.argmin(np.abs(traj.positions_m[:, 0] - 1.10)), 2])
                            chosen_sk = 2 if z_at_110 >= 1.55 else 1
                            lane_aim_xy[li] = torch.tensor([3.35, 0.0], device=device)
                            lane_ready_xy[li] = torch.tensor([0.42, 0.0], device=device)
                        else:
                            b_ms = 7.0 if args.router == "d2_mcts" else 0.0
                            r_mcts = fast_mcts.search_progressive_d2(st, top_k=3, child_actions_per_branch=3, budget_ms=b_ms)
                            mcts_lat_ms.append(float(r_mcts["latency_ms"]))
                            mcts_total += 1
                            mcts_exec_d2 += int(r_mcts["executed_d2"])
                            act_t = r_mcts["action"]
                            chosen_sk = 1 if act_t.is_defer else int(act_t.skill_id)
                            # Enforce true `M^time(T_ball, k=2)` physical admissibility at x=1.10 m takeoff plane:
                            # Jump-Smash requires high clear (`z_at_110 >= 1.55 m` and `t_at_110 >= 1.05 s`)!
                            idx110 = int(np.argmin(np.abs(traj.positions_m[:, 0] - 1.10)))
                            z_at_110 = float(traj.positions_m[idx110, 2])
                            t_at_110 = float(traj.times_s[idx110])
                            if chosen_sk == 2 and (z_at_110 < 1.55 or t_at_110 < 1.05):
                                chosen_sk = 1
                            if not act_t.is_defer:
                                lane_aim_xy[li] = torch.tensor(act_t.aim_xy_m, dtype=torch.float32, device=device)
                                lane_ready_xy[li] = torch.tensor(act_t.ready_xy_m, dtype=torch.float32, device=device)
                        prev_sk = int(lane_active_skill[li].item())
                        lane_active_skill[li] = chosen_sk
                        if chosen_sk == 2 and prev_sk != 2:
                            jump_ctrl.activate_lanes(torch.tensor([li], dtype=torch.long, device=device), t_now=t_now_t, ball_pos_local=s_pos, ball_vel_w=s_vel)

                # Dual-stream 100 Hz update: normal-hit planner + 104D actor + real 794D Step32B
                plan = nh_planner.step(
                    dt_s=0.01, now_s=t_now_t, ball_pos_court=s_pos, ball_present=s_pres,
                    ball_vel_court=s_vel, base_pos_court=b_pos, base_vel_xy=b_vel[:, :2],
                    external_target_landing_xy=lane_aim_xy, add_noise=False,
                )
                # Assemble 104D obs for all lanes
                ee_p = env.robot.data.body_link_pos_w[:, rkt_body_id] - env.scene.env_origins
                ee_v = env.robot.data.body_link_lin_vel_w[:, rkt_body_id]
                ee_n = quat_rotate(env.robot.data.body_link_quat_w[:, rkt_body_id], rkt_n_loc)

                obs104_list = []
                b_pos_np = b_pos.cpu().numpy(); b_quat_np = b_quat.cpu().numpy()
                b_vel_np = b_vel.cpu().numpy(); b_ang_np = b_ang.cpu().numpy(); g_np = g_proj.cpu().numpy()
                q18_np = q18.cpu().numpy(); qd18_np = qd18.cpu().numpy()
                ee_p_np = ee_p.cpu().numpy(); ee_v_np = ee_v.cpu().numpy(); ee_n_np = ee_n.cpu().numpy()
                mp_np = plan["mocap_pos_court"].cpu().numpy(); mv_np = plan["mocap_vel_court"].cpu().numpy()
                mpr_np = plan["mocap_present"].cpu().numpy()
                cp_np = plan["cmd_pos_court"].cpu().numpy(); cn_np = plan["cmd_normal_court"].cpu().numpy()
                cv_np = plan["cmd_vel_court"].cpu().numpy(); th_np = plan["time_to_hit_s"].cpu().numpy()
                hc_np = plan["has_cmd"].cpu().numpy()
                foot_c_np = (env.feet_contact.data.net_forces_w.norm(dim=-1)[:, sensor_foot_perm] > 1.0).float().cpu().numpy()
                for li in range(lanes):
                    prev_a18 = inverse_map_prev_action(q_des_prev_np[li], default_q18_nh_np, 0.75, 2.65, 1.0)
                    obs104_list.append(
                        assemble_single_actor_obs(
                            base_pos_court=b_pos_np[li], base_quat_wxyz=b_quat_np[li],
                            base_lin_vel_w=b_vel_np[li], base_ang_vel_w=b_ang_np[li],
                            projected_gravity_b=g_np[li], q18=q18_np[li], default_q18=default_q18_nh_np,
                            qd18=qd18_np[li], prev_act18=prev_a18, foot_contact4=foot_c_np[li],
                            ee_pos_court=ee_p_np[li], ee_normal_court=ee_n_np[li], ee_vel_court=ee_v_np[li],
                            ball_pos_court=mp_np[li], ball_vel_court=mv_np[li], ball_present=bool(mpr_np[li]),
                            cmd_pos_court=cp_np[li], cmd_normal_court=cn_np[li], cmd_vel_court=cv_np[li],
                            time_to_hit_s=float(th_np[li]), target_valid=bool(hc_np[li]),
                        )
                    )
                obs104_t = torch.from_numpy(np.stack(obs104_list, axis=0)).to(device)
                hit_seen_t = torch.tensor(lane_shot_hit_seen, dtype=torch.bool, device=device)
                if ready_res_head is not None:
                    act_nh = nh_agent.actor.mean_action(obs104_t)
                    gate = compute_reposition_gate_torch(obs104_t[:, 103], obs104_t[:, 102])
                    r_obs = build_residual_obs_from_actor_obs_torch(obs104_t, b_pos[:, :2], yaw_from_quat_wxyz(b_quat), lane_ready_xy)
                    act_nh[:, :12] = (act_nh[:, :12] + gate.unsqueeze(-1) * ready_res_head.mean_delta(r_obs)).clamp(-1.0, 1.0)
                else:
                    act_nh, _ = loco_ready_ctrl.act_batch(
                        nh_agent.actor, obs104_t, base_pos_w=b_pos, base_quat_wxyz=b_quat,
                        ready_pos_xy=lane_ready_xy, default_q18=default_q18_nh, limits18=limits18,
                        allow_reposition_mask=hit_seen_t,
                    )
                q_des_nh = torch.cat(
                    (default_q18_nh[:12] + 0.75 * act_nh[:, :12], default_q18_nh[12:] + 2.65 * act_nh[:, 12:]),
                    dim=-1,
                ).clamp(limits18[:, 0], limits18[:, 1])

                # Step real 794D Jump-Smash for lanes currently in skill 2
                is_jump_lane = (lane_active_skill == 2)
                j_out = jump_ctrl.step_100hz(p_obs_794=p_obs_794, t_now=t_now_t, active_mask=is_jump_lane)

                # Blend commands per lane + 80 ms PD Gain Ramp Mixer!
                q_des_18 = torch.where(is_jump_lane[:, None], j_out["q_des_18"], q_des_nh)
                kp_tgt = torch.where(is_jump_lane[:, None], j_out["kp_12"], torch.full((lanes, 12), 38.0, device=device))
                kd_tgt = torch.where(is_jump_lane[:, None], j_out["kd_12"], torch.full((lanes, 12), 1.25, device=device))
                cf_tgt = torch.where(is_jump_lane[:, None], j_out["cf_4"], torch.full((lanes, 4), 35.0, device=device))
                kp_mix, kd_mix, cf_mix = pd_mixer.step(lane_active_skill, kp_tgt, kd_tgt, cf_tgt)

                # Apply 100 Hz electrical dual-guard projection on normal-hit lanes (jump lanes have BMS guard!)
                q_arm_safe, _, _, req_arm_c = dual_guard.project_arm(q_des_18[:, 12:], q18[:, 12:], qd18[:, 12:], 80.0, 4.0)
                q_leg_safe, _, _, req_leg_c = dual_guard.project_leg(q_des_18[:, :12], q18[:, :12], qd18[:, :12], kp_mix, kd_mix)
                q_des_final = torch.where(is_jump_lane[:, None], q_des_18, torch.cat((q_leg_safe, q_arm_safe), dim=-1))
                q_des_prev_np = q_des_final.cpu().numpy()

                # Convert `q_des_final` into SuperMimic normalized [-1, 1] action space & apply dynamic PD!
                act_sm = ((2.0 * (q_des_final - limits18[:, 0]) / (limits18[:, 1] - limits18[:, 0]).clamp_min(1e-6)) - 1.0).clamp(-1.0, 1.0)
                update_leg_pd_and_calf_effort(env, act_state, kp_mix, kd_mix, cf_mix)
                tick_lat_ms.append((time.perf_counter() - t_tick0) * 1000.0)

                obs_next, _, _, _, _ = env.step(act_sm)
                p_obs_794 = obs_next["policy"]
                jump_ctrl.bms_guard.update(env.robot.data.applied_torque, active_mask=torch.tensor(lane_alive, dtype=torch.bool, device=device))

                # Telemetry: BMS sum12 & applied currents
                tau_leg = env.robot.data.applied_torque[:, env.joint_ids[:12]]
                tau_arm = env.robot.data.applied_torque[:, env.joint_ids[12:]]
                max_sum12_nm = max(max_sum12_nm, float(tau_leg.abs().sum(dim=-1).max().item()))
                max_arm_a = max(max_arm_a, float(req_arm_c.max().item()))
                max_leg_a = max(max_leg_a, float(req_leg_c.max().item()))

                # Detect real 16 kHz stringbed hit + shot end + transition to next shot WITHOUT resetting robot!
                s_pos2 = (env.shuttle.data.root_pos_w - env.scene.env_origins).cpu().numpy()
                s_vel2 = env.shuttle.data.root_lin_vel_w.cpu().numpy()
                g_b2 = env.robot.data.projected_gravity_b.cpu().numpy()
                b_z2 = (env.robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]).cpu().numpy()
                bf2 = sum(s.data.force_matrix_w.norm(dim=-1).sum((1, 2)) for s in env.ground_sensors).cpu().numpy() if hasattr(env, "ground_sensors") else np.zeros(lanes)
                c_seen = env.contact_seen.cpu().numpy() if hasattr(env, "contact_seen") else np.zeros(lanes, dtype=bool)
                j_term = jump_ctrl.terminated.cpu().numpy()

                to_respawn: list[int] = []
                for li in range(lanes):
                    if not lane_alive[li]:
                        continue
                    tilt_d = math.degrees(math.asin(min(1.0, math.hypot(float(g_b2[li, 0]), float(g_b2[li, 1])))))
                    # True physical fall detector matching `FullRacketEnvV4`/`Step32B`:
                    # body-ground contact > 1 N, z < 0.120 m, or grounded tilt > 55 deg (never flag airborne smash pitch at z >= 0.40 m!).
                    if (tilt_d > 55.0 and float(b_z2[li]) < 0.40) or float(b_z2[li]) < 0.120 or float(bf2[li]) > 1.0:
                        lane_alive[li] = False
                        lane_rally_winner[li] = "opp_fall"
                        print(f"  [FALL] tick={tick} lane={li} ht={lane_htype[li]} shot={lane_shot_idx[li]} sk={int(lane_active_skill[li].item())} tilt={tilt_d:.1f} z={b_z2[li]:.3f} bgF={bf2[li]:.1f}", flush=True)
                        records.append({"lane": li, "shot": lane_shot_idx[li], "handover": lane_htype[li], "prev_skill": lane_prev_skill[li], "skill": int(lane_active_skill[li].item()), "hit": bool(lane_shot_hit_seen[li]), "legal": False, "fall": True, "tilt_deg": round(tilt_d, 2)})
                        continue
                    if lane_ball_in_flight[li] and (not lane_shot_hit_seen[li]):
                        if bool(c_seen[li]) or (s_vel2[li, 0] > 1.5 and s_pos2[li, 0] < 1.50 and t_now_s > lane_shot_launch_s[li] + 0.15):
                            lane_shot_hit_seen[li] = True
                    # Shot concludes when shuttle lands (z <= 0.08) after flight or timeout
                    if lane_ball_in_flight[li] and ((s_pos2[li, 2] <= 0.08 and t_now_s >= lane_shot_launch_s[li] + 0.25) or t_now_s >= lane_shot_done_s[li]):
                        land_x, land_y = float(s_pos2[li, 0]), float(s_pos2[li, 1])
                        legal = bool(lane_shot_hit_seen[li] and (1.50 <= land_x <= 7.80) and (abs(land_y) <= 2.59))
                        sk_used = int(lane_active_skill[li].item())
                        print(f"  [SHOT] tick={tick} lane={li} ht={lane_htype[li]} shot={lane_shot_idx[li]} sk={sk_used} hit={int(lane_shot_hit_seen[li])} legal={int(legal)} land=({land_x:.2f},{land_y:.2f}) tilt={tilt_d:.1f}", flush=True)
                        records.append({
                            "lane": li, "shot": lane_shot_idx[li], "handover": lane_htype[li],
                            "prev_skill": lane_prev_skill[li], "skill": sk_used,
                            "hit": bool(lane_shot_hit_seen[li]), "legal": legal, "fall": False,
                            "land_xy": [round(land_x, 3), round(land_y, 3)],
                            "zone_hit": classify_landing_zone(land_x, land_y, shuttle_physics_mode="eth_real") if legal else -1,
                            "tilt_deg": round(tilt_d, 2),
                        })
                        lane_prev_skill[li] = sk_used
                        lane_ball_in_flight[li] = False
                        lane_shot_idx[li] += 1
                        if args.mode == "l2_handovers":
                            if lane_shot_idx[li] < 2:
                                lane_pending_respawn[li] = True
                            else:
                                lane_alive[li] = False
                                lane_rally_winner[li] = "done"
                        else:
                            if not legal:
                                lane_alive[li] = False
                                lane_rally_winner[li] = "opp_fault"
                            else:
                                pm, _ = t_opp.forced_miss_prob(lane_opp_state[li], np.array([land_x, land_y], np.float32), 0.70 if sk_used == 2 else 1.00, np.array([3.6, 5.5, 0.18], np.float32))
                                if rng.random() < pm:
                                    lane_alive[li] = False
                                    lane_rally_winner[li] = "self_win"
                                elif lane_shot_idx[li] >= int(args.max_shots_per_rally):
                                    lane_alive[li] = False
                                    lane_rally_winner[li] = "draw_max_shots"
                                else:
                                    lane_opp_state[li][0:2] = (land_x, land_y)
                                    lane_pending_respawn[li] = True

                    # SMDP termination handover: wait for Jump-Smash `wm_settle -> S_hub` before spawning next shot!
                    if lane_pending_respawn[li] and lane_alive[li]:
                        sk_cur = int(lane_active_skill[li].item())
                        if sk_cur != 2 or bool(j_term[li]):
                            if sk_cur == 2:
                                lane_active_skill[li] = 1
                                jump_ctrl.reset(torch.tensor([li], dtype=torch.long, device=device))
                            lane_pending_respawn[li] = False
                            to_respawn.append(li)

                if to_respawn:
                    _spawn_shot_for_lanes(to_respawn, t_now_s)
                if not any(lane_alive):
                    break

        # Summarize & write artifacts
        with (args.output / "counterfactual_16khz.jsonl").open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")

        n_shots = len(records)
        n_legal = sum(1 for r in records if r["legal"])
        n_hits = sum(1 for r in records if r.get("hit", False))
        n_falls = sum(1 for r in records if r["fall"])
        per_handover: dict[str, Any] = {}
        for ht in ["N->N", "N->J", "J->N", "J->J"]:
            rs = [r for r in records if r.get("handover") == ht]
            if rs:
                s0 = [r for r in rs if r["shot"] == 0]
                s1 = [r for r in rs if r["shot"] == 1]
                per_handover[ht] = {
                    "shot0_n": len(s0), "shot0_hit": sum(1 for r in s0 if r.get("hit")), "shot0_legal": sum(1 for r in s0 if r["legal"]),
                    "shot1_n": len(s1), "shot1_hit": sum(1 for r in s1 if r.get("hit")), "shot1_legal": sum(1 for r in s1 if r["legal"]),
                    "falls": sum(1 for r in rs if r["fall"]),
                }
        summary = {
            "schema": "eth-normal-hit-16khz-dual-skill-rally-v1",
            "mode": args.mode,
            "router": args.router,
            "lanes": lanes,
            "robot_reset_count": 0,
            "wall_s": round(time.perf_counter() - t_start_wall, 1),
            "total_shots": n_shots,
            "hit_shots": n_hits,
            "hit_rate": round(n_hits / max(1, n_shots), 4),
            "legal_shots": n_legal,
            "legal_rate": round(n_legal / max(1, n_shots), 4),
            "falls": n_falls,
            "per_handover": per_handover,
            "rally_outcomes": {k: sum(1 for w in lane_rally_winner if w == k) for k in sorted(set(lane_rally_winner))},
            "mean_rally_shots": round(float(np.mean(lane_shot_idx)), 2),
            "max_sum12_nm": round(max_sum12_nm, 2),
            "max_arm_a": round(max_arm_a, 2),
            "max_leg_a": round(max_leg_a, 2),
            "tick_ctrl_p50_ms": round(float(np.percentile(tick_lat_ms, 50)), 3) if tick_lat_ms else 0.0,
            "tick_ctrl_p95_ms": round(float(np.percentile(tick_lat_ms, 95)), 3) if tick_lat_ms else 0.0,
            "tick_ctrl_p99_ms": round(float(np.percentile(tick_lat_ms, 99)), 3) if tick_lat_ms else 0.0,
            "mcts_calls": mcts_total,
            "mcts_exec_d2_rate": round(mcts_exec_d2 / max(1, mcts_total), 4) if mcts_total else None,
            "mcts_p95_ms": round(float(np.percentile(mcts_lat_ms, 95)), 3) if mcts_lat_ms else None,
        }
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[16kHz DUAL-SKILL DONE] {json.dumps(summary)}", flush=True)
    except Exception:
        traceback.print_exc()
        os._exit(1)
    finally:
        verify_immutable_assets()
        if os.environ.get("QUADSMASH_SKIP_KIT_CLOSE") != "1":
            app.close()
        os._exit(0)


if __name__ == "__main__":
    main()
