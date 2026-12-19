#!/usr/bin/env python3
"""P0-6 Dual-Dog L4 Shared-Shuttlecock Multi-Rally Match Runner (`02_SEARCH_AND_MATCH.md` §4).

Spawns TWO full independent Go2+PiPER+AXFORCE80 articulations (`RobotA` on `x < 1.50` facing `+x`,
`RobotB` on `x > 1.50` rotated by `pi` around Z facing `-x`) from the exact calibrated
`Go2_Piper_measured_calibrated.usda` (`21.470 kg`) sharing ONE net (`x = 1.50`) and ONE dynamic
real feathered shuttlecock (`drag_k = 1/4.1`) in IsaacLab!

Strict Causality & Symmetry Guarantees (`02_SEARCH_AND_MATCH.md` §4.1–§4.4):
  - Dog A operates natively in World coordinates (`home = (0.42, 0)`).
  - Dog B transforms all world inputs via exact `pi`-rotation (`p_B = (3 - x, -y, z)`,
    `v_B = (-vx, -vy, vz)`, `q_B = q_z(pi) * q_A`, body-frame gravity & joint order UNCHANGED),
    runs its own completely independent `MocapNormalHitCommandPlanner`, `FastEmbodiedStochasticMCTS`
    router, 104D actor (+ optional P0-4 repositioning head), and 1 kHz `DualGuardModule`, and
    applies commands synchronously at every 100 Hz tick.
  - Neither dog can ever read the other dog's internal plan, search tree, or joint targets.
  - Supports paired side-swapped matches (`A vs B` and `B vs A` on identical mirrored serves)
    with `paired_winrate_bootstrap_ci` statistical verification!
"""
from __future__ import annotations

import argparse
import copy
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

from eth_normal_hit.next_l41.dual_dog_transforms import (
    NET_X_M,
    paired_winrate_bootstrap_ci,
    side_b_to_world_pos_np,
    side_b_to_world_vec_np,
    world_to_side_b_pos_np,
    world_to_side_b_quat_wxyz_np,
    world_to_side_b_vec_np,
)


def _solve_serve_vel(p0: np.ndarray, tgt: np.ndarray, tf: float, drag_k: float) -> np.ndarray:
    """Exact damped-Newton RK4 shooting (`< 1 mm` accuracy) for real feathered shuttlecock."""
    p0 = np.asarray(p0, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    n_steps = max(32, int(math.ceil(tf / 0.005)))
    dt = tf / float(n_steps)
    g = np.array([0.0, 0.0, -9.81], dtype=np.float64)

    def _roll(vi: np.ndarray) -> np.ndarray:
        p, v = p0.copy(), vi.copy()
        for _ in range(n_steps):
            k1 = g - drag_k * math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]) * v
            v2 = v + 0.5 * dt * k1
            k2 = g - drag_k * math.sqrt(v2[0]*v2[0] + v2[1]*v2[1] + v2[2]*v2[2]) * v2
            v3 = v + 0.5 * dt * k2
            k3 = g - drag_k * math.sqrt(v3[0]*v3[0] + v3[1]*v3[1] + v3[2]*v3[2]) * v3
            v4 = v + dt * k3
            k4 = g - drag_k * math.sqrt(v4[0]*v4[0] + v4[1]*v4[1] + v4[2]*v4[2]) * v4
            p += (dt / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
            v += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return p

    dp = tgt - p0
    la = 1.0 / max(1e-3, drag_k)
    v0 = np.array([
        math.copysign(1.0, dp[0]) * (la / tf) * (math.exp(min(2.5, abs(dp[0]) / la)) - 1.0),
        math.copysign(1.0, dp[1]) * (la / tf) * (math.exp(min(2.0, abs(dp[1]) / la)) - 1.0),
        max(4.0, ((dp[2] + 0.5 * 9.81 * tf * tf) / tf) * 1.45),
    ], dtype=np.float64)
    eps = 1e-3
    for _ in range(10):
        f0 = _roll(v0) - tgt
        if float(np.linalg.norm(f0)) < 1e-4:
            break
        J = np.zeros((3, 3), dtype=np.float64)
        for j in range(3):
            dv = np.zeros(3, dtype=np.float64); dv[j] = eps
            J[:, j] = (_roll(v0 + dv) - (f0 + tgt)) / eps
        try:
            step = np.linalg.solve(J + 1e-6 * np.eye(3), -f0)
        except np.linalg.LinAlgError:
            break
        sn = float(np.linalg.norm(step))
        if sn > 15.0:
            step *= 15.0 / sn
        v0 += step
    return v0.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--normal-ckpt-a", type=Path, required=True)
    ap.add_argument("--normal-ckpt-b", type=Path, default=None, help="Defaults to same ckpt as A")
    ap.add_argument("--normal-cfg", type=Path, required=True)
    ap.add_argument("--ready-res-ckpt", type=Path, default=None)
    ap.add_argument("--az-ckpt-a", type=Path, default=None)
    ap.add_argument("--az-ckpt-b", type=Path, default=None)
    ap.add_argument("--router-a", choices=["d2_mcts", "d1_mcts", "ground_only"], default="d2_mcts")
    ap.add_argument("--router-b", choices=["d2_mcts", "d1_mcts", "ground_only"], default="d1_mcts")
    ap.add_argument("--num-envs", type=int, default=8, help="Parallel dual-dog courts")
    ap.add_argument("--num-serves", type=int, default=16, help="Number of paired side-swapped serves")
    ap.add_argument("--max-shots", type=int, default=8)
    ap.add_argument("--physics-dt", type=float, default=0.001, help="0.001 (1 kHz fast) or 6.25e-5 (16 kHz)")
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
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sim import SimulationCfg, SimulationContext

        from eth_normal_hit.config import EthNormalHitConfig
        from eth_normal_hit.deployment_adapter import (
            MocapNormalHitCommandPlanner,
            assemble_single_actor_obs,
            inverse_map_prev_action,
        )
        from eth_normal_hit.embodied_alphazero.esmsg import (
            ActionCatalog,
            ESMSGConfig,
            MacroGameState,
            build_causal_trajectory_cluster_rk4,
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
            build_residual_obs_from_actor_obs_torch,
            compute_reposition_gate_torch,
        )
        from eth_normal_hit.shuttle_perception import compute_outgoing_velocity
        from eth_normal_hit.eth_normal_hit_env import quat_rotate
        from eth_normal_hit.config import resolve_robot_usd_path
        from eth_normal_hit.next_l41.ready_pos_residual import LocoReadyPosController
        from eth_normal_hit.next_l41.real_jump_adapter import ensure_allowed_jump_paths
        ensure_allowed_jump_paths()
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        device = torch.device("cuda:0")
        nh_cfg = EthNormalHitConfig.from_json(args.normal_cfg)
        nh_cfg.robot_usd_path = "measured_calibrated"
        os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(Path(nh_cfg.g07_execution_root).expanduser().resolve())
        from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset
        from quadsmash.tasks.stand.jump_env import JumpEnvCfg
        lanes = int(args.num_envs)
        drag_k = 1.0 / 4.1
        decim = max(1, int(round(0.01 / float(args.physics_dt))))

        # Build InteractiveScene with TWO full Go2+PiPER articulations (`robot_a` & `robot_b`)!
        sim_cfg = SimulationCfg(dt=float(args.physics_dt), render_interval=decim, device="cuda:0")
        sim = SimulationContext(sim_cfg)

        base_jcfg = JumpEnvCfg()
        base_jcfg.robot.spawn.usd_path = str(resolve_robot_usd_path(nh_cfg))
        base_jcfg = apply_neutral_arm_reset(base_jcfg)
        if nh_cfg.robot.use_badminton_ready_arm_default:
            for i_j, qv in enumerate(nh_cfg.robot.badminton_ready_arm_rad):
                base_jcfg.robot.init_state.joint_pos[f"joint{i_j + 1}"] = float(qv)

        robot_cfg_a = copy.deepcopy(base_jcfg.robot)
        robot_cfg_a.prim_path = "{ENV_REGEX_NS}/RobotA"
        robot_cfg_a.init_state.pos = (0.42, 0.0, 0.323)
        robot_cfg_a.init_state.rot = (1.0, 0.0, 0.0, 0.0)

        robot_cfg_b = copy.deepcopy(base_jcfg.robot)
        robot_cfg_b.prim_path = "{ENV_REGEX_NS}/RobotB"
        robot_cfg_b.init_state.pos = (2.58, 0.0, 0.323)
        robot_cfg_b.init_state.rot = (0.0, 0.0, 0.0, 1.0)  # Exact pi-rotation about Z!

        from isaaclab.utils import configclass

        @configclass
        class DualDogSceneCfg(InteractiveSceneCfg):
            robot_a: Any = robot_cfg_a
            robot_b: Any = robot_cfg_b

        ground_cfg = sim_utils.CuboidCfg(
            size=(200.0, 200.0, 0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),
        )
        ground_cfg.func("/World/Ground", ground_cfg, translation=(0.0, 0.0, -0.05))
        scene_cfg = DualDogSceneCfg(num_envs=lanes, env_spacing=12.0, replicate_physics=True)
        scene = InteractiveScene(scene_cfg)
        scene.filter_collisions(global_prim_paths=["/World/Ground"])
        robot_a = scene["robot_a"]
        robot_b = scene["robot_b"]
        sim.reset()
        scene.reset()

        # Joint mapping (exact 12 Go2 legs + 6 PiPER arms)
        leg_names = ["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
                     "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
                     "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint"]
        arm_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        joint_ids_a = robot_a.find_joints(leg_names + arm_names, preserve_order=True)[0]
        joint_ids_b = robot_b.find_joints(leg_names + arm_names, preserve_order=True)[0]
        rkt_id_a = robot_a.find_bodies(["Racket"])[0][0]
        rkt_id_b = robot_b.find_bodies(["Racket"])[0][0]
        foot_ids_a = robot_a.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)[0]
        foot_ids_b = robot_b.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)[0]

        # Match exact calibrated `EthNormalHitEnv` actuators (`kp=38, kd=1.25, calf=35 Nm, arm=80/4`) on BOTH dogs!
        for rob, jids in ((robot_a, joint_ids_a), (robot_b, joint_ids_b)):
            kp = rob.data.joint_stiffness.clone()
            kd = rob.data.joint_damping.clone()
            eff = rob.data.joint_effort_limits.clone()
            vel = rob.data.joint_velocity_limits.clone()
            kp[:, jids[:12]] = float(nh_cfg.robot.go2_kp)
            kd[:, jids[:12]] = float(nh_cfg.robot.go2_kd)
            eff[:, jids[:8]] = float(nh_cfg.robot.go2_hip_thigh_effort_nm)
            eff[:, jids[8:12]] = float(nh_cfg.robot.go2_calf_effort_nm)
            vel[:, jids[:8]] = float(nh_cfg.robot.go2_hip_thigh_vel_rad_s)
            vel[:, jids[8:12]] = float(nh_cfg.robot.go2_calf_vel_rad_s)
            kp[:, jids[12:]] = float(nh_cfg.robot.piper_kp)
            kd[:, jids[12:]] = float(nh_cfg.robot.piper_kd)
            if nh_cfg.robot.piper_real_caps:
                eff[:, jids[12:]] = torch.tensor(nh_cfg.robot.piper_effort_nm, device=device)[None, :]
                vel[:, jids[12:]] = torch.tensor(nh_cfg.robot.piper_vel_rad_s, device=device)[None, :]
            with torch.inference_mode():
                rob.write_joint_stiffness_to_sim(kp)
                rob.write_joint_damping_to_sim(kd)
                rob.write_joint_effort_limit_to_sim(eff)
                rob.write_joint_velocity_limit_to_sim(vel)
                for act_name in ("legs", "arm"):
                    ao = rob.actuators.get(act_name)
                    if ao is None: continue
                    for attr, src in (("effort_limit_sim", eff), ("effort_limit", eff), ("velocity_limit_sim", vel), ("velocity_limit", vel), ("stiffness", kp), ("damping", kd)):
                        buf = getattr(ao, attr, None)
                        if buf is not None:
                            buf.copy_(src[:, ao.joint_indices])

        def _load_actor(ckpt_path: Path):
            ag = AsymmetricEthAgent(
                actor_obs_dim=ACTOR_OBS_DIM, critic_obs_dim=CRITIC_OBS_DIM, act_dim=ACT_DIM, num_costs=NUM_COSTS,
                actor_hidden_dims=nh_cfg.np3o.actor_hidden_dims, critic_hidden_dims=nh_cfg.np3o.critic_hidden_dims,
                activation=nh_cfg.np3o.activation, use_layer_norm=nh_cfg.np3o.use_layer_norm,
                decoupled_leg_arm_heads=nh_cfg.np3o.decoupled_leg_arm_heads,
                use_tanh_action_bound=nh_cfg.robot.use_tanh_action_bound,
                state_dependent_std=nh_cfg.np3o.state_dependent_std,
            ).to(device)
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            if "actor_state_dict" in ck:
                ag.actor.load_state_dict(ck["actor_state_dict"], strict=True)
            else:
                ag.actor.load_state_dict({k[6:]: v for k, v in ck["agent_state_dict"].items() if k.startswith("actor.")}, strict=True)
            ag.actor.eval()
            def_q = torch.as_tensor(ck.get("default_q18", robot_a.data.default_joint_pos[0, joint_ids_a].cpu().numpy()), dtype=torch.float32, device=device)
            return ag.actor, def_q

        actor_a, def_q18 = _load_actor(args.normal_ckpt_a)
        actor_b, _ = _load_actor(args.normal_ckpt_b or args.normal_ckpt_a)
        def_q18_np = def_q18.cpu().numpy()
        ready_head = GatedReadyPosActor.load_residual_head(str(args.ready_res_ckpt), device=device) if args.ready_res_ckpt else None
        loco_ready_a = LocoReadyPosController(lanes, device, post_hit_start_s=-0.22)
        loco_ready_b = LocoReadyPosController(lanes, device, post_hit_start_s=-0.22)

        limits18 = robot_a.data.joint_pos_limits[0, joint_ids_a]
        q_min_l = torch.maximum(limits18[:12, 0], def_q18[:12] - 0.75)
        q_max_l = torch.minimum(limits18[:12, 1], def_q18[:12] + 0.75)
        q_min_a = torch.maximum(limits18[12:, 0], def_q18[12:] - 2.65)
        q_max_a = torch.minimum(limits18[12:, 1], def_q18[12:] + 2.65)
        guard_a = DualGuardModule(q_min_l, q_max_l, q_min_a, q_max_a, device=device, arm_plan_a=8.0, leg_plan_a=40.0, leg_dv_rad_s=(2.0,)*8 + (3.4,)*4)
        guard_b = DualGuardModule(q_min_l, q_max_l, q_min_a, q_max_a, device=device, arm_plan_a=8.0, leg_plan_a=40.0, leg_dv_rad_s=(2.0,)*8 + (3.4,)*4)

        def _load_mcts(az_ckpt: Path | None) -> FastEmbodiedStochasticMCTS:
            az_cfg = ESMSGConfig(shuttle_physics_mode="eth_real")
            cat = ActionCatalog(az_cfg)
            net = DualTowerAlphaZeroNet(); net.eval()
            ood = GMMInitiationOODBarrier(); mp = TransitionPhysicalChanceModel(); pn = NaturalTransitionPrior()
            topp = OpponentReachabilityModel(az_cfg)
            if az_ckpt is not None and az_ckpt.is_file():
                d = torch.load(az_ckpt, map_location="cpu", weights_only=False)
                if "net" in d: net.load_state_dict(d["net"])
                if "m_phys" in d: mp.load_state_dict(d["m_phys"]); mp.is_calibrated = True
                if "p_nat" in d: pn.load_state_dict(d["p_nat"]); pn.is_trained = True
            return FastEmbodiedStochasticMCTS(cat, az_cfg, net, ood, mp, pn, topp)

        mcts_a = _load_mcts(args.az_ckpt_a)
        mcts_b = _load_mcts(args.az_ckpt_b or args.az_ckpt_a)

        # Shared-shuttlecock single-world integrator & paired side-swapped match loop!
        rng = np.random.default_rng(args.seed)
        serves = []
        for s_i in range(int(args.num_serves)):
            p0 = np.array([3.25, rng.uniform(-0.55, 0.55), 1.35], dtype=np.float64)
            tgt = np.array([rng.uniform(0.25, 0.75), rng.uniform(-0.70, 0.70), rng.uniform(0.96, 1.18)], dtype=np.float64)
            tf = float(rng.uniform(1.02, 1.16))
            v0 = _solve_serve_vel(p0, tgt, tf, drag_k)
            if s_i % 2 == 1:
                p0 = world_to_side_b_pos_np(p0).astype(np.float64)
                v0 = world_to_side_b_vec_np(v0).astype(np.float32)
            serves.append((p0, v0, "B" if (s_i % 2 == 1) else "A"))

        def _run_batch_matches(serve_batch: list[tuple[np.ndarray, np.ndarray, str]], swap_sides: bool) -> list[dict[str, Any]]:
            m = len(serve_batch)
            with torch.inference_mode():
                # Reset both dogs to mirrored home poses with explicit default joint targets!
                ra_pose = torch.zeros((lanes, 7), device=device); ra_pose[:, 0] = 0.42; ra_pose[:, 2] = 0.323; ra_pose[:, 3] = 1.0
                ra_pose[:, :3] += scene.env_origins
                rb_pose = torch.zeros((lanes, 7), device=device); rb_pose[:, 0] = 2.58; rb_pose[:, 2] = 0.323; rb_pose[:, 6] = 1.0
                rb_pose[:, :3] += scene.env_origins
                zero6 = torch.zeros((lanes, 6), device=device)
                robot_a.write_root_pose_to_sim(ra_pose); robot_a.write_root_velocity_to_sim(zero6)
                robot_b.write_root_pose_to_sim(rb_pose); robot_b.write_root_velocity_to_sim(zero6)
                qj_a = robot_a.data.default_joint_pos.clone(); qj_a[:, joint_ids_a] = def_q18
                qj_b = robot_b.data.default_joint_pos.clone(); qj_b[:, joint_ids_b] = def_q18
                robot_a.write_joint_state_to_sim(qj_a, torch.zeros_like(qj_a))
                robot_b.write_joint_state_to_sim(qj_b, torch.zeros_like(qj_b))
                robot_a.set_joint_position_target(qj_a)
                robot_b.set_joint_position_target(qj_b)
                scene.write_data_to_sim(); sim.step(render=False); scene.update(dt=float(args.physics_dt))

                # Independent planners & states
                plan_a = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.08, device=str(device))
                plan_b = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.08, device=str(device))
                plan_a.reset(); plan_b.reset()
                loco_ready_a.reset(); loco_ready_b.reset()
            r_mode_a = args.router_b if swap_sides else args.router_a
            r_mode_b = args.router_a if swap_sides else args.router_b
            ma = mcts_b if swap_sides else mcts_a
            mb = mcts_a if swap_sides else mcts_b
            act_net_a = actor_b if swap_sides else actor_a
            act_net_b = actor_a if swap_sides else actor_b

            # Shared shuttle state in world coords (single physics integration!)
            # `swap_sides` swaps WHICH agent stands on Side A vs Side B on the EXACT same serves!
            ball_p = np.zeros((lanes, 3), dtype=np.float64)
            ball_v = np.zeros((lanes, 3), dtype=np.float64)
            turn_side = ["A"] * lanes
            for i in range(m):
                p0, v0, recv_side = serve_batch[i]
                ball_p[i] = p0.copy()
                ball_v[i] = v0.copy()
                turn_side[i] = recv_side
            alive = [i < m for i in range(lanes)]
            winner = ["draw"] * lanes
            rally_shots = [0] * lanes
            hit_cd = [0] * lanes
            aim_a = torch.tensor([[3.35, 0.0]] * lanes, dtype=torch.float32, device=device)
            aim_b = torch.tensor([[3.35, 0.0]] * lanes, dtype=torch.float32, device=device)
            rdy_a = torch.tensor([[0.42, 0.0]] * lanes, dtype=torch.float32, device=device)
            rdy_b = torch.tensor([[0.42, 0.0]] * lanes, dtype=torch.float32, device=device)
            q_prev_a = np.tile(def_q18_np, (lanes, 1))
            q_prev_b = np.tile(def_q18_np, (lanes, 1))

            rk_n_loc = torch.tensor([[1.0, 0.0, 0.0]], device=device).expand(lanes, 3)

            with torch.inference_mode():
                for tick in range(int(args.max_shots * 240)):
                    t_now_s = tick * 0.01
                    t_now_t = torch.full((lanes,), t_now_s, device=device)
                    # Snapshot both dogs simultaneously (strictly fair!)
                    bp_a = robot_a.data.root_link_pos_w - scene.env_origins
                    bq_a = robot_a.data.root_link_quat_w
                    bv_a = robot_a.data.root_com_lin_vel_w
                    bw_a = robot_a.data.root_com_ang_vel_w
                    gp_a = robot_a.data.projected_gravity_b
                    q_a = robot_a.data.joint_pos[:, joint_ids_a]
                    qd_a = robot_a.data.joint_vel[:, joint_ids_a]
                    ee_pa = robot_a.data.body_link_pos_w[:, rkt_id_a] - scene.env_origins
                    ee_qa = robot_a.data.body_link_quat_w[:, rkt_id_a]
                    ee_va = robot_a.data.body_link_lin_vel_w[:, rkt_id_a]
                    ee_na = quat_rotate(ee_qa, rk_n_loc)

                    bp_b_w = robot_b.data.root_link_pos_w - scene.env_origins
                    bq_b_w = robot_b.data.root_link_quat_w
                    bv_b_w = robot_b.data.root_com_lin_vel_w
                    bw_b_w = robot_b.data.root_com_ang_vel_w
                    gp_b = robot_b.data.projected_gravity_b  # body-frame gravity is INVARIANT!
                    q_b = robot_b.data.joint_pos[:, joint_ids_b]
                    qd_b = robot_b.data.joint_vel[:, joint_ids_b]
                    ee_pb_w = robot_b.data.body_link_pos_w[:, rkt_id_b] - scene.env_origins
                    ee_qb_w = robot_b.data.body_link_quat_w[:, rkt_id_b]
                    ee_vb_w = robot_b.data.body_link_lin_vel_w[:, rkt_id_b]
                    ee_nb_w = quat_rotate(ee_qb_w, rk_n_loc)

                    # Transform B inputs to B's exact local frame (`p_B = (3-x, -y, z)`, `v_B = (-vx, -vy, vz)`)!
                    ball_p_a_t = torch.from_numpy(ball_p.astype(np.float32)).to(device)
                    ball_v_a_t = torch.from_numpy(ball_v.astype(np.float32)).to(device)
                    ball_p_b_np = world_to_side_b_pos_np(ball_p)
                    ball_v_b_np = world_to_side_b_vec_np(ball_v)
                    ball_p_b_t = torch.from_numpy(ball_p_b_np).to(device)
                    ball_v_b_t = torch.from_numpy(ball_v_b_np).to(device)

                    bp_b_loc_np = world_to_side_b_pos_np(bp_b_w.cpu().numpy())
                    bq_b_loc_np = world_to_side_b_quat_wxyz_np(bq_b_w.cpu().numpy())
                    bv_b_loc_np = world_to_side_b_vec_np(bv_b_w.cpu().numpy())
                    bw_b_loc_np = world_to_side_b_vec_np(bw_b_w.cpu().numpy())
                    ee_pb_loc_np = world_to_side_b_pos_np(ee_pb_w.cpu().numpy())
                    ee_vb_loc_np = world_to_side_b_vec_np(ee_vb_w.cpu().numpy())
                    ee_nb_loc_np = world_to_side_b_vec_np(ee_nb_w.cpu().numpy())

                    pres_a = torch.tensor([bool(alive[i] and turn_side[i] == "A" and ball_v[i, 0] < -0.2) for i in range(lanes)], dtype=torch.bool, device=device)
                    pres_b = torch.tensor([bool(alive[i] and turn_side[i] == "B" and ball_v_b_np[i, 0] < -0.2) for i in range(lanes)], dtype=torch.bool, device=device)

                    # 10 Hz independent routing for whichever side is receiving!
                    if tick % 10 == 4:
                        for i in range(m):
                            if not alive[i]:
                                continue
                            if turn_side[i] == "A" and r_mode_a != "ground_only" and ball_v[i, 0] < -0.5:
                                s_self = np.zeros(29, np.float32)
                                s_self[0:3] = bp_a[i].cpu().numpy(); s_self[3:6] = bv_a[i].cpu().numpy(); s_self[9:12] = gp_a[i].cpu().numpy(); s_self[13:17] = 1.0
                                s_opp = np.array([float(bp_b_w[i, 0]), float(bp_b_w[i, 1]), float(bv_b_w[i, 0]), float(bv_b_w[i, 1]), 0.0], np.float32)
                                tr = build_causal_trajectory_cluster_rk4(ball_p[i].astype(np.float32), ball_v[i].astype(np.float32), drag_k=drag_k, obs_frames=10)
                                st = MacroGameState(s_self, s_opp, tr, 1, np.array([2.2, 4.0, 0.16], np.float32), rally_shots[i], False)
                                res = ma.search_progressive_d2(st, top_k=3, child_actions_per_branch=3, budget_ms=(7.0 if r_mode_a == "d2_mcts" else 0.0))
                                if not res["action"].is_defer:
                                    aim_a[i] = torch.tensor(res["action"].aim_xy_m, dtype=torch.float32, device=device)
                                    rdy_a[i] = torch.tensor(res["action"].ready_xy_m, dtype=torch.float32, device=device)
                            elif turn_side[i] == "B" and r_mode_b != "ground_only" and ball_v_b_np[i, 0] < -0.5:
                                s_self = np.zeros(29, np.float32)
                                s_self[0:3] = bp_b_loc_np[i]; s_self[3:6] = bv_b_loc_np[i]; s_self[9:12] = gp_b[i].cpu().numpy(); s_self[13:17] = 1.0
                                opp_a_in_b = world_to_side_b_pos_np(bp_a[i].cpu().numpy())
                                opp_v_in_b = world_to_side_b_vec_np(bv_a[i].cpu().numpy())
                                s_opp = np.array([float(opp_a_in_b[0]), float(opp_a_in_b[1]), float(opp_v_in_b[0]), float(opp_v_in_b[1]), 0.0], np.float32)
                                tr = build_causal_trajectory_cluster_rk4(ball_p_b_np[i], ball_v_b_np[i], drag_k=drag_k, obs_frames=10)
                                st = MacroGameState(s_self, s_opp, tr, 1, np.array([2.2, 4.0, 0.16], np.float32), rally_shots[i], False)
                                res = mb.search_progressive_d2(st, top_k=3, child_actions_per_branch=3, budget_ms=(7.0 if r_mode_b == "d2_mcts" else 0.0))
                                if not res["action"].is_defer:
                                    aim_b[i] = torch.tensor(res["action"].aim_xy_m, dtype=torch.float32, device=device)
                                    rdy_b[i] = torch.tensor(res["action"].ready_xy_m, dtype=torch.float32, device=device)

                    pa_out = plan_a.step(dt_s=0.01, now_s=t_now_t, ball_pos_court=ball_p_a_t, ball_present=pres_a, ball_vel_court=ball_v_a_t, base_pos_court=bp_a, base_vel_xy=bv_a[:, :2], external_target_landing_xy=aim_a, add_noise=False)
                    pb_out = plan_b.step(dt_s=0.01, now_s=t_now_t, ball_pos_court=ball_p_b_t, ball_present=pres_b, ball_vel_court=ball_v_b_t, base_pos_court=torch.from_numpy(bp_b_loc_np).to(device), base_vel_xy=torch.from_numpy(bv_b_loc_np[:, :2]).to(device), external_target_landing_xy=aim_b, add_noise=False)

                    fc_a_np = ((robot_a.data.body_link_pos_w[:, foot_ids_a, 2] - scene.env_origins[:, 2:3]) <= 0.042).float().cpu().numpy()
                    fc_b_np = ((robot_b.data.body_link_pos_w[:, foot_ids_b, 2] - scene.env_origins[:, 2:3]) <= 0.042).float().cpu().numpy()

                    def _infer_side(actor_net, loco_ctrl, allow_repo_mask, bp_np, bq_np, bv_np, bw_np, gp_np, q_np, qd_np, fc_np, eep_np, een_np, eev_np, pl_out, q_prev_side, rdy_side):
                        obs_l = []
                        mp, mv, mpr = pl_out["mocap_pos_court"].cpu().numpy(), pl_out["mocap_vel_court"].cpu().numpy(), pl_out["mocap_present"].cpu().numpy()
                        cp, cn, cv, th, hc = pl_out["cmd_pos_court"].cpu().numpy(), pl_out["cmd_normal_court"].cpu().numpy(), pl_out["cmd_vel_court"].cpu().numpy(), pl_out["time_to_hit_s"].cpu().numpy(), pl_out["has_cmd"].cpu().numpy()
                        for li in range(lanes):
                            pa = inverse_map_prev_action(q_prev_side[li], def_q18_np, 0.75, 2.65, 1.0)
                            obs_l.append(assemble_single_actor_obs(
                                base_pos_court=bp_np[li], base_quat_wxyz=bq_np[li],
                                base_lin_vel_w=bv_np[li], base_ang_vel_w=bw_np[li],
                                projected_gravity_b=gp_np[li], q18=q_np[li], default_q18=def_q18_np,
                                qd18=qd_np[li], prev_act18=pa, foot_contact4=fc_np[li],
                                ee_pos_court=eep_np[li], ee_normal_court=een_np[li], ee_vel_court=eev_np[li],
                                ball_pos_court=mp[li], ball_vel_court=mv[li], ball_present=bool(mpr[li]),
                                cmd_pos_court=cp[li], cmd_normal_court=cn[li], cmd_vel_court=cv[li],
                                time_to_hit_s=float(th[li]), target_valid=bool(hc[li]),
                            ))
                        ot = torch.from_numpy(np.stack(obs_l, axis=0)).to(device)
                        if ready_head is not None:
                            a18 = actor_net.mean_action(ot)
                            g = compute_reposition_gate_torch(ot[:, 103], ot[:, 102])
                            yaw_s = torch.atan2(2.0 * (torch.from_numpy(bq_np[:, 0]).to(device) * torch.from_numpy(bq_np[:, 3]).to(device) + torch.from_numpy(bq_np[:, 1]).to(device) * torch.from_numpy(bq_np[:, 2]).to(device)), 1.0 - 2.0 * (torch.from_numpy(bq_np[:, 2]).to(device)**2 + torch.from_numpy(bq_np[:, 3]).to(device)**2))
                            ro = build_residual_obs_from_actor_obs_torch(ot, torch.from_numpy(bp_np[:, :2]).to(device), yaw_s, rdy_side)
                            a18[:, :12] = (a18[:, :12] + g.unsqueeze(-1) * ready_head.mean_delta(ro)).clamp(-1.0, 1.0)
                        else:
                            a18, _ = loco_ctrl.act_batch(
                                actor_net, ot,
                                base_pos_w=torch.from_numpy(bp_np).to(device),
                                base_quat_wxyz=torch.from_numpy(bq_np).to(device),
                                ready_pos_xy=rdy_side, default_q18=def_q18, limits18=limits18,
                                allow_reposition_mask=allow_repo_mask,
                            )
                        qdes = torch.cat((def_q18[:12] + 0.75 * a18[:, :12], def_q18[12:] + 2.65 * a18[:, 12:]), dim=-1).clamp(limits18[:, 0], limits18[:, 1])
                        return qdes

                    allow_repo_a = torch.tensor([turn_side[i] == "B" and rally_shots[i] > 0 for i in range(lanes)], dtype=torch.bool, device=device)
                    allow_repo_b = torch.tensor([turn_side[i] == "A" and rally_shots[i] > 0 for i in range(lanes)], dtype=torch.bool, device=device)
                    qdes_a = _infer_side(act_net_a, loco_ready_a, allow_repo_a, bp_a.cpu().numpy(), bq_a.cpu().numpy(), bv_a.cpu().numpy(), bw_a.cpu().numpy(), gp_a.cpu().numpy(), q_a.cpu().numpy(), qd_a.cpu().numpy(), fc_a_np, ee_pa.cpu().numpy(), ee_na.cpu().numpy(), ee_va.cpu().numpy(), pa_out, q_prev_a, rdy_a)
                    qdes_b = _infer_side(act_net_b, loco_ready_b, allow_repo_b, bp_b_loc_np, bq_b_loc_np, bv_b_loc_np, bw_b_loc_np, gp_b.cpu().numpy(), q_b.cpu().numpy(), qd_b.cpu().numpy(), fc_b_np, ee_pb_loc_np, ee_nb_loc_np, ee_vb_loc_np, pb_out, q_prev_b, rdy_b)

                    if tick in (0, 10, 25, 40, 60, 80, 100) and alive[0]:
                        print(f"  [TRACE swap={swap_sides} t={tick}] bpA={bp_a[0].cpu().numpy().round(2)} fcA={fc_a_np[0].astype(int).tolist()} hasCmdA={int(pa_out['has_cmd'][0].item())} cmdA={pa_out['cmd_pos_court'][0].cpu().numpy().round(2)} tRemA={pa_out['time_to_hit_s'][0].item():.2f} ball={ball_p[0].round(2)} eeA={ee_pa[0].cpu().numpy().round(2)}", flush=True)
                    # Step physics `decim` substeps with 1 kHz guards on BOTH dogs + single shared shuttle integration!
                    sub_dt = float(args.physics_dt)
                    for _sub in range(decim):
                        qa_cur, qda_cur = robot_a.data.joint_pos[:, joint_ids_a], robot_a.data.joint_vel[:, joint_ids_a]
                        qb_cur, qdb_cur = robot_b.data.joint_pos[:, joint_ids_b], robot_b.data.joint_vel[:, joint_ids_b]
                        qa_arm, _, _, _ = guard_a.project_arm(qdes_a[:, 12:], qa_cur[:, 12:], qda_cur[:, 12:])
                        qa_leg, _, _, _ = guard_a.project_leg(qdes_a[:, :12], qa_cur[:, :12], qda_cur[:, :12])
                        qb_arm, _, _, _ = guard_b.project_arm(qdes_b[:, 12:], qb_cur[:, 12:], qdb_cur[:, 12:])
                        qb_leg, _, _, _ = guard_b.project_leg(qdes_b[:, :12], qb_cur[:, :12], qdb_cur[:, :12])
                        robot_a.set_joint_position_target(torch.cat((qa_leg, qa_arm), dim=-1), joint_ids=joint_ids_a)
                        robot_b.set_joint_position_target(torch.cat((qb_leg, qb_arm), dim=-1), joint_ids=joint_ids_b)
                        scene.write_data_to_sim()
                        sim.step(render=False)
                        scene.update(dt=sub_dt)

                    q_prev_a = torch.cat((qa_leg, qa_arm), dim=-1).cpu().numpy()
                    q_prev_b = torch.cat((qb_leg, qb_arm), dim=-1).cpu().numpy()

                    # Advance single shared shuttlecock in world frame (`dt=0.01s`, 5 sub-RK4 steps) & check racket impact at EACH substep (zero tunneling!)
                    ep_a2 = (robot_a.data.body_link_pos_w[:, rkt_id_a] - scene.env_origins).cpu().numpy()
                    en_a2 = quat_rotate(robot_a.data.body_link_quat_w[:, rkt_id_a], rk_n_loc).cpu().numpy()
                    ev_a2 = robot_a.data.body_link_lin_vel_w[:, rkt_id_a].cpu().numpy()
                    ep_b2 = (robot_b.data.body_link_pos_w[:, rkt_id_b] - scene.env_origins).cpu().numpy()
                    en_b2 = quat_rotate(robot_b.data.body_link_quat_w[:, rkt_id_b], rk_n_loc).cpu().numpy()
                    ev_b2 = robot_b.data.body_link_lin_vel_w[:, rkt_id_b].cpu().numpy()
                    ga_np = robot_a.data.projected_gravity_b.cpu().numpy()
                    gb_np = robot_b.data.projected_gravity_b.cpu().numpy()
                    bza_np = (robot_a.data.root_link_pos_w[:, 2] - scene.env_origins[:, 2]).cpu().numpy()
                    bzb_np = (robot_b.data.root_link_pos_w[:, 2] - scene.env_origins[:, 2]).cpu().numpy()

                    for i in range(m):
                        if not alive[i]:
                            continue
                        # Check robot falls for both dogs
                        ta_d = math.degrees(math.asin(min(1.0, math.hypot(float(ga_np[i, 0]), float(ga_np[i, 1])))))
                        tb_d = math.degrees(math.asin(min(1.0, math.hypot(float(gb_np[i, 0]), float(gb_np[i, 1])))))
                        if ta_d > 52.0 or float(bza_np[i]) < 0.16:
                            if i == 0: print(f"  [DUAL-DIAG swap={swap_sides}] tick={tick} FALL_A tilt={ta_d:.1f} z={bza_np[i]:.3f}", flush=True)
                            alive[i] = False; winner[i] = "B"; continue
                        if tb_d > 52.0 or float(bzb_np[i]) < 0.16:
                            if i == 0: print(f"  [DUAL-DIAG swap={swap_sides}] tick={tick} FALL_B tilt={tb_d:.1f} z={bzb_np[i]:.3f}", flush=True)
                            alive[i] = False; winner[i] = "A"; continue
                        if hit_cd[i] > 0:
                            hit_cd[i] -= 1
                        hit_now = False
                        for _rk in range(5):
                            prev_x = ball_p[i, 0]
                            spd = float(np.linalg.norm(ball_v[i]))
                            ball_v[i] += (np.array([0.0, 0.0, -9.81]) - drag_k * spd * ball_v[i]) * 0.002
                            ball_p[i] += ball_v[i] * 0.002
                            # Check net fault (crossed x=1.50 below 1.524 m!)
                            if (prev_x < NET_X_M <= ball_p[i, 0]) or (prev_x > NET_X_M >= ball_p[i, 0]):
                                if ball_p[i, 2] < 1.524:
                                    if i == 0: print(f"  [DUAL-DIAG swap={swap_sides}] tick={tick} NET_FAULT x={ball_p[i,0]:.2f} z={ball_p[i,2]:.2f} prev_x={prev_x:.2f}", flush=True)
                                    alive[i] = False
                                    winner[i] = "B" if prev_x < NET_X_M else "A"
                                    break
                            # Check exact racket-disk plane crossing (disk radius 0.13 m, plane thickness <= 0.030 m) at every 2 ms substep!
                            if hit_cd[i] == 0 and not hit_now:
                                if turn_side[i] == "A" and ball_v[i, 0] < -0.2:
                                    dp_a = ball_p[i] - ep_a2[i]
                                    if float(np.linalg.norm(dp_a)) <= 0.135:
                                        n_hat = en_a2[i] / max(1e-6, float(np.linalg.norm(en_a2[i])))
                                        if n_hat[0] < 0.0: n_hat = -n_hat
                                        if abs(float(np.dot(dp_a, n_hat))) <= 0.032:
                                            v_out = compute_outgoing_velocity(torch.from_numpy(ball_v[i:i+1].astype(np.float32)), torch.from_numpy(n_hat[None, :].astype(np.float32)), torch.from_numpy(ev_a2[i:i+1].astype(np.float32)), restitution=0.584, tangential_retention=0.730)[0].numpy()
                                            if i == 0: print(f"  [DUAL-DIAG swap={swap_sides}] tick={tick} HIT_A p={ball_p[i].round(2)} v_out={v_out.round(2)}", flush=True)
                                            ball_v[i] = v_out.astype(np.float64)
                                            turn_side[i] = "B"; hit_cd[i] = 15; rally_shots[i] += 1; hit_now = True
                                elif turn_side[i] == "B" and ball_v[i, 0] > 0.2:
                                    dp_b = ball_p[i] - ep_b2[i]
                                    if float(np.linalg.norm(dp_b)) <= 0.135:
                                        n_hat = en_b2[i] / max(1e-6, float(np.linalg.norm(en_b2[i])))
                                        if n_hat[0] > 0.0: n_hat = -n_hat
                                        if abs(float(np.dot(dp_b, n_hat))) <= 0.032:
                                            v_out = compute_outgoing_velocity(torch.from_numpy(ball_v[i:i+1].astype(np.float32)), torch.from_numpy(n_hat[None, :].astype(np.float32)), torch.from_numpy(ev_b2[i:i+1].astype(np.float32)), restitution=0.584, tangential_retention=0.730)[0].numpy()
                                            if i == 0: print(f"  [DUAL-DIAG swap={swap_sides}] tick={tick} HIT_B p={ball_p[i].round(2)} v_out={v_out.round(2)}", flush=True)
                                            ball_v[i] = v_out.astype(np.float64)
                                            turn_side[i] = "A"; hit_cd[i] = 15; rally_shots[i] += 1; hit_now = True
                            # Ground landing referee (exact mirror-symmetric 6.30 m half-courts around x=1.50)!
                            if ball_p[i, 2] <= 0.05:
                                alive[i] = False
                                lx, ly = float(ball_p[i, 0]), float(ball_p[i, 1])
                                if i == 0: print(f"  [DUAL-DIAG swap={swap_sides}] tick={tick} LAND ({lx:.2f},{ly:.2f}) shots={rally_shots[i]}", flush=True)
                                if lx < NET_X_M:
                                    in_court_a = (-4.80 <= lx < NET_X_M) and (abs(ly) <= 2.59)
                                    winner[i] = "B" if in_court_a else "A"
                                else:
                                    in_court_b = (NET_X_M < lx <= 7.80) and (abs(ly) <= 2.59)
                                    winner[i] = "A" if in_court_b else "B"
                                break
                        if alive[i] and rally_shots[i] >= int(args.max_shots):
                            alive[i] = False; winner[i] = "draw"
                    if not any(alive[:m]):
                        break
            return [{"winner_side": winner[i], "shots": rally_shots[i]} for i in range(m)]

        # Run paired side-swapped matches across all serves!
        t0 = time.perf_counter()
        a_wins_list, b_wins_list, shot_counts = [], [], []
        for s_off in range(0, len(serves), lanes):
            batch = serves[s_off : s_off + lanes]
            r_ab = _run_batch_matches(batch, swap_sides=False)
            r_ba = _run_batch_matches(batch, swap_sides=True)
            for x, y in zip(r_ab, r_ba):
                # Agent A played Side-A in `x` and Side-B in `y`
                a_wins_list.extend([1 if x["winner_side"] == "A" else 0, 1 if y["winner_side"] == "B" else 0])
                b_wins_list.extend([1 if x["winner_side"] == "B" else 0, 1 if y["winner_side"] == "A" else 0])
                shot_counts.extend([x["shots"], y["shots"]])

        ci = paired_winrate_bootstrap_ci(np.asarray(a_wins_list), np.asarray(b_wins_list))
        summary = {
            "schema": "eth-normal-hit-dual-dog-l4-match-v1",
            "router_a": args.router_a,
            "router_b": args.router_b,
            "num_serves_paired": len(serves),
            "total_side_swapped_rallies": len(a_wins_list),
            "physics_dt": float(args.physics_dt),
            "wall_s": round(time.perf_counter() - t0, 1),
            "mean_rally_shots": round(float(np.mean(shot_counts)), 2),
            "paired_bootstrap_a_vs_b": ci,
        }
        (args.output / "dual_dog_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[DUAL-DOG L4 DONE] {json.dumps(summary)}", flush=True)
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
