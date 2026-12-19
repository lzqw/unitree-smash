#!/usr/bin/env python3
"""Capture top multi-shot Dual-Dog L4 rallies (50 Hz exact PhysX trajectories) for 3D RTX video showcase.

Runs 16 parallel Dual-Dog courts (`RobotA` vs `RobotB`, both calibrated 21.470 kg Go2+PiPER+AXFORCE80
running `R8-v7/best_s3.pt` + `LocoReadyPosController` + `az_dyna_physx_d2_champion.pt` D2 MCTS)
under real feathered shuttlecock aerodynamics (`L = 4.1 m`), and exports the top 3 longest, cleanest,
zero-fall back-and-forth rallies for photorealistic 1080p Isaac Sim RTX replay!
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
    world_to_side_b_pos_np,
    world_to_side_b_quat_wxyz_np,
    world_to_side_b_vec_np,
)


def _solve_serve_vel(p0: np.ndarray, tgt: np.ndarray, tf: float, drag_k: float) -> np.ndarray:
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
    ap.add_argument("--normal-ckpt", type=Path, default=Path("/home/autodrive/LZQW/experiments/eth_normal_hit/runs/next_l41/R8/r8_leg_only_v7/best_s3.pt"))
    ap.add_argument("--normal-cfg", type=Path, default=Path("/home/autodrive/LZQW/experiments/eth_normal_hit/runs/next_l41/R8/r8_leg_only_v7/resolved_config.json"))
    ap.add_argument("--az-ckpt", type=Path, default=Path("/home/autodrive/LZQW/experiments/eth_normal_hit/runs/next_l41/P05/dyna_physx_d2/az_dyna_physx_d2_champion.pt"))
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--max-shots", type=int, default=12)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--output", type=Path, default=Path("/home/autodrive/LZQW/experiments/eth_normal_hit/runs/next_l41/videos"))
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
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab.utils import configclass

        from eth_normal_hit.config import EthNormalHitConfig, resolve_robot_usd_path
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
        from eth_normal_hit.eth_normal_hit_env import quat_rotate
        from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, NUM_COSTS, AsymmetricEthAgent
        from eth_normal_hit.next_l41.fast_mcts import FastEmbodiedStochasticMCTS
        from eth_normal_hit.next_l41.gpu_guards import DualGuardModule
        from eth_normal_hit.next_l41.ready_pos_residual import LocoReadyPosController
        from eth_normal_hit.next_l41.real_jump_adapter import ensure_allowed_jump_paths
        from eth_normal_hit.shuttle_perception import compute_outgoing_velocity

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
        sub_dt = 0.001
        decim = 10

        sim = SimulationContext(SimulationCfg(dt=sub_dt, render_interval=decim, device="cuda:0"))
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
        robot_cfg_b.init_state.rot = (0.0, 0.0, 0.0, 1.0)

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
        scene = InteractiveScene(DualDogSceneCfg(num_envs=lanes, env_spacing=12.0, replicate_physics=True))
        scene.filter_collisions(global_prim_paths=["/World/Ground"])
        robot_a = scene["robot_a"]
        robot_b = scene["robot_b"]
        sim.reset()
        scene.reset()

        leg_names = [
            "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
            "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
            "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
        ]
        arm_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        joint_ids_a = robot_a.find_joints(leg_names + arm_names, preserve_order=True)[0]
        joint_ids_b = robot_b.find_joints(leg_names + arm_names, preserve_order=True)[0]
        rkt_id_a = robot_a.find_bodies(["Racket"])[0][0]
        rkt_id_b = robot_b.find_bodies(["Racket"])[0][0]
        foot_ids_a = robot_a.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)[0]
        foot_ids_b = robot_b.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)[0]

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

        ag = AsymmetricEthAgent(
            actor_obs_dim=ACTOR_OBS_DIM, critic_obs_dim=CRITIC_OBS_DIM, act_dim=ACT_DIM, num_costs=NUM_COSTS,
            actor_hidden_dims=nh_cfg.np3o.actor_hidden_dims, critic_hidden_dims=nh_cfg.np3o.critic_hidden_dims,
            activation=nh_cfg.np3o.activation, use_layer_norm=nh_cfg.np3o.use_layer_norm,
            decoupled_leg_arm_heads=nh_cfg.np3o.decoupled_leg_arm_heads,
            use_tanh_action_bound=nh_cfg.robot.use_tanh_action_bound,
            state_dependent_std=nh_cfg.np3o.state_dependent_std,
        ).to(device)
        ck = torch.load(args.normal_ckpt, map_location=device, weights_only=False)
        ag.actor.load_state_dict(ck["actor_state_dict"], strict=True)
        ag.actor.eval()
        def_q18 = torch.as_tensor(ck["default_q18"], dtype=torch.float32, device=device)
        def_q18_np = def_q18.cpu().numpy()

        loco_ready_a = LocoReadyPosController(lanes, device, post_hit_start_s=-0.22)
        loco_ready_b = LocoReadyPosController(lanes, device, post_hit_start_s=-0.22)
        limits18 = robot_a.data.joint_pos_limits[0, joint_ids_a]
        q_min_l = torch.maximum(limits18[:12, 0], def_q18[:12] - 0.75)
        q_max_l = torch.minimum(limits18[:12, 1], def_q18[:12] + 0.75)
        q_min_a = torch.maximum(limits18[12:, 0], def_q18[12:] - 2.65)
        q_max_a = torch.minimum(limits18[12:, 1], def_q18[12:] + 2.65)
        guard_a = DualGuardModule(q_min_l, q_max_l, q_min_a, q_max_a, device=device, arm_plan_a=8.0, leg_plan_a=39.5, leg_dv_rad_s=(2.2,)*8 + (4.2,)*4)
        guard_b = DualGuardModule(q_min_l, q_max_l, q_min_a, q_max_a, device=device, arm_plan_a=8.0, leg_plan_a=39.5, leg_dv_rad_s=(2.2,)*8 + (4.2,)*4)

        az_cfg = ESMSGConfig(shuttle_physics_mode="eth_real")
        cat = ActionCatalog(az_cfg)
        net = DualTowerAlphaZeroNet(); net.eval()
        ood = GMMInitiationOODBarrier(); mp = TransitionPhysicalChanceModel(); pn = NaturalTransitionPrior()
        topp = OpponentReachabilityModel(az_cfg)
        if args.az_ckpt.is_file():
            d_az = torch.load(args.az_ckpt, map_location="cpu", weights_only=False)
            if "net" in d_az: net.load_state_dict(d_az["net"])
            if "m_phys" in d_az: mp.load_state_dict(d_az["m_phys"]); mp.is_calibrated = True
            if "p_nat" in d_az: pn.load_state_dict(d_az["p_nat"]); pn.is_trained = True
        mcts_a = FastEmbodiedStochasticMCTS(cat, az_cfg, net, ood, mp, pn, topp)
        mcts_b = FastEmbodiedStochasticMCTS(cat, az_cfg, net, ood, mp, pn, topp)

        rng = np.random.default_rng(args.seed)
        ball_p = np.zeros((lanes, 3), dtype=np.float64)
        ball_v = np.zeros((lanes, 3), dtype=np.float64)
        turn_side = ["A"] * lanes
        for i in range(lanes):
            p0 = np.array([3.15, rng.uniform(-0.45, 0.45), 1.35], dtype=np.float64)
            tgt = np.array([rng.uniform(0.30, 0.72), rng.uniform(-0.60, 0.60), rng.uniform(0.98, 1.16)], dtype=np.float64)
            tf = float(rng.uniform(1.02, 1.14))
            v0 = _solve_serve_vel(p0, tgt, tf, drag_k)
            if i % 2 == 1:
                p0 = world_to_side_b_pos_np(p0).astype(np.float64)
                v0 = world_to_side_b_vec_np(v0).astype(np.float64)
                turn_side[i] = "B"
            ball_p[i] = p0
            ball_v[i] = v0

        with torch.inference_mode():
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
            scene.write_data_to_sim(); sim.step(render=False); scene.update(dt=sub_dt)

            plan_a = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.08, device=str(device))
            plan_b = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.08, device=str(device))
            plan_a.reset(); plan_b.reset()
            loco_ready_a.reset(); loco_ready_b.reset()

            alive = [True] * lanes
            end_reason = ["max_ticks"] * lanes
            winner = ["draw"] * lanes
            fell_any = [False] * lanes
            rally_shots = [0] * lanes
            hit_cd = [0] * lanes
            aim_a = torch.tensor([[3.35, 0.0]] * lanes, dtype=torch.float32, device=device)
            aim_b = torch.tensor([[3.35, 0.0]] * lanes, dtype=torch.float32, device=device)
            rdy_a = torch.tensor([[0.42, 0.0]] * lanes, dtype=torch.float32, device=device)
            rdy_b = torch.tensor([[0.42, 0.0]] * lanes, dtype=torch.float32, device=device)
            q_prev_a = np.tile(def_q18_np, (lanes, 1))
            q_prev_b = np.tile(def_q18_np, (lanes, 1))
            rk_n_loc = torch.tensor([[1.0, 0.0, 0.0]], device=device).expand(lanes, 3)

            # Per-lane 50 Hz trajectory buffers (including all 28 body link world poses for exact pure-USD RTX replay!)
            body_names_a = list(robot_a.body_names)
            traj_buf: list[dict[str, list]] = [
                {"t": [], "ra_root": [], "ra_q": [], "rb_root": [], "rb_q": [],
                 "ra_bpos": [], "ra_bquat": [], "rb_bpos": [], "rb_bquat": [],
                 "ball_p": [], "ball_v": [],
                 "shots": [], "turn": [], "aim_a": [], "aim_b": [], "rdy_a": [], "rdy_b": [], "hit_events": []}
                for _ in range(lanes)
            ]
            # Extra post-rally frames (0.6 s = 30 frames at 50 Hz) so ending doesn't cut abruptly
            post_frames_left = [30] * lanes

            t0_wall = time.perf_counter()
            max_ticks = int(args.max_shots * 140)
            for tick in range(max_ticks):
                t_now_s = tick * 0.01
                t_now_t = torch.full((lanes,), t_now_s, device=device)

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
                gp_b = robot_b.data.projected_gravity_b
                q_b = robot_b.data.joint_pos[:, joint_ids_b]
                qd_b = robot_b.data.joint_vel[:, joint_ids_b]
                ee_pb_w = robot_b.data.body_link_pos_w[:, rkt_id_b] - scene.env_origins
                ee_qb_w = robot_b.data.body_link_quat_w[:, rkt_id_b]
                ee_vb_w = robot_b.data.body_link_lin_vel_w[:, rkt_id_b]
                ee_nb_w = quat_rotate(ee_qb_w, rk_n_loc)

                # Record 50 Hz frame!
                if tick % 2 == 0:
                    ra_r_np = torch.cat((bp_a, bq_a), dim=-1).cpu().numpy().astype(np.float32)
                    rb_r_np = torch.cat((bp_b_w, bq_b_w), dim=-1).cpu().numpy().astype(np.float32)
                    ra_q_np = robot_a.data.joint_pos.cpu().numpy().astype(np.float32)
                    rb_q_np = robot_b.data.joint_pos.cpu().numpy().astype(np.float32)
                    ra_bp_np = (robot_a.data.body_link_pos_w - scene.env_origins[:, None, :]).cpu().numpy().astype(np.float32)
                    ra_bq_np = robot_a.data.body_link_quat_w.cpu().numpy().astype(np.float32)
                    rb_bp_np = (robot_b.data.body_link_pos_w - scene.env_origins[:, None, :]).cpu().numpy().astype(np.float32)
                    rb_bq_np = robot_b.data.body_link_quat_w.cpu().numpy().astype(np.float32)
                    aa_np = aim_a.cpu().numpy().astype(np.float32)
                    ab_np = aim_b.cpu().numpy().astype(np.float32)
                    ra_xy_np = rdy_a.cpu().numpy().astype(np.float32)
                    rb_xy_np = rdy_b.cpu().numpy().astype(np.float32)
                    for i in range(lanes):
                        if alive[i] or post_frames_left[i] > 0:
                            tb = traj_buf[i]
                            tb["t"].append(t_now_s)
                            tb["ra_root"].append(ra_r_np[i])
                            tb["ra_q"].append(ra_q_np[i])
                            tb["rb_root"].append(rb_r_np[i])
                            tb["rb_q"].append(rb_q_np[i])
                            tb["ra_bpos"].append(ra_bp_np[i])
                            tb["ra_bquat"].append(ra_bq_np[i])
                            tb["rb_bpos"].append(rb_bp_np[i])
                            tb["rb_bquat"].append(rb_bq_np[i])
                            tb["ball_p"].append(ball_p[i].astype(np.float32).copy())
                            tb["ball_v"].append(ball_v[i].astype(np.float32).copy())
                            tb["shots"].append(rally_shots[i])
                            tb["turn"].append(0 if turn_side[i] == "A" else 1)
                            tb["aim_a"].append(aa_np[i].copy())
                            tb["aim_b"].append(ab_np[i].copy())
                            tb["rdy_a"].append(ra_xy_np[i].copy())
                            tb["rdy_b"].append(rb_xy_np[i].copy())
                            if not alive[i]:
                                post_frames_left[i] -= 1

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

                # 10 Hz D2 MCTS routing on BOTH dogs (showcase live tactical aiming + repositioning!)
                if tick % 10 == 4:
                    for i in range(lanes):
                        if not alive[i]:
                            continue
                        if turn_side[i] == "A" and ball_v[i, 0] < -0.5:
                            s_self = np.zeros(29, np.float32)
                            s_self[0:3] = bp_a[i].cpu().numpy(); s_self[3:6] = bv_a[i].cpu().numpy(); s_self[9:12] = gp_a[i].cpu().numpy(); s_self[13:17] = 1.0
                            s_opp = np.array([float(bp_b_w[i, 0]), float(bp_b_w[i, 1]), float(bv_b_w[i, 0]), float(bv_b_w[i, 1]), 0.0], np.float32)
                            tr = build_causal_trajectory_cluster_rk4(ball_p[i].astype(np.float32), ball_v[i].astype(np.float32), drag_k=drag_k, obs_frames=10)
                            st = MacroGameState(s_self, s_opp, tr, 1, np.array([2.2, 4.0, 0.16], np.float32), rally_shots[i], False)
                            res = mcts_a.search_progressive_d2(st, top_k=3, child_actions_per_branch=3, budget_ms=6.0)
                            if not res["action"].is_defer:
                                aim_a[i] = torch.tensor(res["action"].aim_xy_m, dtype=torch.float32, device=device)
                                rdy_a[i] = torch.tensor(res["action"].ready_xy_m, dtype=torch.float32, device=device)
                        elif turn_side[i] == "B" and ball_v_b_np[i, 0] < -0.5:
                            s_self = np.zeros(29, np.float32)
                            s_self[0:3] = bp_b_loc_np[i]; s_self[3:6] = bv_b_loc_np[i]; s_self[9:12] = gp_b[i].cpu().numpy(); s_self[13:17] = 1.0
                            opp_a_in_b = world_to_side_b_pos_np(bp_a[i].cpu().numpy())
                            opp_v_in_b = world_to_side_b_vec_np(bv_a[i].cpu().numpy())
                            s_opp = np.array([float(opp_a_in_b[0]), float(opp_a_in_b[1]), float(opp_v_in_b[0]), float(opp_v_in_b[1]), 0.0], np.float32)
                            tr = build_causal_trajectory_cluster_rk4(ball_p_b_np[i], ball_v_b_np[i], drag_k=drag_k, obs_frames=10)
                            st = MacroGameState(s_self, s_opp, tr, 1, np.array([2.2, 4.0, 0.16], np.float32), rally_shots[i], False)
                            res = mcts_b.search_progressive_d2(st, top_k=3, child_actions_per_branch=3, budget_ms=6.0)
                            if not res["action"].is_defer:
                                aim_b[i] = torch.tensor(res["action"].aim_xy_m, dtype=torch.float32, device=device)
                                rdy_b[i] = torch.tensor(res["action"].ready_xy_m, dtype=torch.float32, device=device)

                pa_out = plan_a.step(dt_s=0.01, now_s=t_now_t, ball_pos_court=ball_p_a_t, ball_present=pres_a, ball_vel_court=ball_v_a_t, base_pos_court=bp_a, base_vel_xy=bv_a[:, :2], external_target_landing_xy=aim_a, add_noise=False)
                pb_out = plan_b.step(dt_s=0.01, now_s=t_now_t, ball_pos_court=ball_p_b_t, ball_present=pres_b, ball_vel_court=ball_v_b_t, base_pos_court=torch.from_numpy(bp_b_loc_np).to(device), base_vel_xy=torch.from_numpy(bv_b_loc_np[:, :2]).to(device), external_target_landing_xy=aim_b, add_noise=False)

                fc_a_np = ((robot_a.data.body_link_pos_w[:, foot_ids_a, 2] - scene.env_origins[:, 2:3]) <= 0.042).float().cpu().numpy()
                fc_b_np = ((robot_b.data.body_link_pos_w[:, foot_ids_b, 2] - scene.env_origins[:, 2:3]) <= 0.042).float().cpu().numpy()

                def _infer(loco_ctrl, allow_repo, bp_np, bq_np, bv_np, bw_np, gp_np, q_np, qd_np, fc_np, eep_np, een_np, eev_np, pl_out, q_prev_s, rdy_s):
                    obs_l = []
                    mp_v, mv_v, mpr_v = pl_out["mocap_pos_court"].cpu().numpy(), pl_out["mocap_vel_court"].cpu().numpy(), pl_out["mocap_present"].cpu().numpy()
                    cp_v, cn_v, cv_v, th_v, hc_v = pl_out["cmd_pos_court"].cpu().numpy(), pl_out["cmd_normal_court"].cpu().numpy(), pl_out["cmd_vel_court"].cpu().numpy(), pl_out["time_to_hit_s"].cpu().numpy(), pl_out["has_cmd"].cpu().numpy()
                    for li in range(lanes):
                        pa = inverse_map_prev_action(q_prev_s[li], def_q18_np, 0.75, 2.65, 1.0)
                        obs_l.append(assemble_single_actor_obs(
                            base_pos_court=bp_np[li], base_quat_wxyz=bq_np[li],
                            base_lin_vel_w=bv_np[li], base_ang_vel_w=bw_np[li],
                            projected_gravity_b=gp_np[li], q18=q_np[li], default_q18=def_q18_np,
                            qd18=qd_np[li], prev_act18=pa, foot_contact4=fc_np[li],
                            ee_pos_court=eep_np[li], ee_normal_court=een_np[li], ee_vel_court=eev_np[li],
                            ball_pos_court=mp_v[li], ball_vel_court=mv_v[li], ball_present=bool(mpr_v[li]),
                            cmd_pos_court=cp_v[li], cmd_normal_court=cn_v[li], cmd_vel_court=cv_v[li],
                            time_to_hit_s=float(th_v[li]), target_valid=bool(hc_v[li]),
                        ))
                    ot = torch.from_numpy(np.stack(obs_l, axis=0)).to(device)
                    a18, _ = loco_ctrl.act_batch(
                        ag.actor, ot,
                        base_pos_w=torch.from_numpy(bp_np).to(device),
                        base_quat_wxyz=torch.from_numpy(bq_np).to(device),
                        ready_pos_xy=rdy_s, default_q18=def_q18, limits18=limits18,
                        allow_reposition_mask=allow_repo,
                    )
                    return torch.cat((def_q18[:12] + 0.75 * a18[:, :12], def_q18[12:] + 2.65 * a18[:, 12:]), dim=-1).clamp(limits18[:, 0], limits18[:, 1])

                allow_a = torch.tensor([turn_side[i] == "B" and rally_shots[i] > 0 for i in range(lanes)], dtype=torch.bool, device=device)
                allow_b = torch.tensor([turn_side[i] == "A" and rally_shots[i] > 0 for i in range(lanes)], dtype=torch.bool, device=device)
                qdes_a = _infer(loco_ready_a, allow_a, bp_a.cpu().numpy(), bq_a.cpu().numpy(), bv_a.cpu().numpy(), bw_a.cpu().numpy(), gp_a.cpu().numpy(), q_a.cpu().numpy(), qd_a.cpu().numpy(), fc_a_np, ee_pa.cpu().numpy(), ee_na.cpu().numpy(), ee_va.cpu().numpy(), pa_out, q_prev_a, rdy_a)
                qdes_b = _infer(loco_ready_b, allow_b, bp_b_loc_np, bq_b_loc_np, bv_b_loc_np, bw_b_loc_np, gp_b.cpu().numpy(), q_b.cpu().numpy(), qd_b.cpu().numpy(), fc_b_np, ee_pb_loc_np, ee_nb_loc_np, ee_vb_loc_np, pb_out, q_prev_b, rdy_b)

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

                for i in range(lanes):
                    if not alive[i]:
                        # Keep shuttle resting on ground during post-rally fade frames
                        if ball_p[i, 2] > 0.04:
                            ball_v[i] += np.array([0.0, 0.0, -9.81]) * 0.01
                            ball_p[i] += ball_v[i] * 0.01
                            if ball_p[i, 2] <= 0.04:
                                ball_p[i, 2] = 0.04; ball_v[i] *= 0.0
                        continue
                    ta_d = math.degrees(math.asin(min(1.0, math.hypot(float(ga_np[i, 0]), float(ga_np[i, 1])))))
                    tb_d = math.degrees(math.asin(min(1.0, math.hypot(float(gb_np[i, 0]), float(gb_np[i, 1])))))
                    if ta_d > 52.0 or float(bza_np[i]) < 0.16:
                        alive[i] = False; winner[i] = "B"; end_reason[i] = "fall_A"; fell_any[i] = True; continue
                    if tb_d > 52.0 or float(bzb_np[i]) < 0.16:
                        alive[i] = False; winner[i] = "A"; end_reason[i] = "fall_B"; fell_any[i] = True; continue
                    if hit_cd[i] > 0:
                        hit_cd[i] -= 1
                    hit_now = False
                    for _rk in range(5):
                        prev_x = ball_p[i, 0]
                        spd = float(np.linalg.norm(ball_v[i]))
                        ball_v[i] += (np.array([0.0, 0.0, -9.81]) - drag_k * spd * ball_v[i]) * 0.002
                        ball_p[i] += ball_v[i] * 0.002
                        if (prev_x < NET_X_M <= ball_p[i, 0]) or (prev_x > NET_X_M >= ball_p[i, 0]):
                            if ball_p[i, 2] < 1.524:
                                alive[i] = False
                                winner[i] = "B" if prev_x < NET_X_M else "A"
                                end_reason[i] = "net_fault_A" if prev_x < NET_X_M else "net_fault_B"
                                break
                        if hit_cd[i] == 0 and not hit_now:
                            if turn_side[i] == "A" and ball_v[i, 0] < -0.2:
                                dp_a = ball_p[i] - ep_a2[i]
                                if float(np.linalg.norm(dp_a)) <= 0.135:
                                    n_hat = en_a2[i] / max(1e-6, float(np.linalg.norm(en_a2[i])))
                                    if n_hat[0] < 0.0: n_hat = -n_hat
                                    if abs(float(np.dot(dp_a, n_hat))) <= 0.032:
                                        v_out = compute_outgoing_velocity(torch.from_numpy(ball_v[i:i+1].astype(np.float32)), torch.from_numpy(n_hat[None, :].astype(np.float32)), torch.from_numpy(ev_a2[i:i+1].astype(np.float32)), restitution=0.584, tangential_retention=0.730)[0].numpy()
                                        ball_v[i] = v_out.astype(np.float64)
                                        turn_side[i] = "B"; hit_cd[i] = 15; rally_shots[i] += 1; hit_now = True
                                        traj_buf[i]["hit_events"].append({"t": round(t_now_s, 3), "hitter": "A", "shot": rally_shots[i], "pos": [round(float(x), 3) for x in ball_p[i]], "speed": round(float(np.linalg.norm(v_out)), 2)})
                            elif turn_side[i] == "B" and ball_v[i, 0] > 0.2:
                                dp_b = ball_p[i] - ep_b2[i]
                                if float(np.linalg.norm(dp_b)) <= 0.135:
                                    n_hat = en_b2[i] / max(1e-6, float(np.linalg.norm(en_b2[i])))
                                    if n_hat[0] > 0.0: n_hat = -n_hat
                                    if abs(float(np.dot(dp_b, n_hat))) <= 0.032:
                                        v_out = compute_outgoing_velocity(torch.from_numpy(ball_v[i:i+1].astype(np.float32)), torch.from_numpy(n_hat[None, :].astype(np.float32)), torch.from_numpy(ev_b2[i:i+1].astype(np.float32)), restitution=0.584, tangential_retention=0.730)[0].numpy()
                                        ball_v[i] = v_out.astype(np.float64)
                                        turn_side[i] = "A"; hit_cd[i] = 15; rally_shots[i] += 1; hit_now = True
                                        traj_buf[i]["hit_events"].append({"t": round(t_now_s, 3), "hitter": "B", "shot": rally_shots[i], "pos": [round(float(x), 3) for x in ball_p[i]], "speed": round(float(np.linalg.norm(v_out)), 2)})
                        if ball_p[i, 2] <= 0.04:
                            alive[i] = False
                            ball_p[i, 2] = 0.04; ball_v[i] *= 0.0
                            lx, ly = float(ball_p[i, 0]), float(ball_p[i, 1])
                            if lx < NET_X_M:
                                in_a = (-4.80 <= lx < NET_X_M) and (abs(ly) <= 2.59)
                                winner[i] = "B" if in_a else "A"
                                end_reason[i] = "winner_B_in_court" if in_a else "out_by_B"
                            else:
                                in_b = (NET_X_M < lx <= 7.80) and (abs(ly) <= 2.59)
                                winner[i] = "A" if in_b else "B"
                                end_reason[i] = "winner_A_in_court" if in_b else "out_by_A"
                            break
                    if alive[i] and rally_shots[i] >= int(args.max_shots):
                        alive[i] = False; winner[i] = "draw"; end_reason[i] = "max_shots_reached"

                if not any(alive) and all(pf <= 0 for pf in post_frames_left):
                    break

        # Rank rallies: prefer zero-fall, highest shot count, and clean court winner!
        ranked = sorted(
            range(lanes),
            key=lambda i: (0 if fell_any[i] else 1, rally_shots[i], 1 if "in_court" in end_reason[i] else 0, len(traj_buf[i]["t"])),
            reverse=True,
        )
        chosen = ranked[: int(args.top_k)]
        manifest = {"wall_s": round(time.perf_counter() - t0_wall, 1), "checkpoint": str(args.normal_ckpt), "az_ckpt": str(args.az_ckpt), "body_names": body_names_a, "all_lanes_shots": rally_shots, "chosen_rallies": []}
        for r_idx, li in enumerate(chosen, start=1):
            tb = traj_buf[li]
            npz_path = args.output / f"rally_{r_idx:02d}_lane{li:02d}_{rally_shots[li]}shots.npz"
            np.savez_compressed(
                npz_path,
                t=np.asarray(tb["t"], dtype=np.float32),
                ra_root=np.asarray(tb["ra_root"], dtype=np.float32),
                ra_q=np.asarray(tb["ra_q"], dtype=np.float32),
                rb_root=np.asarray(tb["rb_root"], dtype=np.float32),
                rb_q=np.asarray(tb["rb_q"], dtype=np.float32),
                ra_bpos=np.asarray(tb["ra_bpos"], dtype=np.float32),
                ra_bquat=np.asarray(tb["ra_bquat"], dtype=np.float32),
                rb_bpos=np.asarray(tb["rb_bpos"], dtype=np.float32),
                rb_bquat=np.asarray(tb["rb_bquat"], dtype=np.float32),
                ball_p=np.asarray(tb["ball_p"], dtype=np.float32),
                ball_v=np.asarray(tb["ball_v"], dtype=np.float32),
                shots=np.asarray(tb["shots"], dtype=np.int32),
                turn=np.asarray(tb["turn"], dtype=np.int32),
                aim_a=np.asarray(tb["aim_a"], dtype=np.float32),
                aim_b=np.asarray(tb["aim_b"], dtype=np.float32),
                rdy_a=np.asarray(tb["rdy_a"], dtype=np.float32),
                rdy_b=np.asarray(tb["rdy_b"], dtype=np.float32),
            )
            manifest["chosen_rallies"].append({
                "rally_idx": r_idx, "lane": li, "shots": rally_shots[li], "frames_50hz": len(tb["t"]),
                "duration_s": round(float(tb["t"][-1]) if tb["t"] else 0.0, 2),
                "winner": winner[li], "end_reason": end_reason[li], "fell_any": fell_any[li],
                "hit_events": tb["hit_events"], "npz": str(npz_path),
            })
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, indent=2), flush=True)
    except Exception:
        traceback.print_exc()
        os._exit(1)
    finally:
        verify_immutable_assets()
        os._exit(0)


if __name__ == "__main__":
    main()
