#!/usr/bin/env python3
"""Exact Deterministic Batch-0 Trajectory Capture of `final_dyna_v4_d2_vs_ground_only_128`.

Reproduces Batch 0 (`rally_id 1..16`, `seed=20261251`, `num_serves=64`,
`high_lob_serve_frac=0.30`, `Dyna-v4 D2 MCTS` vs `Ground-Only`) using the EXACT
frozen weights (`R8-v7 best_s3.pt`, `m_phys_calibrated_v4.pt`, `Step32B`), and
continues stepping the physics & robots for `1.20 s` (120 frames at 100 Hz) AFTER
the shuttle lands so the final clip cleanly shows the winning landing, the losing
robot missing/failing, and the rally conclusion.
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

NET_X_M = 1.50


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--normal-ckpt", type=Path, default=E_ROOT / "runs/next_l41/R8/r8_leg_only_v7/best_s3.pt")
    ap.add_argument("--normal-cfg", type=Path, default=E_ROOT / "runs/next_l41/R8/r8_leg_only_v7/resolved_config.json")
    ap.add_argument("--mphys-ckpt", type=Path, default=E_ROOT / "runs/phase2_depth_game/m_phys_calibrated_v4/m_phys_calibrated_v4.pt")
    ap.add_argument("--seed", type=int, default=20261251)
    ap.add_argument("--tail-ticks", type=int, default=120, help="Extra 100 Hz ticks after floor landing (1.20 s)")
    ap.add_argument("--output", type=Path, required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    from eth_normal_hit.next_l41.r8_train import verify_immutable_assets
    verify_immutable_assets()
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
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
        from eth_normal_hit.eth_normal_hit_env import quat_rotate
        from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, NUM_COSTS, AsymmetricEthAgent
        from eth_normal_hit.next_l41.dual_dog_transforms import (
            quat_rotate_inv_np,
            world_to_side_b_pos_np,
            world_to_side_b_quat_wxyz_np,
            world_to_side_b_vec_np,
        )
        from eth_normal_hit.next_l41.gpu_guards import ARM_KM_TUPLE, ARM_VBUS, LEG_KM, LEG_VBUS, DualGuardModule
        from eth_normal_hit.next_l41.ready_pos_residual import LocoReadyPosController
        from eth_normal_hit.next_l41.real_jump_adapter import VectorizedPDGainRampMixer, ensure_allowed_jump_paths
        from eth_normal_hit.phase2_depth_game.dual_dog_l4_arena import _solve_serve_vel
        from eth_normal_hit.phase2_depth_game.factorized_mphys import Depth2MCTSPlanner, FactorizedMPhys
        from eth_normal_hit.phase2_depth_game.standalone_794d_jump import StandaloneRealJumpSmash794D
        from eth_normal_hit.phase2_depth_game.tactical_depth_catalog import (
            READY_ANCHORS_M,
            SHUTTLE_DRAG_K,
            SHUTTLE_RESTITUTION,
            SHUTTLE_TANGENTIAL_RETENTION,
        )
        from eth_normal_hit.shuttle_perception import compute_outgoing_velocity

        ensure_allowed_jump_paths()
        torch.manual_seed(int(args.seed))
        np.random.seed(int(args.seed))
        device = torch.device("cuda:0")

        nh_cfg = EthNormalHitConfig.from_json(args.normal_cfg)
        nh_cfg.robot_usd_path = "measured_calibrated"
        os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(Path(nh_cfg.g07_execution_root).expanduser().resolve())
        from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset
        from quadsmash.tasks.stand.jump_env import JumpEnvCfg

        lanes = 8
        drag_k = float(SHUTTLE_DRAG_K)
        sim_cfg = SimulationCfg(dt=0.001, render_interval=10, device="cuda:0")
        sim = SimulationContext(sim_cfg)

        base_jcfg = JumpEnvCfg()
        base_jcfg.robot.spawn.usd_path = str(resolve_robot_usd_path(nh_cfg))
        base_jcfg = apply_neutral_arm_reset(base_jcfg)
        if nh_cfg.robot.use_badminton_ready_arm_default:
            for i_j, qv in enumerate(nh_cfg.robot.badminton_ready_arm_rad):
                base_jcfg.robot.init_state.joint_pos[f"joint{i_j + 1}"] = float(qv)

        home_x = float(READY_ANCHORS_M["mid_center"][0])
        robot_cfg_a = copy.deepcopy(base_jcfg.robot)
        robot_cfg_a.prim_path = "{ENV_REGEX_NS}/RobotA"
        robot_cfg_a.init_state.pos = (home_x, 0.0, 0.323)
        robot_cfg_a.init_state.rot = (1.0, 0.0, 0.0, 0.0)
        robot_cfg_b = copy.deepcopy(base_jcfg.robot)
        robot_cfg_b.prim_path = "{ENV_REGEX_NS}/RobotB"
        robot_cfg_b.init_state.pos = (2.0 * NET_X_M - home_x, 0.0, 0.323)
        robot_cfg_b.init_state.rot = (0.0, 0.0, 0.0, 1.0)

        @configclass
        class DualDogExactSceneCfg(InteractiveSceneCfg):
            robot_a: Any = robot_cfg_a
            robot_b: Any = robot_cfg_b

        ground_cfg = sim_utils.CuboidCfg(
            size=(200.0, 200.0, 0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),
        )
        ground_cfg.func("/World/Ground", ground_cfg, translation=(0.0, 0.0, -0.05))
        scene = InteractiveScene(DualDogExactSceneCfg(num_envs=lanes, env_spacing=12.0, replicate_physics=True))
        scene.filter_collisions(global_prim_paths=["/World/Ground"])
        robot_a, robot_b = scene["robot_a"], scene["robot_b"]
        sim.reset(); scene.reset()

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
        body_names = list(robot_a.body_names)

        def _write_pd_caps(rob, jids, kp12: torch.Tensor, kd12: torch.Tensor, cf4: torch.Tensor) -> None:
            kp = rob.data.joint_stiffness.clone(); kd = rob.data.joint_damping.clone()
            eff = rob.data.joint_effort_limits.clone(); vel = rob.data.joint_velocity_limits.clone()
            kp[:, jids[:12]] = kp12; kd[:, jids[:12]] = kd12
            eff[:, jids[:8]] = float(nh_cfg.robot.go2_hip_thigh_effort_nm); eff[:, jids[8:12]] = cf4
            vel[:, jids[:8]] = float(nh_cfg.robot.go2_hip_thigh_vel_rad_s); vel[:, jids[8:12]] = float(nh_cfg.robot.go2_calf_vel_rad_s)
            kp[:, jids[12:]] = float(nh_cfg.robot.piper_kp); kd[:, jids[12:]] = float(nh_cfg.robot.piper_kd)
            eff[:, jids[12:]] = torch.tensor(nh_cfg.robot.piper_effort_nm, device=device)[None, :]
            vel[:, jids[12:]] = torch.tensor(nh_cfg.robot.piper_vel_rad_s, device=device)[None, :]
            rob.write_joint_stiffness_to_sim(kp); rob.write_joint_damping_to_sim(kd)
            rob.write_joint_effort_limit_to_sim(eff); rob.write_joint_velocity_limit_to_sim(vel)
            for act_name in ("legs", "arm"):
                ao = rob.actuators.get(act_name)
                if ao is None: continue
                for attr, src in (("effort_limit_sim", eff), ("effort_limit", eff), ("velocity_limit_sim", vel), ("velocity_limit", vel), ("stiffness", kp), ("damping", kd)):
                    buf = getattr(ao, attr, None)
                    if buf is not None: buf.copy_(src[:, ao.joint_indices])

        nh_kp12 = torch.full((lanes, 12), float(nh_cfg.robot.go2_kp), device=device)
        nh_kd12 = torch.full((lanes, 12), float(nh_cfg.robot.go2_kd), device=device)
        nh_cf4 = torch.full((lanes, 4), float(nh_cfg.robot.go2_calf_effort_nm), device=device)
        with torch.inference_mode():
            _write_pd_caps(robot_a, joint_ids_a, nh_kp12, nh_kd12, nh_cf4)
            _write_pd_caps(robot_b, joint_ids_b, nh_kp12, nh_kd12, nh_cf4)

        ag = AsymmetricEthAgent(
            actor_obs_dim=ACTOR_OBS_DIM, critic_obs_dim=CRITIC_OBS_DIM, act_dim=ACT_DIM, num_costs=NUM_COSTS,
            actor_hidden_dims=nh_cfg.np3o.actor_hidden_dims, critic_hidden_dims=nh_cfg.np3o.critic_hidden_dims,
            activation=nh_cfg.np3o.activation, use_layer_norm=nh_cfg.np3o.use_layer_norm,
            decoupled_leg_arm_heads=nh_cfg.np3o.decoupled_leg_arm_heads,
            use_tanh_action_bound=nh_cfg.robot.use_tanh_action_bound,
            state_dependent_std=nh_cfg.np3o.state_dependent_std,
        ).to(device)
        ck = torch.load(args.normal_ckpt, map_location=device, weights_only=False)
        sd = ck["actor_state_dict"] if "actor_state_dict" in ck else {k[6:]: v for k, v in ck["agent_state_dict"].items() if k.startswith("actor.")}
        ag.actor.load_state_dict(sd, strict=True); ag.actor.eval()
        actor = ag.actor
        def_q18 = torch.as_tensor(ck["default_q18"], dtype=torch.float32, device=device)
        def_q18_np = def_q18.cpu().numpy()
        limits18 = robot_a.data.joint_pos_limits[0, joint_ids_a]
        qmin_l = torch.maximum(limits18[:12, 0], def_q18[:12] - 0.75)
        qmax_l = torch.minimum(limits18[:12, 1], def_q18[:12] + 0.75)
        qmin_a = torch.maximum(limits18[12:, 0], def_q18[12:] - 2.65)
        qmax_a = torch.minimum(limits18[12:, 1], def_q18[12:] + 2.65)
        guard_a = DualGuardModule(qmin_l, qmax_l, qmin_a, qmax_a, device=device, arm_plan_a=8.0, leg_plan_a=39.5, leg_dv_rad_s=(2.2,)*8 + (4.2,)*4)
        guard_b = DualGuardModule(qmin_l, qmax_l, qmin_a, qmax_a, device=device, arm_plan_a=8.0, leg_plan_a=39.5, leg_dv_rad_s=(2.2,)*8 + (4.2,)*4)

        loco_ready_a = LocoReadyPosController(lanes, device, post_hit_start_s=-0.22)
        loco_ready_b = LocoReadyPosController(lanes, device, post_hit_start_s=-0.22)
        jump_a = StandaloneRealJumpSmash794D(lanes, def_q18, limits18, device, drag_k=drag_k, leg_ids=joint_ids_a[:12])
        jump_b = StandaloneRealJumpSmash794D(lanes, def_q18, limits18, device, drag_k=drag_k, leg_ids=joint_ids_b[:12])
        mixer_a = VectorizedPDGainRampMixer(lanes, device, ramp_duration_s=0.08, dt_s=0.01)
        mixer_b = VectorizedPDGainRampMixer(lanes, device, ramp_duration_s=0.08, dt_s=0.01)

        mp_a = FactorizedMPhys(); mp_a.load(args.mphys_ckpt)
        mp_b = FactorizedMPhys()
        planner_a_obj = Depth2MCTSPlanner(mp_a, allow_jump_smash=True, allow_reposition=True)
        planner_b_obj = Depth2MCTSPlanner(mp_b, allow_jump_smash=False, allow_reposition=False)

        # EXACT serve bank from `final_dyna_v4_d2_vs_ground_only_128` (seed=20261251, num_serves=64, high_lob=0.30)!
        rng = np.random.default_rng(int(args.seed))
        serves = []
        for s_i in range(64):
            is_high_lob = bool(rng.random() < 0.30)
            if is_high_lob:
                p0 = np.array([rng.uniform(5.4, 6.6), rng.uniform(-0.30, 0.30), rng.uniform(1.30, 1.70)], dtype=np.float64)
                tgt = np.array([1.10, rng.uniform(-0.14, 0.14), rng.uniform(1.75, 1.85)], dtype=np.float64)
                tf = float(rng.uniform(1.92, 2.12))
            else:
                p0 = np.array([rng.uniform(3.2, 4.4), rng.uniform(-0.85, 0.85), rng.uniform(1.20, 1.55)], dtype=np.float64)
                tgt = np.array([rng.uniform(-0.20, 0.70), rng.uniform(-0.95, 0.95), rng.uniform(0.95, 1.32)], dtype=np.float64)
                tf = float(rng.uniform(1.02, 1.24))
            v0 = _solve_serve_vel(p0, tgt, tf, drag_k)
            if s_i % 2 == 1:
                p0 = world_to_side_b_pos_np(p0).astype(np.float64)
                v0 = world_to_side_b_vec_np(v0).astype(np.float32)
            serves.append((p0, v0, "B" if (s_i % 2 == 1) else "A", is_high_lob))

        arm_km_t = torch.tensor(ARM_KM_TUPLE, dtype=torch.float32, device=device)
        arm_inv_km2 = 1.0 / (arm_km_t * arm_km_t)
        leg_inv_km2 = 1.0 / (LEG_KM * LEG_KM)
        elec = {"max_nh_arm_a": 0.0, "max_nh_leg_a": 0.0, "max_sum12_nm": 0.0, "nh_arm_gt8p5_ms": 0.0, "nh_leg_gt42_ms": 0.0}

        t0 = time.perf_counter()
        saved_rallies: list[dict[str, Any]] = []
        rally_counter = 0

        for swap_sides in (False, True):
            batch = serves[:8]
            with torch.inference_mode():
                ra_pose = torch.zeros((lanes, 7), device=device); ra_pose[:, 0] = home_x; ra_pose[:, 2] = 0.323; ra_pose[:, 3] = 1.0; ra_pose[:, :3] += scene.env_origins
                rb_pose = torch.zeros((lanes, 7), device=device); rb_pose[:, 0] = 2.0 * NET_X_M - home_x; rb_pose[:, 2] = 0.323; rb_pose[:, 6] = 1.0; rb_pose[:, :3] += scene.env_origins
                zero6 = torch.zeros((lanes, 6), device=device)
                robot_a.write_root_pose_to_sim(ra_pose); robot_a.write_root_velocity_to_sim(zero6)
                robot_b.write_root_pose_to_sim(rb_pose); robot_b.write_root_velocity_to_sim(zero6)
                qj_a = robot_a.data.default_joint_pos.clone(); qj_a[:, joint_ids_a] = def_q18
                qj_b = robot_b.data.default_joint_pos.clone(); qj_b[:, joint_ids_b] = def_q18
                robot_a.write_joint_state_to_sim(qj_a, torch.zeros_like(qj_a)); robot_b.write_joint_state_to_sim(qj_b, torch.zeros_like(qj_b))
                robot_a.set_joint_position_target(qj_a); robot_b.set_joint_position_target(qj_b)
                _write_pd_caps(robot_a, joint_ids_a, nh_kp12, nh_kd12, nh_cf4)
                _write_pd_caps(robot_b, joint_ids_b, nh_kp12, nh_kd12, nh_cf4)
                scene.write_data_to_sim(); sim.step(render=False); scene.update(dt=0.001)

                plan_a = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.10, device=str(device))
                plan_b = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.10, device=str(device))
                plan_a.reset(); plan_b.reset(); loco_ready_a.reset(); loco_ready_b.reset()
                jump_a.reset(); jump_b.reset(); mixer_a.reset(init_skill=1); mixer_b.reset(init_skill=1)

            r_mode_a = "ground_only" if swap_sides else "d2_mcts"
            r_mode_b = "d2_mcts" if swap_sides else "ground_only"
            pl_a = planner_b_obj if swap_sides else planner_a_obj
            pl_b = planner_a_obj if swap_sides else planner_b_obj

            ball_p = np.zeros((lanes, 3), dtype=np.float64)
            ball_v = np.zeros((lanes, 3), dtype=np.float64)
            turn_side = ["A"] * lanes
            rally_ids = [0] * lanes
            for i in range(lanes):
                rally_counter += 1
                rally_ids[i] = rally_counter
                ball_p[i] = batch[i][0].copy(); ball_v[i] = batch[i][1].copy(); turn_side[i] = batch[i][2]

            alive = [True] * lanes
            tail_rem = [0] * lanes
            winner = ["draw"] * lanes; end_reason = ["max_shots"] * lanes
            rally_shots = [0] * lanes; hit_cd = [0] * lanes
            routed_shot_a = [-1] * lanes; routed_shot_b = [-1] * lanes
            cur_dec_a: list[Any] = [None] * lanes; cur_dec_b: list[Any] = [None] * lanes
            aim_a = torch.tensor([[4.35, 0.0]] * lanes, dtype=torch.float32, device=device)
            aim_b = torch.tensor([[4.35, 0.0]] * lanes, dtype=torch.float32, device=device)
            rdy_a = torch.tensor([[home_x, 0.0]] * lanes, dtype=torch.float32, device=device)
            rdy_b = torch.tensor([[home_x, 0.0]] * lanes, dtype=torch.float32, device=device)
            q_prev_a = np.tile(def_q18_np, (lanes, 1)); q_prev_b = np.tile(def_q18_np, (lanes, 1))
            rk_n_loc = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=device).expand(lanes, 3)

            rec_t: list[list[float]] = [[] for _ in range(lanes)]
            rec_ra_bp: list[list[np.ndarray]] = [[] for _ in range(lanes)]
            rec_ra_bq: list[list[np.ndarray]] = [[] for _ in range(lanes)]
            rec_rb_bp: list[list[np.ndarray]] = [[] for _ in range(lanes)]
            rec_rb_bq: list[list[np.ndarray]] = [[] for _ in range(lanes)]
            rec_bp: list[list[np.ndarray]] = [[] for _ in range(lanes)]
            rec_bv: list[list[np.ndarray]] = [[] for _ in range(lanes)]
            hit_events: list[list[dict[str, Any]]] = [[] for _ in range(lanes)]
            end_t = [0.0] * lanes
            end_ball_xy = [[0.0, 0.0] for _ in range(lanes)]

            with torch.inference_mode():
                for tick in range(1500):
                    t_now_s = tick * 0.01
                    t_now_t = torch.full((lanes,), t_now_s, device=device)
                    bp_a = robot_a.data.root_link_pos_w - scene.env_origins
                    bq_a = robot_a.data.root_link_quat_w; bv_a = robot_a.data.root_com_lin_vel_w
                    bw_a = robot_a.data.root_com_ang_vel_w; gp_a = robot_a.data.projected_gravity_b
                    q_a = robot_a.data.joint_pos[:, joint_ids_a]; qd_a = robot_a.data.joint_vel[:, joint_ids_a]
                    ee_pa = robot_a.data.body_link_pos_w[:, rkt_id_a] - scene.env_origins
                    ee_va = robot_a.data.body_link_lin_vel_w[:, rkt_id_a]
                    ee_na = quat_rotate(robot_a.data.body_link_quat_w[:, rkt_id_a], rk_n_loc)

                    bp_b_w = robot_b.data.root_link_pos_w - scene.env_origins
                    bq_b_w = robot_b.data.root_link_quat_w; bv_b_w = robot_b.data.root_com_lin_vel_w
                    bw_b_w = robot_b.data.root_com_ang_vel_w; gp_b = robot_b.data.projected_gravity_b
                    q_b = robot_b.data.joint_pos[:, joint_ids_b]; qd_b = robot_b.data.joint_vel[:, joint_ids_b]
                    ee_pb_w = robot_b.data.body_link_pos_w[:, rkt_id_b] - scene.env_origins
                    ee_vb_w = robot_b.data.body_link_lin_vel_w[:, rkt_id_b]
                    ee_nb_w = quat_rotate(robot_b.data.body_link_quat_w[:, rkt_id_b], rk_n_loc)

                    bp_a_np = bp_a.cpu().numpy(); bq_a_np = bq_a.cpu().numpy(); bv_a_np = bv_a.cpu().numpy(); bw_a_np = bw_a.cpu().numpy(); gp_a_np = gp_a.cpu().numpy()
                    q_a_np = q_a.cpu().numpy(); qd_a_np = qd_a.cpu().numpy()
                    bp_b_w_np = bp_b_w.cpu().numpy(); bv_b_w_np = bv_b_w.cpu().numpy(); gp_b_np = gp_b.cpu().numpy()
                    q_b_np = q_b.cpu().numpy(); qd_b_np = qd_b.cpu().numpy()
                    bp_b_loc = world_to_side_b_pos_np(bp_b_w_np); bq_b_loc = world_to_side_b_quat_wxyz_np(bq_b_w.cpu().numpy())
                    bv_b_loc = world_to_side_b_vec_np(bv_b_w_np); bw_b_loc = world_to_side_b_vec_np(bw_b_w.cpu().numpy())
                    ee_pb_loc = world_to_side_b_pos_np(ee_pb_w.cpu().numpy()); ee_vb_loc = world_to_side_b_vec_np(ee_vb_w.cpu().numpy()); ee_nb_loc = world_to_side_b_vec_np(ee_nb_w.cpu().numpy())
                    ball_p_b = world_to_side_b_pos_np(ball_p); ball_v_b = world_to_side_b_vec_np(ball_v)
                    fc_a_np = ((robot_a.data.body_link_pos_w[:, foot_ids_a, 2] - scene.env_origins[:, 2:3]) <= 0.042).float().cpu().numpy()
                    fc_b_np = ((robot_b.data.body_link_pos_w[:, foot_ids_b, 2] - scene.env_origins[:, 2:3]) <= 0.042).float().cpu().numpy()

                    if tick % 10 == 4:
                        for i in range(lanes):
                            if not alive[i]: continue
                            if turn_side[i] == "A" and ball_v[i, 0] < -0.5 and routed_shot_a[i] != rally_shots[i]:
                                ta_d = math.degrees(math.asin(min(1.0, math.hypot(float(gp_a_np[i, 0]), float(gp_a_np[i, 1])))))
                                dec = pl_a.plan(mode=r_mode_a, base_pos=bp_a_np[i], base_vel_xy=bv_a_np[i, :2], tilt_deg=ta_d, ball_pos=ball_p[i].astype(np.float32), ball_vel=ball_v[i].astype(np.float32), opp_pos_xy=bp_b_w_np[i, :2].astype(np.float32), opp_vel_xy=bv_b_w_np[i, :2].astype(np.float32), prev_skill=1)
                                cur_dec_a[i] = dec; routed_shot_a[i] = rally_shots[i]
                                aim_a[i] = torch.tensor(dec.action.aim_xy_m, dtype=torch.float32, device=device)
                                rdy_a[i] = torch.tensor(dec.action.ready_xy_m, dtype=torch.float32, device=device)
                            elif turn_side[i] == "B" and ball_v_b[i, 0] < -0.5 and routed_shot_b[i] != rally_shots[i]:
                                tb_d = math.degrees(math.asin(min(1.0, math.hypot(float(gp_b_np[i, 0]), float(gp_b_np[i, 1])))))
                                opp_a_in_b = world_to_side_b_pos_np(bp_a_np[i]); opp_va_in_b = world_to_side_b_vec_np(bv_a_np[i])
                                dec = pl_b.plan(mode=r_mode_b, base_pos=bp_b_loc[i], base_vel_xy=bv_b_loc[i, :2], tilt_deg=tb_d, ball_pos=ball_p_b[i].astype(np.float32), ball_vel=ball_v_b[i].astype(np.float32), opp_pos_xy=opp_a_in_b[:2].astype(np.float32), opp_vel_xy=opp_va_in_b[:2].astype(np.float32), prev_skill=1)
                                cur_dec_b[i] = dec; routed_shot_b[i] = rally_shots[i]
                                aim_b[i] = torch.tensor(dec.action.aim_xy_m, dtype=torch.float32, device=device)
                                rdy_b[i] = torch.tensor(dec.action.ready_xy_m, dtype=torch.float32, device=device)

                    pres_a = torch.tensor([bool(alive[i] and turn_side[i] == "A" and ball_v[i, 0] < -0.2) for i in range(lanes)], dtype=torch.bool, device=device)
                    pres_b = torch.tensor([bool(alive[i] and turn_side[i] == "B" and ball_v_b[i, 0] < -0.2) for i in range(lanes)], dtype=torch.bool, device=device)
                    pa_out = plan_a.step(dt_s=0.01, now_s=t_now_t, ball_pos_court=torch.from_numpy(ball_p.astype(np.float32)).to(device), ball_present=pres_a, ball_vel_court=torch.from_numpy(ball_v.astype(np.float32)).to(device), base_pos_court=bp_a, base_vel_xy=bv_a[:, :2], external_target_landing_xy=aim_a, add_noise=False)
                    pb_out = plan_b.step(dt_s=0.01, now_s=t_now_t, ball_pos_court=torch.from_numpy(ball_p_b.astype(np.float32)).to(device), ball_present=pres_b, ball_vel_court=torch.from_numpy(ball_v_b.astype(np.float32)).to(device), base_pos_court=torch.from_numpy(bp_b_loc).to(device), base_vel_xy=torch.from_numpy(bv_b_loc[:, :2]).to(device), external_target_landing_xy=aim_b, add_noise=False)
                    for _i in range(lanes):
                        if cur_dec_a[_i] is not None and cur_dec_a[_i].action.skill_id == 1 and bool(pa_out["has_cmd"][_i].item()):
                            _bl = cur_dec_a[_i].ballistics
                            if "n_hat" in _bl and "v_rkt_cmd" in _bl:
                                pa_out["cmd_normal_court"][_i] = torch.as_tensor(_bl["n_hat"], dtype=torch.float32, device=device)
                                pa_out["cmd_vel_court"][_i] = torch.as_tensor(_bl["v_rkt_cmd"], dtype=torch.float32, device=device)
                        if cur_dec_b[_i] is not None and cur_dec_b[_i].action.skill_id == 1 and bool(pb_out["has_cmd"][_i].item()):
                            _bl = cur_dec_b[_i].ballistics
                            if "n_hat" in _bl and "v_rkt_cmd" in _bl:
                                pb_out["cmd_normal_court"][_i] = torch.as_tensor(_bl["n_hat"], dtype=torch.float32, device=device)
                                pb_out["cmd_vel_court"][_i] = torch.as_tensor(_bl["v_rkt_cmd"], dtype=torch.float32, device=device)

                    def _infer_nh(loco_ctrl, bp_np, bq_np, bv_np, bw_np, gp_np, q_np, qd_np, fc_np, eep_np, een_np, eev_np, pl_out, q_prev_side, rdy_side):
                        obs_l = []
                        mp, mv, mpr = pl_out["mocap_pos_court"].cpu().numpy(), pl_out["mocap_vel_court"].cpu().numpy(), pl_out["mocap_present"].cpu().numpy()
                        cp, cn, cv, th, hc = pl_out["cmd_pos_court"].cpu().numpy(), pl_out["cmd_normal_court"].cpu().numpy(), pl_out["cmd_vel_court"].cpu().numpy(), pl_out["time_to_hit_s"].cpu().numpy(), pl_out["has_cmd"].cpu().numpy()
                        for li in range(lanes):
                            pa = inverse_map_prev_action(q_prev_side[li], def_q18_np, 0.75, 2.65, 1.0)
                            obs_l.append(assemble_single_actor_obs(
                                base_pos_court=bp_np[li], base_quat_wxyz=bq_np[li], base_lin_vel_w=bv_np[li], base_ang_vel_w=bw_np[li],
                                projected_gravity_b=gp_np[li], q18=q_np[li], default_q18=def_q18_np, qd18=qd_np[li],
                                prev_act18=pa, foot_contact4=fc_np[li], ee_pos_court=eep_np[li], ee_normal_court=een_np[li],
                                ee_vel_court=eev_np[li], ball_pos_court=mp[li], ball_vel_court=mv[li], ball_present=bool(mpr[li]),
                                cmd_pos_court=cp[li], cmd_normal_court=cn[li], cmd_vel_court=cv[li], time_to_hit_s=float(th[li]), target_valid=bool(hc[li]),
                            ))
                        ot = torch.from_numpy(np.stack(obs_l, axis=0)).to(device)
                        a18, _ = loco_ctrl.act_batch(actor, ot, base_pos_w=torch.from_numpy(bp_np).to(device), base_quat_wxyz=torch.from_numpy(bq_np).to(device), ready_pos_xy=rdy_side, default_q18=def_q18, limits18=limits18, allow_reposition_mask=torch.zeros(lanes, dtype=torch.bool, device=device))
                        return torch.cat((def_q18[:12] + 0.75 * a18[:, :12], def_q18[12:] + 2.65 * a18[:, 12:]), dim=-1).clamp(limits18[:, 0], limits18[:, 1])

                    qdes_a = _infer_nh(loco_ready_a, bp_a_np, bq_a_np, bv_a_np, bw_a_np, gp_a_np, q_a_np, qd_a_np, fc_a_np, ee_pa.cpu().numpy(), ee_na.cpu().numpy(), ee_va.cpu().numpy(), pa_out, q_prev_a, rdy_a)
                    qdes_b = _infer_nh(loco_ready_b, bp_b_loc, bq_b_loc, bv_b_loc, bw_b_loc, gp_b_np, q_b_np, qd_b_np, fc_b_np, ee_pb_loc, ee_nb_loc, ee_vb_loc, pb_out, q_prev_b, rdy_b)

                    kp_aa = robot_a.data.joint_stiffness[:, joint_ids_a[12:]]; kd_aa = robot_a.data.joint_damping[:, joint_ids_a[12:]]
                    kp_ab = robot_b.data.joint_stiffness[:, joint_ids_b[12:]]; kd_ab = robot_b.data.joint_damping[:, joint_ids_b[12:]]
                    qa_send = qdes_a.clone(); qb_send = qdes_b.clone()
                    for _sub in range(10):
                        qa_cur, qda_cur = robot_a.data.joint_pos[:, joint_ids_a], robot_a.data.joint_vel[:, joint_ids_a]
                        qb_cur, qdb_cur = robot_b.data.joint_pos[:, joint_ids_b], robot_b.data.joint_vel[:, joint_ids_b]
                        qa_a, _, _, _ = guard_a.project_arm(qdes_a[:, 12:], qa_cur[:, 12:], qda_cur[:, 12:], kp_aa, kd_aa)
                        qa_l, _, _, _ = guard_a.project_leg(qdes_a[:, :12], qa_cur[:, :12], qda_cur[:, :12], nh_kp12, nh_kd12)
                        qb_a, _, _, _ = guard_b.project_arm(qdes_b[:, 12:], qb_cur[:, 12:], qdb_cur[:, 12:], kp_ab, kd_ab)
                        qb_l, _, _, _ = guard_b.project_leg(qdes_b[:, :12], qb_cur[:, :12], qdb_cur[:, :12], nh_kp12, nh_kd12)
                        qa_send = torch.cat((qa_l, qa_a), dim=-1); qb_send = torch.cat((qb_l, qb_a), dim=-1)
                        robot_a.set_joint_position_target(qa_send, joint_ids=joint_ids_a)
                        robot_b.set_joint_position_target(qb_send, joint_ids=joint_ids_b)
                        scene.write_data_to_sim(); sim.step(render=False); scene.update(dt=0.001)

                    qa_post_v = robot_a.data.joint_vel[:, joint_ids_a]; qb_post_v = robot_b.data.joint_vel[:, joint_ids_b]
                    tau_a_leg = robot_a.data.applied_torque[:, joint_ids_a[:12]]; tau_b_leg = robot_b.data.applied_torque[:, joint_ids_b[:12]]
                    elec["max_sum12_nm"] = max(elec["max_sum12_nm"], float(tau_a_leg.abs().sum(-1).max().item()), float(tau_b_leg.abs().sum(-1).max().item()))
                    for tau_a_m, tau_l_m, qd_c in ((robot_a.data.applied_torque[:, joint_ids_a[12:]], tau_a_leg, qa_post_v), (robot_b.data.applied_torque[:, joint_ids_b[12:]], tau_b_leg, qb_post_v)):
                        pa_c = ((tau_a_m * tau_a_m) * arm_inv_km2 + (tau_a_m * qd_c[:, 12:]).clamp_min(0.0)).sum(-1) / ARM_VBUS
                        pl_c = ((tau_l_m * tau_l_m).sum(-1) * leg_inv_km2 + (tau_l_m * qd_c[:, :12]).clamp_min(0.0).sum(-1)) / LEG_VBUS
                        elec["max_nh_arm_a"] = max(elec["max_nh_arm_a"], float(pa_c.max().item()))
                        elec["max_nh_leg_a"] = max(elec["max_nh_leg_a"], float(pl_c.max().item()))
                        elec["nh_arm_gt8p5_ms"] += float((pa_c > 8.5).sum().item()) * 10.0
                        elec["nh_leg_gt42_ms"] += float((pl_c > 42.0).sum().item()) * 10.0
                    q_prev_a = qa_send.cpu().numpy(); q_prev_b = qb_send.cpu().numpy()

                    ep_a1 = ee_pa.cpu().numpy(); ep_b1 = ee_pb_w.cpu().numpy()
                    ep_a2 = (robot_a.data.body_link_pos_w[:, rkt_id_a] - scene.env_origins).cpu().numpy()
                    en_a2 = quat_rotate(robot_a.data.body_link_quat_w[:, rkt_id_a], rk_n_loc).cpu().numpy()
                    ev_a2 = robot_a.data.body_link_lin_vel_w[:, rkt_id_a].cpu().numpy()
                    ep_b2 = (robot_b.data.body_link_pos_w[:, rkt_id_b] - scene.env_origins).cpu().numpy()
                    en_b2 = quat_rotate(robot_b.data.body_link_quat_w[:, rkt_id_b], rk_n_loc).cpu().numpy()
                    ev_b2 = robot_b.data.body_link_lin_vel_w[:, rkt_id_b].cpu().numpy()
                    ra_bp_now = (robot_a.data.body_link_pos_w - scene.env_origins[:, None, :]).cpu().numpy().astype(np.float32)
                    ra_bq_now = robot_a.data.body_link_quat_w.cpu().numpy().astype(np.float32)
                    rb_bp_now = (robot_b.data.body_link_pos_w - scene.env_origins[:, None, :]).cpu().numpy().astype(np.float32)
                    rb_bq_now = robot_b.data.body_link_quat_w.cpu().numpy().astype(np.float32)
                    ga_np = robot_a.data.projected_gravity_b.cpu().numpy(); gb_np = robot_b.data.projected_gravity_b.cpu().numpy()

                    for i in range(lanes):
                        if (not alive[i]) and tail_rem[i] <= 0:
                            continue
                        rec_t[i].append(t_now_s)
                        rec_ra_bp[i].append(ra_bp_now[i].copy()); rec_ra_bq[i].append(ra_bq_now[i].copy())
                        rec_rb_bp[i].append(rb_bp_now[i].copy()); rec_rb_bq[i].append(rb_bq_now[i].copy())
                        rec_bp[i].append(ball_p[i].astype(np.float32).copy()); rec_bv[i].append(ball_v[i].astype(np.float32).copy())

                        if not alive[i]:
                            # Shuttle rests gently on the court floor during the 1.2s ending tail!
                            ball_v[i] *= 0.78
                            ball_p[i, 0] += ball_v[i, 0] * 0.01
                            ball_p[i, 1] += ball_v[i, 1] * 0.01
                            ball_p[i, 2] = 0.055
                            tail_rem[i] -= 1
                            continue

                        ta_d = math.degrees(math.asin(min(1.0, math.hypot(float(ga_np[i, 0]), float(ga_np[i, 1])))))
                        tb_d = math.degrees(math.asin(min(1.0, math.hypot(float(gb_np[i, 0]), float(gb_np[i, 1])))))
                        if ta_d > 52.0 or float(ra_bp_now[i, 0, 2]) < 0.16:
                            alive[i] = False; winner[i] = "B"; end_reason[i] = "fall_a"; tail_rem[i] = 0; continue
                        if tb_d > 52.0 or float(rb_bp_now[i, 0, 2]) < 0.16:
                            alive[i] = False; winner[i] = "A"; end_reason[i] = "fall_b"; tail_rem[i] = 0; continue
                        if hit_cd[i] > 0: hit_cd[i] -= 1
                        hit_now = False
                        for _rk in range(5):
                            prev_x = ball_p[i, 0]
                            spd = float(np.linalg.norm(ball_v[i]))
                            ball_v[i] += (np.array([0.0, 0.0, -9.81]) - drag_k * spd * ball_v[i]) * 0.002
                            ball_p[i] += ball_v[i] * 0.002
                            if (prev_x < NET_X_M <= ball_p[i, 0]) or (prev_x > NET_X_M >= ball_p[i, 0]):
                                if ball_p[i, 2] < 1.524:
                                    alive[i] = False; winner[i] = "B" if prev_x < NET_X_M else "A"; end_reason[i] = "net_fault"
                                    end_t[i] = t_now_s; end_ball_xy[i] = [round(float(ball_p[i, 0]), 3), round(float(ball_p[i, 1]), 3)]
                                    tail_rem[i] = int(args.tail_ticks); break
                            if hit_cd[i] == 0 and not hit_now:
                                _frac = float(_rk + 1) / 5.0
                                if turn_side[i] == "A" and ball_v[i, 0] < -0.2:
                                    dp_a = ball_p[i] - (ep_a1[i] + _frac * (ep_a2[i] - ep_a1[i]))
                                    if float(np.linalg.norm(dp_a)) <= 0.140:
                                        n_hat = en_a2[i] / max(1e-6, float(np.linalg.norm(en_a2[i])))
                                        if n_hat[0] < 0.0: n_hat = -n_hat
                                        if abs(float(np.dot(dp_a, n_hat))) <= 0.042:
                                            v_out = compute_outgoing_velocity(torch.from_numpy(ball_v[i:i+1].astype(np.float32)), torch.from_numpy(n_hat[None, :].astype(np.float32)), torch.from_numpy(ev_a2[i:i+1].astype(np.float32)), restitution=SHUTTLE_RESTITUTION, tangential_retention=SHUTTLE_TANGENTIAL_RETENTION)[0].numpy()
                                            ball_v[i] = v_out.astype(np.float64)
                                            rally_shots[i] += 1; turn_side[i] = "B"; hit_cd[i] = 15; hit_now = True
                                            hit_events[i].append({"shot": rally_shots[i], "hitter": "A", "router": r_mode_a, "t": round(t_now_s, 3), "zone": cur_dec_a[i].action.zone.zone_id if cur_dec_a[i] else "deep_center", "xyz": [round(float(x), 3) for x in ball_p[i]], "speed": round(float(np.linalg.norm(v_out)), 2)})
                                elif turn_side[i] == "B" and ball_v[i, 0] > 0.2:
                                    dp_b = ball_p[i] - (ep_b1[i] + _frac * (ep_b2[i] - ep_b1[i]))
                                    if float(np.linalg.norm(dp_b)) <= 0.140:
                                        n_hat = en_b2[i] / max(1e-6, float(np.linalg.norm(en_b2[i])))
                                        if n_hat[0] > 0.0: n_hat = -n_hat
                                        if abs(float(np.dot(dp_b, n_hat))) <= 0.042:
                                            v_out = compute_outgoing_velocity(torch.from_numpy(ball_v[i:i+1].astype(np.float32)), torch.from_numpy(n_hat[None, :].astype(np.float32)), torch.from_numpy(ev_b2[i:i+1].astype(np.float32)), restitution=SHUTTLE_RESTITUTION, tangential_retention=SHUTTLE_TANGENTIAL_RETENTION)[0].numpy()
                                            ball_v[i] = v_out.astype(np.float64)
                                            rally_shots[i] += 1; turn_side[i] = "A"; hit_cd[i] = 15; hit_now = True
                                            hit_events[i].append({"shot": rally_shots[i], "hitter": "B", "router": r_mode_b, "t": round(t_now_s, 3), "zone": cur_dec_b[i].action.zone.zone_id if cur_dec_b[i] else "deep_center", "xyz": [round(float(x), 3) for x in ball_p[i]], "speed": round(float(np.linalg.norm(v_out)), 2)})
                            if ball_p[i, 2] <= 0.06:
                                alive[i] = False
                                bx, by = float(ball_p[i, 0]), float(ball_p[i, 1])
                                end_t[i] = t_now_s; end_ball_xy[i] = [round(bx, 3), round(by, 3)]
                                if bx >= NET_X_M:
                                    in_b = (bx <= 6.20) and (abs(by) <= 2.60)
                                    winner[i] = "A" if in_b else "B"
                                    end_reason[i] = "winner_a_in_b" if in_b else "out_by_a"
                                else:
                                    in_a = (bx >= -3.20) and (abs(by) <= 2.60)
                                    winner[i] = "B" if in_a else "A"
                                    end_reason[i] = "winner_b_in_a" if in_a else "out_by_b"
                                tail_rem[i] = int(args.tail_ticks); break
                    if (not any(alive)) and all(tr <= 0 for tr in tail_rem):
                        break

            for i in range(lanes):
                rid = rally_ids[i]
                print(f"[DYNA-V4 B0] rally_id={rid:2d} swap={swap_sides} shots={rally_shots[i]} winner={winner[i]} end={end_reason[i]} land={end_ball_xy[i]} frames={len(rec_t[i])}", flush=True)
                if rally_shots[i] >= 3 and end_reason[i] in ("winner_a_in_b", "winner_b_in_a"):
                    npz_p = out_dir / f"dyna_v4_rally{rid:02d}_{rally_shots[i]}shots_{end_reason[i]}.npz"
                    np.savez_compressed(
                        npz_p,
                        t=np.asarray(rec_t[i], dtype=np.float32),
                        ra_bpos=np.stack(rec_ra_bp[i], axis=0), ra_bquat=np.stack(rec_ra_bq[i], axis=0),
                        rb_bpos=np.stack(rec_rb_bp[i], axis=0), rb_bquat=np.stack(rec_rb_bq[i], axis=0),
                        ball_p=np.stack(rec_bp[i], axis=0), ball_v=np.stack(rec_bv[i], axis=0),
                    )
                    saved_rallies.append({
                        "rally_id": rid, "swap_sides": bool(swap_sides),
                        "router_side_a": r_mode_a, "router_side_b": r_mode_b,
                        "shots": int(rally_shots[i]), "winner_side": winner[i], "end_reason": end_reason[i],
                        "end_t_s": round(end_t[i], 3), "duration_s": round(float(rec_t[i][-1]), 3),
                        "tail_after_landing_s": round(float(rec_t[i][-1]) - end_t[i], 3),
                        "final_ball_xy": end_ball_xy[i], "fall": False,
                        "hit_events": hit_events[i], "npz": str(npz_p), "n_frames": len(rec_t[i]),
                    })

        saved_rallies.sort(key=lambda x: (x["shots"], x["rally_id"]), reverse=True)
        out_json = {
            "schema": "phase2-dyna-v4-batch0-decisive-capture-v1",
            "reference_match_dir": str(E_ROOT / "runs/phase2_depth_game/final_dyna_v4_d2_vs_ground_only_128"),
            "seed": int(args.seed), "physics_dt": 0.001, "control_hz": 100,
            "normal_ckpt": str(args.normal_ckpt), "mphys_ckpt": str(args.mphys_ckpt),
            "robot_usd": str(E_ROOT / "assets/Go2_Piper_measured_calibrated.usda"),
            "body_names": body_names,
            "electrical_safety": {k: round(float(v), 3) for k, v in elec.items()},
            "wall_s": round(time.perf_counter() - t0, 1),
            "decisive_rallies": saved_rallies,
        }
        (out_dir / "capture_dyna_v4_b0.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
        print(f"[DYNA-V4 B0 DONE] Saved {len(saved_rallies)} decisive rallies in {out_json['wall_s']}s -> {out_dir / 'capture_dyna_v4_b0.json'}", flush=True)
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
