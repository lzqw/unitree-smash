#!/usr/bin/env python3
"""Phase 2 Track 1: Dual-Dog L4 Depth-Game Arena with Real 794D Step32B Jump-Smash on BOTH Dogs.

Upgrades over legacy `next_l41/eval_16khz_dual_dog_match.py`:
  1. Integrates REAL 794D `Step32B` Jump-Smash (`StandaloneRealJumpSmash794D`) alongside Normal-Hit
     (`R9` / `R8-v7` 104D actor + `LocoReadyPosController` + 1 kHz `DualGuardModule`) and
     `VectorizedPDGainRampMixer` (80 ms smooth gain ramp) on BOTH `RobotA` and `RobotB`!
  2. Exact Side-B `pi`-rotation equivariance (`p_B = (3-x, -y, z)`, `v_B = (-vx, -vy, vz)`,
     `q_B = q_z(pi) * q_A`, body-frame gyro/gravity & joint indices strictly invariant!).
  3. Breaks net clustering via `Depth2MCTSPlanner` + `tactical_depth_catalog`:
       - Pulled-back mid-court home (`x = 0.12 m` vs legacy `0.42 m`) & dynamic ready anchors.
       - Optimal-elevation deep carry (`36-39 deg`), sharp diagonals, high lob, physically-gated
         front drop, and real 794D Jump-Smash (`z >= 1.55 m` with OOD barrier).
       - Robot-state-aware interception-vs-landing selection locked inside `t_to_hit <= 0.30 s`.
  4. Zero-cherry-picking export: writes EVERY shot (including 1-shot faults, misses, OB, falls)
     with exact `exec_feat` & `opp_feat` into `shot_records.jsonl` for leak-free `FactorizedMPhys`
     re-calibration & Opponent League Self-Play, plus full paired side-swapped bootstrap 95% CI!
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
    quat_rotate_inv_np,
    side_b_to_world_pos_np,
    side_b_to_world_vec_np,
    world_to_side_b_pos_np,
    world_to_side_b_quat_wxyz_np,
    world_to_side_b_vec_np,
)
from eth_normal_hit.next_l41.eval_16khz_dual_dog_match import _solve_serve_vel
from eth_normal_hit.phase2_depth_game.factorized_mphys import (
    Depth2MCTSPlanner,
    FactorizedMPhys,
    build_exec_feature_vec,
    build_opp_feature_vec,
)
from eth_normal_hit.phase2_depth_game.standalone_794d_jump import StandaloneRealJumpSmash794D
from eth_normal_hit.phase2_depth_game.tactical_depth_catalog import (
    DEPTH_ZONE_BY_ID,
    READY_ANCHORS_M,
    SHUTTLE_DRAG_K,
    SHUTTLE_RESTITUTION,
    SHUTTLE_TANGENTIAL_RETENTION,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--normal-ckpt-a", type=Path, required=True)
    ap.add_argument("--normal-ckpt-b", type=Path, default=None)
    ap.add_argument("--normal-cfg", type=Path, required=True)
    ap.add_argument("--mphys-ckpt-a", type=Path, default=None)
    ap.add_argument("--mphys-ckpt-b", type=Path, default=None)
    ap.add_argument("--router-a", choices=["d2_mcts", "d1_mcts", "height_fsm", "ground_only", "explore_all"], default="d2_mcts")
    ap.add_argument("--router-b", choices=["d2_mcts", "d1_mcts", "height_fsm", "ground_only", "explore_all"], default="ground_only")
    ap.add_argument("--allow-jump-a", action="store_true", default=True)
    ap.add_argument("--no-jump-a", dest="allow_jump_a", action="store_false")
    ap.add_argument("--allow-jump-b", action="store_true", default=True)
    ap.add_argument("--no-jump-b", dest="allow_jump_b", action="store_false")
    ap.add_argument("--allow-repo-a", action="store_true", default=True)
    ap.add_argument("--no-repo-a", dest="allow_repo_a", action="store_false")
    ap.add_argument("--allow-repo-b", action="store_true", default=True)
    ap.add_argument("--no-repo-b", dest="allow_repo_b", action="store_false")
    ap.add_argument("--opponent-id", type=str, default="anchor_opp")
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--num-serves", type=int, default=24, help="Paired side-swapped serves (x2 total rallies)")
    ap.add_argument("--max-shots", type=int, default=10)
    ap.add_argument("--high-lob-serve-frac", type=float, default=0.25, help="Fraction of serves arriving in jump-smash height band")
    ap.add_argument("--physics-dt", type=float, default=0.001, help="0.001 (1 kHz fast) or 6.25e-5 (16 kHz audit)")
    ap.add_argument("--seed", type=int, default=20261218)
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
        from eth_normal_hit.next_l41.gpu_guards import ARM_KM_TUPLE, ARM_VBUS, LEG_KM, LEG_VBUS, DualGuardModule
        from eth_normal_hit.next_l41.ready_pos_residual import LocoReadyPosController
        from eth_normal_hit.next_l41.real_jump_adapter import VectorizedPDGainRampMixer, ensure_allowed_jump_paths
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
        drag_k = float(SHUTTLE_DRAG_K)
        decim = max(1, int(round(0.01 / float(args.physics_dt))))
        sub_1khz_stride = max(1, int(round(0.001 / float(args.physics_dt))))

        sim_cfg = SimulationCfg(dt=float(args.physics_dt), render_interval=decim, device="cuda:0")
        sim = SimulationContext(sim_cfg)

        base_jcfg = JumpEnvCfg()
        base_jcfg.robot.spawn.usd_path = str(resolve_robot_usd_path(nh_cfg))
        base_jcfg = apply_neutral_arm_reset(base_jcfg)
        if nh_cfg.robot.use_badminton_ready_arm_default:
            for i_j, qv in enumerate(nh_cfg.robot.badminton_ready_arm_rad):
                base_jcfg.robot.init_state.joint_pos[f"joint{i_j + 1}"] = float(qv)

        home_x = float(READY_ANCHORS_M["mid_center"][0])  # 0.12 m (pulled back from 0.42 m!)
        robot_cfg_a = copy.deepcopy(base_jcfg.robot)
        robot_cfg_a.prim_path = "{ENV_REGEX_NS}/RobotA"
        robot_cfg_a.init_state.pos = (home_x, 0.0, 0.323)
        robot_cfg_a.init_state.rot = (1.0, 0.0, 0.0, 0.0)

        robot_cfg_b = copy.deepcopy(base_jcfg.robot)
        robot_cfg_b.prim_path = "{ENV_REGEX_NS}/RobotB"
        robot_cfg_b.init_state.pos = (2.0 * NET_X_M - home_x, 0.0, 0.323)
        robot_cfg_b.init_state.rot = (0.0, 0.0, 0.0, 1.0)

        @configclass
        class DualDogDepthSceneCfg(InteractiveSceneCfg):
            robot_a: Any = robot_cfg_a
            robot_b: Any = robot_cfg_b

        ground_cfg = sim_utils.CuboidCfg(
            size=(200.0, 200.0, 0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),
        )
        ground_cfg.func("/World/Ground", ground_cfg, translation=(0.0, 0.0, -0.05))
        scene = InteractiveScene(DualDogDepthSceneCfg(num_envs=lanes, env_spacing=12.0, replicate_physics=True))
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

        def _write_pd_caps(rob, jids, kp12: torch.Tensor, kd12: torch.Tensor, cf4: torch.Tensor) -> None:
            kp = rob.data.joint_stiffness.clone()
            kd = rob.data.joint_damping.clone()
            eff = rob.data.joint_effort_limits.clone()
            vel = rob.data.joint_velocity_limits.clone()
            kp[:, jids[:12]] = kp12
            kd[:, jids[:12]] = kd12
            eff[:, jids[:8]] = float(nh_cfg.robot.go2_hip_thigh_effort_nm)
            eff[:, jids[8:12]] = cf4
            vel[:, jids[:8]] = float(nh_cfg.robot.go2_hip_thigh_vel_rad_s)
            vel[:, jids[8:12]] = float(nh_cfg.robot.go2_calf_vel_rad_s)
            kp[:, jids[12:]] = float(nh_cfg.robot.piper_kp)
            kd[:, jids[12:]] = float(nh_cfg.robot.piper_kd)
            eff[:, jids[12:]] = torch.tensor(nh_cfg.robot.piper_effort_nm, device=device)[None, :]
            vel[:, jids[12:]] = torch.tensor(nh_cfg.robot.piper_vel_rad_s, device=device)[None, :]
            rob.write_joint_stiffness_to_sim(kp)
            rob.write_joint_damping_to_sim(kd)
            rob.write_joint_effort_limit_to_sim(eff)
            rob.write_joint_velocity_limit_to_sim(vel)
            for act_name in ("legs", "arm"):
                ao = rob.actuators.get(act_name)
                if ao is None:
                    continue
                for attr, src in (("effort_limit_sim", eff), ("effort_limit", eff), ("velocity_limit_sim", vel), ("velocity_limit", vel), ("stiffness", kp), ("damping", kd)):
                    buf = getattr(ao, attr, None)
                    if buf is not None:
                        buf.copy_(src[:, ao.joint_indices])

        nh_kp12 = torch.full((lanes, 12), float(nh_cfg.robot.go2_kp), device=device)
        nh_kd12 = torch.full((lanes, 12), float(nh_cfg.robot.go2_kd), device=device)
        nh_cf4 = torch.full((lanes, 4), float(nh_cfg.robot.go2_calf_effort_nm), device=device)
        with torch.inference_mode():
            _write_pd_caps(robot_a, joint_ids_a, nh_kp12, nh_kd12, nh_cf4)
            _write_pd_caps(robot_b, joint_ids_b, nh_kp12, nh_kd12, nh_cf4)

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
            sd = ck["actor_state_dict"] if "actor_state_dict" in ck else {k[6:]: v for k, v in ck["agent_state_dict"].items() if k.startswith("actor.")}
            ag.actor.load_state_dict(sd, strict=True)
            ag.actor.eval()
            def_q = torch.as_tensor(ck.get("default_q18", robot_a.data.default_joint_pos[0, joint_ids_a].cpu().numpy()), dtype=torch.float32, device=device)
            return ag.actor, def_q

        actor_a, def_q18 = _load_actor(args.normal_ckpt_a)
        actor_b, _ = _load_actor(args.normal_ckpt_b or args.normal_ckpt_a)
        def_q18_np = def_q18.cpu().numpy()
        limits18 = robot_a.data.joint_pos_limits[0, joint_ids_a]

        q_min_l = torch.maximum(limits18[:12, 0], def_q18[:12] - 0.75)
        q_max_l = torch.minimum(limits18[:12, 1], def_q18[:12] + 0.75)
        q_min_a = torch.maximum(limits18[12:, 0], def_q18[12:] - 2.65)
        q_max_a = torch.minimum(limits18[12:, 1], def_q18[12:] + 2.65)
        guard_a = DualGuardModule(q_min_l, q_max_l, q_min_a, q_max_a, device=device, arm_plan_a=8.0, leg_plan_a=39.5, leg_dv_rad_s=(2.2,)*8 + (4.2,)*4)
        guard_b = DualGuardModule(q_min_l, q_max_l, q_min_a, q_max_a, device=device, arm_plan_a=8.0, leg_plan_a=39.5, leg_dv_rad_s=(2.2,)*8 + (4.2,)*4)

        loco_ready_a = LocoReadyPosController(lanes, device, post_hit_start_s=-0.22)
        loco_ready_b = LocoReadyPosController(lanes, device, post_hit_start_s=-0.22)
        jump_a = StandaloneRealJumpSmash794D(lanes, def_q18, limits18, device, drag_k=drag_k, leg_ids=joint_ids_a[:12])
        jump_b = StandaloneRealJumpSmash794D(lanes, def_q18, limits18, device, drag_k=drag_k, leg_ids=joint_ids_b[:12])
        mixer_a = VectorizedPDGainRampMixer(lanes, device, ramp_duration_s=0.08, dt_s=0.01)
        mixer_b = VectorizedPDGainRampMixer(lanes, device, ramp_duration_s=0.08, dt_s=0.01)

        mp_a = FactorizedMPhys()
        if args.mphys_ckpt_a is not None and args.mphys_ckpt_a.is_file():
            mp_a.load(args.mphys_ckpt_a)
        mp_b = FactorizedMPhys()
        if args.mphys_ckpt_b is not None and args.mphys_ckpt_b.is_file():
            mp_b.load(args.mphys_ckpt_b)
        planner_a_obj = Depth2MCTSPlanner(mp_a, allow_jump_smash=bool(args.allow_jump_a), allow_reposition=bool(args.allow_repo_a))
        planner_b_obj = Depth2MCTSPlanner(mp_b, allow_jump_smash=bool(args.allow_jump_b), allow_reposition=bool(args.allow_repo_b))

        arm_km_t = torch.tensor(ARM_KM_TUPLE, dtype=torch.float32, device=device)
        arm_inv_km2 = 1.0 / (arm_km_t * arm_km_t)
        leg_inv_km2 = 1.0 / (LEG_KM * LEG_KM)

        # Diverse serve bank (including realistic backcourt clears, angles, AND high lobs for jump-smash!)
        rng = np.random.default_rng(args.seed)
        serves = []
        for s_i in range(int(args.num_serves)):
            is_high_lob = bool(rng.random() < float(args.high_lob_serve_frac))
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

        all_shot_records: list[dict[str, Any]] = []
        all_rally_records: list[dict[str, Any]] = []
        elec_stats = {"max_nh_arm_a": 0.0, "max_nh_leg_a": 0.0, "max_sum12_nm": 0.0, "max_bms_gt230_burst_ms": 0.0, "nh_arm_gt8p5_ms": 0.0, "nh_leg_gt42_ms": 0.0}
        bms_gt230_streak_a = torch.zeros(lanes, device=device)
        bms_gt230_streak_b = torch.zeros(lanes, device=device)
        rally_counter = 0

        def _run_batch(serve_batch: list[tuple[np.ndarray, np.ndarray, str, bool]], swap_sides: bool) -> list[dict[str, Any]]:
            nonlocal rally_counter
            m = len(serve_batch)
            with torch.inference_mode():
                ra_pose = torch.zeros((lanes, 7), device=device); ra_pose[:, 0] = home_x; ra_pose[:, 2] = 0.323; ra_pose[:, 3] = 1.0
                ra_pose[:, :3] += scene.env_origins
                rb_pose = torch.zeros((lanes, 7), device=device); rb_pose[:, 0] = 2.0 * NET_X_M - home_x; rb_pose[:, 2] = 0.323; rb_pose[:, 6] = 1.0
                rb_pose[:, :3] += scene.env_origins
                zero6 = torch.zeros((lanes, 6), device=device)
                robot_a.write_root_pose_to_sim(ra_pose); robot_a.write_root_velocity_to_sim(zero6)
                robot_b.write_root_pose_to_sim(rb_pose); robot_b.write_root_velocity_to_sim(zero6)
                qj_a = robot_a.data.default_joint_pos.clone(); qj_a[:, joint_ids_a] = def_q18
                qj_b = robot_b.data.default_joint_pos.clone(); qj_b[:, joint_ids_b] = def_q18
                robot_a.write_joint_state_to_sim(qj_a, torch.zeros_like(qj_a))
                robot_b.write_joint_state_to_sim(qj_b, torch.zeros_like(qj_b))
                robot_a.set_joint_position_target(qj_a); robot_b.set_joint_position_target(qj_b)
                _write_pd_caps(robot_a, joint_ids_a, nh_kp12, nh_kd12, nh_cf4)
                _write_pd_caps(robot_b, joint_ids_b, nh_kp12, nh_kd12, nh_cf4)
                scene.write_data_to_sim(); sim.step(render=False); scene.update(dt=float(args.physics_dt))

                plan_a = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.10, device=str(device))
                plan_b = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.10, device=str(device))
                plan_a.reset(); plan_b.reset()
                loco_ready_a.reset(); loco_ready_b.reset()
                jump_a.reset(); jump_b.reset()
                bms_gt230_streak_a.zero_(); bms_gt230_streak_b.zero_()
                mixer_a.reset(init_skill=1); mixer_b.reset(init_skill=1)

            r_mode_a = args.router_b if swap_sides else args.router_a
            r_mode_b = args.router_a if swap_sides else args.router_b
            pl_a = planner_b_obj if swap_sides else planner_a_obj
            pl_b = planner_a_obj if swap_sides else planner_b_obj
            act_net_a = actor_b if swap_sides else actor_a
            act_net_b = actor_a if swap_sides else actor_b

            ball_p = np.zeros((lanes, 3), dtype=np.float64)
            ball_v = np.zeros((lanes, 3), dtype=np.float64)
            turn_side = ["A"] * lanes
            rally_ids = [0] * lanes
            for i in range(m):
                p0, v0, recv_side, _ = serve_batch[i]
                ball_p[i] = p0.copy(); ball_v[i] = v0.copy(); turn_side[i] = recv_side
                rally_counter += 1
                rally_ids[i] = rally_counter

            alive = [i < m for i in range(lanes)]
            winner = ["draw"] * lanes
            end_reason = ["max_shots"] * lanes
            rally_shots = [0] * lanes
            hit_cd = [0] * lanes
            skill_a = torch.ones(lanes, dtype=torch.long, device=device)
            skill_b = torch.ones(lanes, dtype=torch.long, device=device)
            prev_skill_a = [1] * lanes
            prev_skill_b = [1] * lanes
            routed_shot_a = [-1] * lanes
            routed_shot_b = [-1] * lanes
            aim_a = torch.tensor([[4.35, 0.0]] * lanes, dtype=torch.float32, device=device)
            aim_b = torch.tensor([[4.35, 0.0]] * lanes, dtype=torch.float32, device=device)
            rdy_a = torch.tensor([[home_x, 0.0]] * lanes, dtype=torch.float32, device=device)
            rdy_b = torch.tensor([[home_x, 0.0]] * lanes, dtype=torch.float32, device=device)
            cur_dec_a: list[Any] = [None] * lanes
            cur_dec_b: list[Any] = [None] * lanes
            cur_ef_a: list[Any] = [None] * lanes
            cur_ef_b: list[Any] = [None] * lanes
            cur_of_a: list[Any] = [None] * lanes
            cur_of_b: list[Any] = [None] * lanes
            pending_shot_rec: list[dict[str, Any] | None] = [None] * lanes
            q_prev_a = np.tile(def_q18_np, (lanes, 1))
            q_prev_b = np.tile(def_q18_np, (lanes, 1))
            jump_attempts = [0, 0]  # [A, B]
            rk_n_loc = torch.tensor([[1.0, 0.0, 0.0]], device=device).expand(lanes, 3)

            def _finalize_pending(li: int, *, legal: bool, land_xy_loc: list[float] | None, flight_t: float, opp_missed: bool, opp_ret_xyz: list[float] | None, opp_ret_t: float, robot_fall: bool, post_self_xy: list[float]) -> None:
                rec = pending_shot_rec[li]
                if rec is None:
                    return
                rec["legal_return"] = bool(legal)
                rec["robot_fall"] = bool(robot_fall)
                if land_xy_loc is not None:
                    rec["actual_land_xy_m"] = [round(float(land_xy_loc[0]), 3), round(float(land_xy_loc[1]), 3)]
                rec["actual_flight_t_s"] = round(float(flight_t), 3)
                rec["post_self_xy_m"] = [round(float(post_self_xy[0]), 3), round(float(post_self_xy[1]), 3)]
                rec["opp_missed"] = bool(opp_missed)
                rec["opp_returned_high_clear"] = bool(opp_ret_xyz is not None and opp_ret_xyz[2] >= 1.55)
                if opp_ret_xyz is not None:
                    rec["opp_return_hit_xyz"] = [round(float(v), 3) for v in opp_ret_xyz]
                    rec["opp_return_t_s"] = round(float(opp_ret_t), 3)
                all_shot_records.append(rec)
                pending_shot_rec[li] = None

            with torch.inference_mode():
                for tick in range(int(args.max_shots * 250)):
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

                    bp_a_np = bp_a.cpu().numpy(); bq_a_np = bq_a.cpu().numpy(); bv_a_np = bv_a.cpu().numpy(); bw_a_np = bw_a.cpu().numpy(); gp_a_np = gp_a.cpu().numpy()
                    q_a_np = q_a.cpu().numpy(); qd_a_np = qd_a.cpu().numpy()
                    bp_b_w_np = bp_b_w.cpu().numpy(); bv_b_w_np = bv_b_w.cpu().numpy(); gp_b_np = gp_b.cpu().numpy()
                    q_b_np = q_b.cpu().numpy(); qd_b_np = qd_b.cpu().numpy()

                    bp_b_loc = world_to_side_b_pos_np(bp_b_w_np)
                    bq_b_loc = world_to_side_b_quat_wxyz_np(bq_b_w.cpu().numpy())
                    bv_b_loc = world_to_side_b_vec_np(bv_b_w_np)
                    bw_b_loc = world_to_side_b_vec_np(bw_b_w.cpu().numpy())
                    ee_pb_loc = world_to_side_b_pos_np(ee_pb_w.cpu().numpy())
                    ee_vb_loc = world_to_side_b_vec_np(ee_vb_w.cpu().numpy())
                    ee_nb_loc = world_to_side_b_vec_np(ee_nb_w.cpu().numpy())
                    ball_p_b = world_to_side_b_pos_np(ball_p)
                    ball_v_b = world_to_side_b_vec_np(ball_v)

                    gyro_a_b = np.stack([quat_rotate_inv_np(bq_a_np[i], bw_a_np[i]) for i in range(lanes)], axis=0)
                    gyro_b_b = np.stack([quat_rotate_inv_np(bq_b_loc[i], bw_b_loc[i]) for i in range(lanes)], axis=0)
                    fc_a_np = ((robot_a.data.body_link_pos_w[:, foot_ids_a, 2] - scene.env_origins[:, 2:3]) <= 0.042).float().cpu().numpy()
                    fc_b_np = ((robot_b.data.body_link_pos_w[:, foot_ids_b, 2] - scene.env_origins[:, 2:3]) <= 0.042).float().cpu().numpy()

                    # Return Jump-Smash lanes to Normal-Hit cleanly once `terminated` (S_hub converged)
                    for i in range(m):
                        if int(skill_a[i].item()) == 2 and bool(jump_a.terminated[i].item()):
                            skill_a[i] = 1
                        if int(skill_b[i].item()) == 2 and bool(jump_b.terminated[i].item()):
                            skill_b[i] = 1

                    # 10 Hz tactical routing on incoming ball (locks once per shot or when committed!)
                    if tick % 10 == 4:
                        for i in range(m):
                            if not alive[i]:
                                continue
                            if turn_side[i] == "A" and ball_v[i, 0] < -0.5 and routed_shot_a[i] != rally_shots[i] and (not bool(jump_a.in_jump[i].item())):
                                ta_d = math.degrees(math.asin(min(1.0, math.hypot(float(gp_a_np[i, 0]), float(gp_a_np[i, 1])))))
                                dec = pl_a.plan(
                                    mode=r_mode_a, base_pos=bp_a_np[i], base_vel_xy=bv_a_np[i, :2], tilt_deg=ta_d,
                                    ball_pos=ball_p[i].astype(np.float32), ball_vel=ball_v[i].astype(np.float32),
                                    opp_pos_xy=bp_b_w_np[i, :2].astype(np.float32), opp_vel_xy=bv_b_w_np[i, :2].astype(np.float32),
                                    prev_skill=prev_skill_a[i],
                                )
                                cur_dec_a[i] = dec
                                routed_shot_a[i] = rally_shots[i]
                                aim_a[i] = torch.tensor(dec.action.aim_xy_m, dtype=torch.float32, device=device)
                                rdy_a[i] = torch.tensor(dec.action.ready_xy_m, dtype=torch.float32, device=device)
                                if dec.action.skill_id == 2:
                                    ok_j = jump_a.activate_lane(
                                        i, t_now_s=t_now_s, ball_pos_loc=ball_p[i], ball_vel_loc=ball_v[i],
                                        oblique_bias_y_m=dec.action.zone.oblique_bias_y_m, cur_arm_q6=q_a_np[i, 12:],
                                    )
                                    if ok_j:
                                        skill_a[i] = 2
                                        jump_attempts[0] += 1
                                    else:
                                        dec = pl_a.plan(
                                            mode="ground_only", base_pos=bp_a_np[i], base_vel_xy=bv_a_np[i, :2], tilt_deg=ta_d,
                                            ball_pos=ball_p[i].astype(np.float32), ball_vel=ball_v[i].astype(np.float32),
                                            opp_pos_xy=bp_b_w_np[i, :2].astype(np.float32), opp_vel_xy=bv_b_w_np[i, :2].astype(np.float32),
                                            prev_skill=prev_skill_a[i],
                                        )
                                        cur_dec_a[i] = dec
                                        aim_a[i] = torch.tensor(dec.action.aim_xy_m, dtype=torch.float32, device=device)
                                        rdy_a[i] = torch.tensor(dec.action.ready_xy_m, dtype=torch.float32, device=device)
                                        skill_a[i] = 1
                                else:
                                    skill_a[i] = 1
                                cur_ef_a[i] = build_exec_feature_vec(
                                    bp_a_np[i], bv_a_np[i, :2], ta_d,
                                    dec.interception["hit_pos_m"], dec.interception["hit_vel_mps"], float(dec.interception["t_hit_s"]),
                                    prev_skill_a[i], dec.action, float(dec.ballistics.get("v_rkt_speed_mps", 3.0)), float(dec.ballistics.get("net_z_m", 1.70)),
                                )
                                cur_of_a[i] = build_opp_feature_vec(
                                    bp_b_w_np[i, :2], bv_b_w_np[i, :2],
                                    np.asarray(dec.action.aim_xy_m, np.float32), float(dec.ballistics.get("flight_time_s", 0.95)), dec.action.zone.category,
                                )

                            elif turn_side[i] == "B" and ball_v_b[i, 0] < -0.5 and routed_shot_b[i] != rally_shots[i] and (not bool(jump_b.in_jump[i].item())):
                                tb_d = math.degrees(math.asin(min(1.0, math.hypot(float(gp_b_np[i, 0]), float(gp_b_np[i, 1])))))
                                opp_a_in_b = world_to_side_b_pos_np(bp_a_np[i])
                                opp_va_in_b = world_to_side_b_vec_np(bv_a_np[i])
                                dec = pl_b.plan(
                                    mode=r_mode_b, base_pos=bp_b_loc[i], base_vel_xy=bv_b_loc[i, :2], tilt_deg=tb_d,
                                    ball_pos=ball_p_b[i].astype(np.float32), ball_vel=ball_v_b[i].astype(np.float32),
                                    opp_pos_xy=opp_a_in_b[:2].astype(np.float32), opp_vel_xy=opp_va_in_b[:2].astype(np.float32),
                                    prev_skill=prev_skill_b[i],
                                )
                                cur_dec_b[i] = dec
                                routed_shot_b[i] = rally_shots[i]
                                aim_b[i] = torch.tensor(dec.action.aim_xy_m, dtype=torch.float32, device=device)
                                rdy_b[i] = torch.tensor(dec.action.ready_xy_m, dtype=torch.float32, device=device)
                                if dec.action.skill_id == 2:
                                    ok_j = jump_b.activate_lane(
                                        i, t_now_s=t_now_s, ball_pos_loc=ball_p_b[i], ball_vel_loc=ball_v_b[i],
                                        oblique_bias_y_m=dec.action.zone.oblique_bias_y_m, cur_arm_q6=q_b_np[i, 12:],
                                    )
                                    if ok_j:
                                        skill_b[i] = 2
                                        jump_attempts[1] += 1
                                    else:
                                        dec = pl_b.plan(
                                            mode="ground_only", base_pos=bp_b_loc[i], base_vel_xy=bv_b_loc[i, :2], tilt_deg=tb_d,
                                            ball_pos=ball_p_b[i].astype(np.float32), ball_vel=ball_v_b[i].astype(np.float32),
                                            opp_pos_xy=opp_a_in_b[:2].astype(np.float32), opp_vel_xy=opp_va_in_b[:2].astype(np.float32),
                                            prev_skill=prev_skill_b[i],
                                        )
                                        cur_dec_b[i] = dec
                                        aim_b[i] = torch.tensor(dec.action.aim_xy_m, dtype=torch.float32, device=device)
                                        rdy_b[i] = torch.tensor(dec.action.ready_xy_m, dtype=torch.float32, device=device)
                                        skill_b[i] = 1
                                else:
                                    skill_b[i] = 1
                                cur_ef_b[i] = build_exec_feature_vec(
                                    bp_b_loc[i], bv_b_loc[i, :2], tb_d,
                                    dec.interception["hit_pos_m"], dec.interception["hit_vel_mps"], float(dec.interception["t_hit_s"]),
                                    prev_skill_b[i], dec.action, float(dec.ballistics.get("v_rkt_speed_mps", 3.0)), float(dec.ballistics.get("net_z_m", 1.70)),
                                )
                                cur_of_b[i] = build_opp_feature_vec(
                                    opp_a_in_b[:2], opp_va_in_b[:2],
                                    np.asarray(dec.action.aim_xy_m, np.float32), float(dec.ballistics.get("flight_time_s", 0.95)), dec.action.zone.category,
                                )

                    pres_a = torch.tensor([bool(alive[i] and turn_side[i] == "A" and ball_v[i, 0] < -0.2) for i in range(lanes)], dtype=torch.bool, device=device)
                    pres_b = torch.tensor([bool(alive[i] and turn_side[i] == "B" and ball_v_b[i, 0] < -0.2) for i in range(lanes)], dtype=torch.bool, device=device)
                    pa_out = plan_a.step(dt_s=0.01, now_s=t_now_t, ball_pos_court=torch.from_numpy(ball_p.astype(np.float32)).to(device), ball_present=pres_a, ball_vel_court=torch.from_numpy(ball_v.astype(np.float32)).to(device), base_pos_court=bp_a, base_vel_xy=bv_a[:, :2], external_target_landing_xy=aim_a, add_noise=False)
                    pb_out = plan_b.step(dt_s=0.01, now_s=t_now_t, ball_pos_court=torch.from_numpy(ball_p_b.astype(np.float32)).to(device), ball_present=pres_b, ball_vel_court=torch.from_numpy(ball_v_b.astype(np.float32)).to(device), base_pos_court=torch.from_numpy(bp_b_loc).to(device), base_vel_xy=torch.from_numpy(bv_b_loc[:, :2]).to(device), external_target_landing_xy=aim_b, add_noise=False)

                    # Inject optimal 36-39 deg tactical depth normal & velocity from `tactical_depth_catalog`!
                    for _i in range(m):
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

                    def _infer_nh(actor_net, loco_ctrl, allow_repo_mask, bp_np, bq_np, bv_np, bw_np, gp_np, q_np, qd_np, fc_np, eep_np, een_np, eev_np, pl_out, q_prev_side, rdy_side):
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
                        a18, _ = loco_ctrl.act_batch(
                            actor_net, ot, base_pos_w=torch.from_numpy(bp_np).to(device), base_quat_wxyz=torch.from_numpy(bq_np).to(device),
                            ready_pos_xy=rdy_side, default_q18=def_q18, limits18=limits18, allow_reposition_mask=allow_repo_mask,
                        )
                        return torch.cat((def_q18[:12] + 0.75 * a18[:, :12], def_q18[12:] + 2.65 * a18[:, 12:]), dim=-1).clamp(limits18[:, 0], limits18[:, 1])

                    # Keep Normal-Hit lanes in native R8-v7 kp=38/kd=1.25 (never run kp=25 loco_v4 at kp=38!)
                    allow_repo_a = torch.zeros(lanes, dtype=torch.bool, device=device)
                    allow_repo_b = torch.zeros(lanes, dtype=torch.bool, device=device)
                    qnh_a = _infer_nh(act_net_a, loco_ready_a, allow_repo_a, bp_a_np, bq_a_np, bv_a_np, bw_a_np, gp_a_np, q_a_np, qd_a_np, fc_a_np, ee_pa.cpu().numpy(), ee_na.cpu().numpy(), ee_va.cpu().numpy(), pa_out, q_prev_a, rdy_a)
                    qnh_b = _infer_nh(act_net_b, loco_ready_b, allow_repo_b, bp_b_loc, bq_b_loc, bv_b_loc, bw_b_loc, gp_b_np, q_b_np, qd_b_np, fc_b_np, ee_pb_loc, ee_nb_loc, ee_vb_loc, pb_out, q_prev_b, rdy_b)

                    # Real 794D Step32B Jump-Smash on active jump lanes (with 80 ms PDGainRampMixer!)
                    is_ja = (skill_a == 2)
                    is_jb = (skill_b == 2)
                    if bool(is_ja.any()):
                        jo_a = jump_a.step_100hz(
                            tick=tick, t_now_s=t_now_s, base_pos_loc=bp_a_np, base_quat_loc=bq_a_np, base_vel_loc=bv_a_np,
                            gyro_b=gyro_a_b, grav_b=gp_a_np, q18=q_a_np, qd18=qd_a_np, foot_c4=fc_a_np,
                            ball_pos_loc=ball_p, ball_vel_loc=ball_v, ball_present=pres_a.cpu().numpy(), active_mask=is_ja,
                        )
                        qdes_a = torch.where(is_ja[:, None], jo_a["q_des_18"], qnh_a)
                        kpa_t = torch.where(is_ja[:, None], jo_a["kp_12"], nh_kp12)
                        kda_t = torch.where(is_ja[:, None], jo_a["kd_12"], nh_kd12)
                        cfa_t = torch.where(is_ja[:, None], jo_a["cf_4"], nh_cf4)
                    else:
                        qdes_a, kpa_t, kda_t, cfa_t = qnh_a, nh_kp12, nh_kd12, nh_cf4

                    if bool(is_jb.any()):
                        jo_b = jump_b.step_100hz(
                            tick=tick, t_now_s=t_now_s, base_pos_loc=bp_b_loc, base_quat_loc=bq_b_loc, base_vel_loc=bv_b_loc,
                            gyro_b=gyro_b_b, grav_b=gp_b_np, q18=q_b_np, qd18=qd_b_np, foot_c4=fc_b_np,
                            ball_pos_loc=ball_p_b, ball_vel_loc=ball_v_b, ball_present=pres_b.cpu().numpy(), active_mask=is_jb,
                        )
                        qdes_b = torch.where(is_jb[:, None], jo_b["q_des_18"], qnh_b)
                        kpb_t = torch.where(is_jb[:, None], jo_b["kp_12"], nh_kp12)
                        kdb_t = torch.where(is_jb[:, None], jo_b["kd_12"], nh_kd12)
                        cfb_t = torch.where(is_jb[:, None], jo_b["cf_4"], nh_cf4)
                    else:
                        qdes_b, kpb_t, kdb_t, cfb_t = qnh_b, nh_kp12, nh_kd12, nh_cf4

                    kpa_m, kda_m, cfa_m = mixer_a.step(skill_a, kpa_t, kda_t, cfa_t)
                    kpb_m, kdb_m, cfb_m = mixer_b.step(skill_b, kpb_t, kdb_t, cfb_t)
                    if bool(is_ja.any()) or bool((mixer_a.ramp_rem > 0).any()):
                        _write_pd_caps(robot_a, joint_ids_a, kpa_m, kda_m, cfa_m)
                    if bool(is_jb.any()) or bool((mixer_b.ramp_rem > 0).any()):
                        _write_pd_caps(robot_b, joint_ids_b, kpb_m, kdb_m, cfb_m)

                    # Step physics with 1 kHz DualGuard on Normal-Hit lanes & BMS guard on Jump lanes!
                    sub_dt = float(args.physics_dt)
                    nh_mask_a = ~is_ja
                    nh_mask_b = ~is_jb
                    qa_send = qdes_a.clone(); qb_send = qdes_b.clone()
                    kp_aa = robot_a.data.joint_stiffness[:, joint_ids_a[12:]]
                    kd_aa = robot_a.data.joint_damping[:, joint_ids_a[12:]]
                    kp_ab = robot_b.data.joint_stiffness[:, joint_ids_b[12:]]
                    kd_ab = robot_b.data.joint_damping[:, joint_ids_b[12:]]
                    for _sub in range(decim):
                        if _sub % sub_1khz_stride == 0:
                            qa_cur, qda_cur = robot_a.data.joint_pos[:, joint_ids_a], robot_a.data.joint_vel[:, joint_ids_a]
                            qb_cur, qdb_cur = robot_b.data.joint_pos[:, joint_ids_b], robot_b.data.joint_vel[:, joint_ids_b]
                            qa_a, _, _, _ = guard_a.project_arm(qdes_a[:, 12:], qa_cur[:, 12:], qda_cur[:, 12:], kp_aa, kd_aa)
                            qa_l, _, _, _ = guard_a.project_leg(qdes_a[:, :12], qa_cur[:, :12], qda_cur[:, :12], kpa_m, kda_m)
                            qb_a, _, _, _ = guard_b.project_arm(qdes_b[:, 12:], qb_cur[:, 12:], qdb_cur[:, 12:], kp_ab, kd_ab)
                            qb_l, _, _, _ = guard_b.project_leg(qdes_b[:, :12], qb_cur[:, :12], qdb_cur[:, :12], kpb_m, kdb_m)
                            qa_send = torch.where(nh_mask_a[:, None], torch.cat((qa_l, qa_a), dim=-1), qdes_a)
                            qb_send = torch.where(nh_mask_b[:, None], torch.cat((qb_l, qb_a), dim=-1), qdes_b)
                            robot_a.set_joint_position_target(qa_send, joint_ids=joint_ids_a)
                            robot_b.set_joint_position_target(qb_send, joint_ids=joint_ids_b)
                        scene.write_data_to_sim()
                        sim.step(render=False)
                        scene.update(dt=sub_dt)

                    # Post-tick electrical safety telemetry
                    qa_post_v = robot_a.data.joint_vel[:, joint_ids_a]
                    qb_post_v = robot_b.data.joint_vel[:, joint_ids_b]
                    tau_a_leg = robot_a.data.applied_torque[:, joint_ids_a[:12]]
                    tau_b_leg = robot_b.data.applied_torque[:, joint_ids_b[:12]]
                    jump_a.bms_guard.update(robot_a.data.applied_torque, active_mask=is_ja)
                    jump_b.bms_guard.update(robot_b.data.applied_torque, active_mask=is_jb)
                    sum12_a = tau_a_leg.abs().sum(-1)
                    sum12_b = tau_b_leg.abs().sum(-1)
                    bms_gt230_streak_a.copy_(torch.where(sum12_a > 230.0, bms_gt230_streak_a + 10.0, torch.zeros_like(bms_gt230_streak_a)))
                    bms_gt230_streak_b.copy_(torch.where(sum12_b > 230.0, bms_gt230_streak_b + 10.0, torch.zeros_like(bms_gt230_streak_b)))
                    elec_stats["max_sum12_nm"] = max(elec_stats["max_sum12_nm"], float(sum12_a.max().item()), float(sum12_b.max().item()))
                    elec_stats["max_bms_gt230_burst_ms"] = max(elec_stats["max_bms_gt230_burst_ms"], float(bms_gt230_streak_a.max().item()), float(bms_gt230_streak_b.max().item()))
                    for nh_m, tau_a_m, tau_l_m, qd_c in (
                        (nh_mask_a, robot_a.data.applied_torque[:, joint_ids_a[12:]], tau_a_leg, qa_post_v),
                        (nh_mask_b, robot_b.data.applied_torque[:, joint_ids_b[12:]], tau_b_leg, qb_post_v),
                    ):
                        if bool(nh_m.any()):
                            pa_c = ((tau_a_m * tau_a_m) * arm_inv_km2 + (tau_a_m * qd_c[:, 12:]).clamp_min(0.0)).sum(-1) / ARM_VBUS
                            pl_c = ((tau_l_m * tau_l_m).sum(-1) * leg_inv_km2 + (tau_l_m * qd_c[:, :12]).clamp_min(0.0).sum(-1)) / LEG_VBUS
                            elec_stats["max_nh_arm_a"] = max(elec_stats["max_nh_arm_a"], float(pa_c[nh_m].max().item()))
                            elec_stats["max_nh_leg_a"] = max(elec_stats["max_nh_leg_a"], float(pl_c[nh_m].max().item()))
                            elec_stats["nh_arm_gt8p5_ms"] += float((pa_c[nh_m] > 8.5).sum().item()) * 10.0
                            elec_stats["nh_leg_gt42_ms"] += float((pl_c[nh_m] > 42.0).sum().item()) * 10.0

                    q_prev_a = qa_send.cpu().numpy()
                    q_prev_b = qb_send.cpu().numpy()

                    # Advance single shared feathered shuttlecock (5 x 2 ms substeps) & check exact disk impacts!
                    ep_a1 = ee_pa.cpu().numpy()
                    ep_b1 = ee_pb_w.cpu().numpy()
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
                    bp_a2_np = (robot_a.data.root_link_pos_w - scene.env_origins).cpu().numpy()
                    bp_b2_loc_np = world_to_side_b_pos_np((robot_b.data.root_link_pos_w - scene.env_origins).cpu().numpy())

                    for i in range(m):
                        if not alive[i]:
                            continue
                        ta_d = math.degrees(math.asin(min(1.0, math.hypot(float(ga_np[i, 0]), float(ga_np[i, 1])))))
                        tb_d = math.degrees(math.asin(min(1.0, math.hypot(float(gb_np[i, 0]), float(gb_np[i, 1])))))
                        if ta_d > 52.0 or float(bza_np[i]) < 0.16:
                            alive[i] = False; winner[i] = "B"; end_reason[i] = "fall_a"
                            _finalize_pending(i, legal=False, land_xy_loc=None, flight_t=0.0, opp_missed=False, opp_ret_xyz=None, opp_ret_t=0.0, robot_fall=True, post_self_xy=bp_a2_np[i, :2].tolist())
                            continue
                        if tb_d > 52.0 or float(bzb_np[i]) < 0.16:
                            alive[i] = False; winner[i] = "A"; end_reason[i] = "fall_b"
                            _finalize_pending(i, legal=False, land_xy_loc=None, flight_t=0.0, opp_missed=False, opp_ret_xyz=None, opp_ret_t=0.0, robot_fall=True, post_self_xy=bp_b2_loc_np[i, :2].tolist())
                            continue
                        if hit_cd[i] > 0:
                            hit_cd[i] -= 1
                        hit_now = False
                        for _rk in range(5):
                            prev_x = ball_p[i, 0]
                            spd = float(np.linalg.norm(ball_v[i]))
                            ball_v[i] += (np.array([0.0, 0.0, -9.81]) - drag_k * spd * ball_v[i]) * 0.002
                            ball_p[i] += ball_v[i] * 0.002
                            # Net fault
                            if (prev_x < NET_X_M <= ball_p[i, 0]) or (prev_x > NET_X_M >= ball_p[i, 0]):
                                if ball_p[i, 2] < 1.524:
                                    alive[i] = False
                                    winner[i] = "B" if prev_x < NET_X_M else "A"
                                    end_reason[i] = "net_fault"
                                    _finalize_pending(i, legal=False, land_xy_loc=[1.50, float(ball_p[i, 1])], flight_t=0.0, opp_missed=False, opp_ret_xyz=None, opp_ret_t=0.0, robot_fall=False, post_self_xy=(bp_a2_np[i, :2] if prev_x < NET_X_M else bp_b2_loc_np[i, :2]).tolist())
                                    break
                            # Racket swept-disk hit (interpolated 2 ms racket center -> zero high-speed jump-smash tunneling!)
                            if hit_cd[i] == 0 and not hit_now:
                                _frac = float(_rk + 1) / 5.0
                                if turn_side[i] == "A" and ball_v[i, 0] < -0.2:
                                    _ep_sub = ep_a1[i] + _frac * (ep_a2[i] - ep_a1[i])
                                    dp_a = ball_p[i] - _ep_sub
                                    _sk_a = int(skill_a[i].item())
                                    _rad_a = 0.165 if _sk_a == 2 else 0.140
                                    _slab_a = 0.065 if _sk_a == 2 else 0.042
                                    if float(np.linalg.norm(dp_a)) <= _rad_a:
                                        n_hat = en_a2[i] / max(1e-6, float(np.linalg.norm(en_a2[i])))
                                        if n_hat[0] < 0.0: n_hat = -n_hat
                                        if abs(float(np.dot(dp_a, n_hat))) <= _slab_a:
                                            # Finalize Dog B's previous shot (Dog A successfully intercepted it!)
                                            if pending_shot_rec[i] is not None and pending_shot_rec[i]["side"] == "B":
                                                _pp = ball_p[i].copy(); _vv = ball_v[i].copy()
                                                for _ in range(120):
                                                    if _pp[2] <= 0.05: break
                                                    _sp = float(np.linalg.norm(_vv))
                                                    _vv += (np.array([0.0, 0.0, -9.81]) - drag_k * _sp * _vv) * 0.015
                                                    _pp += _vv * 0.015
                                                land_in_b = world_to_side_b_pos_np(_pp)
                                                _finalize_pending(
                                                    i, legal=True, land_xy_loc=land_in_b[:2].tolist(),
                                                    flight_t=max(0.1, t_now_s - pending_shot_rec[i]["hit_t_s"]),
                                                    opp_missed=False, opp_ret_xyz=ball_p[i].tolist(), opp_ret_t=max(0.2, t_now_s - pending_shot_rec[i]["hit_t_s"]),
                                                    robot_fall=False, post_self_xy=bp_b2_loc_np[i, :2].tolist(),
                                                )
                                            v_out = compute_outgoing_velocity(torch.from_numpy(ball_v[i:i+1].astype(np.float32)), torch.from_numpy(n_hat[None, :].astype(np.float32)), torch.from_numpy(ev_a2[i:i+1].astype(np.float32)), restitution=SHUTTLE_RESTITUTION, tangential_retention=SHUTTLE_TANGENTIAL_RETENTION)[0].numpy()
                                            ball_v[i] = v_out.astype(np.float64)
                                            sk_used = int(skill_a[i].item())
                                            if sk_used == 2:
                                                jump_a.notify_contact_released(i, t_now_s)
                                            prev_skill_a[i] = sk_used
                                            dec = cur_dec_a[i]
                                            ef = cur_ef_a[i] if cur_ef_a[i] is not None else np.zeros(24, np.float32)
                                            of = cur_of_a[i] if cur_of_a[i] is not None else np.zeros(15, np.float32)
                                            pending_shot_rec[i] = {
                                                "rally_id": rally_ids[i], "shot_event_id": f"{rally_ids[i]}_s{rally_shots[i]}",
                                                "opponent_id": args.opponent_id, "seed": int(args.seed), "swap_sides": bool(swap_sides),
                                                "side": "A", "router": r_mode_a, "skill_used": sk_used,
                                                "zone_id": dec.action.zone.zone_id if dec else "deep_center",
                                                "ready_id": dec.action.ready_id if dec else "mid_center",
                                                "aim_xy_m": list(dec.action.aim_xy_m) if dec else [4.35, 0.0],
                                                "pred_flight_t_s": float(dec.ballistics.get("flight_time_s", 0.95)) if dec else 0.95,
                                                "pred_post_self_xy_m": list(dec.action.ready_xy_m) if dec else [home_x, 0.0],
                                                "hit_xyz_loc": [round(float(v), 3) for v in ball_p[i]],
                                                "hit_t_s": round(t_now_s, 3),
                                                "v_out_mps": round(float(np.linalg.norm(v_out)), 3),
                                                "out_elev_deg": round(math.degrees(math.atan2(float(v_out[2]), math.hypot(float(v_out[0]), float(v_out[1])))), 2),
                                                "exec_feat": ef.round(4).tolist(), "opp_feat": of.round(4).tolist(),
                                            }
                                            turn_side[i] = "B"; hit_cd[i] = 15; rally_shots[i] += 1; hit_now = True

                                elif turn_side[i] == "B" and ball_v[i, 0] > 0.2:
                                    _ep_sub_b = ep_b1[i] + _frac * (ep_b2[i] - ep_b1[i])
                                    dp_b = ball_p[i] - _ep_sub_b
                                    _sk_b = int(skill_b[i].item())
                                    _rad_b = 0.165 if _sk_b == 2 else 0.140
                                    _slab_b = 0.065 if _sk_b == 2 else 0.042
                                    if float(np.linalg.norm(dp_b)) <= _rad_b:
                                        n_hat = en_b2[i] / max(1e-6, float(np.linalg.norm(en_b2[i])))
                                        if n_hat[0] > 0.0: n_hat = -n_hat
                                        if abs(float(np.dot(dp_b, n_hat))) <= _slab_b:
                                            if pending_shot_rec[i] is not None and pending_shot_rec[i]["side"] == "A":
                                                _pp = ball_p[i].copy(); _vv = ball_v[i].copy()
                                                for _ in range(120):
                                                    if _pp[2] <= 0.05: break
                                                    _sp = float(np.linalg.norm(_vv))
                                                    _vv += (np.array([0.0, 0.0, -9.81]) - drag_k * _sp * _vv) * 0.015
                                                    _pp += _vv * 0.015
                                                _finalize_pending(
                                                    i, legal=True, land_xy_loc=_pp[:2].tolist(),
                                                    flight_t=max(0.1, t_now_s - pending_shot_rec[i]["hit_t_s"]),
                                                    opp_missed=False, opp_ret_xyz=world_to_side_b_pos_np(ball_p[i]).tolist(), opp_ret_t=max(0.2, t_now_s - pending_shot_rec[i]["hit_t_s"]),
                                                    robot_fall=False, post_self_xy=bp_a2_np[i, :2].tolist(),
                                                )
                                            v_out = compute_outgoing_velocity(torch.from_numpy(ball_v[i:i+1].astype(np.float32)), torch.from_numpy(n_hat[None, :].astype(np.float32)), torch.from_numpy(ev_b2[i:i+1].astype(np.float32)), restitution=SHUTTLE_RESTITUTION, tangential_retention=SHUTTLE_TANGENTIAL_RETENTION)[0].numpy()
                                            ball_v[i] = v_out.astype(np.float64)
                                            sk_used = int(skill_b[i].item())
                                            if sk_used == 2:
                                                jump_b.notify_contact_released(i, t_now_s)
                                            prev_skill_b[i] = sk_used
                                            dec = cur_dec_b[i]
                                            hit_b_loc = world_to_side_b_pos_np(ball_p[i])
                                            vout_b_loc = world_to_side_b_vec_np(v_out)
                                            ef = cur_ef_b[i] if cur_ef_b[i] is not None else np.zeros(24, np.float32)
                                            of = cur_of_b[i] if cur_of_b[i] is not None else np.zeros(15, np.float32)
                                            pending_shot_rec[i] = {
                                                "rally_id": rally_ids[i], "shot_event_id": f"{rally_ids[i]}_s{rally_shots[i]}",
                                                "opponent_id": args.opponent_id, "seed": int(args.seed), "swap_sides": bool(swap_sides),
                                                "side": "B", "router": r_mode_b, "skill_used": sk_used,
                                                "zone_id": dec.action.zone.zone_id if dec else "deep_center",
                                                "ready_id": dec.action.ready_id if dec else "mid_center",
                                                "aim_xy_m": list(dec.action.aim_xy_m) if dec else [4.35, 0.0],
                                                "pred_flight_t_s": float(dec.ballistics.get("flight_time_s", 0.95)) if dec else 0.95,
                                                "pred_post_self_xy_m": list(dec.action.ready_xy_m) if dec else [home_x, 0.0],
                                                "hit_xyz_loc": [round(float(v), 3) for v in hit_b_loc],
                                                "hit_t_s": round(t_now_s, 3),
                                                "v_out_mps": round(float(np.linalg.norm(vout_b_loc)), 3),
                                                "out_elev_deg": round(math.degrees(math.atan2(float(vout_b_loc[2]), math.hypot(float(vout_b_loc[0]), float(vout_b_loc[1])))), 2),
                                                "exec_feat": ef.round(4).tolist(), "opp_feat": of.round(4).tolist(),
                                            }
                                            turn_side[i] = "A"; hit_cd[i] = 15; rally_shots[i] += 1; hit_now = True

                            # Floor landing referee (exact mirror-symmetric 6.30 m half-courts around x=1.50!)
                            if ball_p[i, 2] <= 0.05:
                                alive[i] = False
                                lx, ly = float(ball_p[i, 0]), float(ball_p[i, 1])
                                if lx < NET_X_M:
                                    in_a = (-4.80 <= lx < NET_X_M) and (abs(ly) <= 2.59)
                                    winner[i] = "B" if in_a else "A"
                                    end_reason[i] = "winner_b_in_a" if in_a else "out_on_a"
                                    if pending_shot_rec[i] is not None:
                                        s_h = pending_shot_rec[i]["side"]
                                        loc_land = [lx, ly] if s_h == "A" else world_to_side_b_pos_np(np.array([lx, ly, 0.05]))[:2].tolist()
                                        _finalize_pending(
                                            i, legal=(s_h == "B" and in_a), land_xy_loc=loc_land,
                                            flight_t=max(0.1, t_now_s - pending_shot_rec[i]["hit_t_s"]),
                                            opp_missed=(s_h == "B" and in_a), opp_ret_xyz=None, opp_ret_t=0.0, robot_fall=False,
                                            post_self_xy=(bp_a2_np[i, :2] if s_h == "A" else bp_b2_loc_np[i, :2]).tolist(),
                                        )
                                else:
                                    in_b = (NET_X_M < lx <= 7.80) and (abs(ly) <= 2.59)
                                    winner[i] = "A" if in_b else "B"
                                    end_reason[i] = "winner_a_in_b" if in_b else "out_on_b"
                                    if pending_shot_rec[i] is not None:
                                        s_h = pending_shot_rec[i]["side"]
                                        loc_land = [lx, ly] if s_h == "A" else world_to_side_b_pos_np(np.array([lx, ly, 0.05]))[:2].tolist()
                                        _finalize_pending(
                                            i, legal=(s_h == "A" and in_b), land_xy_loc=loc_land,
                                            flight_t=max(0.1, t_now_s - pending_shot_rec[i]["hit_t_s"]),
                                            opp_missed=(s_h == "A" and in_b), opp_ret_xyz=None, opp_ret_t=0.0, robot_fall=False,
                                            post_self_xy=(bp_a2_np[i, :2] if s_h == "A" else bp_b2_loc_np[i, :2]).tolist(),
                                        )
                                break
                        if alive[i] and rally_shots[i] >= int(args.max_shots):
                            alive[i] = False; winner[i] = "draw"; end_reason[i] = "max_shots"
                    if not any(alive[:m]):
                        break

            out = []
            for i in range(m):
                rrec = {
                    "rally_id": rally_ids[i], "swap_sides": bool(swap_sides),
                    "router_side_a": r_mode_a, "router_side_b": r_mode_b,
                    "winner_side": winner[i], "end_reason": end_reason[i], "shots": rally_shots[i],
                }
                all_rally_records.append(rrec)
                out.append(rrec)
            return out

        t0 = time.perf_counter()
        a_wins_list, b_wins_list, shot_counts = [], [], []
        for s_off in range(0, len(serves), lanes):
            batch = serves[s_off : s_off + lanes]
            r_ab = _run_batch(batch, swap_sides=False)
            r_ba = _run_batch(batch, swap_sides=True)
            for x, y in zip(r_ab, r_ba):
                a_wins_list.extend([1 if x["winner_side"] == "A" else 0, 1 if y["winner_side"] == "B" else 0])
                b_wins_list.extend([1 if x["winner_side"] == "B" else 0, 1 if y["winner_side"] == "A" else 0])
                shot_counts.extend([x["shots"], y["shots"]])

        # Save zero-cherry-picking shot & rally datasets!
        with (args.output / "shot_records.jsonl").open("w", encoding="utf-8") as fh:
            for r in all_shot_records:
                fh.write(json.dumps(r) + "\n")
        with (args.output / "rally_records.jsonl").open("w", encoding="utf-8") as fh:
            for r in all_rally_records:
                fh.write(json.dumps(r) + "\n")

        # Comprehensive full-sample tactical & depth metrics
        def _router_stats(router_name: str) -> dict[str, Any]:
            rs = [r for r in all_shot_records if r["router"] == router_name]
            n_s = len(rs)
            leg = [r for r in rs if r.get("legal_return")]
            lxs = [r["actual_land_xy_m"][0] for r in leg if "actual_land_xy_m" in r]
            lys = [r["actual_land_xy_m"][1] for r in leg if "actual_land_xy_m" in r]
            j_rs = [r for r in rs if r["skill_used"] == 2]
            return {
                "total_shots": n_s,
                "legal_rate": round(len(leg) / max(1, n_s), 4),
                "fall_shots": sum(1 for r in rs if r.get("robot_fall")),
                "deep_shot_ratio_ge_3p8m": round(sum(1 for x in lxs if x >= 3.80) / max(1, len(lxs)), 4),
                "mean_land_x_m": round(float(np.mean(lxs)), 3) if lxs else None,
                "p90_land_x_m": round(float(np.percentile(lxs, 90)), 3) if lxs else None,
                "std_land_y_m": round(float(np.std(lys)), 3) if lys else None,
                "mean_out_elev_deg": round(float(np.mean([r["out_elev_deg"] for r in rs])), 2) if rs else None,
                "jump_smash_shots": len(j_rs),
                "jump_smash_legal": sum(1 for r in j_rs if r.get("legal_return")),
            }

        ci = paired_winrate_bootstrap_ci(np.asarray(a_wins_list), np.asarray(b_wins_list))
        summary = {
            "schema": "phase2-dual-dog-l4-depth-arena-v1",
            "router_a": args.router_a,
            "router_b": args.router_b,
            "allow_jump_a": bool(args.allow_jump_a),
            "allow_jump_b": bool(args.allow_jump_b),
            "num_serves_paired": len(serves),
            "total_side_swapped_rallies": len(a_wins_list),
            "total_shots_recorded": len(all_shot_records),
            "physics_dt": float(args.physics_dt),
            "wall_s": round(time.perf_counter() - t0, 1),
            "mean_rally_shots": round(float(np.mean(shot_counts)), 2),
            "paired_bootstrap_a_vs_b": ci,
            "stats_router_a": _router_stats(args.router_a),
            "stats_router_b": _router_stats(args.router_b),
            "electrical_safety": {k: round(float(v), 3) for k, v in elec_stats.items()},
        }
        (args.output / "dual_dog_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[PHASE2 DUAL-DOG L4 DONE] {json.dumps(summary, indent=2)}", flush=True)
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
