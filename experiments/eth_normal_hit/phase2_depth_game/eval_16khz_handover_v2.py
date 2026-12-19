#!/usr/bin/env python3
"""Phase 2 True 16 kHz PhysX Continuous Dual-Skill Handover Evaluator v2 (N->N, N->J, J->N, J->J).

Runs multi-batch independent 16 kHz 64-stringbed continuous handovers with ZERO robot resets between
Shot 0 and Shot 1 (`robot_reset_count = 0`), auditing:
  - Shot 0 & Shot 1 hit rate, legal return rate, fall rate, landing recovery rate per class (`N->N, N->J, J->N, J->J`)
  - Exact Wilson 95% confidence intervals for expanded independent samples (e.g., N=32/class = 128 pairs)
  - Electrical safety: peak 12-motor BMS `sum12` (Nm), `>225 Nm` duration (ms), post-guard arm/leg currents
  - Exact `N->J` / `J->J` takeoff entry kinematics `(pos_err, spd_xy, yaw_deg, tilt_deg)` for every lane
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

from eth_normal_hit.next_l41.eval_16khz_dual_skill_rally import _solve_launch_vel_to_target
from eth_normal_hit.next_l41.real_jump_adapter import (
    DEFAULT_BRIDGE_CKPT,
    DEFAULT_LOCO_CKPT,
    DEFAULT_STEP32B_CKPT,
    VectorizedPDGainRampMixer,
    ensure_allowed_jump_paths,
)
from eth_normal_hit.phase2_depth_game.real_jump_adapter_v2 import (
    VectorizedRealJumpSmash794DV2,
    reset_env_shot_latches,
)


def wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / float(n)
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    half = (z / den) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return [round(max(0.0, ctr - half), 4), round(min(1.0, ctr + half), 4)]


def _launch_clean_shot(env, lane_ids: list[int], p0_list: list[np.ndarray], v0_list: list[np.ndarray]) -> None:
    if not lane_ids:
        return
    dev = env.device
    ids_t = torch.tensor(lane_ids, dtype=torch.long, device=dev)
    reset_env_shot_latches(env, ids_t)
    pos_t = torch.as_tensor(np.stack(p0_list, axis=0), dtype=torch.float32, device=dev)
    vel_t = torch.as_tensor(np.stack(v0_list, axis=0), dtype=torch.float32, device=dev)
    env.initialize_rally_launch(ids_t, position=pos_t, velocity=vel_t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--normal-ckpt", type=Path, required=True)
    ap.add_argument("--normal-cfg", type=Path, required=True)
    ap.add_argument("--step32b-ckpt", type=Path, default=DEFAULT_STEP32B_CKPT)
    ap.add_argument("--bridge-ckpt", type=Path, default=DEFAULT_BRIDGE_CKPT)
    ap.add_argument("--loco-ckpt", type=Path, default=DEFAULT_LOCO_CKPT)
    ap.add_argument("--num-envs", type=int, default=32, help="Parallel 16 kHz lanes per batch (multiple of 4)")
    ap.add_argument("--batches", type=int, default=1, help="Independent seeded batches (e.g. 4 x 32 = 128 pairs -> 32/class)")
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
            MocapNormalHitCommandPlanner,
            assemble_single_actor_obs,
            inverse_map_prev_action,
        )
        from eth_normal_hit.eth_normal_hit_env import quat_rotate
        from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, NUM_COSTS, AsymmetricEthAgent
        from eth_normal_hit.next_l41.gpu_guards import DualGuardModule, ARM_KM_TUPLE, ARM_VBUS, LEG_KM, LEG_VBUS
        from eth_normal_hit.next_l41.ready_pos_residual import LocoReadyPosController
        from eth_normal_hit.shuttle_perception import classify_landing_zone

        device = torch.device("cuda:0")
        drag_k = 1.0 / 4.1
        lanes = int(args.num_envs)
        assert lanes % 4 == 0, "--num-envs must be multiple of 4"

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

        jump_ctrl = VectorizedRealJumpSmash794DV2(
            env, actor_ckpt=args.step32b_ckpt, bridge_ckpt=args.bridge_ckpt, loco_ckpt=args.loco_ckpt, drag_k=drag_k
        )
        pd_mixer = VectorizedPDGainRampMixer(lanes, device, ramp_duration_s=0.08, dt_s=0.01)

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
        loco_ready_ctrl = LocoReadyPosController(lanes, device, post_hit_start_s=-0.22, loco_ckpt=str(args.loco_ckpt))
        rkt_body_id = int(env.racket_body_id) if hasattr(env, "racket_body_id") else int(env.robot.find_bodies(["Racket"])[0][0])
        rkt_n_loc = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=device).expand(lanes, 3)

        default_q18_nh = torch.as_tensor(nh_ckpt.get("default_q18", env._sm_residual_default[0].cpu().numpy()), dtype=torch.float32, device=device)
        default_q18_nh_np = default_q18_nh.cpu().numpy()
        limits18 = env.robot.data.joint_pos_limits[0, env.joint_ids]
        q_min_leg = torch.maximum(limits18[:12, 0], default_q18_nh[:12] - 0.75)
        q_max_leg = torch.minimum(limits18[:12, 1], default_q18_nh[:12] + 0.75)
        q_min_arm = torch.maximum(limits18[12:, 0], default_q18_nh[12:] - 2.65)
        q_max_arm = torch.minimum(limits18[12:, 1], default_q18_nh[12:] + 2.65)
        dual_guard = DualGuardModule(q_min_leg, q_max_leg, q_min_arm, q_max_arm, device=device, arm_plan_a=8.0, leg_plan_a=39.5, leg_dv_rad_s=(2.2,)*8 + (4.2,)*4)
        arm_km_t = torch.tensor(ARM_KM_TUPLE, dtype=torch.float32, device=device)
        arm_inv_km2 = 1.0 / (arm_km_t * arm_km_t)
        leg_inv_km2 = 1.0 / (LEG_KM * LEG_KM)

        _, foot_names_ordered = env.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
        sensor_names = list(env.feet_contact.body_names)
        sensor_foot_perm = torch.tensor([sensor_names.index(nm) for nm in foot_names_ordered], dtype=torch.long, device=device)
        nh_planner = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.08, device=str(device))

        all_records: list[dict[str, Any]] = []
        max_sum12_nm = 0.0
        max_bms_burst_ms = 0
        max_post_arm_nh_a = 0.0
        max_post_leg_nh_a = 0.0
        t_start_wall = time.perf_counter()

        for batch_idx in range(int(args.batches)):
            b_seed = int(args.seed) + batch_idx * 997
            torch.manual_seed(b_seed)
            np.random.seed(b_seed)
            rng = np.random.default_rng(b_seed)

            with torch.inference_mode():
                obs_d, _ = env.reset()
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
                loco_ready_ctrl.reset()

                handover_types = ["N->N", "N->J", "J->N", "J->J"]
                lane_htype = [handover_types[i % 4] for i in range(lanes)]
                lane_shot_idx = [0] * lanes
                lane_alive = [True] * lanes
                lane_active_skill = torch.ones(lanes, dtype=torch.long, device=device)
                lane_prev_skill = [0] * lanes
                lane_ready_xy = torch.tensor([[0.42, 0.0]] * lanes, dtype=torch.float32, device=device)
                lane_aim_xy = torch.tensor([[3.35, 0.0]] * lanes, dtype=torch.float32, device=device)
                lane_shot_hit_seen = [False] * lanes
                lane_shot_launch_s = [0.0] * lanes
                lane_shot_done_s = [0.0] * lanes
                lane_ball_in_flight = [False] * lanes
                lane_pending_respawn = [False] * lanes
                lane_pending_post_jump_check = [False] * lanes
                lane_last_rec_idx = [-1] * lanes
                q_des_prev_np = np.tile(default_q18_nh_np, (lanes, 1))
                bms_consec = np.zeros(lanes, dtype=np.int32)

                def _spawn_shot(l_ids: list[int], t_now_s: float) -> None:
                    p0s, v0s = [], []
                    for li in l_ids:
                        s_idx = lane_shot_idx[li]
                        ht = lane_htype[li]
                        want_jump = (ht[0] == "J") if s_idx == 0 else (ht[-1] == "J")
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
                        lane_active_skill[li] = 2 if want_jump else 1
                    _launch_clean_shot(env, l_ids, p0s, v0s)
                    j_ids = [li for li in l_ids if int(lane_active_skill[li].item()) == 2]
                    if j_ids:
                        j_t = torch.tensor(j_ids, dtype=torch.long, device=device)
                        bp_loc = env.shuttle.data.root_pos_w - env.scene.env_origins
                        jump_ctrl.activate_lanes(
                            j_t, t_now=torch.full((lanes,), t_now_s, device=device),
                            ball_pos_local=bp_loc, ball_vel_w=env.shuttle.data.root_lin_vel_w,
                        )

                _spawn_shot(list(range(lanes)), 0.0)
                max_ticks = 820  # extra settle room so Shot 1 jump landing recovery is fully verified!

                for tick in range(max_ticks):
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

                    plan = nh_planner.step(
                        dt_s=0.01, now_s=t_now_t, ball_pos_court=s_pos, ball_present=s_pres,
                        ball_vel_court=s_vel, base_pos_court=b_pos, base_vel_xy=b_vel[:, :2],
                        external_target_landing_xy=lane_aim_xy, add_noise=False,
                    )
                    ee_p = d.body_link_pos_w[:, rkt_body_id] - env.scene.env_origins
                    ee_v = d.body_link_lin_vel_w[:, rkt_body_id]
                    ee_n = quat_rotate(d.body_link_quat_w[:, rkt_body_id], rkt_n_loc)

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
                    act_nh, _ = loco_ready_ctrl.act_batch(
                        nh_agent.actor, obs104_t, base_pos_w=b_pos, base_quat_wxyz=b_quat,
                        ready_pos_xy=lane_ready_xy, default_q18=default_q18_nh, limits18=limits18,
                        allow_reposition_mask=hit_seen_t,
                    )
                    q_des_nh = torch.cat(
                        (default_q18_nh[:12] + 0.75 * act_nh[:, :12], default_q18_nh[12:] + 2.65 * act_nh[:, 12:]),
                        dim=-1,
                    ).clamp(limits18[:, 0], limits18[:, 1])

                    is_jump_lane = (lane_active_skill == 2)
                    j_out = jump_ctrl.step_100hz(p_obs_794=p_obs_794, t_now=t_now_t, active_mask=is_jump_lane)

                    q_des_18 = torch.where(is_jump_lane[:, None], j_out["q_des_18"], q_des_nh)
                    kp_tgt = torch.where(is_jump_lane[:, None], j_out["kp_12"], torch.full((lanes, 12), 38.0, device=device))
                    kd_tgt = torch.where(is_jump_lane[:, None], j_out["kd_12"], torch.full((lanes, 12), 1.25, device=device))
                    cf_tgt = torch.where(is_jump_lane[:, None], j_out["cf_4"], torch.full((lanes, 4), 35.0, device=device))
                    kp_mix, kd_mix, cf_mix = pd_mixer.step(lane_active_skill, kp_tgt, kd_tgt, cf_tgt)

                    q_arm_safe, _, _, _ = dual_guard.project_arm(q_des_18[:, 12:], q18[:, 12:], qd18[:, 12:], 80.0, 4.0)
                    q_leg_safe, _, _, _ = dual_guard.project_leg(q_des_18[:, :12], q18[:, :12], qd18[:, :12], kp_mix, kd_mix)
                    q_des_final = torch.where(is_jump_lane[:, None], q_des_18, torch.cat((q_leg_safe, q_arm_safe), dim=-1))
                    q_des_prev_np = q_des_final.cpu().numpy()

                    act_sm = ((2.0 * (q_des_final - limits18[:, 0]) / (limits18[:, 1] - limits18[:, 0]).clamp_min(1e-6)) - 1.0).clamp(-1.0, 1.0)
                    update_leg_pd_and_calf_effort(env, act_state, kp_mix, kd_mix, cf_mix)

                    obs_next, _, _, _, _ = env.step(act_sm)
                    p_obs_794 = obs_next["policy"]
                    alive_t = torch.tensor(lane_alive, dtype=torch.bool, device=device)
                    jump_ctrl.bms_guard.update(env.robot.data.applied_torque, active_mask=alive_t)

                    # Electrical audit on alive lanes
                    tau_leg = env.robot.data.applied_torque[:, env.joint_ids[:12]]
                    tau_arm = env.robot.data.applied_torque[:, env.joint_ids[12:]]
                    qd_post = env.robot.data.joint_vel[:, env.joint_ids]
                    sum12_np = tau_leg.abs().sum(dim=-1).cpu().numpy()
                    nh_alive = alive_t & (~is_jump_lane)
                    if bool(alive_t.any()):
                        max_sum12_nm = max(max_sum12_nm, float(sum12_np[alive_t.cpu().numpy()].max()))
                        for li in range(lanes):
                            if lane_alive[li] and sum12_np[li] > 225.0:
                                bms_consec[li] += 10
                                max_bms_burst_ms = max(max_bms_burst_ms, int(bms_consec[li]))
                            else:
                                bms_consec[li] = 0
                    if bool(nh_alive.any()):
                        ta_nh = tau_arm[nh_alive]; qa_nh = qd_post[nh_alive, 12:]
                        tl_nh = tau_leg[nh_alive]; ql_nh = qd_post[nh_alive, :12]
                        pa_c = ((ta_nh * ta_nh) * arm_inv_km2 + (ta_nh * qa_nh).clamp_min(0.0)).sum(dim=-1) / ARM_VBUS
                        pl_c = ((tl_nh * tl_nh).sum(dim=-1) * leg_inv_km2 + (tl_nh * ql_nh).clamp_min(0.0).sum(dim=-1)) / LEG_VBUS
                        max_post_arm_nh_a = max(max_post_arm_nh_a, float(pa_c.max().item()))
                        max_post_leg_nh_a = max(max_post_leg_nh_a, float(pl_c.max().item()))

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
                        if (tilt_d > 55.0 and float(b_z2[li]) < 0.40) or float(b_z2[li]) < 0.120 or float(bf2[li]) > 1.0:
                            lane_alive[li] = False
                            if lane_pending_post_jump_check[li] and lane_last_rec_idx[li] >= 0:
                                all_records[lane_last_rec_idx[li]]["landing_recovered"] = False
                                all_records[lane_last_rec_idx[li]]["fall"] = True
                            else:
                                rec = {
                                    "batch": batch_idx, "lane": li, "shot": lane_shot_idx[li],
                                    "handover": lane_htype[li], "prev_skill": lane_prev_skill[li],
                                    "skill": int(lane_active_skill[li].item()),
                                    "hit": bool(lane_shot_hit_seen[li]), "legal": False,
                                    "fall": True, "landing_recovered": False,
                                    "tilt_deg": round(tilt_d, 2), "z_m": round(float(b_z2[li]), 3),
                                    "bg_force_n": round(float(bf2[li]), 2),
                                    **jump_ctrl.last_entry_diag[li],
                                }
                                all_records.append(rec)
                            continue

                        if lane_pending_post_jump_check[li]:
                            if bool(j_term[li]):
                                if lane_last_rec_idx[li] >= 0:
                                    all_records[lane_last_rec_idx[li]]["landing_recovered"] = True
                                lane_pending_post_jump_check[li] = False
                                lane_alive[li] = False
                            continue

                        if lane_ball_in_flight[li] and (not lane_shot_hit_seen[li]):
                            if bool(c_seen[li]) or (s_vel2[li, 0] > 1.5 and s_pos2[li, 0] < 1.50 and t_now_s > lane_shot_launch_s[li] + 0.15):
                                lane_shot_hit_seen[li] = True

                        if lane_ball_in_flight[li] and ((s_pos2[li, 2] <= 0.08 and t_now_s >= lane_shot_launch_s[li] + 0.25) or t_now_s >= lane_shot_done_s[li]):
                            land_x, land_y = float(s_pos2[li, 0]), float(s_pos2[li, 1])
                            legal = bool(lane_shot_hit_seen[li] and (1.50 <= land_x <= 7.80) and (abs(land_y) <= 2.59))
                            sk_used = int(lane_active_skill[li].item())
                            rec = {
                                "batch": batch_idx, "lane": li, "shot": lane_shot_idx[li],
                                "handover": lane_htype[li], "prev_skill": lane_prev_skill[li],
                                "skill": sk_used, "hit": bool(lane_shot_hit_seen[li]),
                                "legal": legal, "fall": False,
                                "landing_recovered": (True if sk_used == 1 else bool(j_term[li])),
                                "land_xy": [round(land_x, 3), round(land_y, 3)],
                                "zone_hit": classify_landing_zone(land_x, land_y, shuttle_physics_mode="eth_real") if legal else -1,
                                "tilt_deg": round(tilt_d, 2),
                                **(jump_ctrl.last_entry_diag[li] if sk_used == 2 else {}),
                            }
                            all_records.append(rec)
                            lane_last_rec_idx[li] = len(all_records) - 1
                            lane_prev_skill[li] = sk_used
                            lane_ball_in_flight[li] = False
                            lane_shot_idx[li] += 1
                            if lane_shot_idx[li] < 2:
                                lane_pending_respawn[li] = True
                            else:
                                if sk_used == 2 and not bool(j_term[li]):
                                    lane_pending_post_jump_check[li] = True
                                else:
                                    lane_alive[li] = False

                        if lane_pending_respawn[li] and lane_alive[li]:
                            sk_cur = int(lane_active_skill[li].item())
                            if sk_cur != 2 or bool(j_term[li]):
                                if sk_cur == 2:
                                    if lane_last_rec_idx[li] >= 0:
                                        all_records[lane_last_rec_idx[li]]["landing_recovered"] = True
                                    lane_active_skill[li] = 1
                                    jump_ctrl.reset(torch.tensor([li], dtype=torch.long, device=device))
                                lane_pending_respawn[li] = False
                                to_respawn.append(li)

                    if to_respawn:
                        _spawn_shot(to_respawn, t_now_s)
                    if not any(lane_alive):
                        break

                print(f"[BATCH {batch_idx+1}/{args.batches} DONE] records={len(all_records)} wall={time.perf_counter()-t_start_wall:.1f}s", flush=True)

        # Write full jsonl and aggregate summary
        with (args.output / "handover_records.jsonl").open("w", encoding="utf-8") as fh:
            for r in all_records:
                fh.write(json.dumps(r) + "\n")

        per_handover: dict[str, Any] = {}
        for ht in ["N->N", "N->J", "J->N", "J->J"]:
            rs = [r for r in all_records if r["handover"] == ht]
            s0 = [r for r in rs if r["shot"] == 0]
            s1 = [r for r in rs if r["shot"] == 1]
            s1_leg = sum(1 for r in s1 if r["legal"])
            s1_hit = sum(1 for r in s1 if r["hit"])
            s1_rec = sum(1 for r in s1 if r.get("landing_recovered", False) and not r["fall"])
            s1_falls = sum(1 for r in s1 if r["fall"])
            per_handover[ht] = {
                "shot0_n": len(s0),
                "shot0_hit": sum(1 for r in s0 if r["hit"]),
                "shot0_legal": sum(1 for r in s0 if r["legal"]),
                "shot1_n": len(s1),
                "shot1_hit": s1_hit,
                "shot1_legal": s1_leg,
                "shot1_legal_rate": round(s1_leg / max(1, len(s1)), 4),
                "shot1_legal_ci95": wilson_ci95(s1_leg, len(s1)),
                "shot1_landing_recovered": s1_rec,
                "shot1_falls": s1_falls,
                "total_falls": sum(1 for r in rs if r["fall"]),
            }

        n_tot = len(all_records)
        n_hit = sum(1 for r in all_records if r["hit"])
        n_leg = sum(1 for r in all_records if r["legal"])
        n_fall = sum(1 for r in all_records if r["fall"])
        summary = {
            "schema": "phase2-16khz-dual-skill-handover-v2",
            "normal_ckpt": str(args.normal_ckpt),
            "step32b_ckpt": str(args.step32b_ckpt),
            "batches": int(args.batches),
            "lanes_per_batch": lanes,
            "total_pairs": int(args.batches) * lanes,
            "robot_reset_count_within_pair": 0,
            "wall_s": round(time.perf_counter() - t_start_wall, 1),
            "total_shots": n_tot,
            "hit_shots": n_hit,
            "hit_rate": round(n_hit / max(1, n_tot), 4),
            "legal_shots": n_leg,
            "legal_rate": round(n_leg / max(1, n_tot), 4),
            "falls": n_fall,
            "per_handover": per_handover,
            "max_sum12_nm": round(max_sum12_nm, 2),
            "max_bms_gt225_burst_ms": int(max_bms_burst_ms),
            "max_post_arm_nh_a": round(max_post_arm_nh_a, 3),
            "max_post_leg_nh_a": round(max_post_leg_nh_a, 3),
        }
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[HANDOVER V2 DONE] {json.dumps(summary, indent=2)}", flush=True)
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
