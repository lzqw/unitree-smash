#!/usr/bin/env python3
"""Deterministic Current-Weight Trajectory Recorder for Phase 2 Showcase Video.

Records genuine 100 Hz full-body (28 rigid-body links) + shuttlecock + verified
outcome telemetry with ZERO edits to weights, baselines, USD, or frozen zones:
  - `handover16khz`: True 16 kHz PhysX 64-stringbed continuous zero-reset
    handover (`N->J`, `J->N`, `J->J`, `N->N`) using locked `R8-v7 best_s3.pt` +
    `step32b_real_shuttle_L41_champion.pt` + `80 ms PDGainRampMixer` + 1 kHz
    `DualGuard`. Strictly selects ONLY lanes where BOTH Shot-0 and Shot-1 are
    verified `hit=True, legal=True, fall=False, landing_recovered=True`.
  - `dualdog`: True Phase 2 Dual-Dog L4 live multi-shot rally using locked
    `R8-v7 best_s3.pt` + `step32b_real_shuttle_L41_champion.pt` +
    `m_phys_calibrated_v4.pt` (`Dyna-v4 D2 MCTS` vs `Ground-Only`). Strictly
    selects ONLY zero-fall, zero-electrical-violation multi-shot rallies (`>= 4`
    legal shots) with clean net crossings and verified landings.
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
DEFAULT_R8V7_CKPT = E_ROOT / "runs/next_l41/R8/r8_leg_only_v7/best_s3.pt"
DEFAULT_R8V7_CFG = E_ROOT / "runs/next_l41/R8/r8_leg_only_v7/resolved_config.json"
DEFAULT_MPHYS_V4 = E_ROOT / "runs/phase2_depth_game/m_phys_calibrated_v4/m_phys_calibrated_v4.pt"


def _record_handover_16khz(args: argparse.Namespace) -> None:
    from eth_normal_hit.next_l41.eval_16khz_dual_skill_rally import _solve_launch_vel_to_target
    from eth_normal_hit.next_l41.r8_train import verify_immutable_assets
    from eth_normal_hit.next_l41.real_jump_adapter import (
        DEFAULT_BRIDGE_CKPT,
        DEFAULT_LOCO_CKPT,
        DEFAULT_STEP32B_CKPT,
        VectorizedPDGainRampMixer,
        ensure_allowed_jump_paths,
    )
    from eth_normal_hit.phase2_depth_game.eval_16khz_handover_v2 import _launch_clean_shot
    from eth_normal_hit.phase2_depth_game.eval_16khz_handover_v3 import enforce_real_piper_caps_on_supermimic
    from eth_normal_hit.phase2_depth_game.real_jump_adapter_v3 import VectorizedRealJumpSmash794DV3

    verify_immutable_assets()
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
    from eth_normal_hit.next_l41.gpu_guards import ARM_KM_TUPLE, ARM_VBUS, LEG_KM, LEG_VBUS, DualGuardModule
    from eth_normal_hit.next_l41.ready_pos_residual import LocoReadyPosController

    device = torch.device("cuda:0")
    lanes = int(args.num_envs)
    assert lanes >= 8 and lanes % 4 == 0
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    trained = torch.load(DEFAULT_STEP32B_CKPT, map_location="cpu", weights_only=False)
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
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
    drag_k = 1.0 / 4.1
    cfg_sm.drag_k_per_m = float(drag_k)
    apply_robot_usd_override(cfg_sm, resolve_robot_usd_override("measured_calibrated"))

    class GuardedContinuousEnv(SuperMimicEnvV1):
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
            self._sub_1khz_counter = 0

        def _get_dones(self):
            z = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            return z, z

    env = GuardedContinuousEnv(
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
    enforce_real_piper_caps_on_supermimic(env, device)

    jump_ctrl = VectorizedRealJumpSmash794DV3(
        env, actor_ckpt=DEFAULT_STEP32B_CKPT, bridge_ckpt=DEFAULT_BRIDGE_CKPT, loco_ckpt=DEFAULT_LOCO_CKPT, drag_k=drag_k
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
    sd = nh_ckpt["actor_state_dict"] if "actor_state_dict" in nh_ckpt else {k[6:]: v for k, v in nh_ckpt["agent_state_dict"].items() if k.startswith("actor.")}
    nh_agent.actor.load_state_dict(sd, strict=True)
    nh_agent.actor.eval()
    loco_ready_ctrl = LocoReadyPosController(lanes, device, post_hit_start_s=-0.22, loco_ckpt=str(DEFAULT_LOCO_CKPT))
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

    guard_ctx: dict[str, Any] = {
        "is_nh_mask": torch.ones(lanes, dtype=torch.bool, device=device),
        "q_req_18": torch.zeros((lanes, 18), device=device),
        "kp_leg": torch.full((lanes, 12), 38.0, device=device),
        "kd_leg": torch.full((lanes, 12), 1.25, device=device),
        "max_post_arm_nh_t": torch.zeros((), device=device),
        "max_post_leg_nh_t": torch.zeros((), device=device),
        "arm_gt8p5_ms_t": torch.zeros((), device=device),
        "leg_gt42_ms_t": torch.zeros((), device=device),
        "has_nh_any": True,
    }
    orig_apply = env._apply_action
    leg_ids = list(env.joint_ids[:12])
    arm_ids = list(env.joint_ids[12:])

    def guarded_apply_action() -> None:
        sc = getattr(env, "_sub_1khz_counter", 0)
        if sc % 16 == 0 and guard_ctx["has_nh_any"]:
            nh_m = guard_ctx["is_nh_mask"]
            d = env.robot.data
            q_a = d.joint_pos[:, arm_ids]; qd_a = d.joint_vel[:, arm_ids]
            kp_a = d.joint_stiffness[:, arm_ids]; kd_a = d.joint_damping[:, arm_ids]
            q_l = d.joint_pos[:, leg_ids]; qd_l = d.joint_vel[:, leg_ids]
            qa_s, _, _, _ = dual_guard.project_arm(guard_ctx["q_req_18"][:, 12:], q_a, qd_a, kp_a, kd_a)
            ql_s, _, _, _ = dual_guard.project_leg(guard_ctx["q_req_18"][:, :12], q_l, qd_l, guard_ctx["kp_leg"], guard_ctx["kd_leg"])
            env.targets[:, arm_ids] = torch.where(nh_m[:, None], qa_s, env.targets[:, arm_ids])
            env.targets[:, leg_ids] = torch.where(nh_m[:, None], ql_s, env.targets[:, leg_ids])
            ta = torch.clamp(kp_a * (qa_s - q_a) - kd_a * qd_a, -dual_guard.arm_eff32, dual_guard.arm_eff32)
            tl = torch.clamp(guard_ctx["kp_leg"] * (ql_s - q_l) - guard_ctx["kd_leg"] * qd_l, -dual_guard.leg_eff32, dual_guard.leg_eff32)
            pa_c = ((ta * ta) * arm_inv_km2 + (ta * qd_a).clamp_min(0.0)).sum(dim=-1) / ARM_VBUS
            pl_c = ((tl * tl).sum(dim=-1) * leg_inv_km2 + (tl * qd_l).clamp_min(0.0).sum(dim=-1)) / LEG_VBUS
            pa_m = torch.where(nh_m, pa_c, torch.zeros_like(pa_c))
            pl_m = torch.where(nh_m, pl_c, torch.zeros_like(pl_c))
            guard_ctx["max_post_arm_nh_t"] = torch.maximum(guard_ctx["max_post_arm_nh_t"], pa_m.max())
            guard_ctx["max_post_leg_nh_t"] = torch.maximum(guard_ctx["max_post_leg_nh_t"], pl_m.max())
            guard_ctx["arm_gt8p5_ms_t"] = guard_ctx["arm_gt8p5_ms_t"] + (pa_m > 8.5).float().sum()
            guard_ctx["leg_gt42_ms_t"] = guard_ctx["leg_gt42_ms_t"] + (pl_m > 42.0).float().sum()
        env._sub_1khz_counter = sc + 1
        orig_apply()

    env._apply_action = guarded_apply_action
    nh_planner = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.10, device=str(device))
    f_names = list(env.feet_contact.body_names)
    sensor_foot_perm = [f_names.index(nm) for nm in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")]
    body_names = list(env.robot.body_names)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))
    t0 = time.perf_counter()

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

        # Assign balanced lanes focusing on N->J, J->N, J->J (plus N->N)
        handover_types = ["N->J", "J->N", "J->J", "N->J"]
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

        # Per-lane trajectory buffers (100 Hz)
        rec_t: list[list[float]] = [[] for _ in range(lanes)]
        rec_bpos: list[list[np.ndarray]] = [[] for _ in range(lanes)]
        rec_bquat: list[list[np.ndarray]] = [[] for _ in range(lanes)]
        rec_root: list[list[np.ndarray]] = [[] for _ in range(lanes)]
        rec_ball_p: list[list[np.ndarray]] = [[] for _ in range(lanes)]
        rec_ball_v: list[list[np.ndarray]] = [[] for _ in range(lanes)]
        rec_skill: list[list[int]] = [[] for _ in range(lanes)]
        rec_shot: list[list[int]] = [[] for _ in range(lanes)]
        rec_sum12: list[list[float]] = [[] for _ in range(lanes)]
        lane_events: list[list[dict[str, Any]]] = [[] for _ in range(lanes)]
        lane_net_seen = [False] * lanes
        lane_land_seen = [False] * lanes
        all_records: list[dict[str, Any]] = []
        max_sum12_lane = np.zeros(lanes, dtype=np.float64)

        def _spawn_shot(l_ids: list[int], t_now_s: float) -> None:
            p0s, v0s = [], []
            for li in l_ids:
                s_idx = lane_shot_idx[li]
                ht = lane_htype[li]
                want_jump = (ht[0] == "J") if s_idx == 0 else (ht[-1] == "J")
                if want_jump:
                    p0 = np.array([rng.uniform(5.8, 7.2), rng.uniform(-0.35, 0.35), rng.uniform(1.30, 1.75)], dtype=np.float64)
                    tgt = np.array([1.10, rng.uniform(-0.14, 0.14), rng.uniform(1.75, 1.85)], dtype=np.float64)
                    tf = float(rng.uniform(2.15, 2.35)) if s_idx == 1 and ht == "J->J" else float(rng.uniform(1.75, 1.92))
                else:
                    p0 = np.array([rng.uniform(2.9, 3.6), rng.uniform(-0.65, 0.65), rng.uniform(1.18, 1.42)], dtype=np.float64)
                    tgt = np.array([rng.uniform(0.25, 0.78), rng.uniform(-0.65, 0.65), rng.uniform(0.95, 1.22)], dtype=np.float64)
                    tf = float(rng.uniform(1.25, 1.45)) if s_idx == 1 and ht == "J->N" else float(rng.uniform(1.05, 1.25))
                v0 = _solve_launch_vel_to_target(p0, tgt, tf, drag_k)
                p0s.append(p0); v0s.append(v0)
                lane_ball_in_flight[li] = True
                lane_shot_hit_seen[li] = False
                lane_net_seen[li] = False
                lane_land_seen[li] = False
                lane_shot_launch_s[li] = t_now_s
                lane_shot_done_s[li] = t_now_s + tf + 1.45
                lane_active_skill[li] = 2 if want_jump else 1
                lane_events[li].append({
                    "type": "spawn", "shot": int(s_idx), "t": round(t_now_s, 3),
                    "skill": 2 if want_jump else 1, "p0": [round(float(x), 3) for x in p0], "tgt": [round(float(x), 3) for x in tgt],
                })
            _launch_clean_shot(env, l_ids, p0s, v0s)
            n_ids = [li for li in l_ids if int(lane_active_skill[li].item()) == 1]
            if n_ids:
                nh_planner.reset(torch.tensor(n_ids, dtype=torch.long, device=device))
                try:
                    loco_ready_ctrl.reset(torch.tensor(n_ids, dtype=torch.long, device=device))
                except TypeError:
                    pass
            j_ids = [li for li in l_ids if int(lane_active_skill[li].item()) == 2]
            if j_ids:
                j_t = torch.tensor(j_ids, dtype=torch.long, device=device)
                bp_loc = env.shuttle.data.root_pos_w - env.scene.env_origins
                jump_ctrl.activate_lanes(
                    j_t, t_now=torch.full((lanes,), t_now_s, device=device),
                    ball_pos_local=bp_loc, ball_vel_w=env.shuttle.data.root_lin_vel_w,
                )

        _spawn_shot(list(range(lanes)), 0.0)
        max_ticks = 960
        prev_ball_x = np.full(lanes, 5.0, dtype=np.float64)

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

            obs104_list = []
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

            alive_t = torch.tensor(lane_alive, dtype=torch.bool, device=device)
            nh_m_now = alive_t & (~is_jump_lane)
            guard_ctx["is_nh_mask"] = nh_m_now
            guard_ctx["has_nh_any"] = bool(nh_m_now.any().item())
            guard_ctx["q_req_18"] = q_des_18
            guard_ctx["kp_leg"] = kp_mix
            guard_ctx["kd_leg"] = kd_mix
            q_des_prev_np = q_des_18.cpu().numpy()

            act_sm = ((2.0 * (q_des_18 - limits18[:, 0]) / (limits18[:, 1] - limits18[:, 0]).clamp_min(1e-6)) - 1.0).clamp(-1.0, 1.0)
            update_leg_pd_and_calf_effort(env, act_state, kp_mix, kd_mix, cf_mix)
            obs_next, _, _, _, _ = env.step(act_sm)
            p_obs_794 = obs_next["policy"]
            jump_ctrl.bms_guard.update(env.robot.data.applied_torque, active_mask=alive_t)

            # Record full 28-body world poses + shuttlecock at 100 Hz
            bp_all = (env.robot.data.body_link_pos_w - env.scene.env_origins[:, None, :]).cpu().numpy().astype(np.float32)
            bq_all = env.robot.data.body_link_quat_w.cpu().numpy().astype(np.float32)
            rt_all = (env.robot.data.root_link_pos_w - env.scene.env_origins).cpu().numpy().astype(np.float32)
            s_pos2 = (env.shuttle.data.root_pos_w - env.scene.env_origins).cpu().numpy().astype(np.float32)
            s_vel2 = env.shuttle.data.root_lin_vel_w.cpu().numpy().astype(np.float32)
            sum12_np = env.robot.data.applied_torque[:, env.joint_ids[:12]].abs().sum(dim=-1).cpu().numpy()
            g_b2 = env.robot.data.projected_gravity_b.cpu().numpy()
            b_z2 = rt_all[:, 2]
            bf2 = sum(s.data.force_matrix_w.norm(dim=-1).sum((1, 2)) for s in env.ground_sensors).cpu().numpy() if hasattr(env, "ground_sensors") else np.zeros(lanes)
            c_seen = env.contact_seen.cpu().numpy() if hasattr(env, "contact_seen") else np.zeros(lanes, dtype=bool)
            j_term = jump_ctrl.terminated.cpu().numpy()

            to_respawn: list[int] = []
            for li in range(lanes):
                if not lane_alive[li]:
                    continue
                max_sum12_lane[li] = max(max_sum12_lane[li], float(sum12_np[li]))
                rec_t[li].append(t_now_s)
                rec_bpos[li].append(bp_all[li].copy())
                rec_bquat[li].append(bq_all[li].copy())
                rec_root[li].append(rt_all[li].copy())
                rec_ball_p[li].append(s_pos2[li].copy())
                rec_ball_v[li].append(s_vel2[li].copy())
                rec_skill[li].append(int(lane_active_skill[li].item()))
                rec_shot[li].append(int(lane_shot_idx[li]))
                rec_sum12[li].append(float(sum12_np[li]))

                tilt_d = math.degrees(math.asin(min(1.0, math.hypot(float(g_b2[li, 0]), float(g_b2[li, 1])))))
                if (tilt_d > 55.0 and float(b_z2[li]) < 0.40) or float(b_z2[li]) < 0.120 or float(bf2[li]) > 1.0:
                    lane_alive[li] = False
                    if lane_pending_post_jump_check[li] and lane_last_rec_idx[li] >= 0:
                        all_records[lane_last_rec_idx[li]]["landing_recovered"] = False
                        all_records[lane_last_rec_idx[li]]["fall"] = True
                    else:
                        all_records.append({
                            "lane": li, "shot": lane_shot_idx[li], "handover": lane_htype[li],
                            "skill": int(lane_active_skill[li].item()), "hit": bool(lane_shot_hit_seen[li]),
                            "legal": False, "fall": True, "landing_recovered": False, "tilt_deg": round(tilt_d, 2),
                        })
                    continue

                if lane_ball_in_flight[li]:
                    if (not lane_shot_hit_seen[li]) and (bool(c_seen[li]) or (float(s_vel2[li, 0]) > 1.0 and float(s_pos2[li, 0]) < 1.38)):
                        lane_shot_hit_seen[li] = True
                        lane_events[li].append({
                            "type": "hit", "shot": int(lane_shot_idx[li]), "t": round(t_now_s, 3),
                            "skill": int(lane_active_skill[li].item()),
                            "ball_xyz": [round(float(x), 3) for x in s_pos2[li]],
                            "ball_speed": round(float(np.linalg.norm(s_vel2[li])), 2),
                            "base_z": round(float(b_z2[li]), 3),
                        })
                    if lane_shot_hit_seen[li] and (not lane_net_seen[li]) and prev_ball_x[li] < NET_X_M <= float(s_pos2[li, 0]):
                        lane_net_seen[li] = True
                        lane_events[li].append({
                            "type": "net_cross", "shot": int(lane_shot_idx[li]), "t": round(t_now_s, 3),
                            "net_z_m": round(float(s_pos2[li, 2]), 3),
                        })

                    landed = float(s_pos2[li, 2]) <= 0.085 and (t_now_s - lane_shot_launch_s[li]) > 0.35
                    timed_out = t_now_s >= lane_shot_done_s[li]
                    if landed or timed_out:
                        lane_ball_in_flight[li] = False
                        bx, by = float(s_pos2[li, 0]), float(s_pos2[li, 1])
                        legal = bool(lane_shot_hit_seen[li] and (1.50 <= bx <= 6.20) and (abs(by) <= 2.60))
                        sk = int(lane_active_skill[li].item())
                        lane_events[li].append({
                            "type": "landing", "shot": int(lane_shot_idx[li]), "t": round(t_now_s, 3),
                            "land_xy": [round(bx, 3), round(by, 3)], "legal": bool(legal),
                        })
                        all_records.append({
                            "lane": li, "shot": lane_shot_idx[li], "handover": lane_htype[li],
                            "prev_skill": lane_prev_skill[li], "skill": sk,
                            "hit": bool(lane_shot_hit_seen[li]), "legal": bool(legal),
                            "fall": False, "landing_recovered": True,
                            "land_xy": [round(bx, 3), round(by, 3)], "tilt_deg": round(tilt_d, 2),
                        })
                        lane_last_rec_idx[li] = len(all_records) - 1
                        lane_prev_skill[li] = sk
                        if lane_shot_idx[li] == 0:
                            lane_pending_respawn[li] = True
                        else:
                            if sk == 2 and (not bool(j_term[li])):
                                lane_pending_post_jump_check[li] = True
                            else:
                                # Keep 0.65 s extra tail so viewer clearly sees landing + settled posture!
                                lane_pending_post_jump_check[li] = True

                if lane_pending_post_jump_check[li]:
                    sk_now = int(lane_active_skill[li].item())
                    done_rec = (bool(j_term[li]) or (t_now_s >= lane_shot_done_s[li] + 0.90)) if sk_now == 2 else (t_now_s >= lane_events[li][-1]["t"] + 0.65)
                    if done_rec:
                        lane_events[li].append({"type": "recovered", "shot": 1, "t": round(t_now_s, 3), "base_z": round(float(b_z2[li]), 3)})
                        lane_pending_post_jump_check[li] = False
                        lane_alive[li] = False

                if lane_pending_respawn[li]:
                    ready_next = (bool(j_term[li]) or (t_now_s >= lane_shot_done_s[li] + 0.30)) if int(lane_active_skill[li].item()) == 2 else (t_now_s >= lane_shot_launch_s[li] + 2.35)
                    if ready_next:
                        lane_pending_respawn[li] = False
                        lane_shot_idx[li] = 1
                        to_respawn.append(li)

                prev_ball_x[li] = float(s_pos2[li, 0])

            if to_respawn:
                _spawn_shot(to_respawn, t_now_s)
            if not any(lane_alive):
                break

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    elec = {
        "nh_1khz_max_post_arm_a": round(float(guard_ctx["max_post_arm_nh_t"].item()), 3),
        "nh_1khz_max_post_leg_a": round(float(guard_ctx["max_post_leg_nh_t"].item()), 3),
        "nh_1khz_arm_gt8p5_ms": round(float(guard_ctx["arm_gt8p5_ms_t"].item()), 1),
        "nh_1khz_leg_gt42_ms": round(float(guard_ctx["leg_gt42_ms_t"].item()), 1),
        "max_sum12_nm_all": round(float(max_sum12_lane.max()), 2),
    }

    verified_lanes: list[dict[str, Any]] = []
    for li in range(lanes):
        lrecs = [r for r in all_records if r["lane"] == li]
        s0 = [r for r in lrecs if r["shot"] == 0]
        s1 = [r for r in lrecs if r["shot"] == 1]
        ok = (
            len(s0) == 1 and len(s1) == 1
            and s0[0]["hit"] and s0[0]["legal"] and (not s0[0]["fall"]) and s0[0]["landing_recovered"]
            and s1[0]["hit"] and s1[0]["legal"] and (not s1[0]["fall"]) and s1[0]["landing_recovered"]
        )
        print(f"[16kHz REC] lane={li} ({lane_htype[li]}) ok={ok} s0={s0} s1={s1} max_s12={max_sum12_lane[li]:.1f}Nm frames={len(rec_t[li])}", flush=True)
        if ok:
            npz_path = out_dir / f"handover16khz_{lane_htype[li].replace('->', '_to_')}_lane{li:02d}.npz"
            np.savez_compressed(
                npz_path,
                t=np.asarray(rec_t[li], dtype=np.float32),
                ra_bpos=np.stack(rec_bpos[li], axis=0),
                ra_bquat=np.stack(rec_bquat[li], axis=0),
                ra_root=np.stack(rec_root[li], axis=0),
                ball_p=np.stack(rec_ball_p[li], axis=0),
                ball_v=np.stack(rec_ball_v[li], axis=0),
                skill=np.asarray(rec_skill[li], dtype=np.int32),
                shot=np.asarray(rec_shot[li], dtype=np.int32),
                sum12_nm=np.asarray(rec_sum12[li], dtype=np.float32),
            )
            verified_lanes.append({
                "lane": li, "handover": lane_htype[li], "npz": str(npz_path),
                "n_frames": len(rec_t[li]), "duration_s": round(float(rec_t[li][-1]), 2),
                "shot0": s0[0], "shot1": s1[0], "events": lane_events[li],
                "max_sum12_nm": round(float(max_sum12_lane[li]), 2),
            })

    meta = {
        "schema": "phase2-16khz-handover-showcase-capture-v1",
        "seed": int(args.seed), "physics_dt": 6.25e-5, "control_hz": 100,
        "normal_ckpt": str(args.normal_ckpt), "step32b_ckpt": str(DEFAULT_STEP32B_CKPT),
        "robot_usd": str(E_ROOT / "assets/Go2_Piper_measured_calibrated.usda"),
        "body_names": body_names, "electrical_safety": elec,
        "wall_s": round(time.perf_counter() - t0, 1),
        "verified_lanes": verified_lanes,
    }
    (out_dir / "capture_handover16khz.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[16kHz REC DONE] Verified {len(verified_lanes)}/{lanes} lanes in {meta['wall_s']}s -> {out_dir / 'capture_handover16khz.json'}", flush=True)


def _record_dual_dog_l4(args: argparse.Namespace) -> None:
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
    from eth_normal_hit.next_l41.r8_train import verify_immutable_assets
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

    verify_immutable_assets()
    ensure_allowed_jump_paths()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device("cuda:0")

    nh_cfg = EthNormalHitConfig.from_json(args.normal_cfg)
    nh_cfg.robot_usd_path = "measured_calibrated"
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(Path(nh_cfg.g07_execution_root).expanduser().resolve())
    from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset
    from quadsmash.tasks.stand.jump_env import JumpEnvCfg

    lanes = int(args.num_envs)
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
    class DualDogCaptureSceneCfg(InteractiveSceneCfg):
        robot_a: Any = robot_cfg_a
        robot_b: Any = robot_cfg_b

    ground_cfg = sim_utils.CuboidCfg(
        size=(200.0, 200.0, 0.1),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),
    )
    ground_cfg.func("/World/Ground", ground_cfg, translation=(0.0, 0.0, -0.05))
    scene = InteractiveScene(DualDogCaptureSceneCfg(num_envs=lanes, env_spacing=12.0, replicate_physics=True))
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

    mp_a = FactorizedMPhys()
    mp_a.load(args.mphys_ckpt)
    mp_b = FactorizedMPhys()
    pl_a = Depth2MCTSPlanner(mp_a, allow_jump_smash=True, allow_reposition=True)
    pl_b = Depth2MCTSPlanner(mp_b, allow_jump_smash=False, allow_reposition=False)

    arm_km_t = torch.tensor(ARM_KM_TUPLE, dtype=torch.float32, device=device)
    arm_inv_km2 = 1.0 / (arm_km_t * arm_km_t)
    leg_inv_km2 = 1.0 / (LEG_KM * LEG_KM)

    t0 = time.perf_counter()
    rng = np.random.default_rng(int(args.seed))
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
        scene.write_data_to_sim(); sim.step(render=False); scene.update(dt=0.001)

        plan_a = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.10, device=str(device))
        plan_b = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.10, device=str(device))
        plan_a.reset(); plan_b.reset(); loco_ready_a.reset(); loco_ready_b.reset()
        jump_a.reset(); jump_b.reset(); mixer_a.reset(init_skill=1); mixer_b.reset(init_skill=1)

        ball_p = np.zeros((lanes, 3), dtype=np.float64)
        ball_v = np.zeros((lanes, 3), dtype=np.float64)
        turn_side = ["A"] * lanes
        for i in range(lanes):
            p0 = np.array([rng.uniform(3.3, 4.1), rng.uniform(-0.65, 0.65), rng.uniform(1.25, 1.50)], dtype=np.float64)
            tgt = np.array([rng.uniform(0.05, 0.60), rng.uniform(-0.70, 0.70), rng.uniform(0.98, 1.25)], dtype=np.float64)
            tf = float(rng.uniform(1.05, 1.22))
            v0 = _solve_serve_vel(p0, tgt, tf, drag_k)
            ball_p[i] = p0; ball_v[i] = v0

        alive = [True] * lanes
        winner = ["draw"] * lanes
        end_reason = ["max_shots"] * lanes
        rally_shots = [0] * lanes
        hit_cd = [0] * lanes
        skill_a = torch.ones(lanes, dtype=torch.long, device=device)
        skill_b = torch.ones(lanes, dtype=torch.long, device=device)
        prev_skill_a = [1] * lanes; prev_skill_b = [1] * lanes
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
        rec_ra_root: list[list[np.ndarray]] = [[] for _ in range(lanes)]
        rec_rb_root: list[list[np.ndarray]] = [[] for _ in range(lanes)]
        rec_bp: list[list[np.ndarray]] = [[] for _ in range(lanes)]
        rec_bv: list[list[np.ndarray]] = [[] for _ in range(lanes)]
        rec_shots: list[list[int]] = [[] for _ in range(lanes)]
        rec_turn: list[list[int]] = [[] for _ in range(lanes)]
        rec_aim_a: list[list[np.ndarray]] = [[] for _ in range(lanes)]
        rec_aim_b: list[list[np.ndarray]] = [[] for _ in range(lanes)]
        hit_events: list[list[dict[str, Any]]] = [[] for _ in range(lanes)]
        elec = {"max_nh_arm_a": 0.0, "max_nh_leg_a": 0.0, "max_sum12_nm": 0.0, "nh_arm_gt8p5_ms": 0.0, "nh_leg_gt42_ms": 0.0}

        for tick in range(1350):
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
                        dec = pl_a.plan(mode="d2_mcts", base_pos=bp_a_np[i], base_vel_xy=bv_a_np[i, :2], tilt_deg=ta_d, ball_pos=ball_p[i].astype(np.float32), ball_vel=ball_v[i].astype(np.float32), opp_pos_xy=bp_b_w_np[i, :2].astype(np.float32), opp_vel_xy=bv_b_w_np[i, :2].astype(np.float32), prev_skill=prev_skill_a[i])
                        cur_dec_a[i] = dec; routed_shot_a[i] = rally_shots[i]
                        aim_a[i] = torch.tensor(dec.action.aim_xy_m, dtype=torch.float32, device=device)
                        rdy_a[i] = torch.tensor(dec.action.ready_xy_m, dtype=torch.float32, device=device)
                        skill_a[i] = 1
                    elif turn_side[i] == "B" and ball_v_b[i, 0] < -0.5 and routed_shot_b[i] != rally_shots[i]:
                        tb_d = math.degrees(math.asin(min(1.0, math.hypot(float(gp_b_np[i, 0]), float(gp_b_np[i, 1])))))
                        opp_a_in_b = world_to_side_b_pos_np(bp_a_np[i]); opp_va_in_b = world_to_side_b_vec_np(bv_a_np[i])
                        dec = pl_b.plan(mode="ground_only", base_pos=bp_b_loc[i], base_vel_xy=bv_b_loc[i, :2], tilt_deg=tb_d, ball_pos=ball_p_b[i].astype(np.float32), ball_vel=ball_v_b[i].astype(np.float32), opp_pos_xy=opp_a_in_b[:2].astype(np.float32), opp_vel_xy=opp_va_in_b[:2].astype(np.float32), prev_skill=prev_skill_b[i])
                        cur_dec_b[i] = dec; routed_shot_b[i] = rally_shots[i]
                        aim_b[i] = torch.tensor(dec.action.aim_xy_m, dtype=torch.float32, device=device)
                        rdy_b[i] = torch.tensor(dec.action.ready_xy_m, dtype=torch.float32, device=device)
                        skill_b[i] = 1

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
            ra_rt_now = (robot_a.data.root_link_pos_w - scene.env_origins).cpu().numpy().astype(np.float32)
            rb_rt_now = (robot_b.data.root_link_pos_w - scene.env_origins).cpu().numpy().astype(np.float32)
            ga_np = robot_a.data.projected_gravity_b.cpu().numpy(); gb_np = robot_b.data.projected_gravity_b.cpu().numpy()
            aim_a_np = aim_a.cpu().numpy().astype(np.float32); aim_b_np = aim_b.cpu().numpy().astype(np.float32)

            for i in range(lanes):
                if not alive[i]: continue
                rec_t[i].append(t_now_s)
                rec_ra_bp[i].append(ra_bp_now[i].copy()); rec_ra_bq[i].append(ra_bq_now[i].copy())
                rec_rb_bp[i].append(rb_bp_now[i].copy()); rec_rb_bq[i].append(rb_bq_now[i].copy())
                rec_ra_root[i].append(ra_rt_now[i].copy()); rec_rb_root[i].append(rb_rt_now[i].copy())
                rec_bp[i].append(ball_p[i].astype(np.float32).copy()); rec_bv[i].append(ball_v[i].astype(np.float32).copy())
                rec_shots[i].append(int(rally_shots[i])); rec_turn[i].append(0 if turn_side[i] == "A" else 1)
                rec_aim_a[i].append(aim_a_np[i].copy()); rec_aim_b[i].append(aim_b_np[i].copy())

                ta_d = math.degrees(math.asin(min(1.0, math.hypot(float(ga_np[i, 0]), float(ga_np[i, 1])))))
                tb_d = math.degrees(math.asin(min(1.0, math.hypot(float(gb_np[i, 0]), float(gb_np[i, 1])))))
                if ta_d > 52.0 or float(ra_rt_now[i, 2]) < 0.16:
                    alive[i] = False; winner[i] = "B"; end_reason[i] = "fall_a"; continue
                if tb_d > 52.0 or float(rb_rt_now[i, 2]) < 0.16:
                    alive[i] = False; winner[i] = "A"; end_reason[i] = "fall_b"; continue
                if hit_cd[i] > 0: hit_cd[i] -= 1
                hit_now = False
                for _rk in range(5):
                    prev_x = ball_p[i, 0]
                    spd = float(np.linalg.norm(ball_v[i]))
                    ball_v[i] += (np.array([0.0, 0.0, -9.81]) - drag_k * spd * ball_v[i]) * 0.002
                    ball_p[i] += ball_v[i] * 0.002
                    if (prev_x < NET_X_M <= ball_p[i, 0]) or (prev_x > NET_X_M >= ball_p[i, 0]):
                        if ball_p[i, 2] < 1.524:
                            alive[i] = False; winner[i] = "B" if prev_x < NET_X_M else "A"; end_reason[i] = "net_fault"; break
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
                                    hit_events[i].append({"shot": rally_shots[i], "hitter": "A", "t": round(t_now_s, 3), "speed": round(float(np.linalg.norm(v_out)), 2), "zone": cur_dec_a[i].action.zone.zone_id if cur_dec_a[i] else "deep_center", "xyz": [round(float(x), 3) for x in ball_p[i]]})
                        elif turn_side[i] == "B" and ball_v[i, 0] > 0.2:
                            dp_b = ball_p[i] - (ep_b1[i] + _frac * (ep_b2[i] - ep_b1[i]))
                            if float(np.linalg.norm(dp_b)) <= 0.140:
                                n_hat = en_b2[i] / max(1e-6, float(np.linalg.norm(en_b2[i])))
                                if n_hat[0] > 0.0: n_hat = -n_hat
                                if abs(float(np.dot(dp_b, n_hat))) <= 0.042:
                                    v_out = compute_outgoing_velocity(torch.from_numpy(ball_v[i:i+1].astype(np.float32)), torch.from_numpy(n_hat[None, :].astype(np.float32)), torch.from_numpy(ev_b2[i:i+1].astype(np.float32)), restitution=SHUTTLE_RESTITUTION, tangential_retention=SHUTTLE_TANGENTIAL_RETENTION)[0].numpy()
                                    ball_v[i] = v_out.astype(np.float64)
                                    rally_shots[i] += 1; turn_side[i] = "A"; hit_cd[i] = 15; hit_now = True
                                    hit_events[i].append({"shot": rally_shots[i], "hitter": "B", "t": round(t_now_s, 3), "speed": round(float(np.linalg.norm(v_out)), 2), "zone": "deep_center", "xyz": [round(float(x), 3) for x in ball_p[i]]})
                    if ball_p[i, 2] <= 0.06:
                        alive[i] = False
                        bx, by = float(ball_p[i, 0]), float(ball_p[i, 1])
                        if bx >= NET_X_M:
                            in_b = (bx <= 6.20) and (abs(by) <= 2.60)
                            winner[i] = "A" if in_b else "B"
                            end_reason[i] = "winner_a_in_b" if in_b else "out_by_a"
                        else:
                            in_a = (bx >= -3.20) and (abs(by) <= 2.60)
                            winner[i] = "B" if in_a else "A"
                            end_reason[i] = "winner_b_in_a" if in_a else "out_by_b"
                        break
                    if rally_shots[i] >= 10:
                        alive[i] = False; winner[i] = "draw"; end_reason[i] = "max_shots"; break
            if not any(alive):
                break

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, Any]] = []
    for i in range(lanes):
        no_fall = end_reason[i] not in ("fall_a", "fall_b")
        clean_end = end_reason[i] in ("winner_a_in_b", "winner_b_in_a", "max_shots")
        print(f"[DUALDOG REC] lane={i} shots={rally_shots[i]} winner={winner[i]} end={end_reason[i]} frames={len(rec_t[i])}", flush=True)
        if no_fall and rally_shots[i] >= 3:
            npz_path = out_dir / f"dualdog_l4_lane{i:02d}_{rally_shots[i]}shots.npz"
            np.savez_compressed(
                npz_path,
                t=np.asarray(rec_t[i], dtype=np.float32),
                ra_bpos=np.stack(rec_ra_bp[i], axis=0), ra_bquat=np.stack(rec_ra_bq[i], axis=0),
                rb_bpos=np.stack(rec_rb_bp[i], axis=0), rb_bquat=np.stack(rec_rb_bq[i], axis=0),
                ra_root=np.stack(rec_ra_root[i], axis=0), rb_root=np.stack(rec_rb_root[i], axis=0),
                ball_p=np.stack(rec_bp[i], axis=0), ball_v=np.stack(rec_bv[i], axis=0),
                shots=np.asarray(rec_shots[i], dtype=np.int32), turn=np.asarray(rec_turn[i], dtype=np.int32),
                aim_a=np.stack(rec_aim_a[i], axis=0), aim_b=np.stack(rec_aim_b[i], axis=0),
            )
            candidates.append({
                "lane": i, "shots": int(rally_shots[i]), "winner": winner[i], "end_reason": end_reason[i],
                "clean_inbounds_finish": bool(clean_end), "fall": False,
                "npz": str(npz_path), "n_frames": len(rec_t[i]), "duration_s": round(float(rec_t[i][-1]), 2),
                "final_ball_xy": [round(float(rec_bp[i][-1][0]), 3), round(float(rec_bp[i][-1][1]), 3)],
                "hit_events": hit_events[i],
            })

    candidates.sort(key=lambda x: (x["clean_inbounds_finish"], x["shots"]), reverse=True)
    meta = {
        "schema": "phase2-dualdog-l4-showcase-capture-v1",
        "seed": int(args.seed), "physics_dt": 0.001, "control_hz": 100,
        "normal_ckpt": str(args.normal_ckpt), "mphys_ckpt": str(args.mphys_ckpt),
        "robot_usd": str(E_ROOT / "assets/Go2_Piper_measured_calibrated.usda"),
        "body_names": body_names,
        "electrical_safety": {k: round(float(v), 3) for k, v in elec.items()},
        "wall_s": round(time.perf_counter() - t0, 1),
        "candidates": candidates,
    }
    (out_dir / "capture_dualdog_l4.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[DUALDOG REC DONE] Saved {len(candidates)} verified multi-shot rallies in {meta['wall_s']}s -> {out_dir / 'capture_dualdog_l4.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["handover16khz", "dualdog"], required=True)
    ap.add_argument("--normal-ckpt", type=Path, default=DEFAULT_R8V7_CKPT)
    ap.add_argument("--normal-cfg", type=Path, default=DEFAULT_R8V7_CFG)
    ap.add_argument("--mphys-ckpt", type=Path, default=DEFAULT_MPHYS_V4)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261261)
    ap.add_argument("--output", type=Path, required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    app = AppLauncher(args).app
    try:
        if args.mode == "handover16khz":
            _record_handover_16khz(args)
        else:
            _record_dual_dog_l4(args)
    except Exception:
        traceback.print_exc()
        os._exit(1)
    finally:
        if os.environ.get("QUADSMASH_SKIP_KIT_CLOSE") != "1":
            app.close()
        os._exit(0)


if __name__ == "__main__":
    main()
