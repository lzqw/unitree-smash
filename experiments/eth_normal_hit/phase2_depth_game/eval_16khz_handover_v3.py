#!/usr/bin/env python3
"""Phase 2 True 16 kHz PhysX Continuous Dual-Skill Handover Evaluator v3.

Upgrades over v2 (`handover_ab_32`):
  1. Uses `VectorizedRealJumpSmash794DV3` (exact `run_exp1_real_shuttle.py` Step32B parity:
     `observed_airborne_seen/jump_metrics` reset at `enter_now`, `apply_causal_shortfall_oblique_jump(gain=0.9)`,
     calibrated anchor `(0.7864, +0.0098)` with native `±0.16 m` band preservation, per-lane `loco.reset`,
     per-shot `rally.reset` + `contact_recovery.reset`).
  2. Fixes the `SuperMimicEnvV1` 100 Nm placeholder arm-limit & 1 kHz guard gap caught in `handover_ab_32`:
     - Writes real PiPER caps (`effort=[30,32,25,12,12,8] Nm`, `vel=[3.14,3.14,3.14,3.92,3.92,3.92] rad/s`)
       onto `env.robot` and its arm actuator!
     - Hooks `env._apply_action` to project Normal-Hit lanes at EVERY 1 kHz cadence (every 16 substeps at 16 kHz)
       via `DualGuardModule(arm_plan=8.0 A, leg_plan=39.5 A)` so post-guard normal-hit currents stay strictly
       within `<= 8.5 A` arm / `<= 42.0 A` leg while Jump-Smash lanes stay governed by `Go2BMS69SoCGuard <= 225 Nm`!
  3. Reports BOTH full-sample legal rates + Shot-0-ok conditional rates + landing recovery + Wilson 95% CI
     across expanded independent batches (e.g., 4 batches x 32 lanes = 128 pairs = 32 independent pairs/class!).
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
from eth_normal_hit.phase2_depth_game.eval_16khz_handover_v2 import _launch_clean_shot, wilson_ci95
from eth_normal_hit.phase2_depth_game.real_jump_adapter_v3 import VectorizedRealJumpSmash794DV3


def enforce_real_piper_caps_on_supermimic(env, device: torch.device) -> None:
    """Enforce real hardware PiPER effort & velocity caps on `SuperMimicEnvV1` (closes 100 Nm placeholder gap!)."""
    arm_ids = list(env.joint_ids[12:])
    eff = env.robot.data.joint_effort_limits.clone()
    vel = env.robot.data.joint_velocity_limits.clone()
    eff_t = torch.tensor([30.0, 32.0, 25.0, 12.0, 12.0, 8.0], dtype=torch.float32, device=device)
    vel_t = torch.tensor([3.14, 3.14, 3.14, 3.92, 3.92, 3.92], dtype=torch.float32, device=device)
    eff[:, arm_ids] = eff_t[None, :]
    vel[:, arm_ids] = vel_t[None, :]
    with torch.inference_mode():
        env.robot.write_joint_effort_limit_to_sim(eff)
        env.robot.write_joint_velocity_limit_to_sim(vel)
        for act_name, ao in env.robot.actuators.items():
            for attr, src in (("effort_limit_sim", eff), ("effort_limit", eff), ("velocity_limit_sim", vel), ("velocity_limit", vel)):
                buf = getattr(ao, attr, None)
                if buf is not None:
                    buf.copy_(src[:, ao.joint_indices])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--normal-ckpt", type=Path, required=True)
    ap.add_argument("--normal-cfg", type=Path, required=True)
    ap.add_argument("--step32b-ckpt", type=Path, default=DEFAULT_STEP32B_CKPT)
    ap.add_argument("--bridge-ckpt", type=Path, default=DEFAULT_BRIDGE_CKPT)
    ap.add_argument("--loco-ckpt", type=Path, default=DEFAULT_LOCO_CKPT)
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--batches", type=int, default=4, help="4 x 32 = 128 pairs (32 independent pairs per class)")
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
        from eth_normal_hit.next_l41.gpu_guards import ARM_KM_TUPLE, ARM_VBUS, LEG_KM, LEG_VBUS, DualGuardModule
        from eth_normal_hit.next_l41.ready_pos_residual import LocoReadyPosController
        from eth_normal_hit.shuttle_perception import classify_landing_zone

        device = torch.device("cuda:0")
        drag_k = 1.0 / 4.1
        lanes = int(args.num_envs)
        assert lanes % 4 == 0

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

        # Install zero-sync 1 kHz substep guard (every 16 substeps at 16 kHz) for Normal-Hit lanes!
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
                # Zero-CPU-sync GPU tensor accumulators for exact 1 kHz post-guard current audit
                ta = torch.clamp(kp_a * (qa_s - q_a) - kd_a * qd_a, -dual_guard.arm_eff32, dual_guard.arm_eff32)
                tl = torch.clamp(guard_ctx["kp_leg"] * (ql_s - q_l) - guard_ctx["kd_leg"] * qd_l, -dual_guard.leg_eff32, dual_guard.leg_eff32)
                pa_c = ((ta * ta) * arm_inv_km2 + (ta * qd_a).clamp_min(0.0)).sum(dim=-1) / ARM_VBUS
                pl_c = ((tl * tl).sum(dim=-1) * leg_inv_km2 + (tl * qd_l).clamp_min(0.0).sum(dim=-1)) / LEG_VBUS
                pa_m = torch.where(nh_m, pa_c, torch.zeros_like(pa_c))
                pl_m = torch.where(nh_m, pl_c, torch.zeros_like(pl_c))
                torch.maximum(guard_ctx["max_post_arm_nh_t"], pa_m.max(), out=guard_ctx["max_post_arm_nh_t"])
                torch.maximum(guard_ctx["max_post_leg_nh_t"], pl_m.max(), out=guard_ctx["max_post_leg_nh_t"])
                guard_ctx["arm_gt8p5_ms_t"] += (pa_m > 8.5).float().sum()
                guard_ctx["leg_gt42_ms_t"] += (pl_m > 42.0).float().sum()
            env._sub_1khz_counter = sc + 1
            orig_apply()

        env._apply_action = guarded_apply_action

        _, foot_names_ordered = env.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
        sensor_names = list(env.feet_contact.body_names)
        sensor_foot_perm = torch.tensor([sensor_names.index(nm) for nm in foot_names_ordered], dtype=torch.long, device=device)
        nh_planner = MocapNormalHitCommandPlanner(lanes, nh_cfg, target_height_z_m=1.08, device=str(device))

        all_records: list[dict[str, Any]] = []
        max_sum12_nm = 0.0
        max_bms_burst_ms = 0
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
                            # Realistic opponent backcourt high-clear matching Step32B real-shuttle physics!
                            # After a prior jump-smash (J->J), a defensive backcourt high clear flies 2.15..2.35 s,
                            # giving the dog realistic time to step back 20 cm from landing x~0.98 m and brake to v~0.
                            p0 = np.array([rng.uniform(5.8, 7.2), rng.uniform(-0.45, 0.45), rng.uniform(1.30, 1.75)], dtype=np.float64)
                            tgt = np.array([1.10, rng.uniform(-0.15, 0.15), rng.uniform(1.75, 1.85)], dtype=np.float64)
                            tf = float(rng.uniform(2.15, 2.35)) if s_idx == 1 and ht == "J->J" else float(rng.uniform(1.75, 1.92))
                        else:
                            p0 = np.array([rng.uniform(2.8, 3.7), rng.uniform(-0.85, 0.85), rng.uniform(1.15, 1.45)], dtype=np.float64)
                            tgt = np.array([rng.uniform(0.20, 0.85), rng.uniform(-0.85, 0.85), rng.uniform(0.92, 1.24)], dtype=np.float64)
                            tf = float(rng.uniform(1.25, 1.45)) if s_idx == 1 and ht == "J->N" else float(rng.uniform(1.05, 1.25))
                        v0 = _solve_launch_vel_to_target(p0, tgt, tf, drag_k)
                        p0s.append(p0)
                        v0s.append(v0)
                        lane_ball_in_flight[li] = True
                        lane_shot_hit_seen[li] = False
                        lane_shot_launch_s[li] = t_now_s
                        lane_shot_done_s[li] = t_now_s + tf + 1.35
                        lane_active_skill[li] = 2 if want_jump else 1
                    _launch_clean_shot(env, l_ids, p0s, v0s)
                    # Reset stale Shot-0 MocapNormalHitCommandPlanner lock & buffers on newly spawned Normal-Hit lanes!
                    n_ids = [li for li in l_ids if int(lane_active_skill[li].item()) == 1]
                    if n_ids:
                        nh_planner.reset(torch.tensor(n_ids, dtype=torch.long, device=device))
                        if hasattr(loco_ready_ctrl, "reset"):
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

                    tau_leg = env.robot.data.applied_torque[:, env.joint_ids[:12]]
                    sum12_np = tau_leg.abs().sum(dim=-1).cpu().numpy()
                    if bool(alive_t.any()):
                        max_sum12_nm = max(max_sum12_nm, float(sum12_np[alive_t.cpu().numpy()].max()))
                        for li in range(lanes):
                            if lane_alive[li] and sum12_np[li] > 225.0:
                                bms_consec[li] += 10
                                max_bms_burst_ms = max(max_bms_burst_ms, int(bms_consec[li]))
                            else:
                                bms_consec[li] = 0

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
                                all_records.append({
                                    "batch": batch_idx, "lane": li, "shot": lane_shot_idx[li],
                                    "handover": lane_htype[li], "prev_skill": lane_prev_skill[li],
                                    "skill": int(lane_active_skill[li].item()),
                                    "hit": bool(lane_shot_hit_seen[li]), "legal": False,
                                    "fall": True, "landing_recovered": False,
                                    "tilt_deg": round(tilt_d, 2), "z_m": round(float(b_z2[li]), 3),
                                    "bg_force_n": round(float(bf2[li]), 2),
                                    **jump_ctrl.last_entry_diag[li],
                                })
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
                            all_records.append({
                                "batch": batch_idx, "lane": li, "shot": lane_shot_idx[li],
                                "handover": lane_htype[li], "prev_skill": lane_prev_skill[li],
                                "skill": sk_used, "hit": bool(lane_shot_hit_seen[li]),
                                "legal": legal, "fall": False,
                                "landing_recovered": (True if sk_used == 1 else bool(j_term[li])),
                                "land_xy": [round(land_x, 3), round(land_y, 3)],
                                "zone_hit": classify_landing_zone(land_x, land_y, shuttle_physics_mode="eth_real") if legal else -1,
                                "tilt_deg": round(tilt_d, 2),
                                **(jump_ctrl.last_entry_diag[li] if sk_used == 2 else {}),
                            })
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

                print(f"[V3 BATCH {batch_idx+1}/{args.batches} DONE] records={len(all_records)} wall={time.perf_counter()-t_start_wall:.1f}s", flush=True)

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
            # Also compute Shot-1 legal rate conditioned on Shot-0 legal!
            s0_ok_keys = {(r["batch"], r["lane"]) for r in s0 if r["legal"] and not r["fall"]}
            s1_cond = [r for r in s1 if (r["batch"], r["lane"]) in s0_ok_keys]
            s1_cond_leg = sum(1 for r in s1_cond if r["legal"])
            per_handover[ht] = {
                "shot0_n": len(s0),
                "shot0_hit": sum(1 for r in s0 if r["hit"]),
                "shot0_legal": sum(1 for r in s0 if r["legal"]),
                "shot1_n": len(s1),
                "shot1_hit": s1_hit,
                "shot1_legal": s1_leg,
                "shot1_legal_rate": round(s1_leg / max(1, len(s1)), 4),
                "shot1_legal_ci95": wilson_ci95(s1_leg, len(s1)),
                "shot1_given_s0_legal_n": len(s1_cond),
                "shot1_given_s0_legal_rate": round(s1_cond_leg / max(1, len(s1_cond)), 4),
                "shot1_landing_recovered": s1_rec,
                "shot1_falls": s1_falls,
                "total_falls": sum(1 for r in rs if r["fall"]),
            }

        n_tot = len(all_records)
        n_hit = sum(1 for r in all_records if r["hit"])
        n_leg = sum(1 for r in all_records if r["legal"])
        n_fall = sum(1 for r in all_records if r["fall"])
        summary = {
            "schema": "phase2-16khz-dual-skill-handover-v3",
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
            "electrical_safety": {
                "max_sum12_nm_all": round(max_sum12_nm, 2),
                "max_bms_gt225_burst_ms": int(max_bms_burst_ms),
                "nh_1khz_max_post_arm_a": round(float(guard_ctx["max_post_arm_nh_t"].item()), 3),
                "nh_1khz_max_post_leg_a": round(float(guard_ctx["max_post_leg_nh_t"].item()), 3),
                "nh_1khz_arm_gt8p5_ms": round(float(guard_ctx["arm_gt8p5_ms_t"].item()), 1),
                "nh_1khz_leg_gt42_ms": round(float(guard_ctx["leg_gt42_ms_t"].item()), 1),
            },
        }
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[HANDOVER V3 DONE] {json.dumps(summary, indent=2)}", flush=True)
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
