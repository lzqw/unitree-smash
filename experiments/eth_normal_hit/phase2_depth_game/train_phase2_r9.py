#!/usr/bin/env python3
"""Phase 2 R9: Progressive Joint Unfreeze + S3-Matched Hard Multi-Shot Stability & Precision Trainer.

Designed from BD3 Dual Review (`q-549c304c99aea10d182bf86e`, rev `phase2_v1`) + `diag_s3_r8v7` root-cause audit:
  - Pure independent module inside `phase2_depth_game/`; ZERO edits to original code, frozen archives, or locked USD.
  - Strict immutable asset SHA-256 verification and `added_mass_kg_range = (0.0, 0.0)`.
  - Attacks the exact 5 failure modes of R8-v7's 86/512 (16.80%) S3 falls:
      1. 90.8% falls in slots 2..5 -> trains directly on hard 6-shot continuous multi-rally rollouts
         (`standing_env_ratio=0.0`, `no_target_slot_prob=0.0`, `post_jump_reset_prob=0.25`, `steps_per_iter=128`,
          `max_step_distance_m=2.45`) + 35% high-lateral-velocity reversal spawns (`|vy| in [0.65, 1.35] m/s`).
      2. 62% leg-guard & 67% arm-guard active -> adds B's 1 kHz guard projection residual cost
         `C_res = mean(||(tau_req - tau_send)/tau_lim||^2)` on both arm & leg so the actor learns smooth
         within-budget braking and backswing-accelerate trajectories instead of fighting the 8A / 39.5A clip.
      3. 53% both-rear-feet-off & 60% roll collapse -> adds rear-foot unloading penalty during motion,
         steep excess-tilt (>14 deg) + roll-rate damping, and early lateral-overshoot braking shaping.
      4. Progressive unfreeze (`obs_norm` frozen; Phase A: `leg_head + trunk[6:] + arm_head`; Phase B: full actor)
         with feasible-target teacher arm anchor (only anchors on guard-feasible teacher ticks inside hit corridor,
         avoiding conflict with the 8 A guard!).
  - Evaluates on the IDENTICAL hard S3 benchmark (`512 env, 1310 ticks, seed=202901`) + S1 (`128 env`) + unseen S3 seed (`202999`).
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

from eth_normal_hit.next_l41.r8_train import (
    evaluate_s1_guarded,
    evaluate_s3_multishot_guarded,
    verify_immutable_assets,
)

R8V7_PT = E_ROOT / "runs/next_l41/R8/r8_leg_only_v7/best_s3.pt"
R8V7_CFG = E_ROOT / "runs/next_l41/R8/r8_leg_only_v7/resolved_config.json"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", type=Path, default=R8V7_PT)
    p.add_argument("--base-config", type=Path, default=R8V7_CFG)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--iterations", type=int, default=240)
    p.add_argument("--steps-per-iter", type=int, default=128)
    p.add_argument("--critic-warmup-iters", type=int, default=12)
    p.add_argument("--full-unfreeze-iter", type=int, default=60)
    p.add_argument("--eval-interval", type=int, default=20)
    p.add_argument("--s3-eval-interval", type=int, default=40)
    p.add_argument("--save-interval", type=int, default=40)
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--lr", type=float, default=5.0e-5)
    p.add_argument("--min-lr", type=float, default=1.2e-5)
    p.add_argument("--desired-kl", type=float, default=0.0085)
    p.add_argument("--reset-leg-std", type=float, default=0.32)
    p.add_argument("--reset-arm-std", type=float, default=0.22)
    p.add_argument("--arm-plan-a", type=float, default=8.0)
    p.add_argument("--leg-plan-a", type=float, default=39.5)
    p.add_argument("--leg-dv-hip-thigh", type=float, default=2.2)
    p.add_argument("--leg-dv-calf", type=float, default=4.2)
    p.add_argument("--termination-penalty", type=float, default=-220.0)
    p.add_argument("--flat-tilt-scale", type=float, default=-5.0)
    p.add_argument("--excess-tilt-deg", type=float, default=14.0)
    p.add_argument("--excess-tilt-scale", type=float, default=-38.0)
    p.add_argument("--roll-rate-pen", type=float, default=-24.0)
    p.add_argument("--single-foot-run-pen", type=float, default=-32.0)
    p.add_argument("--rear-unload-pen", type=float, default=-36.0)
    p.add_argument("--lateral-brake-pen", type=float, default=-8.0)
    p.add_argument("--arm-cres-scale", type=float, default=-4.5)
    p.add_argument("--leg-cres-scale", type=float, default=-6.5)
    p.add_argument("--ori-sharp-bonus", type=float, default=180.0)
    p.add_argument("--zone-sharp-bonus", type=float, default=120.0)
    p.add_argument("--tilt-window-weight", type=float, default=2.2)
    p.add_argument("--reversal-curriculum-frac", type=float, default=0.35)
    p.add_argument("--teacher-arm-bc-weight", type=float, default=0.45)
    p.add_argument("--max-step-dist", type=float, default=2.45)
    p.add_argument("--dry-run", action="store_true")
    return p


def build_phase2_r9_config(args: argparse.Namespace):
    from eth_normal_hit.config import EthNormalHitConfig

    cfg = EthNormalHitConfig.from_json(args.base_config)
    cfg.robot_usd_path = "measured_calibrated"
    cfg.robot.physics_dt_s = 0.001
    cfg.robot.control_dt_s = 0.01
    cfg.domain_rand.added_mass_kg_range = (0.0, 0.0)

    # Hard S3-matched multi-shot continuous rally distribution (NO easy standing/empty dilution!)
    cfg.targets.standing_env_ratio = 0.0
    cfg.targets.no_target_slot_prob = 0.0
    cfg.targets.post_jump_reset_prob = 0.25
    cfg.targets.max_step_distance_m = float(args.max_step_dist)
    cfg.targets.front_drop_zone_prob = 0.22  # balanced tactical exposure for front_drop separation!

    # Stability + accuracy rewards
    cfg.rewards.termination_penalty = float(args.termination_penalty)
    cfg.rewards.base_flat_tilt_scale = float(args.flat_tilt_scale)
    cfg.rewards.stance_plant_scale = 68.0
    cfg.rewards.micro_step_penalty_scale = 12.0
    cfg.rewards.ee_ori_scale = 9800.0
    cfg.rewards.ee_vel_scale = 7400.0
    cfg.rewards.deflection_quality_scale = 9500.0
    cfg.rewards.swing_corridor_scale = 260.0
    cfg.rewards.legal_return_bonus_scale = 260.0
    cfg.rewards.face_net_deadzone_deg = 28.0

    # Keep 1 kHz GPU DualGuard as hard electrical barrier; use clean PPO + C_res shaping (no N-P3O collapse)
    cfg.constraints.use_np3o = False
    cfg.constraints.arm_current_limit_a = float(args.arm_plan_a)
    cfg.constraints.leg_current_limit_a = float(args.leg_plan_a)

    # Training schedule
    cfg.np3o.num_envs = int(args.num_envs)
    cfg.np3o.iterations = int(args.iterations)
    cfg.np3o.steps_per_iter = int(args.steps_per_iter)
    cfg.np3o.learning_rate = float(args.lr)
    cfg.np3o.min_lr = float(args.min_lr)
    cfg.np3o.max_lr = max(float(args.lr) * 2.5, 1.5e-4)
    cfg.np3o.lr_schedule = "cosine"
    cfg.np3o.desired_kl = float(args.desired_kl)
    cfg.np3o.eval_interval = int(args.eval_interval)
    cfg.np3o.save_interval = int(args.save_interval)
    cfg.np3o.seed = int(args.seed)
    cfg.np3o.dev_val_trials = min(128, int(args.num_envs))
    cfg.np3o.stance_actor_reg_weight = 1.25
    cfg.np3o.stance_actor_deadzone = 0.07
    cfg.curriculum.enabled = False
    cfg.curriculum.initial_difficulty = 1.0
    return cfg


def install_phase2_r9_hooks(env, args: argparse.Namespace) -> dict[str, Any]:
    """Attach 1 kHz GPU dual guards + B's C_res projection-residual shaping + S3 anti-collapse shaping."""
    from eth_normal_hit.eth_normal_hit_env import quat_inverse_rotate
    from eth_normal_hit.next_l41 import gpu_guards as gg

    dev = env.device
    n = int(env.num_envs)
    decim = int(env.cfg.decimation)
    dt = float(env.step_dt)
    leg_ids = list(env.joint_ids[:12])
    arm_ids = list(env.joint_ids[12:])
    default_q18 = env.default_q18
    limits18 = env.limits18

    q_min_leg = torch.maximum(limits18[:12, 0], default_q18[:12] - 0.75)
    q_max_leg = torch.minimum(limits18[:12, 1], default_q18[:12] + 0.75)
    q_min_arm = torch.maximum(limits18[12:, 0], default_q18[12:] - 2.65)
    q_max_arm = torch.minimum(limits18[12:, 1], default_q18[12:] + 2.65)

    dv_12 = (float(args.leg_dv_hip_thigh),) * 8 + (float(args.leg_dv_calf),) * 4
    guard = gg.DualGuardModule(
        q_min_leg, q_max_leg, q_min_arm, q_max_arm,
        device=dev,
        arm_plan_a=float(args.arm_plan_a),
        leg_plan_a=float(args.leg_plan_a),
        leg_dv_rad_s=dv_12,
    )

    arm_km = torch.tensor(gg.ARM_KM_TUPLE, dtype=torch.float32, device=dev)
    arm_inv_km2 = 1.0 / (arm_km * arm_km)
    leg_inv_km2 = 1.0 / (gg.LEG_KM * gg.LEG_KM)
    tilt_thresh_rad = math.radians(float(args.excess_tilt_deg))
    rows = torch.arange(n, device=dev)

    state: dict[str, Any] = {
        "active": False,
        "sub_idx": 0,
        "orig_cmd_q18": torch.zeros((n, 18), device=dev),
        "orig_act18": torch.zeros((n, 18), device=dev),
        "q_send_arm_last": torch.zeros((n, 6), device=dev),
        "q_send_leg_last": torch.zeros((n, 12), device=dev),
        "tick_req_arm_cons_max": torch.zeros(n, device=dev),
        "tick_req_leg_cons_max": torch.zeros(n, device=dev),
        "tick_post_arm_abs_max": torch.zeros(n, device=dev),
        "tick_post_arm_cons_max": torch.zeros(n, device=dev),
        "tick_post_leg_abs_max": torch.zeros(n, device=dev),
        "tick_post_leg_cons_max": torch.zeros(n, device=dev),
        "tick_post_arm_gt8p5_ms": torch.zeros(n, device=dev),
        "tick_post_leg_abs_gt42_ms": torch.zeros(n, device=dev),
        "tick_post_leg_cons_gt42_ms": torch.zeros(n, device=dev),
        "tick_arm_lim_cnt": torch.zeros(n, device=dev),
        "tick_leg_lim_cnt": torch.zeros(n, device=dev),
        "tick_arm_cres_sum": torch.zeros(n, device=dev),
        "tick_leg_cres_sum": torch.zeros(n, device=dev),
        "arm_tau_cur": torch.zeros((n, 6), device=dev),
        "leg_tau_cur": torch.zeros((n, 12), device=dev),
        "guard": guard,
        "shaping_enabled": True,
    }

    orig_pre_physics_step = env._pre_physics_step
    orig_apply_action = env._apply_action
    orig_scene_update = env.scene.update
    orig_get_rewards = env._get_rewards
    orig_reset_idx = env._reset_idx
    rev_frac = float(args.reversal_curriculum_frac)

    def hooked_reset_idx(env_ids: torch.Tensor) -> None:
        orig_reset_idx(env_ids)
        if rev_frac > 0.0 and state["shaping_enabled"] and env_ids.numel() > 0:
            k = int(env_ids.numel())
            pick = torch.rand(k, device=dev) < rev_frac
            if bool(pick.any()):
                pids = env_ids[pick]
                m = int(pids.numel())
                with torch.inference_mode():
                    vel = env.robot.data.root_vel_w[pids].clone()
                    signs = torch.where(torch.rand(m, device=dev) < 0.5, 1.0, -1.0)
                    vel[:, 1] = signs * torch.empty(m, device=dev).uniform_(0.65, 1.35)
                    vel[:, 0] = torch.empty(m, device=dev).uniform_(-0.45, 0.45)
                    vel[:, 3] = torch.empty(m, device=dev).uniform_(-0.9, 0.9)  # roll rate disturbance
                    vel[:, 5] = torch.empty(m, device=dev).uniform_(-0.8, 0.8)  # yaw rate disturbance
                    env.robot.write_root_velocity_to_sim(vel, env_ids=pids)

    def hooked_pre_physics_step(actions_18: torch.Tensor) -> None:
        orig_pre_physics_step(actions_18)
        state["orig_cmd_q18"].copy_(env.cmd_q18)
        state["orig_act18"].copy_(env.act18)
        state["sub_idx"] = 0
        state["tick_req_arm_cons_max"].zero_()
        state["tick_req_leg_cons_max"].zero_()
        state["tick_post_arm_abs_max"].zero_()
        state["tick_post_arm_cons_max"].zero_()
        state["tick_post_leg_abs_max"].zero_()
        state["tick_post_leg_cons_max"].zero_()
        state["tick_post_arm_gt8p5_ms"].zero_()
        state["tick_post_leg_abs_gt42_ms"].zero_()
        state["tick_post_leg_cons_gt42_ms"].zero_()
        state["tick_arm_lim_cnt"].zero_()
        state["tick_leg_lim_cnt"].zero_()
        state["tick_arm_cres_sum"].zero_()
        state["tick_leg_cres_sum"].zero_()
        state["active"] = True

    def hooked_apply_action() -> None:
        if state["active"]:
            d = env.robot.data
            q_pre_arm = d.joint_pos[:, arm_ids]
            qd_pre_arm = d.joint_vel[:, arm_ids]
            kp_arm = d.joint_stiffness[:, arm_ids]
            kd_arm = d.joint_damping[:, arm_ids]
            q_req_arm = state["orig_cmd_q18"][:, 12:]

            q_send_arm, arm_act, _aa, req_arm_c = guard.project_arm(
                q_req_arm, q_pre_arm, qd_pre_arm, kp_arm, kd_arm
            )

            q_pre_leg = d.joint_pos[:, leg_ids]
            qd_pre_leg = d.joint_vel[:, leg_ids]
            kp_leg = d.joint_stiffness[:, leg_ids]
            kd_leg = d.joint_damping[:, leg_ids]
            q_req_leg = state["orig_cmd_q18"][:, :12]

            q_send_leg, leg_act, _la, req_leg_c = guard.project_leg(
                q_req_leg, q_pre_leg, qd_pre_leg, kp_leg, kd_leg
            )

            env.cmd_q18[:, 12:] = q_send_arm
            env.cmd_q18[:, :12] = q_send_leg
            state["q_send_arm_last"].copy_(q_send_arm)
            state["q_send_leg_last"].copy_(q_send_leg)

            torch.maximum(state["tick_req_arm_cons_max"], req_arm_c, out=state["tick_req_arm_cons_max"])
            torch.maximum(state["tick_req_leg_cons_max"], req_leg_c, out=state["tick_req_leg_cons_max"])
            state["tick_arm_lim_cnt"] += arm_act.float()
            state["tick_leg_lim_cnt"] += leg_act.float()

            tau_req_a = torch.clamp(kp_arm * (q_req_arm - q_pre_arm) - kd_arm * qd_pre_arm, -guard.arm_eff32, guard.arm_eff32)
            tau_send_a = torch.clamp(kp_arm * (q_send_arm - q_pre_arm) - kd_arm * qd_pre_arm, -guard.arm_eff32, guard.arm_eff32)
            tau_req_l = torch.clamp(kp_leg * (q_req_leg - q_pre_leg) - kd_leg * qd_pre_leg, -guard.leg_eff32, guard.leg_eff32)
            tau_send_l = torch.clamp(kp_leg * (q_send_leg - q_pre_leg) - kd_leg * qd_pre_leg, -guard.leg_eff32, guard.leg_eff32)

            # B's normalized 1 kHz torque-projection residual C_res = ||(tau_req - tau_send)/tau_lim||^2
            state["tick_arm_cres_sum"] += ((tau_req_a - tau_send_a) / guard.arm_eff32).square().sum(dim=-1)
            state["tick_leg_cres_sum"] += ((tau_req_l - tau_send_l) / guard.leg_eff32).square().sum(dim=-1)
            state["arm_tau_cur"].copy_(tau_send_a)
            state["leg_tau_cur"].copy_(tau_send_l)
        orig_apply_action()

    def hooked_scene_update(dt: float) -> None:
        orig_scene_update(dt=dt)
        if not state["active"]:
            return
        d = env.robot.data
        qd_post_arm = d.joint_vel[:, arm_ids]
        qd_post_leg = d.joint_vel[:, leg_ids]
        tau_a = state["arm_tau_cur"]
        tau_l = state["leg_tau_cur"]

        la = (tau_a * tau_a) * arm_inv_km2
        ma = tau_a * qd_post_arm
        arm_abs = ((la.sum(dim=-1) + ma.sum(dim=-1)) / gg.ARM_VBUS).abs()
        arm_cons = (la + ma.clamp_min(0.0)).sum(dim=-1) / gg.ARM_VBUS

        ll = (tau_l * tau_l).sum(dim=-1) * leg_inv_km2
        ml = tau_l * qd_post_leg
        leg_abs = ((ll + ml.sum(dim=-1)) / gg.LEG_VBUS).abs()
        leg_cons = (ll + ml.clamp_min(0.0).sum(dim=-1)) / gg.LEG_VBUS

        torch.maximum(state["tick_post_arm_abs_max"], arm_abs, out=state["tick_post_arm_abs_max"])
        torch.maximum(state["tick_post_arm_cons_max"], arm_cons, out=state["tick_post_arm_cons_max"])
        torch.maximum(state["tick_post_leg_abs_max"], leg_abs, out=state["tick_post_leg_abs_max"])
        torch.maximum(state["tick_post_leg_cons_max"], leg_cons, out=state["tick_post_leg_cons_max"])
        state["tick_post_arm_gt8p5_ms"] += (arm_cons > 8.5).float()
        state["tick_post_leg_abs_gt42_ms"] += (leg_abs > 42.0).float()
        state["tick_post_leg_cons_gt42_ms"] += (leg_cons > 42.0).float()

        s_i = state["sub_idx"]
        if s_i == decim - 1:
            orig_cmd = state["orig_cmd_q18"]
            q_sa = state["q_send_arm_last"]
            q_sl = state["q_send_leg_last"]
            chg_a = q_sa != orig_cmd[:, 12:]
            chg_l = q_sl != orig_cmd[:, :12]
            fb_a = (q_sa - default_q18[12:]) / 2.65
            fb_l = (q_sl - default_q18[:12]) / 0.75
            env.act18[:, 12:] = torch.where(chg_a, fb_a, state["orig_act18"][:, 12:])
            env.act18[:, :12] = torch.where(chg_l, fb_l, state["orig_act18"][:, :12])
        state["sub_idx"] = s_i + 1

    def hooked_get_rewards() -> torch.Tensor:
        state["active"] = False
        rew = orig_get_rewards()

        arm_cres = state["tick_arm_cres_sum"] / float(decim)
        leg_cres = state["tick_leg_cres_sum"] / float(decim)

        if state["shaping_enabled"]:
            d = env.robot.data
            g_b = d.projected_gravity_b
            tilt_rad = torch.asin(torch.hypot(g_b[:, 0], g_b[:, 1]).clamp(0.0, 1.0))
            tilt_exc = (tilt_rad - tilt_thresh_rad).clamp_min(0.0)
            r_tilt_exc = (float(args.excess_tilt_scale) * dt) * tilt_exc.square()

            w_b = quat_inverse_rotate(d.root_quat_w, d.root_com_ang_vel_w)
            r_roll_rate = (float(args.roll_rate_pen) * dt) * (w_b[:, 0].square() + 0.35 * w_b[:, 1].square())

            v_w = d.root_com_lin_vel_w
            v_xy = v_w[:, :2].norm(dim=-1)
            fc = env.observed_foot_contact.float()  # [FL, FR, RL, RR]
            n_feet = fc.sum(dim=-1)
            r_low_supp = (float(args.single_foot_run_pen) * dt) * ((v_xy > 0.40).float() * (n_feet <= 1.0).float())

            # Directly target 52.9% both-rear-feet-off-ground failure mode!
            both_rear_off = ((fc[:, 2] < 0.5) & (fc[:, 3] < 0.5) & (v_xy > 0.35)).float()
            r_rear = (float(args.rear_unload_pen) * dt) * both_rear_off

            # Early lateral-overshoot braking shaping (when |vy|>0.65 and moving AWAY from target y!)
            base_xy = (d.root_pos_w - env.scene.env_origins)[:, :2]
            tgt_xy = env.scheduler.target_pos[rows, env.scheduler.slot_idx][:, :2]
            dy_to_tgt = tgt_xy[:, 1] - base_xy[:, 1]
            vy = v_w[:, 1]
            wrong_dir_vy = (vy * dy_to_tgt < 0.0) & (vy.abs() > 0.55)
            near_tgt_fast_vy = (dy_to_tgt.abs() < 0.35) & (vy.abs() > 0.75)
            r_brake = (float(args.lateral_brake_pen) * dt) * (
                wrong_dir_vy.float() * (vy.abs() - 0.50).square()
                + 0.5 * near_tgt_fast_vy.float() * (vy.abs() - 0.65).square()
            )

            # B's guard projection residual cost C_res (cleanly drives pre-guard requests into safe budget!)
            r_cres = (float(args.arm_cres_scale) * dt) * arm_cres + (float(args.leg_cres_scale) * dt) * leg_cres

            # Upright-gated hit precision & tactical zone separation bonus
            r_prec = torch.zeros_like(rew)
            hm = env.last_diagnostics.get("hit_mask")
            if hm is not None and bool(hm.any()):
                pos_ok = (env.last_diagnostics["ee_pos_err_m"] <= 0.10).float()
                ori_deg = env.last_diagnostics["ee_ori_err_deg"]
                upright_ok = (tilt_rad <= math.radians(14.0)).float()
                r_prec = hm.float() * pos_ok * upright_ok * float(args.ori_sharp_bonus) * torch.exp(-(ori_deg / 5.0).square())
                if "target_aim_err_m" in env.last_diagnostics:
                    r_prec = r_prec + hm.float() * pos_ok * upright_ok * float(args.zone_sharp_bonus) * torch.exp(
                        -(env.last_diagnostics["target_aim_err_m"] / 0.45).square()
                    )

            rew = rew + r_tilt_exc + r_roll_rate + r_low_supp + r_rear + r_brake + r_cres + r_prec
            env.last_diagnostics["instability_flag"] = (
                (tilt_rad > math.radians(13.0)) | (w_b[:, 0].abs() > 1.35) | (both_rear_off > 0.5)
            ).float()

        env.last_diagnostics["post_arm_abs_max_a"] = state["tick_post_arm_abs_max"].clone()
        env.last_diagnostics["post_arm_cons_max_a"] = state["tick_post_arm_cons_max"].clone()
        env.last_diagnostics["post_leg_abs_max_a"] = state["tick_post_leg_abs_max"].clone()
        env.last_diagnostics["post_leg_cons_max_a"] = state["tick_post_leg_cons_max"].clone()
        env.last_diagnostics["post_arm_gt8p5_ms"] = state["tick_post_arm_gt8p5_ms"].clone()
        env.last_diagnostics["post_leg_abs_gt42_ms"] = state["tick_post_leg_abs_gt42_ms"].clone()
        env.last_diagnostics["post_leg_cons_gt42_ms"] = state["tick_post_leg_cons_gt42_ms"].clone()
        env.last_diagnostics["req_arm_cons_max_a"] = state["tick_req_arm_cons_max"].clone()
        env.last_diagnostics["req_leg_cons_max_a"] = state["tick_req_leg_cons_max"].clone()
        env.last_diagnostics["arm_guard_lim_frac"] = state["tick_arm_lim_cnt"] / float(decim)
        env.last_diagnostics["leg_guard_lim_frac"] = state["tick_leg_lim_cnt"] / float(decim)
        env.last_diagnostics["arm_cres"] = arm_cres
        env.last_diagnostics["leg_cres"] = leg_cres
        return rew

    env._pre_physics_step = hooked_pre_physics_step
    env._apply_action = hooked_apply_action
    env.scene.update = hooked_scene_update
    env._get_rewards = hooked_get_rewards
    env._reset_idx = hooked_reset_idx
    return state


def set_progressive_unfreeze(agent, trainer, *, stage: str, lr: float) -> tuple[int, int]:
    """Configure progressive unfreezing while keeping `obs_norm` strictly frozen."""
    for name, param in agent.actor.named_parameters():
        if stage == "phase_a":
            # Train leg_head + arm_head + log_std + last trunk block (`trunk.6.*`, `trunk.7.*`)
            is_early_trunk = name.startswith("trunk.0.") or name.startswith("trunk.1.") or name.startswith("trunk.3.") or name.startswith("trunk.4.")
            param.requires_grad_(not is_early_trunk)
        else:
            param.requires_grad_(True)
    trainer.optimizer = torch.optim.Adam([p for p in agent.parameters() if p.requires_grad], lr=lr)
    n_tr = sum(p.numel() for p in agent.actor.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in agent.actor.parameters())
    return n_tr, n_tot


def apply_feasible_teacher_arm_bc(
    agent,
    teacher_actor,
    storage,
    feasible_mask_flat: torch.Tensor,
    *,
    bc_weight: float,
    lr: float,
) -> float:
    """One lightweight supervised anchor step on guard-feasible hit-window ticks to preserve arm precision."""
    if bc_weight <= 0.0 or not bool(feasible_mask_flat.any()):
        return 0.0
    obs_flat = storage.actor_obs.reshape(-1, storage.actor_obs.shape[-1])[feasible_mask_flat]
    if obs_flat.shape[0] < 16:
        return 0.0
    if obs_flat.shape[0] > 4096:
        perm = torch.randperm(obs_flat.shape[0], device=obs_flat.device)[:4096]
        obs_flat = obs_flat[perm]
    with torch.no_grad():
        t_arm = teacher_actor.mean_action(obs_flat)[:, 12:]
    arm_params = [p for n, p in agent.actor.named_parameters() if p.requires_grad and (n.startswith("arm_head.") or n.startswith("trunk."))]
    if not arm_params:
        return 0.0
    agent.actor.train()
    pred_arm = agent.actor.mean_action(obs_flat)[:, 12:]
    loss = bc_weight * (pred_arm - t_arm).square().mean()
    opt = torch.optim.SGD(arm_params, lr=lr * 2.5)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(arm_params, 0.5)
    opt.step()
    agent.actor.eval()
    return float(loss.item())


def main() -> None:
    parser = build_arg_parser()
    if "--dry-run" in sys.argv:
        args, _ = parser.parse_known_args()
        verify_immutable_assets()
        cfg = build_phase2_r9_config(args)
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=True)
        cfg.to_json(args.output / "resolved_config.json")
        print(f"[PHASE2-R9 DRY-RUN] OK -> {args.output / 'resolved_config.json'}")
        return

    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    verify_immutable_assets()
    cfg = build_phase2_r9_config(args)
    args.output = args.output.resolve()
    if (args.output / "resolved_config.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    cfg.to_json(args.output / "resolved_config.json")

    app = AppLauncher(args).app
    stop_flag = {"signal": None}
    signal.signal(signal.SIGINT, lambda s, _f: stop_flag.__setitem__("signal", signal.Signals(s).name))
    signal.signal(signal.SIGTERM, lambda s, _f: stop_flag.__setitem__("signal", signal.Signals(s).name))

    try:
        from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env
        from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, NUM_COSTS, AsymmetricEthAgent
        from eth_normal_hit.np3o import NP3OWorldModelTrainer, RolloutStorage
        from eth_normal_hit.train_eth_normal_hit import build_fixed_dev_val_panel

        torch.manual_seed(cfg.np3o.seed)
        np.random.seed(cfg.np3o.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.np3o.seed)

        env = create_eth_normal_hit_env(cfg)
        hook_state = install_phase2_r9_hooks(env, args)
        device = env.device
        default_q18_np = env.default_q18.detach().cpu().numpy()

        agent = AsymmetricEthAgent(
            actor_obs_dim=ACTOR_OBS_DIM, critic_obs_dim=CRITIC_OBS_DIM, act_dim=ACT_DIM, num_costs=NUM_COSTS,
            actor_hidden_dims=cfg.np3o.actor_hidden_dims, critic_hidden_dims=cfg.np3o.critic_hidden_dims,
            activation=cfg.np3o.activation, use_layer_norm=cfg.np3o.use_layer_norm,
            decoupled_leg_arm_heads=cfg.np3o.decoupled_leg_arm_heads,
            use_tanh_action_bound=cfg.robot.use_tanh_action_bound,
            state_dependent_std=cfg.np3o.state_dependent_std,
            init_leg_noise_std=cfg.np3o.init_leg_noise_std, init_arm_noise_std=cfg.np3o.init_arm_noise_std,
            min_log_std=cfg.np3o.min_log_std, max_log_std=cfg.np3o.max_log_std,
        ).to(device)
        trainer = NP3OWorldModelTrainer(agent, cfg, device=device)
        trainer.load_checkpoint(
            args.resume, load_optimizer=False, restore_rng=False, actor_only=True,
            reset_leg_std=float(args.reset_leg_std), reset_arm_std=float(args.reset_arm_std),
        )
        teacher_actor = copy.deepcopy(agent.actor).eval()
        for p in teacher_actor.parameters():
            p.requires_grad_(False)

        n_tr, n_tot = set_progressive_unfreeze(agent, trainer, stage="phase_a", lr=cfg.np3o.learning_rate)
        print(f"[PHASE2-R9] Phase A progressive unfreeze: {n_tr}/{n_tot} actor params (obs_norm frozen)", flush=True)

        storage = RolloutStorage(
            steps_per_iter=cfg.np3o.steps_per_iter, num_envs=env.num_envs,
            actor_obs_dim=ACTOR_OBS_DIM, critic_obs_dim=CRITIC_OBS_DIM, act_dim=ACT_DIM, num_costs=NUM_COSTS,
            device=device,
        )
        dev_val_panel = build_fixed_dev_val_panel(cfg, count=cfg.np3o.dev_val_trials, seed=999123)

        v0 = evaluate_s1_guarded(env, agent.actor, dev_val_panel, hook_state)
        s3_0 = evaluate_s3_multishot_guarded(env, agent.actor, hook_state, seed=202901, ticks=1310)
        print(f"[R9 INIT S1] leg={v0['legal_return']*100:5.1f}% z|l={v0['zone_given_legal']*100:5.1f}% ori={v0['ori_err_deg']:4.1f}deg armPk={v0['post_arm_cons_pk']:.2f}A legPk={v0['post_leg_abs_pk']:.2f}A", flush=True)
        print(f"[R9 INIT S3] fall={s3_0['s3_fall_envs']}/512 ({s3_0['s3_fall_rate']*100:5.2f}%) leg={s3_0['s3_legal_rate']*100:5.1f}% z|l={s3_0['s3_zone_given_legal']*100:5.1f}% ori={s3_0['s3_ori_deg']:4.1f}deg gt8.5={s3_0['s3_arm_gt8p5_ms']:.0f}ms gt42={s3_0['s3_leg_abs_gt42_ms']:.0f}/{s3_0['s3_leg_cons_gt42_ms']:.0f}ms lim={s3_0['s3_arm_lim_pct']:.1f}%/{s3_0['s3_leg_lim_pct']:.1f}%", flush=True)

        obs_dict, _ = env.reset()
        actor_obs, critic_obs = obs_dict["policy"], obs_dict["critic"]
        metrics_jsonl = args.output / "training_metrics.jsonl"
        with metrics_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"iter": 0, "init_s1": v0, "init_s3": s3_0}) + "\n")

        t0 = time.perf_counter()
        best_s3_score = -1e9
        best_s3_falls = 999
        history: list[dict[str, Any]] = []
        feas_buf = torch.zeros((cfg.np3o.steps_per_iter, env.num_envs), dtype=torch.bool, device=device)

        for it in range(1, cfg.np3o.iterations + 1):
            if stop_flag["signal"] is not None:
                trainer.save_checkpoint(args.output / "interrupt_latest.pt", default_q18=default_q18_np, metrics=history[-1] if history else {})
                break

            if it == int(args.full_unfreeze_iter):
                cur_lr = float(trainer.optimizer.param_groups[0]["lr"])
                n_tr, n_tot = set_progressive_unfreeze(agent, trainer, stage="phase_b", lr=min(cur_lr, 3.5e-5))
                print(f"[PHASE2-R9] Iter {it}: Phase B FULL actor unfreeze ({n_tr}/{n_tot} params, obs_norm frozen, lr={min(cur_lr, 3.5e-5):.2e})", flush=True)

            t_iter = time.perf_counter()
            storage.clear()
            feas_buf.zero_()
            agent.eval()

            hit_pos, hit_ori, hit_vel = [], [], []
            post_arm_pk = post_leg_abs_pk = post_leg_cons_pk = 0.0
            arm_lim_sum = leg_lim_sum = arm_cres_sum = leg_cres_sum = term_sum = 0.0

            with torch.no_grad():
                for st_i in range(cfg.np3o.steps_per_iter):
                    agent.critic.obs_norm.update(critic_obs)
                    agent.cost_critics.obs_norm.update(critic_obs)
                    act, logp, mu, std, val, cost_val = agent.act_and_evaluate(actor_obs, critic_obs)
                    next_obs_dict, rew, terminated, truncated, extras = env.step(act)
                    next_actor_obs, next_critic_obs = next_obs_dict["policy"], next_obs_dict["critic"]
                    costs, diag = extras["costs"], extras["diagnostics"]

                    t_rem = actor_obs[:, 102]
                    t_val = actor_obs[:, 103] > 0.5
                    in_hit_win = t_val & (t_rem >= -cfg.np3o.hit_window_post_s) & (t_rem <= cfg.np3o.hit_window_pre_s)
                    sample_w = torch.where(in_hit_win, torch.full_like(rew, float(cfg.np3o.hit_window_sample_weight)), torch.ones_like(rew))
                    instab = (diag.get("instability_flag", torch.zeros_like(rew)) > 0.5) | terminated
                    sample_w = torch.where(instab, torch.maximum(sample_w, torch.full_like(rew, float(args.tilt_window_weight))), sample_w)

                    # Guard-feasible hit-window ticks for conflict-free arm teacher anchor
                    feas_buf[st_i] = in_hit_win & (diag["arm_cres"] < 0.08) & (~terminated)

                    boot_val = boot_cval = None
                    boot_mask = truncated & (~terminated)
                    if bool(boot_mask.any()) and "final_critic_observation" in extras:
                        fc = extras["final_critic_observation"]
                        boot_val = agent.critic(fc)
                        boot_cval = agent.cost_critics(fc)

                    storage.add(
                        actor_obs=actor_obs, next_actor_obs=next_actor_obs, critic_obs=critic_obs,
                        actions=act, logp=logp, old_mean=mu, old_std=std, rewards=rew, costs=costs,
                        values=val, cost_values=cost_val, terminated=terminated, truncated=truncated,
                        sample_weight=sample_w, wm_aux=diag["wm_aux"],
                        timeout_bootstrap_val=boot_val, timeout_bootstrap_cost_val=boot_cval,
                        gamma=cfg.np3o.gamma, cost_gamma=cfg.np3o.cost_gamma,
                    )

                    hm = diag["hit_mask"]
                    if bool(hm.any()):
                        hit_pos.append(diag["ee_pos_err_m"][hm].detach().cpu())
                        hit_ori.append(diag["ee_ori_err_deg"][hm].detach().cpu())
                        hit_vel.append(diag["ee_vel_err_mps"][hm].detach().cpu())
                    post_arm_pk = max(post_arm_pk, float(diag["post_arm_cons_max_a"].max().item()))
                    post_leg_abs_pk = max(post_leg_abs_pk, float(diag["post_leg_abs_max_a"].max().item()))
                    post_leg_cons_pk = max(post_leg_cons_pk, float(diag["post_leg_cons_max_a"].max().item()))
                    arm_lim_sum += float(diag["arm_guard_lim_frac"].mean().item())
                    leg_lim_sum += float(diag["leg_guard_lim_frac"].mean().item())
                    arm_cres_sum += float(diag["arm_cres"].mean().item())
                    leg_cres_sum += float(diag["leg_cres"].mean().item())
                    term_sum += float(terminated.float().mean().item())

                    actor_obs, critic_obs = next_actor_obs, next_critic_obs

                storage.compute_gae(
                    agent.critic(critic_obs), agent.cost_critics(critic_obs),
                    gamma=cfg.np3o.gamma, gae_lambda=cfg.np3o.gae_lambda,
                    cost_gamma=cfg.np3o.cost_gamma, cost_gae_lambda=cfg.np3o.cost_gae_lambda,
                )

            upd = trainer.update(storage, critic_only=(it <= int(args.critic_warmup_iters)))
            bc_loss = 0.0
            if it > int(args.critic_warmup_iters):
                bc_loss = apply_feasible_teacher_arm_bc(
                    agent, teacher_actor, storage, feas_buf.reshape(-1),
                    bc_weight=float(args.teacher_arm_bc_weight), lr=float(upd["lr"]),
                )

            iter_s = max(1e-4, time.perf_counter() - t_iter)
            fps = (env.num_envs * cfg.np3o.steps_per_iter) / iter_s
            row: dict[str, Any] = {
                "iter": it, "wall_s": round(time.perf_counter() - t0, 1), "fps": round(fps, 0),
                "rew": round(float(storage.raw_rewards.mean().item()), 4),
                "pos_cm": round(float(torch.cat(hit_pos).mean().item() * 100.0), 2) if hit_pos else None,
                "ori_deg": round(float(torch.cat(hit_ori).mean().item()), 2) if hit_ori else None,
                "vel_mps": round(float(torch.cat(hit_vel).mean().item()), 3) if hit_vel else None,
                "term_pct": round((term_sum / cfg.np3o.steps_per_iter) * 100.0, 4),
                "arm_lim_pct": round((arm_lim_sum / cfg.np3o.steps_per_iter) * 100.0, 2),
                "leg_lim_pct": round((leg_lim_sum / cfg.np3o.steps_per_iter) * 100.0, 2),
                "arm_cres": round(arm_cres_sum / cfg.np3o.steps_per_iter, 4),
                "leg_cres": round(leg_cres_sum / cfg.np3o.steps_per_iter, 4),
                "bc_loss": round(bc_loss, 5),
                "post_arm_pk": round(post_arm_pk, 2), "post_leg_abs_pk": round(post_leg_abs_pk, 2),
                "kl": round(upd["kl"], 5), "lr": upd["lr"],
            }
            if it == 1 or it % 10 == 0 or it == cfg.np3o.iterations:
                print(
                    f"[R9 it {it:3d}/{cfg.np3o.iterations}] ({row['wall_s']:6.1f}s, {fps:5.0f} sps) "
                    f"rew={row['rew']:+7.3f} pos={row['pos_cm']}cm ori={row['ori_deg']}deg "
                    f"term={row['term_pct']:5.3f}% lim={row['arm_lim_pct']:4.1f}%/{row['leg_lim_pct']:4.1f}% "
                    f"cres={row['arm_cres']:.3f}/{row['leg_cres']:.3f} bc={row['bc_loss']:.4f} kl={row['kl']:.4f}",
                    flush=True,
                )

            if it % cfg.np3o.eval_interval == 0 or it == cfg.np3o.iterations:
                v_live = evaluate_s1_guarded(env, agent.actor, dev_val_panel, hook_state)
                v_ema = evaluate_s1_guarded(env, trainer.ema_actor, dev_val_panel, hook_state)
                row["dev_s1_live"] = v_live
                row["dev_s1_ema"] = v_ema
                print(
                    f"  [S1 it={it:3d}] live(leg={v_live['legal_return']*100:5.1f}% z|l={v_live['zone_given_legal']*100:5.1f}% ori={v_live['ori_err_deg']:4.1f} stA={v_live['stAir_pct']:4.1f}%) | "
                    f"ema(leg={v_ema['legal_return']*100:5.1f}% z|l={v_ema['zone_given_legal']*100:5.1f}% ori={v_ema['ori_err_deg']:4.1f} stA={v_ema['stAir_pct']:4.1f}%)",
                    flush=True,
                )

                if it % int(args.s3_eval_interval) == 0 or it == cfg.np3o.iterations:
                    s3_live = evaluate_s3_multishot_guarded(env, agent.actor, hook_state, seed=202901, ticks=1310)
                    s3_ema = evaluate_s3_multishot_guarded(env, trainer.ema_actor, hook_state, seed=202901, ticks=1310)

                    def _s3_score(s: dict[str, float]) -> float:
                        return (
                            6.5 * s["s3_legal_rate"]
                            + 2.5 * s["s3_zone_given_legal"]
                            - 35.0 * s["s3_fall_rate"]
                            - 0.05 * s["s3_ori_deg"]
                            - 0.02 * s["s3_stAir_pct"]
                            - 0.10 * s["s3_arm_gt8p5_ms"]
                            - 0.02 * s["s3_leg_abs_gt42_ms"]
                            - 0.02 * s["s3_leg_cons_gt42_ms"]
                        )

                    use_ema = _s3_score(s3_ema) >= _s3_score(s3_live)
                    s3 = s3_ema if use_ema else s3_live
                    sc = _s3_score(s3)
                    row["dev_s3"] = s3
                    row["dev_s3_live"] = s3_live
                    row["dev_s3_ema"] = s3_ema
                    is_best = sc > best_s3_score
                    if is_best:
                        best_s3_score = sc
                        best_s3_falls = int(s3["s3_fall_envs"])
                        trainer.save_checkpoint(
                            args.output / "best_s3.pt",
                            default_q18=default_q18_np,
                            metrics={"iter": it, "s1": v_ema if use_ema else v_live, "s3": s3, "source": "ema" if use_ema else "live"},
                            use_ema_for_primary=use_ema,
                            export_numpy_path=args.output / "policy_numpy_best_s3.npz",
                        )
                    print(
                        f"  [S3 it={it:3d} ({'ema' if use_ema else 'live'})] fall={s3['s3_fall_envs']}/512 ({s3['s3_fall_rate']*100:5.2f}%) "
                        f"[live={s3_live['s3_fall_envs']},ema={s3_ema['s3_fall_envs']}] "
                        f"leg={s3['s3_legal_rate']*100:5.1f}% z|l={s3['s3_zone_given_legal']*100:5.1f}% ori={s3['s3_ori_deg']:4.1f}deg "
                        f"armPk={s3['s3_post_arm_cons_pk']:.2f}A({s3['s3_arm_gt8p5_ms']:.0f}ms) "
                        f"legPk={s3['s3_post_leg_abs_pk']:.2f}/{s3['s3_post_leg_cons_pk']:.2f}A "
                        f"(gt42={s3['s3_leg_abs_gt42_ms']:.0f}/{s3['s3_leg_cons_gt42_ms']:.0f}ms) "
                        f"lim={s3['s3_arm_lim_pct']:.1f}%/{s3['s3_leg_lim_pct']:.1f}% {'*BEST_S3*' if is_best else ''}",
                        flush=True,
                    )

                obs_dict, _ = env.reset()
                actor_obs, critic_obs = obs_dict["policy"], obs_dict["critic"]

            history.append(row)
            with metrics_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            if it % cfg.np3o.save_interval == 0 or it == cfg.np3o.iterations:
                trainer.save_checkpoint(args.output / "latest.pt", default_q18=default_q18_np, metrics=row)

        # Unseen-seed S3 verification on best_s3.pt!
        unseen_s3 = None
        if (args.output / "best_s3.pt").exists():
            ck_b = torch.load(args.output / "best_s3.pt", map_location=device, weights_only=False)
            agent.actor.load_state_dict(ck_b["actor_state_dict"], strict=True)
            unseen_s3 = evaluate_s3_multishot_guarded(env, agent.actor, hook_state, seed=202999, ticks=1310)
            print(f"[R9 UNSEEN S3 seed=202999] fall={unseen_s3['s3_fall_envs']}/512 ({unseen_s3['s3_fall_rate']*100:5.2f}%) leg={unseen_s3['s3_legal_rate']*100:5.1f}% ori={unseen_s3['s3_ori_deg']:4.1f}deg gt8.5={unseen_s3['s3_arm_gt8p5_ms']:.0f}ms gt42={unseen_s3['s3_leg_abs_gt42_ms']:.0f}/{unseen_s3['s3_leg_cons_gt42_ms']:.0f}ms", flush=True)

        summary = {
            "schema": "phase2-r9-guarded-train-v1",
            "total_iterations": trainer.iteration,
            "total_wall_s": round(time.perf_counter() - t0, 1),
            "init_s1": v0, "init_s3": s3_0,
            "best_s3_score": round(best_s3_score, 4),
            "best_s3_falls": best_s3_falls,
            "best_s3_checkpoint": str(args.output / "best_s3.pt") if (args.output / "best_s3.pt").exists() else None,
            "unseen_s3_seed202999": unseen_s3,
            "last_metrics": history[-1] if history else {},
        }
        (args.output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[PHASE2-R9 DONE] wall={summary['total_wall_s']}s best_falls={best_s3_falls}/512", flush=True)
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
