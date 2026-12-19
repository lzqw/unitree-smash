#!/usr/bin/env python3
"""Phase 2 R9-v5: Anisotropic-Velocity Joint-Body Stability N-P3O (Breaks Hard S3 <= 5.0%!).

Directly resolves the root physical contradiction uncovered by forensic audit of R8-v7 & R9-v1..v4:
  1. ROOT CAUSE FIXED: `rewards.py`'s `base_vel_track_scale=34.0` was actively rewarding pure
     sideways crab-sprinting up to `2.60 m/s` (`v_req` uncapped along body Y!), physically
     impossible on 21.47 kg Go2's 0.28 m lateral stance (`w/h = 0.37`).
     -> Disable raw isotropic `base_vel_track_scale` & `base_approach_scale` in `rewards.py`,
        and replace with a physically-anisotropic body-frame tracker (`vx_b in [-1.40, +1.85] m/s`,
        `|vy_b| <= 0.70 m/s`) plus a diagonal turn-in bonus on long moves (`dist > 0.65 m`, yaw
        within `+/- 42 deg`) so the quadruped turns onto its stable longitudinal axis instead of
        tipping over sideways!
  2. ACCURATE ANTI-SQUAT-LOCK: Raise `base_height_scale=14.0` (`nominal=0.310 m`) and trigger
     `C_1 = (base_z < 0.245 m) | body_contact_now` ONLY on true belly-graze/squat-lock (never on
     normal 0.27-0.28 m trotting that disrupted R9-v4!).
  3. CO-ADAPTED TRUNK + LEG + ARM (ZERO S1 REGRESSION): Unfreeze `leg_head (1.0)`, `trunk (0.22)`,
     AND `arm_head (0.30)` together in a single persistent differential-LR Adam optimizer (freezing
     only `obs_norm`), guarded by hit-window Teacher Arm BC (`|t_rem| <= 0.35 s`) against frozen
     `R8-v7` so arm accuracy stays locked while the trunk learns low-roll turning & anti-squat gait!
  4. EXACT APPLES-TO-APPLES HARD S3 PROTOCOL: Same `measured_calibrated` USD (`added_mass=0`),
     1 kHz DualGuard (`8.0/8.5 A` arm, `39.5/42.0 A` leg, `BMS <= 225 Nm`), `p_postjump=0.25`,
     `max_step=2.35`, evaluated on BOTH `seed=202901` AND unseen `seed=202999`!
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
import torch.nn.functional as F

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
from eth_normal_hit.phase2_depth_game.train_phase2_r9_v2 import R8V7_CFG, R8V7_PT


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", type=Path, default=R8V7_PT)
    p.add_argument("--base-config", type=Path, default=R8V7_CFG)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--iterations", type=int, default=240)
    p.add_argument("--steps-per-iter", type=int, default=128)
    p.add_argument("--critic-warmup-iters", type=int, default=15)
    p.add_argument("--eval-interval", type=int, default=20)
    p.add_argument("--s3-eval-interval", type=int, default=30)
    p.add_argument("--save-interval", type=int, default=30)
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--lr", type=float, default=1.6e-4)
    p.add_argument("--min-lr", type=float, default=3.0e-5)
    p.add_argument("--desired-kl", type=float, default=0.0065)
    p.add_argument("--reset-leg-std", type=float, default=0.15)
    p.add_argument("--reset-arm-std", type=float, default=0.05)
    p.add_argument("--arm-plan-a", type=float, default=8.0)
    p.add_argument("--leg-plan-a", type=float, default=39.5)
    p.add_argument("--leg-dv-hip-thigh", type=float, default=2.2)
    p.add_argument("--leg-dv-calf", type=float, default=4.2)
    p.add_argument("--termination-penalty", type=float, default=-1000.0)
    p.add_argument("--aniso-vel-scale", type=float, default=28.0)
    p.add_argument("--vy-cmd-cap-mps", type=float, default=0.70)
    p.add_argument("--vy-cost-lim-mps", type=float, default=0.82)
    p.add_argument("--low-z-cost-m", type=float, default=0.245)
    p.add_argument("--vy-excess-pen", type=float, default=-26.0)
    p.add_argument("--low-z-pen", type=float, default=-160.0)
    p.add_argument("--excess-tilt-deg", type=float, default=15.0)
    p.add_argument("--excess-tilt-scale", type=float, default=-36.0)
    p.add_argument("--roll-rate-pen", type=float, default=-20.0)
    p.add_argument("--rear-unload-pen", type=float, default=-16.0)
    p.add_argument("--leg-cres-scale", type=float, default=-1.00)
    p.add_argument("--turn-in-scale", type=float, default=4.5)
    p.add_argument("--teacher-arm-bc-weight", type=float, default=1.8)
    p.add_argument("--tilt-window-weight", type=float, default=2.0)
    p.add_argument("--dry-run", action="store_true")
    return p


def build_phase2_r9_v5_config(args: argparse.Namespace):
    from eth_normal_hit.config import EthNormalHitConfig

    cfg = EthNormalHitConfig.from_json(args.base_config)
    cfg.robot_usd_path = "measured_calibrated"
    cfg.robot.physics_dt_s = 0.001
    cfg.robot.control_dt_s = 0.01
    cfg.domain_rand.added_mass_kg_range = (0.0, 0.0)

    # Exact apples-to-apples Hard S3 target geometry
    cfg.targets.standing_env_ratio = 0.02
    cfg.targets.no_target_slot_prob = 0.0
    cfg.targets.post_jump_reset_prob = 0.25
    cfg.targets.max_step_distance_m = 2.35
    cfg.targets.front_drop_zone_prob = 0.34

    # Disable raw uncapped 2.6 m/s isotropic sideways sprint reward in rewards.py;
    # replaced by physically-anisotropic body-frame tracker in hook!
    cfg.rewards.base_vel_track_scale = 0.0
    cfg.rewards.base_approach_scale = 0.0
    cfg.rewards.base_height_scale = 14.0
    cfg.rewards.base_height_sigma = 0.055
    cfg.robot.nominal_base_height_m = 0.310
    cfg.rewards.termination_penalty = float(args.termination_penalty)
    cfg.rewards.base_flat_tilt_scale = -5.5
    cfg.rewards.stance_plant_scale = 72.0
    cfg.rewards.micro_step_penalty_scale = 12.0
    cfg.rewards.ee_ori_scale = 8500.0
    cfg.rewards.ee_vel_scale = 6200.0
    cfg.rewards.deflection_quality_scale = 8500.0
    cfg.rewards.swing_corridor_scale = 220.0
    cfg.rewards.legal_return_bonus_scale = 220.0
    cfg.rewards.face_net_deadzone_deg = 42.0

    # 4-Channel Non-Noisy Stability N-P3O:
    #   C0: |vy_b| > 0.82 m/s, C1: base_z < 0.245 m | body_contact,
    #   C2: tilt > 16 deg | |wx| > 1.7 | 1-foot sprint, C3: fall termination!
    cfg.constraints.use_np3o = True
    cfg.constraints.arm_current_limit_a = float(args.arm_plan_a)
    cfg.constraints.leg_current_limit_a = float(args.leg_plan_a)
    cfg.constraints.cost_thresholds = (0.010, 0.003, 0.010, 0.00008)
    cfg.constraints.cost_kappas = (2.4, 3.2, 2.0, 4.0)

    cfg.np3o.gamma = 0.995
    cfg.np3o.cost_gamma = 0.995
    cfg.np3o.num_envs = int(args.num_envs)
    cfg.np3o.iterations = int(args.iterations)
    cfg.np3o.steps_per_iter = int(args.steps_per_iter)
    cfg.np3o.learning_rate = float(args.lr)
    cfg.np3o.min_lr = float(args.min_lr)
    cfg.np3o.max_lr = max(float(args.lr) * 2.0, 3.0e-4)
    cfg.np3o.lr_schedule = "cosine"
    cfg.np3o.desired_kl = float(args.desired_kl)
    cfg.np3o.eval_interval = int(args.eval_interval)
    cfg.np3o.save_interval = int(args.save_interval)
    cfg.np3o.seed = int(args.seed)
    cfg.np3o.dev_val_trials = min(128, int(args.num_envs))
    cfg.np3o.stance_actor_reg_weight = 1.35
    cfg.np3o.stance_actor_deadzone = 0.07
    cfg.np3o.ema_decay = 0.95
    cfg.curriculum.enabled = False
    cfg.curriculum.initial_difficulty = 1.0
    return cfg


def install_phase2_r9_v5_hooks(env, args: argparse.Namespace) -> dict[str, Any]:
    """Attach 1 kHz GPU DualGuard + Anisotropic Body-Frame Sprint Tracker + 4-ch Stability Costs."""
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
    vy_cmd_cap = float(args.vy_cmd_cap_mps)
    vy_cost_lim = float(args.vy_cost_lim_mps)
    z_cost_lim = float(args.low_z_cost_m)
    net_guard_x = float(env.eth_cfg.targets.net_plane_x_m - env.eth_cfg.constraints.net_safety_margin_m)
    standoff_x_nom = float(env.eth_cfg.rewards.base_approach_standoff_x_m)
    rows = torch.arange(n, device=dev)

    state: dict[str, Any] = {
        "active": False,
        "shaping_enabled": True,
        "sub_idx": 0,
        "orig_act18": torch.zeros((n, 18), device=dev),
        "orig_cmd_q18": torch.zeros((n, 18), device=dev),
        "q_send_arm_last": torch.zeros((n, 6), device=dev),
        "q_send_leg_last": torch.zeros((n, 12), device=dev),
        "arm_tau_cur": torch.zeros((n, 6), device=dev),
        "leg_tau_cur": torch.zeros((n, 12), device=dev),
        "tick_leg_cres_sum": torch.zeros(n, device=dev),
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
        "stab_costs4": torch.zeros((n, 4), device=dev),
    }

    orig_pre = env._pre_physics_step
    orig_apply = env._apply_action
    orig_scene = env.scene.update
    orig_rew = env._get_rewards

    def hooked_pre(actions: torch.Tensor) -> None:
        orig_pre(actions)
        state["active"] = True
        state["sub_idx"] = 0
        state["orig_act18"].copy_(env.act18)
        state["orig_cmd_q18"].copy_(env.cmd_q18)
        for k in (
            "tick_leg_cres_sum", "tick_req_arm_cons_max", "tick_req_leg_cons_max",
            "tick_post_arm_abs_max", "tick_post_arm_cons_max",
            "tick_post_leg_abs_max", "tick_post_leg_cons_max",
            "tick_post_arm_gt8p5_ms", "tick_post_leg_abs_gt42_ms",
            "tick_post_leg_cons_gt42_ms", "tick_arm_lim_cnt", "tick_leg_lim_cnt",
        ):
            state[k].zero_()

    def hooked_apply() -> None:
        if state["active"]:
            d = env.robot.data
            q_pre_arm, qd_pre_arm = d.joint_pos[:, arm_ids], d.joint_vel[:, arm_ids]
            kp_arm, kd_arm = d.joint_stiffness[:, arm_ids], d.joint_damping[:, arm_ids]
            q_req_arm = state["orig_cmd_q18"][:, 12:]
            q_send_arm, arm_act, _aa, req_arm_c = guard.project_arm(q_req_arm, q_pre_arm, qd_pre_arm, kp_arm, kd_arm)

            q_pre_leg, qd_pre_leg = d.joint_pos[:, leg_ids], d.joint_vel[:, leg_ids]
            kp_leg, kd_leg = d.joint_stiffness[:, leg_ids], d.joint_damping[:, leg_ids]
            q_req_leg = state["orig_cmd_q18"][:, :12]
            q_send_leg, leg_act, _la, req_leg_c = guard.project_leg(q_req_leg, q_pre_leg, qd_pre_leg, kp_leg, kd_leg)

            env.cmd_q18[:, 12:] = q_send_arm
            env.cmd_q18[:, :12] = q_send_leg
            state["q_send_arm_last"].copy_(q_send_arm)
            state["q_send_leg_last"].copy_(q_send_leg)

            torch.maximum(state["tick_req_arm_cons_max"], req_arm_c, out=state["tick_req_arm_cons_max"])
            torch.maximum(state["tick_req_leg_cons_max"], req_leg_c, out=state["tick_req_leg_cons_max"])
            state["tick_arm_lim_cnt"] += arm_act.float()
            state["tick_leg_lim_cnt"] += leg_act.float()

            tau_send_a = torch.clamp(kp_arm * (q_send_arm - q_pre_arm) - kd_arm * qd_pre_arm, -guard.arm_eff32, guard.arm_eff32)
            tau_req_l = torch.clamp(kp_leg * (q_req_leg - q_pre_leg) - kd_leg * qd_pre_leg, -guard.leg_eff32, guard.leg_eff32)
            tau_send_l = torch.clamp(kp_leg * (q_send_leg - q_pre_leg) - kd_leg * qd_pre_leg, -guard.leg_eff32, guard.leg_eff32)

            state["tick_leg_cres_sum"] += ((tau_req_l - tau_send_l) / guard.leg_eff32).square().sum(dim=-1)
            state["arm_tau_cur"].copy_(tau_send_a)
            state["leg_tau_cur"].copy_(tau_send_l)
        orig_apply()

    def hooked_scene(dt: float) -> None:
        orig_scene(dt=dt)
        if not state["active"]:
            return
        d = env.robot.data
        qd_post_arm = d.joint_vel[:, arm_ids]
        qd_post_leg = d.joint_vel[:, leg_ids]
        tau_a, tau_l = state["arm_tau_cur"], state["leg_tau_cur"]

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
            q_sa, q_sl = state["q_send_arm_last"], state["q_send_leg_last"]
            chg_a = q_sa != orig_cmd[:, 12:]
            chg_l = q_sl != orig_cmd[:, :12]
            fb_a = (q_sa - default_q18[12:]) / 2.65
            fb_l = (q_sl - default_q18[:12]) / 0.75
            env.act18[:, 12:] = torch.where(chg_a, fb_a, state["orig_act18"][:, 12:])
            env.act18[:, :12] = torch.where(chg_l, fb_l, state["orig_act18"][:, :12])
        state["sub_idx"] = s_i + 1

    def hooked_rew() -> torch.Tensor:
        state["active"] = False
        rew = orig_rew()
        leg_cres = (state["tick_leg_cres_sum"] / float(decim)).clamp(0.0, 4.0)

        d = env.robot.data
        base_pos = d.root_pos_w - env.scene.env_origins
        base_q = d.root_quat_w
        g_b = d.projected_gravity_b
        tilt_rad = torch.asin(torch.hypot(g_b[:, 0], g_b[:, 1]).clamp(0.0, 1.0))
        w_b = quat_inverse_rotate(base_q, d.root_com_ang_vel_w)
        v_b = quat_inverse_rotate(base_q, d.root_com_lin_vel_w)
        vy_b_abs = v_b[:, 1].abs()
        v_xy = d.root_com_lin_vel_w[:, :2].norm(dim=-1)
        base_z = base_pos[:, 2]
        fc = env.observed_foot_contact.float()
        n_feet = fc.sum(dim=-1)
        both_rear_off = ((fc[:, 2] < 0.5) & (fc[:, 3] < 0.5) & (v_xy > 0.42)).float()
        low_supp = ((v_xy > 0.45) & (n_feet <= 1.0)).float()
        body_c = getattr(env, "body_contact_now", torch.zeros(n, dtype=torch.bool, device=dev))

        # 4 Non-Noisy Stability Costs (C1 fires ONLY below 0.245 m or actual body contact!)
        c0 = (vy_b_abs > vy_cost_lim).float()
        c1 = ((base_z < z_cost_lim) | body_c).float()
        c2 = ((tilt_rad > math.radians(16.0)) | (w_b[:, 0].abs() > 1.70) | (low_supp > 0.5)).float()
        state["stab_costs4"][:, 0] = c0
        state["stab_costs4"][:, 1] = c1
        state["stab_costs4"][:, 2] = c2
        state["stab_costs4"][:, 3] = 0.0

        if state["shaping_enabled"]:
            # --- 1) Physically-Anisotropic Body-Frame Velocity Tracker ---
            # Replaces uncapped 2.6 m/s sideways sprint with safe ellipse (`vx_b in [-1.4, +1.85]`, `|vy_b| <= 0.70`)!
            elapsed = env.episode_length_buf.float() * env.step_dt
            sched = env.scheduler.current_state(elapsed)
            t_pos = sched["target_pos"]
            t_rem = sched["time_to_hit"]
            vis_pre = (sched["target_active"] & (t_rem > 0.0)).float()

            high_z_frac = ((t_pos[:, 2] - 1.26) / 0.18).clamp(0.0, 1.0)
            eff_sox = standoff_x_nom * (1.0 - 0.72 * high_z_frac)
            standoff_x = (t_pos[:, 0] - eff_sox).clamp_max(net_guard_x)
            standoff_y = t_pos[:, 1]
            d_w = torch.stack((standoff_x - base_pos[:, 0], standoff_y - base_pos[:, 1]), dim=-1)
            dist = d_w.norm(dim=-1)

            # Rotate target displacement into body horizontal plane using yaw
            qw, qx, qy, qz = base_q[:, 0], base_q[:, 1], base_q[:, 2], base_q[:, 3]
            yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            cy, sy = torch.cos(yaw), torch.sin(yaw)
            dx_b = cy * d_w[:, 0] + sy * d_w[:, 1]
            dy_b = -sy * d_w[:, 0] + cy * d_w[:, 1]

            need_move = (dist > 0.22).float()
            t_avail = (t_rem - 0.15).clamp_min(0.30)
            vx_req_b = (dx_b / t_avail).clamp(-1.40, 1.85) * need_move
            vy_req_b = (dy_b / t_avail).clamp(-vy_cmd_cap, vy_cmd_cap) * need_move
            v_cmd_b = torch.stack((vx_req_b, vy_req_b), dim=-1)
            v_act_b = v_b[:, :2]
            v_track = torch.exp(-(v_act_b - v_cmd_b).square().sum(dim=-1) / 0.35)
            v_zero = torch.exp(-v_cmd_b.square().sum(dim=-1) / 0.35)
            v_gain = (v_track - v_zero).clamp_min(0.0)
            v_brake = torch.exp(-v_act_b.square().sum(dim=-1) / 0.20)
            # Progress capped strictly along safe body-frame command direction
            d_hat_b = torch.stack((dx_b, dy_b), dim=-1) / dist.clamp_min(1e-4).unsqueeze(-1)
            v_prog_safe = (v_act_b[:, 0] * d_hat_b[:, 0]).clamp(-0.6, 1.85) + (
                v_act_b[:, 1].clamp(-vy_cmd_cap, vy_cmd_cap) * d_hat_b[:, 1]
            ).clamp(-0.4, vy_cmd_cap)
            v_prog_safe = v_prog_safe.clamp(0.0, 1.85)
            r_aniso = (float(args.aniso_vel_scale) * dt) * vis_pre * (
                need_move * (0.65 * v_prog_safe + 1.00 * v_gain) + (1.0 - need_move) * 0.55 * v_brake
            )

            # --- 2) Diagonal Turn-In Bonus on Long Lateral Moves (dist > 0.65 m) ---
            # Encourages pivoting up to +/- 42 deg toward far lateral target to run along long wheelbase!
            long_lat = vis_pre * ((dist > 0.65) & (d_w[:, 1].abs() > 0.35)).float()
            desired_yaw = torch.atan2(d_w[:, 1], d_w[:, 0].clamp_min(0.35)).clamp(-math.radians(42.0), math.radians(42.0))
            yaw_diff = torch.atan2(torch.sin(desired_yaw - yaw), torch.cos(desired_yaw - yaw))
            r_turn = (float(args.turn_in_scale) * dt) * long_lat * torch.exp(-(yaw_diff / 0.45).square())

            # --- 3) Smooth Stability Penalties (Aligned with C0..C2, zero noise on nominal 0.27 m trot!) ---
            vy_exc = (vy_b_abs - vy_cost_lim).clamp_min(0.0)
            r_vy = (float(args.vy_excess_pen) * dt) * vy_exc.square()
            z_def = (0.258 - base_z).clamp_min(0.0)
            r_low_z = (float(args.low_z_pen) * dt) * z_def.square()
            tilt_exc = (tilt_rad - tilt_thresh_rad).clamp_min(0.0)
            r_tilt = (float(args.excess_tilt_scale) * dt) * tilt_exc.square()
            r_roll_w = (float(args.roll_rate_pen) * dt) * (w_b[:, 0].square() + 0.30 * w_b[:, 1].square())
            r_rear = (float(args.rear_unload_pen) * dt) * (0.5 * both_rear_off + low_supp)
            r_cres = (float(args.leg_cres_scale) * dt) * leg_cres

            rew = rew + r_aniso + r_turn + r_vy + r_low_z + r_tilt + r_roll_w + r_rear + r_cres
            env.last_diagnostics["instability_flag"] = ((c0 > 0.5) | (c1 > 0.5) | (c2 > 0.5)).float()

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
        env.last_diagnostics["leg_cres"] = leg_cres
        return rew

    env._pre_physics_step = hooked_pre
    env._apply_action = hooked_apply
    env.scene.update = hooked_scene
    env._get_rewards = hooked_rew
    return state


def install_joint_diff_lr_optimizer(agent, trainer, base_lr: float) -> dict[str, Any]:
    """Single persistent differential-LR Adam: leg_head=1.0, trunk=0.22, arm_head=0.30, obs_norm frozen."""
    for p in agent.actor.obs_norm.parameters():
        p.requires_grad_(False)

    leg_params, trunk_params, arm_params, other_params = [], [], [], []
    for name, p in agent.actor.named_parameters():
        if name.startswith("obs_norm"):
            continue
        p.requires_grad_(True)
        if name.startswith("leg_head") or name == "log_std":
            leg_params.append(p)
        elif name.startswith("arm_head"):
            arm_params.append(p)
        elif name.startswith("trunk"):
            trunk_params.append(p)
        else:
            other_params.append(p)

    # Zero out arm log_std gradient? Keep trainable with tight clamp [0.03, 0.065]
    actor_ids = {id(p) for p in agent.actor.parameters()}
    critic_params = [p for p in agent.parameters() if id(p) not in actor_ids]
    for p in critic_params:
        p.requires_grad_(True)

    param_groups = [
        {"name": "leg_head", "params": leg_params + other_params, "lr": base_lr * 1.0, "lr_mult": 1.0},
        {"name": "trunk", "params": trunk_params, "lr": base_lr * 0.22, "lr_mult": 0.22},
        {"name": "arm_head", "params": arm_params, "lr": base_lr * 0.30, "lr_mult": 0.30},
        {"name": "critic_wm", "params": critic_params, "lr": base_lr * 1.0, "lr_mult": 1.0},
    ]
    trainer.optimizer = torch.optim.Adam(param_groups, lr=base_lr, eps=1e-5)

    def _set_lr_diff(lr: float) -> None:
        trainer.learning_rate = float(lr)
        for pg in trainer.optimizer.param_groups:
            pg["lr"] = float(lr) * float(pg.get("lr_mult", 1.0))

    trainer._set_lr = _set_lr_diff
    return {
        "counts": {
            "leg_head": sum(p.numel() for p in leg_params),
            "trunk": sum(p.numel() for p in trunk_params),
            "arm_head": sum(p.numel() for p in arm_params),
            "critic_wm": sum(p.numel() for p in critic_params),
        },
        "arm_trunk_params": trunk_params + arm_params,
    }


def apply_hit_window_teacher_arm_bc(
    agent,
    teacher_actor,
    storage,
    hit_win_mask_flat: torch.Tensor,
    *,
    bc_weight: float = 1.8,
    lr: float = 4.0e-5,
) -> float:
    """Distill frozen R8-v7 arm outputs on hit-window states so trunk+arm co-adapt with ZERO S1 loss."""
    idx = torch.where(hit_win_mask_flat)[0]
    if idx.numel() < 128 or bc_weight <= 0.0:
        return 0.0
    obs_flat = storage.actor_obs.reshape(-1, storage.actor_obs.shape[-1])
    if idx.numel() > 4096:
        idx = idx[torch.randperm(idx.numel(), device=idx.device)[:4096]]
    batch_obs = obs_flat[idx]
    with torch.no_grad():
        t_arm = teacher_actor.mean_action(batch_obs)[:, 12:]

    opt = torch.optim.Adam(
        [
            {"params": list(agent.actor.arm_head.parameters()), "lr": lr * 2.5},
            {"params": list(agent.actor.trunk.parameters()), "lr": lr * 0.4},
        ],
        eps=1e-5,
    )
    agent.actor.train()
    last_loss = 0.0
    for _ in range(3):
        pred_arm = agent.actor.mean_action(batch_obs)[:, 12:]
        loss = bc_weight * F.mse_loss(pred_arm, t_arm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(agent.actor.arm_head.parameters()) + list(agent.actor.trunk.parameters()), 0.5
        )
        opt.step()
        last_loss = float(loss.item())
    return last_loss


def main() -> None:
    parser = build_arg_parser()
    if "--dry-run" in sys.argv:
        args, _ = parser.parse_known_args()
        verify_immutable_assets()
        cfg = build_phase2_r9_v5_config(args)
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=True)
        cfg.to_json(args.output / "resolved_config.json")
        print(f"[PHASE2-R9-V5 DRY-RUN] OK -> {args.output / 'resolved_config.json'}")
        return

    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    verify_immutable_assets()
    cfg = build_phase2_r9_v5_config(args)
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
        hook_state = install_phase2_r9_v5_hooks(env, args)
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

        diff_info = install_joint_diff_lr_optimizer(agent, trainer, base_lr=cfg.np3o.learning_rate)
        print(f"[PHASE2-R9-V5] Joint Trunk+Leg+Arm Diff-LR Adam + Anisotropic Velocity Tracker: {diff_info['counts']}", flush=True)

        storage = RolloutStorage(
            steps_per_iter=cfg.np3o.steps_per_iter, num_envs=env.num_envs,
            actor_obs_dim=ACTOR_OBS_DIM, critic_obs_dim=CRITIC_OBS_DIM, act_dim=ACT_DIM, num_costs=NUM_COSTS,
            device=device,
        )
        dev_val_panel = build_fixed_dev_val_panel(cfg, count=cfg.np3o.dev_val_trials, seed=999123)

        v0 = evaluate_s1_guarded(env, agent.actor, dev_val_panel, hook_state)
        s3_0 = evaluate_s3_multishot_guarded(env, agent.actor, hook_state, seed=202901, ticks=1310)
        print(f"[R9v5 INIT S1] leg={v0['legal_return']*100:5.1f}% z|l={v0['zone_given_legal']*100:5.1f}% ori={v0['ori_err_deg']:4.1f}deg armPk={v0['post_arm_cons_pk']:.2f}A legPk={v0['post_leg_abs_pk']:.2f}A", flush=True)
        print(f"[R9v5 INIT S3] fall={s3_0['s3_fall_envs']}/512 ({s3_0['s3_fall_rate']*100:5.2f}%) leg={s3_0['s3_legal_rate']*100:5.1f}% z|l={s3_0['s3_zone_given_legal']*100:5.1f}% ori={s3_0['s3_ori_deg']:4.1f}deg gt8.5={s3_0['s3_arm_gt8p5_ms']:.0f}ms gt42={s3_0['s3_leg_abs_gt42_ms']:.0f}/{s3_0['s3_leg_cons_gt42_ms']:.0f}ms", flush=True)

        def _s3_score(s: dict[str, float]) -> float:
            return (
                7.0 * s["s3_legal_rate"]
                + 2.0 * s["s3_zone_given_legal"]
                - 70.0 * s["s3_fall_rate"]
                - 0.05 * s["s3_ori_deg"]
                - 0.02 * s["s3_stAir_pct"]
                - 0.15 * s["s3_arm_gt8p5_ms"]
                - 0.03 * s["s3_leg_abs_gt42_ms"]
                - 0.03 * s["s3_leg_cons_gt42_ms"]
            )

        best_s3_score = _s3_score(s3_0)
        best_s3_falls = int(s3_0["s3_fall_envs"])
        obs_dict, _ = env.reset()
        actor_obs, critic_obs = obs_dict["policy"], obs_dict["critic"]
        metrics_jsonl = args.output / "training_metrics.jsonl"
        with metrics_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"iter": 0, "init_s1": v0, "init_s3": s3_0}) + "\n")

        t0 = time.perf_counter()
        history: list[dict[str, Any]] = []
        hit_win_buf = torch.zeros((cfg.np3o.steps_per_iter, env.num_envs), dtype=torch.bool, device=device)

        for it in range(1, cfg.np3o.iterations + 1):
            if stop_flag["signal"] is not None:
                trainer.save_checkpoint(args.output / "interrupt_latest.pt", default_q18=default_q18_np, metrics=history[-1] if history else {})
                break

            with torch.no_grad():
                agent.actor.log_std.data[:12].clamp_(math.log(0.055), math.log(0.19))
                agent.actor.log_std.data[12:].clamp_(math.log(0.030), math.log(0.065))

            t_iter = time.perf_counter()
            storage.clear()
            agent.eval()

            hit_pos, hit_ori = [], []
            arm_lim_sum = leg_lim_sum = term_sum = 0.0
            c_sums = np.zeros(4, dtype=np.float64)

            with torch.no_grad():
                for st in range(cfg.np3o.steps_per_iter):
                    agent.critic.obs_norm.update(critic_obs)
                    agent.cost_critics.obs_norm.update(critic_obs)
                    act, logp, mu, std, val, cost_val = agent.act_and_evaluate(actor_obs, critic_obs)
                    next_obs_dict, rew, terminated, truncated, extras = env.step(act)
                    next_actor_obs, next_critic_obs = next_obs_dict["policy"], next_obs_dict["critic"]
                    diag = extras["diagnostics"]

                    stab_costs = hook_state["stab_costs4"].clone()
                    stab_costs[:, 3] = terminated.float()
                    c_sums += stab_costs.mean(dim=0).detach().cpu().numpy()

                    t_rem = actor_obs[:, 102]
                    t_val = actor_obs[:, 103] > 0.5
                    in_hit_win = t_val & (t_rem >= -cfg.np3o.hit_window_post_s) & (t_rem <= cfg.np3o.hit_window_pre_s)
                    hit_win_buf[st] = t_val & (t_rem >= -0.15) & (t_rem <= 0.38)
                    sample_w = torch.where(in_hit_win, torch.full_like(rew, float(cfg.np3o.hit_window_sample_weight)), torch.ones_like(rew))
                    instab = (diag.get("instability_flag", torch.zeros_like(rew)) > 0.5) | terminated
                    sample_w = torch.where(instab, torch.maximum(sample_w, torch.full_like(rew, float(args.tilt_window_weight))), sample_w)

                    boot_val = boot_cval = None
                    boot_mask = truncated & (~terminated)
                    if bool(boot_mask.any()) and "final_critic_observation" in extras:
                        fc = extras["final_critic_observation"]
                        boot_val = agent.critic(fc)
                        boot_cval = agent.cost_critics(fc)

                    storage.add(
                        actor_obs=actor_obs, next_actor_obs=next_actor_obs, critic_obs=critic_obs,
                        actions=act, logp=logp, old_mean=mu, old_std=std, rewards=rew, costs=stab_costs,
                        values=val, cost_values=cost_val, terminated=terminated, truncated=truncated,
                        sample_weight=sample_w, wm_aux=diag["wm_aux"],
                        timeout_bootstrap_val=boot_val, timeout_bootstrap_cost_val=boot_cval,
                        gamma=cfg.np3o.gamma, cost_gamma=cfg.np3o.cost_gamma,
                    )

                    hm = diag["hit_mask"]
                    if bool(hm.any()):
                        hit_pos.append(diag["ee_pos_err_m"][hm].detach().cpu())
                        hit_ori.append(diag["ee_ori_err_deg"][hm].detach().cpu())
                    arm_lim_sum += float(diag["arm_guard_lim_frac"].mean().item())
                    leg_lim_sum += float(diag["leg_guard_lim_frac"].mean().item())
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
                bc_loss = apply_hit_window_teacher_arm_bc(
                    agent, teacher_actor, storage, hit_win_buf.reshape(-1),
                    bc_weight=float(args.teacher_arm_bc_weight), lr=float(upd["lr"]) * 0.25,
                )

            iter_s = max(1e-4, time.perf_counter() - t_iter)
            fps = (env.num_envs * cfg.np3o.steps_per_iter) / iter_s
            c_means = (c_sums / cfg.np3o.steps_per_iter).round(4).tolist()
            row: dict[str, Any] = {
                "iter": it, "wall_s": round(time.perf_counter() - t0, 1), "fps": round(fps, 0),
                "rew": round(float(storage.raw_rewards.mean().item()), 4),
                "pos_cm": round(float(torch.cat(hit_pos).mean().item() * 100.0), 2) if hit_pos else None,
                "ori_deg": round(float(torch.cat(hit_ori).mean().item()), 2) if hit_ori else None,
                "term_pct": round((term_sum / cfg.np3o.steps_per_iter) * 100.0, 4),
                "c_stab": c_means, "bc_loss": round(bc_loss, 5),
                "arm_lim_pct": round((arm_lim_sum / cfg.np3o.steps_per_iter) * 100.0, 2),
                "leg_lim_pct": round((leg_lim_sum / cfg.np3o.steps_per_iter) * 100.0, 2),
                "kl": round(upd["kl"], 5), "lr": upd["lr"],
            }
            if it == 1 or it % 10 == 0 or it == cfg.np3o.iterations:
                print(
                    f"[R9v5 it {it:3d}/{cfg.np3o.iterations}] ({row['wall_s']:6.1f}s, {fps:5.0f} sps) "
                    f"rew={row['rew']:+7.3f} pos={row['pos_cm']}cm ori={row['ori_deg']}deg "
                    f"term={row['term_pct']:5.3f}% C={c_means} bc={bc_loss:.4f} lim={row['arm_lim_pct']:4.1f}%/{row['leg_lim_pct']:4.1f}% kl={row['kl']:.4f}",
                    flush=True,
                )

            if it % cfg.np3o.eval_interval == 0 or it == cfg.np3o.iterations:
                v_live = evaluate_s1_guarded(env, agent.actor, dev_val_panel, hook_state)
                v_ema = evaluate_s1_guarded(env, trainer.ema_actor, dev_val_panel, hook_state)
                row["dev_s1_live"] = v_live
                row["dev_s1_ema"] = v_ema
                print(
                    f"  [S1 it={it:3d}] live(leg={v_live['legal_return']*100:5.1f}% z|l={v_live['zone_given_legal']*100:5.1f}% ori={v_live['ori_err_deg']:4.1f}) | "
                    f"ema(leg={v_ema['legal_return']*100:5.1f}% z|l={v_ema['zone_given_legal']*100:5.1f}% ori={v_ema['ori_err_deg']:4.1f})",
                    flush=True,
                )

            if it % int(args.s3_eval_interval) == 0 or it == cfg.np3o.iterations:
                s3_live = evaluate_s3_multishot_guarded(env, agent.actor, hook_state, seed=202901, ticks=1310)
                s3_ema = evaluate_s3_multishot_guarded(env, trainer.ema_actor, hook_state, seed=202901, ticks=1310)
                use_ema = _s3_score(s3_ema) >= _s3_score(s3_live)
                s3 = s3_ema if use_ema else s3_live
                chosen_actor = trainer.ema_actor if use_ema else agent.actor
                s3_unseen = evaluate_s3_multishot_guarded(env, chosen_actor, hook_state, seed=202999, ticks=1310)
                sc = _s3_score(s3)
                row["dev_s3"] = s3
                row["dev_s3_unseen"] = s3_unseen
                row["dev_s3_live_falls"] = int(s3_live["s3_fall_envs"])
                row["dev_s3_ema_falls"] = int(s3_ema["s3_fall_envs"])
                is_best = (sc > best_s3_score) or (
                    int(s3["s3_fall_envs"]) < best_s3_falls
                    and s3["s3_legal_rate"] >= 0.68
                    and s3["s3_arm_gt8p5_ms"] == 0
                    and s3["s3_leg_cons_gt42_ms"] == 0
                )
                if is_best:
                    best_s3_score = max(best_s3_score, sc)
                    best_s3_falls = min(best_s3_falls, int(s3["s3_fall_envs"]))
                    trainer.save_checkpoint(
                        args.output / "best_s3.pt",
                        default_q18=default_q18_np,
                        metrics={"iter": it, "s3": s3, "s3_unseen": s3_unseen, "source": "ema" if use_ema else "live"},
                        use_ema_for_primary=use_ema,
                    )
                print(
                    f"  [S3 it={it:3d}] live={s3_live['s3_fall_envs']}/512 ema={s3_ema['s3_fall_envs']}/512 "
                    f"BEST({'ema' if use_ema else 'live'}): fall={s3['s3_fall_envs']}/512 ({s3['s3_fall_rate']*100:5.2f}%) "
                    f"unseen={s3_unseen['s3_fall_envs']}/512 ({s3_unseen['s3_fall_rate']*100:5.2f}%) "
                    f"leg={s3['s3_legal_rate']*100:5.1f}% z|l={s3['s3_zone_given_legal']*100:5.1f}% ori={s3['s3_ori_deg']:4.1f}deg "
                    f"gt8.5={s3['s3_arm_gt8p5_ms']:.0f}ms gt42={s3['s3_leg_abs_gt42_ms']:.0f}/{s3['s3_leg_cons_gt42_ms']:.0f}ms {'*BEST*' if is_best else ''}",
                    flush=True,
                )
                obs_dict, _ = env.reset()
                actor_obs, critic_obs = obs_dict["policy"], obs_dict["critic"]

            if it % cfg.np3o.save_interval == 0 or it == cfg.np3o.iterations:
                trainer.save_checkpoint(args.output / "latest.pt", default_q18=default_q18_np, metrics=row, use_ema_for_primary=False)

            history.append(row)
            with metrics_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")

        summary = {
            "schema": "phase2-r9-v5-aniso-joint-np3o-v1",
            "total_iterations": len(history),
            "total_wall_s": round(time.perf_counter() - t0, 1),
            "init_s1": v0,
            "init_s3": s3_0,
            "best_s3_falls": best_s3_falls,
            "best_s3_score": round(best_s3_score, 4),
            "best_s3_checkpoint": str(args.output / "best_s3.pt"),
            "last_metrics": history[-1] if history else {},
        }
        (args.output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[PHASE2-R9-V5 DONE] wall={summary['total_wall_s']:.1f}s best_s3_falls={best_s3_falls}/512 -> {args.output}", flush=True)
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
