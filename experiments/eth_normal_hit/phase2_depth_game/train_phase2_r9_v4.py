#!/usr/bin/env python3
"""Phase 2 R9-v4: Physics-Targeted 4-Channel Stability N-P3O (|vy_b| + base_z + tilt/rear + fall)
with Frozen Trunk+Arm Protection (Zero S1/Arm Accuracy Loss!).

Directly synthesizes the exact forensic findings from `diag_s3_r8v7` + `R9-v2` + `R9-v3`:
  1. `R9-v3` proved Stability N-P3O cuts instability costs by 70%, while revealing two things to fix:
       (a) Early `trunk.6..7` unfreeze + hit-reward attenuation dropped `S1 legal` from `80.5% -> 71.1%`.
           -> FIX: Keep `trunk` + `obs_norm` + `arm_head` + `arm_log_std` FROZEN (`leg_head` only,
              exact `R8-v7` arm-preservation guarantee!), and keep hit rewards 100% un-attenuated!
       (b) `s3_fall_diag.json` proved 100% of S3 falls come from TWO exact physical violations not
           explicitly in `R9-v3`'s cost channels:
             - Failure Mode #1 (~25%): Low squat (`z = 0.216..0.273 m`, `leglim = 100%`) -> `body_contact_now`.
             - Failure Mode #2 (~75%): Pure sideways crab-sprint (`|vy_b| = 0.72..1.45 m/s`, `10/10` exact
               anti-correlation `sign(roll) = -sign(vy)` over Go2's narrow `0.28 m` lateral stance!).
           -> FIX: Wire N-P3O's 4 cost channels DIRECTLY to these exact root causes (`cost_gamma=0.995`):
               - C_0: Body-frame lateral crab-sprint excess (`|vy_b| > 0.72 m/s`) [d=0.010, kappa=2.2]
               - C_1: Low-squat / belly-graze margin (`base_z < 0.285 m` or `body_contact`) [d=0.008, kappa=2.5]
               - C_2: Roll/tilt > 14 deg OR both-rear-off/1-foot sprint (`v_xy > 0.38`) [d=0.015, kappa=1.6]
               - C_3: Hard fall termination (`terminated`) [d=0.00010 (~1.3%/1310t), kappa=3.5]
           -> PLUS widen `face_net_deadzone_deg = 42.0` so the dog can pivot slightly to sprint fast
              along its long longitudinal wheelbase instead of pure sideways crab-sprinting!
  2. Exact apples-to-apples `R8-v7` S3 protocol (`max_step=2.35`, `front_drop=0.34`, `p_postjump=0.25`,
     1 kHz DualGuard `8.0/8.5 A` arm, `39.5/42.0 A` leg, `BMS <= 225 Nm`, locked USD `added_mass=0`).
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
    p.add_argument("--iterations", type=int, default=180)
    p.add_argument("--steps-per-iter", type=int, default=128)
    p.add_argument("--critic-warmup-iters", type=int, default=15)
    p.add_argument("--eval-interval", type=int, default=15)
    p.add_argument("--s3-eval-interval", type=int, default=30)
    p.add_argument("--save-interval", type=int, default=30)
    p.add_argument("--seed", type=int, default=20261216)  # exact R8-v7 seed for apples-to-apples!
    p.add_argument("--lr", type=float, default=1.8e-4)
    p.add_argument("--min-lr", type=float, default=3.5e-5)
    p.add_argument("--desired-kl", type=float, default=0.0065)
    p.add_argument("--reset-leg-std", type=float, default=0.16)
    p.add_argument("--reset-arm-std", type=float, default=0.05)
    p.add_argument("--arm-plan-a", type=float, default=8.0)
    p.add_argument("--leg-plan-a", type=float, default=39.5)
    p.add_argument("--leg-dv-hip-thigh", type=float, default=2.2)
    p.add_argument("--leg-dv-calf", type=float, default=4.2)
    p.add_argument("--termination-penalty", type=float, default=-1600.0)
    p.add_argument("--vy-limit-mps", type=float, default=0.72)
    p.add_argument("--min-z-margin-m", type=float, default=0.280)
    p.add_argument("--vy-excess-pen", type=float, default=-22.0)
    p.add_argument("--low-z-pen", type=float, default=-120.0)
    p.add_argument("--excess-tilt-deg", type=float, default=13.0)
    p.add_argument("--excess-tilt-scale", type=float, default=-40.0)
    p.add_argument("--roll-rate-pen", type=float, default=-22.0)
    p.add_argument("--rear-unload-pen", type=float, default=-20.0)
    p.add_argument("--leg-cres-scale", type=float, default=-1.20)
    p.add_argument("--tilt-window-weight", type=float, default=2.2)
    p.add_argument("--dry-run", action="store_true")
    return p


def build_phase2_r9_v4_config(args: argparse.Namespace):
    from eth_normal_hit.config import EthNormalHitConfig

    cfg = EthNormalHitConfig.from_json(args.base_config)
    cfg.robot_usd_path = "measured_calibrated"
    cfg.robot.physics_dt_s = 0.001
    cfg.robot.control_dt_s = 0.01
    cfg.domain_rand.added_mass_kg_range = (0.0, 0.0)

    # Exact apples-to-apples R8-v7 S3 target geometry
    cfg.targets.standing_env_ratio = 0.02
    cfg.targets.no_target_slot_prob = 0.0
    cfg.targets.post_jump_reset_prob = 0.25
    cfg.targets.max_step_distance_m = 2.35
    cfg.targets.front_drop_zone_prob = 0.34

    # Keep hit accuracy intact; allow 42 deg yaw pivot so dog runs diagonally instead of crab-sprinting!
    cfg.rewards.termination_penalty = float(args.termination_penalty)
    cfg.rewards.base_flat_tilt_scale = -6.0
    cfg.rewards.stance_plant_scale = 72.0
    cfg.rewards.micro_step_penalty_scale = 12.0
    cfg.rewards.ee_ori_scale = 8500.0
    cfg.rewards.ee_vel_scale = 6200.0
    cfg.rewards.deflection_quality_scale = 8500.0
    cfg.rewards.swing_corridor_scale = 220.0
    cfg.rewards.legal_return_bonus_scale = 220.0
    cfg.rewards.face_net_deadzone_deg = 42.0

    # 4-Channel Physics-Targeted Stability N-P3O:
    #   C0 = |vy_b| > 0.72 m/s, C1 = base_z < 0.285 m | body_contact, C2 = tilt/rear, C3 = fall!
    cfg.constraints.use_np3o = True
    cfg.constraints.arm_current_limit_a = float(args.arm_plan_a)
    cfg.constraints.leg_current_limit_a = float(args.leg_plan_a)
    cfg.constraints.cost_thresholds = (0.010, 0.008, 0.015, 0.00010)
    cfg.constraints.cost_kappas = (2.2, 2.5, 1.6, 3.5)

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


def install_phase2_r9_v4_hooks(env, args: argparse.Namespace) -> dict[str, Any]:
    """Attach 1 kHz GPU dual guards + exact (|vy_b|, base_z, tilt/rear, fall) N-P3O stability costs."""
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
    vy_lim = float(args.vy_limit_mps)
    z_lim = float(args.min_z_margin_m)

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
        "tick_leg_cres_sum": torch.zeros(n, device=dev),
        "arm_tau_cur": torch.zeros((n, 6), device=dev),
        "leg_tau_cur": torch.zeros((n, 12), device=dev),
        "stab_costs4": torch.zeros((n, 4), device=dev),
        "guard": guard,
        "shaping_enabled": True,
    }

    orig_pre_physics_step = env._pre_physics_step
    orig_apply_action = env._apply_action
    orig_scene_update = env.scene.update
    orig_get_rewards = env._get_rewards

    def hooked_pre_physics_step(actions_18: torch.Tensor) -> None:
        orig_pre_physics_step(actions_18)
        state["orig_cmd_q18"].copy_(env.cmd_q18)
        state["orig_act18"].copy_(env.act18)
        state["sub_idx"] = 0
        for k in (
            "tick_req_arm_cons_max", "tick_req_leg_cons_max",
            "tick_post_arm_abs_max", "tick_post_arm_cons_max",
            "tick_post_leg_abs_max", "tick_post_leg_cons_max",
            "tick_post_arm_gt8p5_ms", "tick_post_leg_abs_gt42_ms", "tick_post_leg_cons_gt42_ms",
            "tick_arm_lim_cnt", "tick_leg_lim_cnt", "tick_leg_cres_sum",
        ):
            state[k].zero_()
        state["active"] = True

    def hooked_apply_action() -> None:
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
        orig_apply_action()

    def hooked_scene_update(dt: float) -> None:
        orig_scene_update(dt=dt)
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

    def hooked_get_rewards() -> torch.Tensor:
        state["active"] = False
        rew = orig_get_rewards()
        leg_cres = (state["tick_leg_cres_sum"] / float(decim)).clamp(0.0, 4.0)

        d = env.robot.data
        g_b = d.projected_gravity_b
        tilt_rad = torch.asin(torch.hypot(g_b[:, 0], g_b[:, 1]).clamp(0.0, 1.0))
        w_b = quat_inverse_rotate(d.root_quat_w, d.root_com_ang_vel_w)
        v_b = quat_inverse_rotate(d.root_quat_w, d.root_com_lin_vel_w)
        vy_b_abs = v_b[:, 1].abs()
        v_xy = d.root_com_lin_vel_w[:, :2].norm(dim=-1)
        base_z = d.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
        fc = env.observed_foot_contact.float()
        n_feet = fc.sum(dim=-1)
        both_rear_off = ((fc[:, 2] < 0.5) & (fc[:, 3] < 0.5) & (v_xy > 0.38)).float()
        low_supp = ((v_xy > 0.42) & (n_feet <= 1.0)).float()
        body_c = getattr(env, "body_contact_now", torch.zeros(n, dtype=torch.bool, device=dev))

        # 4 Physics-Targeted N-P3O Stability Costs (directly covering 100% of s3_fall_diag modes!)
        c0 = (vy_b_abs > vy_lim).float()
        c1 = ((base_z < z_lim) | body_c).float()
        c2 = ((tilt_rad > math.radians(14.0)) | (w_b[:, 0].abs() > 1.45) | (both_rear_off > 0.5) | (low_supp > 0.5)).float()
        state["stab_costs4"][:, 0] = c0
        state["stab_costs4"][:, 1] = c1
        state["stab_costs4"][:, 2] = c2
        state["stab_costs4"][:, 3] = 0.0

        if state["shaping_enabled"]:
            # Smooth continuous shaping aligned with C0..C2 — NO hit-reward attenuation!
            vy_exc = (vy_b_abs - vy_lim).clamp_min(0.0)
            r_vy = (float(args.vy_excess_pen) * dt) * vy_exc.square()
            z_def = (z_lim - base_z).clamp_min(0.0)
            r_low_z = (float(args.low_z_pen) * dt) * z_def.square()
            tilt_exc = (tilt_rad - tilt_thresh_rad).clamp_min(0.0)
            r_tilt = (float(args.excess_tilt_scale) * dt) * tilt_exc.square()
            r_roll_w = (float(args.roll_rate_pen) * dt) * (w_b[:, 0].square() + 0.30 * w_b[:, 1].square())
            r_rear = (float(args.rear_unload_pen) * dt) * (both_rear_off + low_supp)
            r_cres = (float(args.leg_cres_scale) * dt) * leg_cres
            rew = rew + r_vy + r_low_z + r_tilt + r_roll_w + r_rear + r_cres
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

    env._pre_physics_step = hooked_pre_physics_step
    env._apply_action = hooked_apply_action
    env.scene.update = hooked_scene_update
    env._get_rewards = hooked_get_rewards
    return state


def main() -> None:
    parser = build_arg_parser()
    if "--dry-run" in sys.argv:
        args, _ = parser.parse_known_args()
        verify_immutable_assets()
        cfg = build_phase2_r9_v4_config(args)
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=True)
        cfg.to_json(args.output / "resolved_config.json")
        print(f"[PHASE2-R9-V4 DRY-RUN] OK -> {args.output / 'resolved_config.json'}")
        return

    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    verify_immutable_assets()
    cfg = build_phase2_r9_v4_config(args)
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
        hook_state = install_phase2_r9_v4_hooks(env, args)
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

        # Strictly freeze trunk + obs_norm + arm_head + arm_log_std so arm precision stays 100% protected!
        for name, param in agent.actor.named_parameters():
            if name.startswith("trunk.") or name.startswith("arm_head."):
                param.requires_grad_(False)
            elif name.startswith("log_std"):
                def _mask_arm(g: torch.Tensor) -> torch.Tensor:
                    out = g.clone()
                    if out.ndim >= 1 and out.shape[0] >= 18:
                        out[12:] = 0.0
                    return out
                param.register_hook(_mask_arm)
        trainer.optimizer = torch.optim.Adam([p for p in agent.parameters() if p.requires_grad], lr=cfg.np3o.learning_rate)
        n_tr = sum(p.numel() for p in agent.actor.parameters() if p.requires_grad)
        n_tot = sum(p.numel() for p in agent.actor.parameters())
        print(f"[PHASE2-R9-V4] Frozen trunk+arm+obs_norm, Physics-Targeted N-P3O on leg_head ({n_tr}/{n_tot} actor params)", flush=True)

        storage = RolloutStorage(
            steps_per_iter=cfg.np3o.steps_per_iter, num_envs=env.num_envs,
            actor_obs_dim=ACTOR_OBS_DIM, critic_obs_dim=CRITIC_OBS_DIM, act_dim=ACT_DIM, num_costs=NUM_COSTS,
            device=device,
        )
        dev_val_panel = build_fixed_dev_val_panel(cfg, count=cfg.np3o.dev_val_trials, seed=999123)

        v0 = evaluate_s1_guarded(env, agent.actor, dev_val_panel, hook_state)
        s3_0 = evaluate_s3_multishot_guarded(env, agent.actor, hook_state, seed=202901, ticks=1310)
        print(f"[R9v4 INIT S1] leg={v0['legal_return']*100:5.1f}% z|l={v0['zone_given_legal']*100:5.1f}% ori={v0['ori_err_deg']:4.1f}deg armPk={v0['post_arm_cons_pk']:.2f}A legPk={v0['post_leg_abs_pk']:.2f}A", flush=True)
        print(f"[R9v4 INIT S3] fall={s3_0['s3_fall_envs']}/512 ({s3_0['s3_fall_rate']*100:5.2f}%) leg={s3_0['s3_legal_rate']*100:5.1f}% z|l={s3_0['s3_zone_given_legal']*100:5.1f}% ori={s3_0['s3_ori_deg']:4.1f}deg gt8.5={s3_0['s3_arm_gt8p5_ms']:.0f}ms gt42={s3_0['s3_leg_abs_gt42_ms']:.0f}/{s3_0['s3_leg_cons_gt42_ms']:.0f}ms lim={s3_0['s3_arm_lim_pct']:.1f}%/{s3_0['s3_leg_lim_pct']:.1f}%", flush=True)

        def _s3_score(s: dict[str, float]) -> float:
            return (
                7.0 * s["s3_legal_rate"]
                + 2.0 * s["s3_zone_given_legal"]
                - 60.0 * s["s3_fall_rate"]
                - 0.05 * s["s3_ori_deg"]
                - 0.02 * s["s3_stAir_pct"]
                - 0.10 * s["s3_arm_gt8p5_ms"]
                - 0.02 * s["s3_leg_abs_gt42_ms"]
                - 0.02 * s["s3_leg_cons_gt42_ms"]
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

        for it in range(1, cfg.np3o.iterations + 1):
            if stop_flag["signal"] is not None:
                trainer.save_checkpoint(args.output / "interrupt_latest.pt", default_q18=default_q18_np, metrics=history[-1] if history else {})
                break

            with torch.no_grad():
                agent.actor.log_std.data[:12].clamp_(math.log(0.06), math.log(0.20))

            t_iter = time.perf_counter()
            storage.clear()
            agent.eval()

            hit_pos, hit_ori = [], []
            arm_lim_sum = leg_lim_sum = term_sum = 0.0
            c_sums = np.zeros(4, dtype=np.float64)

            with torch.no_grad():
                for _st in range(cfg.np3o.steps_per_iter):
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
            iter_s = max(1e-4, time.perf_counter() - t_iter)
            fps = (env.num_envs * cfg.np3o.steps_per_iter) / iter_s
            c_means = (c_sums / cfg.np3o.steps_per_iter).round(4).tolist()
            row: dict[str, Any] = {
                "iter": it, "wall_s": round(time.perf_counter() - t0, 1), "fps": round(fps, 0),
                "rew": round(float(storage.raw_rewards.mean().item()), 4),
                "pos_cm": round(float(torch.cat(hit_pos).mean().item() * 100.0), 2) if hit_pos else None,
                "ori_deg": round(float(torch.cat(hit_ori).mean().item()), 2) if hit_ori else None,
                "term_pct": round((term_sum / cfg.np3o.steps_per_iter) * 100.0, 4),
                "c_stab": c_means,
                "arm_lim_pct": round((arm_lim_sum / cfg.np3o.steps_per_iter) * 100.0, 2),
                "leg_lim_pct": round((leg_lim_sum / cfg.np3o.steps_per_iter) * 100.0, 2),
                "kl": round(upd["kl"], 5), "lr": upd["lr"],
            }
            if it == 1 or it % 10 == 0 or it == cfg.np3o.iterations:
                print(
                    f"[R9v4 it {it:3d}/{cfg.np3o.iterations}] ({row['wall_s']:6.1f}s, {fps:5.0f} sps) "
                    f"rew={row['rew']:+7.3f} pos={row['pos_cm']}cm ori={row['ori_deg']}deg "
                    f"term={row['term_pct']:5.3f}% C={c_means} lim={row['arm_lim_pct']:4.1f}%/{row['leg_lim_pct']:4.1f}% kl={row['kl']:.4f}",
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
                    use_ema = _s3_score(s3_ema) >= _s3_score(s3_live)
                    s3 = s3_ema if use_ema else s3_live
                    sc = _s3_score(s3)
                    row["dev_s3"] = s3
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

        unseen_s3 = None
        if (args.output / "best_s3.pt").exists():
            ck_b = torch.load(args.output / "best_s3.pt", map_location=device, weights_only=False)
            agent.actor.load_state_dict(ck_b["actor_state_dict"], strict=True)
            unseen_s3 = evaluate_s3_multishot_guarded(env, agent.actor, hook_state, seed=202999, ticks=1310)
            print(f"[R9v4 UNSEEN S3 seed=202999] fall={unseen_s3['s3_fall_envs']}/512 ({unseen_s3['s3_fall_rate']*100:5.2f}%) leg={unseen_s3['s3_legal_rate']*100:5.1f}% ori={unseen_s3['s3_ori_deg']:4.1f}deg gt8.5={unseen_s3['s3_arm_gt8p5_ms']:.0f}ms gt42={unseen_s3['s3_leg_abs_gt42_ms']:.0f}/{unseen_s3['s3_leg_cons_gt42_ms']:.0f}ms", flush=True)

        summary = {
            "schema": "phase2-r9-v4-physics-np3o-v1",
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
        print(f"[PHASE2-R9-V4 DONE] wall={summary['total_wall_s']}s best_falls={best_s3_falls}/512", flush=True)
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
