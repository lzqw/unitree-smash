#!/usr/bin/env python3
"""R8 Guard-in-the-Loop Constrained Training (P0-1 Stability + P0-2 8.5A/42A Power & Footwork + P0-3 Accuracy).

Pure composition inside `next_l41/` — ZERO edits to original project files, frozen archives, USD,
or mass/inertia parameters (`added_mass_kg_range = (0.0, 0.0)` strictly enforced).

Key upgrades over R7 (`champion_physx_real_L41.pt`):
1. 1 kHz GPU-native dual guards (`DualGuardModule`) active at EVERY physics substep during BOTH
   rollout AND DEV_VAL:
   - Arm 6-axis `velocity-box` (`8.0 A` plan / `8.5 A` hard, `U = max(|qd_pre|, VBOX_ARM)`).
   - Leg 12-axis directional `velocity-box` (`40.0 A` plan / `42.0 A` hard, `dv = (2.0)*8 + (2.8)*4`).
   - Exact per-env DR `kp`/`kd` awareness + last-substep `act18` feedback on changed axes.
2. N-P3O (`use_np3o = True`) driven by pre-guard requested conservative arm (`8.0 A`) & leg (`38.0 A`)
   currents + BMS (`225 Nm > 30 ms`) so the policy co-adapts and rarely hits the guard ceilings.
3. P0-1 Stability surgery targeting `T02-v3`'s 53/76 `-roll` collapse & 68/76 rear-leg unloading:
   - Stronger `termination_penalty` (`-150.0`), `base_flat_tilt_scale` (`-4.0`), additive steep
     excess-tilt penalty above `18 deg`, and high-speed (`v_xy > 0.5 m/s`) `<=1` foot support penalty.
4. P0-2 Footwork & P0-3 Accuracy:
   - `stance_plant_scale = 65.0`, `micro_step_penalty_scale = 12.0`, `stance_actor_reg_weight = 1.35`,
     rear-leg (`RL/RR`) 1.25x stance emphasis.
   - `ee_ori_scale = 9800.0`, `ee_vel_scale = 6800.0`, `deflection_quality_scale = 9200.0`,
     `swing_corridor_scale = 240.0`, `legal_return_bonus_scale = 260.0`, `face_net_deadzone_deg = 28.0`.
5. Dual S1 (single-shot) + S3 (multi-shot 6-rally 13.1 s) held-out DEV_VAL checkpoint selection with
   1 kHz post-step arm/leg current monitoring.
"""
from __future__ import annotations

import argparse
import hashlib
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

MEASURED_WEIGHTS_SHA = "e90488ad5bd4cda3b042ecd91dd72b954b3fcd8166803b4470f6a0b84e75d2e3"
USD_OVERLAY_SHA = "01a3d1f499b60a158d5799eedb695f7d90c72367b350030c40e5e02e035fe83d"
R7_LIVE_PT = E_ROOT / "runs/champion_physx_real_L41/champion_physx_real_L41.pt"
R7_RESOLVED_CFG = E_ROOT / "runs/champion_physx_real_L41/stage_r7/resolved_config.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_immutable_assets() -> None:
    mw = E_ROOT / "assets/measured_weights.json"
    usd = E_ROOT / "assets/Go2_Piper_measured_calibrated.usda"
    if _sha256_file(mw) != MEASURED_WEIGHTS_SHA:
        raise RuntimeError(f"measured_weights.json hash mismatch: {_sha256_file(mw)}")
    if _sha256_file(usd) != USD_OVERLAY_SHA:
        raise RuntimeError(f"Go2_Piper_measured_calibrated.usda hash mismatch: {_sha256_file(usd)}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="Exclusive new output directory under runs/next_l41/R8/...")
    p.add_argument("--resume", type=Path, default=R7_LIVE_PT, help="Warm-start checkpoint (default: R7 LIVE)")
    p.add_argument("--base-config", type=Path, default=R7_RESOLVED_CFG, help="Base JSON config (default: R7 resolved_config)")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--steps-per-iter", type=int, default=96)
    p.add_argument("--critic-warmup-iters", type=int, default=15)
    p.add_argument("--eval-interval", type=int, default=20, help="S1 DEV_VAL interval (iters)")
    p.add_argument("--s3-eval-interval", type=int, default=40, help="S3 6-shot multi-rally DEV_VAL interval (iters)")
    p.add_argument("--save-interval", type=int, default=40)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--lr", type=float, default=5.5e-5)
    p.add_argument("--min-lr", type=float, default=1.5e-5)
    p.add_argument("--max-lr", type=float, default=2.5e-4)
    p.add_argument("--lr-schedule", type=str, default="cosine", choices=["cosine", "adaptive"])
    p.add_argument("--desired-kl", type=float, default=0.010)
    p.add_argument("--tilt-window-weight", type=float, default=1.0)
    p.add_argument("--zone-sharp-bonus", type=float, default=0.0)
    p.add_argument("--reset-leg-std", type=float, default=0.34)
    p.add_argument("--reset-arm-std", type=float, default=0.28)
    p.add_argument("--arm-plan-a", type=float, default=8.0)
    p.add_argument("--leg-plan-a", type=float, default=40.0)
    p.add_argument("--leg-dv-hip-thigh", type=float, default=2.0)
    p.add_argument("--leg-dv-calf", type=float, default=2.8)
    p.add_argument("--termination-penalty", type=float, default=-150.0)
    p.add_argument("--flat-tilt-scale", type=float, default=-4.0)
    p.add_argument("--excess-tilt-scale", type=float, default=-25.0)
    p.add_argument("--excess-tilt-deg", type=float, default=16.0)
    p.add_argument("--single-foot-run-pen", type=float, default=-30.0)
    p.add_argument("--roll-rate-pen", type=float, default=-18.0)
    p.add_argument("--req-arm-shape-scale", type=float, default=-0.80)
    p.add_argument("--req-leg-shape-scale", type=float, default=-0.10)
    p.add_argument("--freeze-actor-obs-norm", action="store_true", default=True)
    p.add_argument("--max-step-dist", type=float, default=2.35)
    p.add_argument("--ori-sharp-bonus", type=float, default=140.0)
    p.add_argument("--ori-scale", type=float, default=8500.0)
    p.add_argument("--vel-scale", type=float, default=6200.0)
    p.add_argument("--deflect-scale", type=float, default=8500.0)
    p.add_argument("--corridor-scale", type=float, default=220.0)
    p.add_argument("--legal-bonus", type=float, default=220.0)
    p.add_argument("--face-deadzone-deg", type=float, default=28.0)
    p.add_argument("--stance-plant-scale", type=float, default=70.0)
    p.add_argument("--stance-reg", type=float, default=1.40)
    p.add_argument("--micro-step-pen", type=float, default=12.0)
    p.add_argument("--cost-kappa-arm", type=float, default=0.35)
    p.add_argument("--cost-kappa-leg", type=float, default=0.30)
    p.add_argument("--cost-thresh-arm", type=float, default=0.12)
    p.add_argument("--cost-thresh-leg", type=float, default=0.08)
    p.add_argument("--disable-np3o", action="store_true", help="Disable N-P3O cost critics (let 1 kHz GPU DualGuard enforce electrical bounds cleanly)")
    p.add_argument("--freeze-arm-and-trunk", action="store_true", help="Freeze actor trunk, obs_norm, arm_head, and arm log_std; train ONLY leg_head for pure stability without arm regression")
    p.add_argument("--reversal-curriculum-frac", type=float, default=0.0, help="Fraction of training resets spawned with high lateral velocity vy in +-0.55..1.25 m/s to fix delayed braking credit assignment")
    p.add_argument("--s3-ema-only", action="store_true", help="Evaluate S3 on EMA actor only during intermediate iters for 2x faster eval")
    p.add_argument("--dry-run", action="store_true", help="Verify assets & write resolved_config.json only")
    return p


def build_r8_config(args: argparse.Namespace):
    from eth_normal_hit.config import EthNormalHitConfig

    cfg = EthNormalHitConfig.from_json(args.base_config)
    cfg.robot_usd_path = "measured_calibrated"
    cfg.robot.physics_dt_s = 0.001
    cfg.robot.control_dt_s = 0.01

    # Strict 01_MASTER_PLAN.md red line: NO mass randomization
    cfg.domain_rand.added_mass_kg_range = (0.0, 0.0)

    # P0-1 Stability upgrades + hard S3 reversal coverage
    cfg.rewards.termination_penalty = float(args.termination_penalty)
    cfg.rewards.base_flat_tilt_scale = float(args.flat_tilt_scale)
    cfg.targets.max_step_distance_m = float(args.max_step_dist)

    # P0-2 N-P3O 8.0 A / 40.0 A hardware constraints & footwork
    cfg.constraints.use_np3o = not bool(getattr(args, "disable_np3o", False))
    cfg.constraints.arm_current_limit_a = float(args.arm_plan_a)
    cfg.constraints.leg_current_limit_a = float(args.leg_plan_a)
    cfg.constraints.cost_thresholds = (float(args.cost_thresh_arm), float(args.cost_thresh_leg), 0.01, 0.005)
    cfg.constraints.cost_kappas = (float(args.cost_kappa_arm), float(args.cost_kappa_leg), 0.8, 1.5)
    cfg.rewards.stance_plant_scale = float(args.stance_plant_scale)
    cfg.rewards.micro_step_penalty_scale = float(args.micro_step_pen)
    cfg.np3o.stance_actor_reg_weight = float(args.stance_reg)
    cfg.np3o.stance_actor_deadzone = 0.07

    # P0-3 Accuracy & tactical zone precision
    cfg.rewards.ee_ori_scale = float(args.ori_scale)
    cfg.rewards.ee_vel_scale = float(args.vel_scale)
    cfg.rewards.deflection_quality_scale = float(args.deflect_scale)
    cfg.rewards.swing_corridor_scale = float(args.corridor_scale)
    cfg.rewards.legal_return_bonus_scale = float(args.legal_bonus)
    cfg.rewards.face_net_deadzone_deg = float(args.face_deadzone_deg)

    # Training schedule
    cfg.np3o.num_envs = int(args.num_envs)
    cfg.np3o.iterations = int(args.iterations)
    cfg.np3o.steps_per_iter = int(args.steps_per_iter)
    cfg.np3o.learning_rate = float(args.lr)
    cfg.np3o.min_lr = float(args.min_lr)
    cfg.np3o.max_lr = float(args.max_lr)
    cfg.np3o.lr_schedule = str(args.lr_schedule)
    cfg.np3o.desired_kl = float(args.desired_kl)
    cfg.np3o.eval_interval = int(args.eval_interval)
    cfg.np3o.save_interval = int(args.save_interval)
    cfg.np3o.seed = int(args.seed)
    cfg.np3o.dev_val_trials = min(128, int(args.num_envs))
    cfg.curriculum.enabled = False
    cfg.curriculum.initial_difficulty = 1.0
    return cfg


def install_r8_env_hooks(env, args: argparse.Namespace) -> dict[str, Any]:
    """Attach zero-CPU-sync GPU 1 kHz arm+leg guards + R8 stability/power reward shaping to `env`."""
    import torch
    from eth_normal_hit.next_l41 import gpu_guards as gg

    dev = env.device
    n = int(env.num_envs)
    decim = int(env.cfg.decimation)
    dt = float(env.step_dt)
    leg_ids = list(env.joint_ids[:12])
    arm_ids = list(env.joint_ids[12:])
    default_q18 = env.default_q18
    limits18 = env.limits18

    q_min_leg = torch.maximum(limits18[:12, 0], default_q18[:12] - float(gg.LEG_KP * 0.0 + 0.75))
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
    excess_tilt_scale = float(args.excess_tilt_scale)
    single_foot_pen = float(args.single_foot_run_pen)
    roll_rate_pen = float(getattr(args, "roll_rate_pen", -18.0))
    ori_sharp_bonus = float(getattr(args, "ori_sharp_bonus", 0.0))
    zone_sharp_bonus = float(getattr(args, "zone_sharp_bonus", 0.0))
    req_arm_shape = float(args.req_arm_shape_scale)
    req_leg_shape = float(args.req_leg_shape_scale)
    arm_plan_a = float(args.arm_plan_a)
    leg_cost_ref_a = max(1.0, float(args.leg_plan_a) - 2.0)  # 38.0 A N-P3O pre-guard cost target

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
    rev_frac = float(getattr(args, "reversal_curriculum_frac", 0.0))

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
                    vel[:, 1] = signs * torch.empty(m, device=dev).uniform_(0.55, 1.25)
                    vel[:, 0] = torch.empty(m, device=dev).uniform_(-0.35, 0.35)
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
        state["active"] = True

    def hooked_apply_action() -> None:
        if state["active"]:
            d = env.robot.data
            q_pre_arm = d.joint_pos[:, arm_ids]
            qd_pre_arm = d.joint_vel[:, arm_ids]
            kp_arm = d.joint_stiffness[:, arm_ids]
            kd_arm = d.joint_damping[:, arm_ids]
            q_req_arm = state["orig_cmd_q18"][:, 12:]

            q_send_arm, arm_act, _arm_alpha, req_arm_c = guard.project_arm(
                q_req_arm, q_pre_arm, qd_pre_arm, kp_arm, kd_arm
            )

            q_pre_leg = d.joint_pos[:, leg_ids]
            qd_pre_leg = d.joint_vel[:, leg_ids]
            kp_leg = d.joint_stiffness[:, leg_ids]
            kd_leg = d.joint_damping[:, leg_ids]
            q_req_leg = state["orig_cmd_q18"][:, :12]

            q_send_leg, leg_act, _leg_alpha, req_leg_c = guard.project_leg(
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

            # Compute exact applied torque at write time (matching implicit PD clamp)
            tau_a = torch.clamp(kp_arm * (q_send_arm - q_pre_arm) - kd_arm * qd_pre_arm, -guard.arm_eff32, guard.arm_eff32)
            tau_l = torch.clamp(kp_leg * (q_send_leg - q_pre_leg) - kd_leg * qd_pre_leg, -guard.leg_eff32, guard.leg_eff32)
            state["arm_tau_cur"].copy_(tau_a)
            state["leg_tau_cur"].copy_(tau_l)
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
            # Feed back actual projected targets on changed axes so policy obs history matches deployment!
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

        # Override N-P3O costs with pre-guard requested conservative arm (8 A) & leg (38 A) excess!
        req_arm = state["tick_req_arm_cons_max"]
        req_leg = state["tick_req_leg_cons_max"]
        c_arm = (req_arm - arm_plan_a).clamp_min(0.0) / max(1.0, arm_plan_a)
        c_leg_curr = (req_leg - leg_cost_ref_a).clamp_min(0.0) / leg_cost_ref_a
        c_bms_dur = (env.bms_monitor.cont_surge_s - 0.03).clamp_min(0.0) / 0.03
        c_leg = torch.maximum(c_leg_curr, c_bms_dur)
        env.last_costs[:, 0] = c_arm.clamp(0.0, 5.0)
        env.last_costs[:, 1] = c_leg.clamp(0.0, 5.0)

        if state["shaping_enabled"]:
            d = env.robot.data
            # 1) Steep excess tilt penalty above 18 deg (directly attacks T02-v3's 53/76 roll collapses!)
            g_b = d.projected_gravity_b
            tilt_sin = torch.hypot(g_b[:, 0], g_b[:, 1]).clamp(0.0, 1.0)
            tilt_rad = torch.asin(tilt_sin)
            tilt_exc = (tilt_rad - tilt_thresh_rad).clamp_min(0.0)
            r_tilt_exc = (excess_tilt_scale * dt) * tilt_exc.square()

            # 2) High-speed <=1-foot support penalty (directly attacks T02-v3's 68/76 rear-leg unloading!)
            v_xy = d.root_com_lin_vel_w[:, :2].norm(dim=-1)
            n_feet = env.observed_foot_contact.float().sum(dim=-1)
            run_low_support = (v_xy > 0.45).float() * (n_feet <= 1.0).float()
            r_support = (single_foot_pen * dt) * run_low_support

            # 2b) Direct roll-rate damping (damps -roll collapse angular velocity during hard lateral cuts!)
            from eth_normal_hit.eth_normal_hit_env import quat_inverse_rotate
            w_b = quat_inverse_rotate(d.root_quat_w, d.root_com_ang_vel_w)
            r_roll_rate = (roll_rate_pen * dt) * w_b[:, 0].square()

            # 3) Strong pre-guard electrical awareness so actor stays naturally below 8 A / 36 A
            r_arm_e = (req_arm_shape * dt) * (req_arm - (arm_plan_a - 0.5)).clamp_min(0.0)
            r_leg_e = (req_leg_shape * dt) * (req_leg - (leg_cost_ref_a - 3.0)).clamp_min(0.0)

            # 4) Sharp ori <= 5.5 deg + target tactical-zone precision bonus gated by upright stability (no diving!)
            r_ori_sharp = torch.zeros_like(rew)
            if ori_sharp_bonus > 0.0 or zone_sharp_bonus > 0.0:
                hm = env.last_diagnostics.get("hit_mask")
                if hm is not None and bool(hm.any()):
                    pos_ok = (env.last_diagnostics["ee_pos_err_m"] <= 0.10).float()
                    ori_deg = env.last_diagnostics["ee_ori_err_deg"]
                    upright_ok = (tilt_rad <= math.radians(16.0)).float()
                    ori_kern = torch.exp(-(ori_deg / 5.5).square())
                    r_ori_sharp = hm.float() * pos_ok * upright_ok * ori_sharp_bonus * ori_kern
                    if zone_sharp_bonus > 0.0 and "target_aim_err_m" in env.last_diagnostics:
                        aim_kern = torch.exp(-(env.last_diagnostics["target_aim_err_m"] / 0.55).square())
                        r_ori_sharp = r_ori_sharp + hm.float() * pos_ok * upright_ok * zone_sharp_bonus * aim_kern

            rew = rew + r_tilt_exc + r_support + r_roll_rate + r_arm_e + r_leg_e + r_ori_sharp
            env.last_diagnostics["instability_flag"] = ((tilt_rad > math.radians(14.0)) | (w_b[:, 0].abs() > 1.5)).float()

        # Attach 1 kHz post-step telemetry to diagnostics for logging & DEV_VAL
        env.last_diagnostics["post_arm_abs_max_a"] = state["tick_post_arm_abs_max"].clone()
        env.last_diagnostics["post_arm_cons_max_a"] = state["tick_post_arm_cons_max"].clone()
        env.last_diagnostics["post_leg_abs_max_a"] = state["tick_post_leg_abs_max"].clone()
        env.last_diagnostics["post_leg_cons_max_a"] = state["tick_post_leg_cons_max"].clone()
        env.last_diagnostics["post_arm_gt8p5_ms"] = state["tick_post_arm_gt8p5_ms"].clone()
        env.last_diagnostics["post_leg_abs_gt42_ms"] = state["tick_post_leg_abs_gt42_ms"].clone()
        env.last_diagnostics["post_leg_cons_gt42_ms"] = state["tick_post_leg_cons_gt42_ms"].clone()
        env.last_diagnostics["req_arm_cons_max_a"] = req_arm.clone()
        env.last_diagnostics["req_leg_cons_max_a"] = req_leg.clone()
        env.last_diagnostics["arm_guard_lim_frac"] = state["tick_arm_lim_cnt"] / float(decim)
        env.last_diagnostics["leg_guard_lim_frac"] = state["tick_leg_lim_cnt"] / float(decim)
        return rew

    env._pre_physics_step = hooked_pre_physics_step
    env._apply_action = hooked_apply_action
    env.scene.update = hooked_scene_update
    env._get_rewards = hooked_get_rewards
    env._reset_idx = hooked_reset_idx
    return state


@torch.no_grad()
def evaluate_s1_guarded(env, actor, panel: dict[str, np.ndarray], hook_state: dict[str, Any]) -> dict[str, float]:
    """Held-out 128-env S1 evaluation under the live 1 kHz dual guards (reports real 1 kHz post-step peaks)."""
    import torch
    from eth_normal_hit.shuttle_perception import (
        classify_landing_zone,
        compute_outgoing_velocity,
        get_tactical_zone_center,
        rollout_shuttle_flight_rk4,
        solve_ballistic_return_command,
    )

    n = env.num_envs
    k = min(n, int(panel["pos"].shape[0]))
    dev = env.device
    tcfg = env.eth_cfg.targets
    old_manual = env.eval_manual_target_override
    old_det = env.eval_deterministic_mocap
    old_shape = hook_state["shaping_enabled"]

    env.eval_manual_target_override = True
    env.eval_deterministic_mocap = True
    hook_state["shaping_enabled"] = False
    actor.eval()
    try:
        env.reset()
        pos_t = torch.from_numpy(panel["pos"][:k]).to(dev)
        tids = (torch.arange(k, device=dev, dtype=torch.long) * 7) % env.traj_pool.pool_size
        v_in = env.traj_pool.v_at_hit[tids]
        gids = torch.tensor([i % 4 for i in range(k)], dtype=torch.long, device=dev)
        mode = tcfg.shuttle_physics_mode
        centers = torch.tensor([get_tactical_zone_center(i, shuttle_physics_mode=mode) for i in range(4)], dtype=torch.float32, device=dev)
        aim_xy = centers[gids].clone()
        max_feas_x = torch.where(gids == 3, (pos_t[:, 0] + 3.05).clamp(1.98, 2.65), (pos_t[:, 0] + 3.55).clamp_min(2.75))
        aim_xy[:, 0] = torch.minimum(aim_xy[:, 0], max_feas_x)
        drag_k = 1.0 / (0.5 * sum(tcfg.eth_aero_length_range_m))

        n_cmd, v_cmd = solve_ballistic_return_command(
            pos_t, v_in, aim_xy,
            net_x_m=tcfg.net_plane_x_m,
            net_clearance_z_m=tcfg.net_center_top_m + 0.30,
            drag_k=drag_k,
            restitution=tcfg.shuttle_restitution,
            tangential_retention=tcfg.shuttle_tangential_retention,
            speed_bounds=tcfg.swing_speed_range_mps,
            elev_deg_bounds=tcfg.normal_elev_deg_range,
            yaw_deg_bounds=tcfg.normal_yaw_deg_range,
            pd_lag_comp_mps=float(getattr(tcfg, "high_drag_pd_lag_comp_mps", 0.0)),
        )
        env.scheduler.target_pos[:k, 0] = pos_t
        env.scheduler.target_normal[:k, 0] = n_cmd
        env.scheduler.target_vel[:k, 0] = v_cmd
        env.scheduler.traj_ids[:k, 0] = tids
        env.scheduler.incoming_vel[:k, 0] = v_in
        env.scheduler.target_zone_id[:k, 0] = gids
        env.scheduler.target_aim_xy[:k, 0] = aim_xy
        env.scheduler.target_times[:k, 0] = torch.from_numpy(panel["t_hit"][:k]).to(dev)
        env.scheduler.target_active[:k, 0] = True
        env.scheduler.forecast_lock_delay[:k, 0] = 0.08
        env.scheduler.slot_idx[:k] = 0
        env.scheduler.hit_fired[:k] = False

        hit_tick = int(round(float(panel["t_hit"][0]) / env.step_dt))
        total_ticks = hit_tick + int(round(0.35 / env.step_dt))
        obs = env._get_observations()["policy"]

        pos_err = torch.full((k,), float("nan"), device=dev)
        ori_err = torch.full((k,), float("nan"), device=dev)
        vel_err = torch.full((k,), float("nan"), device=dev)
        ee_n_hit = torch.zeros((k, 3), device=dev)
        ee_v_hit = torch.zeros((k, 3), device=dev)
        fallen = torch.zeros(k, dtype=torch.bool, device=dev)
        max_arm_post = 0.0
        max_leg_abs_post = 0.0
        max_leg_cons_post = 0.0
        arm_gt8p5_ms = 0.0
        leg_abs_gt42_ms = 0.0
        leg_cons_gt42_ms = 0.0
        max_sum12 = 0.0
        stance_air_sum = torch.zeros(k, device=dev)
        stance_ticks = torch.zeros(k, device=dev)
        micro_steps = torch.zeros(k, device=dev)

        for step in range(1, total_ticks + 1):
            act = actor.mean_action(obs)
            obs_dict, _rew, term, _trunc, extras = env.step(act)
            obs = obs_dict["policy"]
            diag = extras["diagnostics"]
            fallen |= term[:k]
            max_arm_post = max(max_arm_post, float(diag["post_arm_cons_max_a"][:k].max().item()))
            max_leg_abs_post = max(max_leg_abs_post, float(diag["post_leg_abs_max_a"][:k].max().item()))
            max_leg_cons_post = max(max_leg_cons_post, float(diag["post_leg_cons_max_a"][:k].max().item()))
            arm_gt8p5_ms += float(diag["post_arm_gt8p5_ms"][:k].sum().item())
            leg_abs_gt42_ms += float(diag["post_leg_abs_gt42_ms"][:k].sum().item())
            leg_cons_gt42_ms += float(diag["post_leg_cons_gt42_ms"][:k].sum().item())
            max_sum12 = max(max_sum12, float(diag["sum12_tau_nm"][:k].max().item()))
            stance_air_sum += diag["stance_foot_air_frac"][:k]
            stance_ticks += diag["in_stance_zone"][:k]
            micro_steps += diag["micro_step_count"][:k]
            if step == hit_tick:
                pos_err.copy_(diag["ee_pos_err_m"][:k])
                ori_err.copy_(diag["ee_ori_err_deg"][:k])
                vel_err.copy_(diag["ee_vel_err_mps"][:k])
                from eth_normal_hit.shuttle_perception import quat_rotate
                d_r = env.robot.data
                ee_q = d_r.body_link_quat_w[:k, env.racket_body_id]
                ee_n_hit.copy_(quat_rotate(ee_q, env.racket_normal_local.expand(k, -1)))
                ee_v_hit.copy_(d_r.body_link_lin_vel_w[:k, env.racket_body_id])

        sign_flip = torch.where((ee_n_hit * n_cmd).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
        v_out_exec = compute_outgoing_velocity(
            v_in, ee_n_hit * sign_flip, ee_v_hit,
            restitution=tcfg.shuttle_restitution,
            tangential_retention=tcfg.shuttle_tangential_retention,
        )
        lxy, _nz, _cl, legal_fl = rollout_shuttle_flight_rk4(
            pos_t, v_out_exec, drag_k=drag_k,
            net_x_m=tcfg.net_plane_x_m, net_top_z_m=tcfg.net_center_top_m, dt=0.030, n_steps=100,
        )
        legal_ok = (pos_err <= 0.12) & (~fallen) & legal_fl
        zh = 0
        lxy_np, gids_np, leg_np = lxy.cpu().numpy(), gids.cpu().numpy(), legal_ok.cpu().numpy()
        for i in range(k):
            if leg_np[i] and classify_landing_zone(float(lxy_np[i, 0]), float(lxy_np[i, 1]), shuttle_physics_mode=mode) == int(gids_np[i]):
                zh += 1
        return {
            "n_val": k,
            "legal_return": round(float(legal_ok.float().mean().item()), 4),
            "zone_given_legal": round(float(zh / max(1, int(legal_ok.sum().item()))) if bool(legal_ok.any()) else 0.0, 4),
            "hit_8cm": round(float(((pos_err <= 0.08) & (~fallen)).float().mean().item()), 4),
            "pos_err_cm": round(float(pos_err.nanmean().item() * 100.0), 2),
            "ori_err_deg": round(float(ori_err.nanmean().item()), 2),
            "vel_err_mps": round(float(vel_err.nanmean().item()), 3),
            "fall_rate": round(float(fallen.float().mean().item()), 4),
            "stAir_pct": round(float((stance_air_sum.sum() / stance_ticks.sum().clamp_min(1.0)).item() * 100.0), 2),
            "uStep": round(float(micro_steps.mean().item()), 2),
            "post_arm_cons_pk": round(max_arm_post, 3),
            "post_leg_abs_pk": round(max_leg_abs_post, 3),
            "post_leg_cons_pk": round(max_leg_cons_post, 3),
            "arm_gt8p5_ms": round(arm_gt8p5_ms, 1),
            "leg_abs_gt42_ms": round(leg_abs_gt42_ms, 1),
            "leg_cons_gt42_ms": round(leg_cons_gt42_ms, 1),
            "max_sum12_nm": round(max_sum12, 1),
        }
    finally:
        env.eval_manual_target_override = old_manual
        env.eval_deterministic_mocap = old_det
        hook_state["shaping_enabled"] = old_shape


@torch.no_grad()
def evaluate_s3_multishot_guarded(env, actor, hook_state: dict[str, Any], *, seed: int = 202901, ticks: int = 1310) -> dict[str, float]:
    """Full N-env S3 6-shot multi-rally 13.1 s evaluation under the live 1 kHz dual guards (clean noise-free)."""
    import torch
    from eth_normal_hit.shuttle_perception import (
        classify_landing_zone,
        compute_outgoing_velocity,
        quat_rotate,
        rollout_shuttle_flight_rk4,
    )

    n = int(env.num_envs)
    dev = env.device
    tcfg = env.eth_cfg.targets
    drag_k = 1.0 / (0.5 * sum(tcfg.eth_aero_length_range_m))

    # Temporarily disable training noise/DR/push for clean S3 eval (matching T02-v3 protocol!)
    old_state = (
        env.eth_cfg.domain_rand.enabled,
        env.eth_cfg.domain_rand.push_enabled,
        env.eth_cfg.obs_noise.enabled,
        env.eth_cfg.mocap.add_mocap_noise,
        env.eth_cfg.targets.standing_env_ratio,
        env.eth_cfg.targets.no_target_slot_prob,
        env.eth_cfg.targets.post_jump_reset_prob,
        env.eval_deterministic_mocap,
        env.eval_manual_target_override,
        hook_state["shaping_enabled"],
    )
    rng_torch = torch.get_rng_state()
    rng_np = np.random.get_state()

    env.eth_cfg.domain_rand.enabled = False
    env.eth_cfg.domain_rand.push_enabled = False
    env.eth_cfg.obs_noise.enabled = False
    env.eth_cfg.mocap.add_mocap_noise = False
    env.eth_cfg.targets.standing_env_ratio = 0.0
    env.eth_cfg.targets.no_target_slot_prob = 0.0
    env.eth_cfg.targets.post_jump_reset_prob = 0.25
    env.eval_deterministic_mocap = True
    env.eval_manual_target_override = False
    hook_state["shaping_enabled"] = False
    actor.eval()
    try:
        torch.manual_seed(seed)
        np.random.seed(seed)
        obs_dict, _ = env.reset()
        obs = obs_dict["policy"]

        fallen_ever = torch.zeros(n, dtype=torch.bool, device=dev)
        total_term_events = 0
        total_shots = 0
        total_legal = 0
        total_zone_legal = 0
        ori_sum = 0.0
        pos_sum = 0.0
        max_arm_post = 0.0
        max_leg_abs_post = 0.0
        max_leg_cons_post = 0.0
        arm_gt8p5_ms = 0.0
        leg_abs_gt42_ms = 0.0
        leg_cons_gt42_ms = 0.0
        max_sum12 = 0.0
        arm_lim_sum = 0.0
        leg_lim_sum = 0.0
        st_air_num = 0.0
        st_air_den = 0.0

        rows = torch.arange(n, device=dev)
        for _step in range(1, ticks + 1):
            # Capture pre-step slot target info before auto-reset inside env.step!
            s_idx_pre = env.scheduler.slot_idx.clone()
            t_pos_pre = env.scheduler.target_pos[rows, s_idx_pre].clone()
            t_n_pre = env.scheduler.target_normal[rows, s_idx_pre].clone()
            t_vin_pre = env.scheduler.incoming_vel[rows, s_idx_pre].clone()
            t_zid_pre = env.scheduler.target_zone_id[rows, s_idx_pre].clone()

            act = actor.mean_action(obs)
            obs_dict, _rew, term, _trunc, extras = env.step(act)
            obs = obs_dict["policy"]
            diag = extras["diagnostics"]

            fallen_ever |= term
            total_term_events += int(term.sum().item())
            max_arm_post = max(max_arm_post, float(diag["post_arm_cons_max_a"].max().item()))
            max_leg_abs_post = max(max_leg_abs_post, float(diag["post_leg_abs_max_a"].max().item()))
            max_leg_cons_post = max(max_leg_cons_post, float(diag["post_leg_cons_max_a"].max().item()))
            arm_gt8p5_ms += float(diag["post_arm_gt8p5_ms"].sum().item())
            leg_abs_gt42_ms += float(diag["post_leg_abs_gt42_ms"].sum().item())
            leg_cons_gt42_ms += float(diag["post_leg_cons_gt42_ms"].sum().item())
            max_sum12 = max(max_sum12, float(diag["sum12_tau_nm"].max().item()))
            arm_lim_sum += float(diag["arm_guard_lim_frac"].mean().item())
            leg_lim_sum += float(diag["leg_guard_lim_frac"].mean().item())
            st_air_num += float(diag["stance_foot_air_frac"].sum().item())
            st_air_den += float(diag["in_stance_zone"].sum().item())

            valid_hit = diag["hit_mask"] & (~term)
            if bool(valid_hit.any()):
                h_ids = torch.where(valid_hit)[0]
                d_r = env.robot.data
                ee_q = d_r.body_link_quat_w[h_ids, env.racket_body_id]
                ee_n = quat_rotate(ee_q, env.racket_normal_local.expand(h_ids.numel(), -1))
                ee_v = d_r.body_link_lin_vel_w[h_ids, env.racket_body_id]
                nt = t_n_pre[h_ids]
                sf = torch.where((ee_n * nt).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
                v_out = compute_outgoing_velocity(
                    t_vin_pre[h_ids], ee_n * sf, ee_v,
                    restitution=tcfg.shuttle_restitution,
                    tangential_retention=tcfg.shuttle_tangential_retention,
                )
                lxy, _nz, _cl, lfl = rollout_shuttle_flight_rk4(
                    t_pos_pre[h_ids], v_out, drag_k=drag_k,
                    net_x_m=tcfg.net_plane_x_m, net_top_z_m=tcfg.net_center_top_m, dt=0.030, n_steps=100,
                )
                p_err = diag["ee_pos_err_m"][h_ids]
                o_err = diag["ee_ori_err_deg"][h_ids]
                leg_h = (p_err <= 0.12) & lfl
                total_shots += int(h_ids.numel())
                total_legal += int(leg_h.sum().item())
                pos_sum += float(p_err.sum().item())
                ori_sum += float(o_err.sum().item())
                if bool(leg_h.any()):
                    lxy_np = lxy[leg_h].cpu().numpy()
                    z_np = t_zid_pre[h_ids][leg_h].cpu().numpy()
                    for j in range(lxy_np.shape[0]):
                        if classify_landing_zone(float(lxy_np[j, 0]), float(lxy_np[j, 1]), shuttle_physics_mode="eth_real") == int(z_np[j]):
                            total_zone_legal += 1

        fall_env_rate = float(fallen_ever.float().mean().item())
        return {
            "n_envs": n,
            "s3_fall_envs": int(fallen_ever.sum().item()),
            "s3_fall_rate": round(fall_env_rate, 4),
            "s3_term_events": total_term_events,
            "s3_valid_shots": total_shots,
            "s3_legal_rate": round(total_legal / max(1, total_shots), 4),
            "s3_zone_given_legal": round(total_zone_legal / max(1, total_legal), 4),
            "s3_pos_cm": round((pos_sum / max(1, total_shots)) * 100.0, 2),
            "s3_ori_deg": round(ori_sum / max(1, total_shots), 2),
            "s3_stAir_pct": round((st_air_num / max(1.0, st_air_den)) * 100.0, 2),
            "s3_post_arm_cons_pk": round(max_arm_post, 3),
            "s3_post_leg_abs_pk": round(max_leg_abs_post, 3),
            "s3_post_leg_cons_pk": round(max_leg_cons_post, 3),
            "s3_arm_gt8p5_ms": round(arm_gt8p5_ms, 1),
            "s3_leg_abs_gt42_ms": round(leg_abs_gt42_ms, 1),
            "s3_leg_cons_gt42_ms": round(leg_cons_gt42_ms, 1),
            "s3_max_sum12_nm": round(max_sum12, 1),
            "s3_arm_lim_pct": round((arm_lim_sum / ticks) * 100.0, 2),
            "s3_leg_lim_pct": round((leg_lim_sum / ticks) * 100.0, 2),
        }
    finally:
        (
            env.eth_cfg.domain_rand.enabled,
            env.eth_cfg.domain_rand.push_enabled,
            env.eth_cfg.obs_noise.enabled,
            env.eth_cfg.mocap.add_mocap_noise,
            env.eth_cfg.targets.standing_env_ratio,
            env.eth_cfg.targets.no_target_slot_prob,
            env.eth_cfg.targets.post_jump_reset_prob,
            env.eval_deterministic_mocap,
            env.eval_manual_target_override,
            hook_state["shaping_enabled"],
        ) = old_state
        torch.set_rng_state(rng_torch)
        np.random.set_state(rng_np)


def main() -> None:
    parser = build_arg_parser()
    if "--dry-run" in sys.argv:
        args, _ = parser.parse_known_args()
        verify_immutable_assets()
        cfg = build_r8_config(args)
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=True)
        cfg.to_json(args.output / "resolved_config.json")
        print(f"[R8 DRY-RUN] Assets verified. Config saved to {args.output / 'resolved_config.json'}")
        return

    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    verify_immutable_assets()
    cfg = build_r8_config(args)
    args.output = args.output.resolve()
    if (args.output / "resolved_config.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing run in: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    cfg.to_json(args.output / "resolved_config.json")

    app = AppLauncher(args).app
    stop_flag = {"signal": None}

    def _on_sig(sig, _frame):
        stop_flag["signal"] = signal.Signals(sig).name

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    try:
        _run_r8(cfg, args, stop_flag)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        verify_immutable_assets()
        sys.stdout.flush()
        sys.stderr.flush()
        if os.environ.get("QUADSMASH_SKIP_KIT_CLOSE") != "1":
            app.close()
        os._exit(0)


def _run_r8(cfg, args: argparse.Namespace, stop_flag: dict[str, Any]) -> None:
    import torch
    from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env
    from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, NUM_COSTS, AsymmetricEthAgent
    from eth_normal_hit.np3o import NP3OWorldModelTrainer, RolloutStorage
    from eth_normal_hit.train_eth_normal_hit import build_fixed_dev_val_panel

    torch.manual_seed(cfg.np3o.seed)
    np.random.seed(cfg.np3o.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.np3o.seed)

    env = create_eth_normal_hit_env(cfg)
    hook_state = install_r8_env_hooks(env, args)
    device = env.device
    default_q18_np = env.default_q18.detach().cpu().numpy()

    agent = AsymmetricEthAgent(
        actor_obs_dim=ACTOR_OBS_DIM,
        critic_obs_dim=CRITIC_OBS_DIM,
        act_dim=ACT_DIM,
        num_costs=NUM_COSTS,
        actor_hidden_dims=cfg.np3o.actor_hidden_dims,
        critic_hidden_dims=cfg.np3o.critic_hidden_dims,
        activation=cfg.np3o.activation,
        use_layer_norm=cfg.np3o.use_layer_norm,
        decoupled_leg_arm_heads=cfg.np3o.decoupled_leg_arm_heads,
        use_tanh_action_bound=cfg.robot.use_tanh_action_bound,
        state_dependent_std=cfg.np3o.state_dependent_std,
        init_leg_noise_std=cfg.np3o.init_leg_noise_std,
        init_arm_noise_std=cfg.np3o.init_arm_noise_std,
        min_log_std=cfg.np3o.min_log_std,
        max_log_std=cfg.np3o.max_log_std,
    ).to(device)
    trainer = NP3OWorldModelTrainer(agent, cfg, device=device)

    trainer.load_checkpoint(
        args.resume,
        load_optimizer=False,
        restore_rng=False,
        actor_only=True,
        reset_leg_std=float(args.reset_leg_std),
        reset_arm_std=float(args.reset_arm_std),
    )
    if getattr(args, "freeze_arm_and_trunk", False):
        args.freeze_actor_obs_norm = True
        for name, param in agent.actor.named_parameters():
            if name.startswith("trunk.") or name.startswith("arm_head."):
                param.requires_grad_(False)
            elif name.startswith("log_std"):
                def _mask_arm_grad(g: torch.Tensor) -> torch.Tensor:
                    out = g.clone()
                    if out.ndim >= 1 and out.shape[0] >= 18:
                        out[12:] = 0.0
                    return out
                param.register_hook(_mask_arm_grad)
        # Rebuild optimizer strictly on trainable params so frozen trunk/arm have zero Adam drift!
        trainer.optimizer = torch.optim.Adam(
            [p for p in agent.parameters() if p.requires_grad],
            lr=cfg.np3o.learning_rate,
        )
        n_train = sum(p.numel() for p in agent.actor.parameters() if p.requires_grad)
        n_tot = sum(p.numel() for p in agent.actor.parameters())
        print(f"[R8] FROZE trunk + obs_norm + arm_head + arm_log_std! Trainable actor params: {n_train}/{n_tot} (leg_head only)", flush=True)
    print(f"[R8] Warm-started actor from {args.resume} (fresh critics + cost critics + optimizer)", flush=True)

    storage = RolloutStorage(
        steps_per_iter=cfg.np3o.steps_per_iter,
        num_envs=env.num_envs,
        actor_obs_dim=ACTOR_OBS_DIM,
        critic_obs_dim=CRITIC_OBS_DIM,
        act_dim=ACT_DIM,
        num_costs=NUM_COSTS,
        device=device,
    )
    dev_val_panel = build_fixed_dev_val_panel(cfg, count=cfg.np3o.dev_val_trials, seed=999123)

    # Iter-0 baseline under exact R8 1 kHz dual guards!
    v0 = evaluate_s1_guarded(env, agent.actor, dev_val_panel, hook_state)
    s3_0 = evaluate_s3_multishot_guarded(env, agent.actor, hook_state, seed=202901, ticks=1310)
    print(
        f"[R8 INIT S1] leg={v0['legal_return']*100:5.1f}% zone|leg={v0['zone_given_legal']*100:5.1f}% "
        f"pos={v0['pos_err_cm']:4.1f}cm ori={v0['ori_err_deg']:4.1f}deg stAir={v0['stAir_pct']:4.1f}% "
        f"uStep={v0['uStep']:4.2f} armPk={v0['post_arm_cons_pk']:.2f}A legPk={v0['post_leg_abs_pk']:.2f}/{v0['post_leg_cons_pk']:.2f}A "
        f"gt8.5={v0['arm_gt8p5_ms']:.0f}ms gt42={v0['leg_abs_gt42_ms']:.0f}/{v0['leg_cons_gt42_ms']:.0f}ms",
        flush=True,
    )
    print(
        f"[R8 INIT S3] fall={s3_0['s3_fall_envs']}/{s3_0['n_envs']} ({s3_0['s3_fall_rate']*100:5.2f}%) "
        f"leg={s3_0['s3_legal_rate']*100:5.1f}% zone|leg={s3_0['s3_zone_given_legal']*100:5.1f}% "
        f"ori={s3_0['s3_ori_deg']:4.1f}deg stAir={s3_0['s3_stAir_pct']:4.1f}% "
        f"armPk={s3_0['s3_post_arm_cons_pk']:.2f}A({s3_0['s3_arm_gt8p5_ms']:.0f}ms) "
        f"legPk={s3_0['s3_post_leg_abs_pk']:.2f}/{s3_0['s3_post_leg_cons_pk']:.2f}A "
        f"(gt42={s3_0['s3_leg_abs_gt42_ms']:.0f}/{s3_0['s3_leg_cons_gt42_ms']:.0f}ms) "
        f"s12={s3_0['s3_max_sum12_nm']:.1f}Nm lim={s3_0['s3_arm_lim_pct']:.1f}%/{s3_0['s3_leg_lim_pct']:.1f}%",
        flush=True,
    )

    obs_dict, _ = env.reset()
    actor_obs = obs_dict["policy"]
    critic_obs = obs_dict["critic"]
    metrics_jsonl = args.output / "training_metrics.jsonl"
    with metrics_jsonl.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"iter": 0, "init_s1": v0, "init_s3": s3_0}) + "\n")

    t0 = time.perf_counter()
    best_s1_score = -1e9
    best_s3_score = -1e9
    history: list[dict[str, Any]] = []

    for it in range(1, cfg.np3o.iterations + 1):
        if stop_flag["signal"] is not None:
            print(f"[R8] Caught {stop_flag['signal']}, saving interrupt checkpoint...", flush=True)
            trainer.save_checkpoint(
                args.output / "interrupt_latest.pt",
                default_q18=default_q18_np,
                metrics=history[-1] if history else {},
                export_numpy_path=args.output / "policy_numpy_latest.npz",
            )
            break

        t_iter = time.perf_counter()
        storage.clear()
        agent.eval()

        hit_pos, hit_ori, hit_vel = [], [], []
        post_arm_pk = 0.0
        post_leg_abs_pk = 0.0
        post_leg_cons_pk = 0.0
        req_arm_pk = 0.0
        req_leg_pk = 0.0
        arm_lim_sum = 0.0
        leg_lim_sum = 0.0
        term_sum = 0.0

        with torch.no_grad():
            for _step in range(cfg.np3o.steps_per_iter):
                if getattr(args, "freeze_actor_obs_norm", True):
                    agent.critic.obs_norm.update(critic_obs)
                    agent.cost_critics.obs_norm.update(critic_obs)
                else:
                    agent.update_normalizers(actor_obs, critic_obs)
                act, logp, mu, std, val, cost_val = agent.act_and_evaluate(actor_obs, critic_obs)
                next_obs_dict, rew, terminated, truncated, extras = env.step(act)
                next_actor_obs = next_obs_dict["policy"]
                next_critic_obs = next_obs_dict["critic"]
                costs = extras["costs"]
                diag = extras["diagnostics"]

                t_rem = actor_obs[:, 102]
                t_val = actor_obs[:, 103] > 0.5
                in_hit_win = t_val & (t_rem >= -cfg.np3o.hit_window_post_s) & (t_rem <= cfg.np3o.hit_window_pre_s)
                sample_w = torch.where(in_hit_win, torch.full_like(rew, float(cfg.np3o.hit_window_sample_weight)), torch.ones_like(rew))
                tilt_w = float(getattr(args, "tilt_window_weight", 1.0))
                if tilt_w > 1.0:
                    instab = (diag.get("instability_flag", torch.zeros_like(rew)) > 0.5) | terminated
                    sample_w = torch.where(instab, torch.maximum(sample_w, torch.full_like(rew, tilt_w)), sample_w)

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
                req_arm_pk = max(req_arm_pk, float(diag["req_arm_cons_max_a"].max().item()))
                req_leg_pk = max(req_leg_pk, float(diag["req_leg_cons_max_a"].max().item()))
                arm_lim_sum += float(diag["arm_guard_lim_frac"].mean().item())
                leg_lim_sum += float(diag["leg_guard_lim_frac"].mean().item())
                term_sum += float(terminated.float().mean().item())

                actor_obs = next_actor_obs
                critic_obs = next_critic_obs

            storage.compute_gae(
                agent.critic(critic_obs), agent.cost_critics(critic_obs),
                gamma=cfg.np3o.gamma, gae_lambda=cfg.np3o.gae_lambda,
                cost_gamma=cfg.np3o.cost_gamma, cost_gae_lambda=cfg.np3o.cost_gae_lambda,
            )

        upd = trainer.update(storage, critic_only=(it <= int(args.critic_warmup_iters)))
        iter_s = max(1e-4, time.perf_counter() - t_iter)
        fps = (env.num_envs * cfg.np3o.steps_per_iter) / iter_s
        mean_rew = float(storage.raw_rewards.mean().item())
        mean_term = term_sum / cfg.np3o.steps_per_iter
        arm_lim_pct = (arm_lim_sum / cfg.np3o.steps_per_iter) * 100.0
        leg_lim_pct = (leg_lim_sum / cfg.np3o.steps_per_iter) * 100.0
        pos_cm = float(torch.cat(hit_pos).mean().item() * 100.0) if hit_pos else float("nan")
        ori_deg = float(torch.cat(hit_ori).mean().item()) if hit_ori else float("nan")
        vel_mps = float(torch.cat(hit_vel).mean().item()) if hit_vel else float("nan")

        row: dict[str, Any] = {
            "iter": it,
            "wall_s": round(time.perf_counter() - t0, 1),
            "fps": round(fps, 0),
            "rew": round(mean_rew, 4),
            "pos_cm": None if not np.isfinite(pos_cm) else round(pos_cm, 2),
            "ori_deg": None if not np.isfinite(ori_deg) else round(ori_deg, 2),
            "vel_mps": None if not np.isfinite(vel_mps) else round(vel_mps, 3),
            "term_pct": round(mean_term * 100.0, 4),
            "arm_lim_pct": round(arm_lim_pct, 2),
            "leg_lim_pct": round(leg_lim_pct, 2),
            "req_arm_pk": round(req_arm_pk, 2),
            "req_leg_pk": round(req_leg_pk, 2),
            "post_arm_pk": round(post_arm_pk, 2),
            "post_leg_abs_pk": round(post_leg_abs_pk, 2),
            "post_leg_cons_pk": round(post_leg_cons_pk, 2),
            "np3o_pen": round(upd["np3o_penalty"], 5),
            "c_arm": round(upd.get("cost_step_arm_current", 0.0), 5),
            "c_leg": round(upd.get("cost_step_leg_bms", 0.0), 5),
            "kl": round(upd["kl"], 5),
            "lr": upd["lr"],
        }

        if it == 1 or it % 10 == 0 or it == cfg.np3o.iterations:
            print(
                f"[R8 it {it:3d}/{cfg.np3o.iterations}] ({row['wall_s']:6.1f}s, {fps:5.0f} sps) "
                f"rew={mean_rew:+7.3f} pos={pos_cm:4.1f}cm ori={ori_deg:4.1f}deg vel={vel_mps:4.2f} "
                f"term={mean_term*100:5.3f}% lim={arm_lim_pct:4.1f}%/{leg_lim_pct:4.1f}% "
                f"post={post_arm_pk:.2f}A/{post_leg_abs_pk:.1f}A pen={upd['np3o_penalty']:.4f} kl={upd['kl']:.4f}",
                flush=True,
            )

        if it % cfg.np3o.eval_interval == 0 or it == cfg.np3o.iterations:
            v_live = evaluate_s1_guarded(env, agent.actor, dev_val_panel, hook_state)
            v_ema = evaluate_s1_guarded(env, trainer.ema_actor, dev_val_panel, hook_state)

            def _s1_score(v: dict[str, float]) -> float:
                return (
                    6.0 * v["legal_return"]
                    + 2.5 * v["zone_given_legal"]
                    + 1.5 * v["hit_8cm"]
                    - 0.03 * v["ori_err_deg"]
                    - 10.0 * v["fall_rate"]
                    - 0.025 * v["stAir_pct"]
                    - 0.04 * v["uStep"]
                )

            use_ema = _s1_score(v_ema) >= _s1_score(v_live)
            win = v_ema if use_ema else v_live
            sc = _s1_score(win)
            row["dev_s1_live"] = v_live
            row["dev_s1_ema"] = v_ema
            is_best = sc > best_s1_score
            if is_best:
                best_s1_score = sc
                trainer.save_checkpoint(
                    args.output / "best_s1.pt",
                    default_q18=default_q18_np,
                    metrics={"iter": it, "s1": win, "source": "ema" if use_ema else "live"},
                    use_ema_for_primary=use_ema,
                    export_numpy_path=args.output / "policy_numpy_best_s1.npz",
                )
            print(
                f"  [S1 it={it:3d}] live(leg={v_live['legal_return']*100:5.1f}% z|l={v_live['zone_given_legal']*100:5.1f}% ori={v_live['ori_err_deg']:4.1f} stA={v_live['stAir_pct']:4.1f}%) | "
                f"ema(leg={v_ema['legal_return']*100:5.1f}% z|l={v_ema['zone_given_legal']*100:5.1f}% ori={v_ema['ori_err_deg']:4.1f} stA={v_ema['stAir_pct']:4.1f}%) "
                f"armPk={win['post_arm_cons_pk']:.2f}A legPk={win['post_leg_abs_pk']:.2f}A {'*BEST_S1*' if is_best else ''}",
                flush=True,
            )

            if it % int(args.s3_eval_interval) == 0 or it == cfg.np3o.iterations:
                s3_ema = evaluate_s3_multishot_guarded(env, trainer.ema_actor, hook_state, seed=202901, ticks=1310)
                if getattr(args, "s3_ema_only", False) and it < cfg.np3o.iterations:
                    s3_live = s3_ema
                else:
                    s3_live = evaluate_s3_multishot_guarded(env, agent.actor, hook_state, seed=202901, ticks=1310)

                def _s3_score(s: dict[str, float]) -> float:
                    return (
                        6.0 * s["s3_legal_rate"]
                        + 2.5 * s["s3_zone_given_legal"]
                        - 25.0 * s["s3_fall_rate"]
                        - 0.04 * s["s3_ori_deg"]
                        - 0.03 * s["s3_stAir_pct"]
                        - 0.05 * s["s3_arm_gt8p5_ms"]
                        - 0.01 * s["s3_leg_abs_gt42_ms"]
                    )

                s3_use_ema = _s3_score(s3_ema) >= _s3_score(s3_live)
                s3 = s3_ema if s3_use_ema else s3_live
                s3_sc = _s3_score(s3)
                row["dev_s3"] = s3
                row["dev_s3_live"] = s3_live
                row["dev_s3_ema"] = s3_ema
                is_best_s3 = s3_sc > best_s3_score
                if is_best_s3:
                    best_s3_score = s3_sc
                    trainer.save_checkpoint(
                        args.output / "best_s3.pt",
                        default_q18=default_q18_np,
                        metrics={"iter": it, "s1": win, "s3": s3, "source": "ema" if s3_use_ema else "live"},
                        use_ema_for_primary=s3_use_ema,
                        export_numpy_path=args.output / "policy_numpy_best_s3.npz",
                    )
                print(
                    f"  [S3 it={it:3d} ({'ema' if s3_use_ema else 'live'})] fall={s3['s3_fall_envs']}/{s3['n_envs']} ({s3['s3_fall_rate']*100:5.2f}%) "
                    f"[live={s3_live['s3_fall_envs']},ema={s3_ema['s3_fall_envs']}] "
                    f"leg={s3['s3_legal_rate']*100:5.1f}% z|l={s3['s3_zone_given_legal']*100:5.1f}% "
                    f"ori={s3['s3_ori_deg']:4.1f}deg stAir={s3['s3_stAir_pct']:4.1f}% "
                    f"armPk={s3['s3_post_arm_cons_pk']:.2f}A({s3['s3_arm_gt8p5_ms']:.0f}ms) "
                    f"legPk={s3['s3_post_leg_abs_pk']:.2f}/{s3['s3_post_leg_cons_pk']:.2f}A "
                    f"(gt42={s3['s3_leg_abs_gt42_ms']:.0f}/{s3['s3_leg_cons_gt42_ms']:.0f}ms) "
                    f"s12={s3['s3_max_sum12_nm']:.1f}Nm {'*BEST_S3*' if is_best_s3 else ''}",
                    flush=True,
                )

            obs_dict, _ = env.reset()
            actor_obs = obs_dict["policy"]
            critic_obs = obs_dict["critic"]

        history.append(row)
        with metrics_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

        if it % cfg.np3o.save_interval == 0 or it == cfg.np3o.iterations:
            trainer.save_checkpoint(
                args.output / "latest.pt",
                default_q18=default_q18_np,
                metrics=row,
                use_ema_for_primary=False,
                export_numpy_path=args.output / "policy_numpy_latest.npz",
            )

    summary = {
        "schema": "eth-normal-hit-r8-guarded-train-v1",
        "total_iterations": trainer.iteration,
        "total_wall_s": round(time.perf_counter() - t0, 1),
        "init_s1": v0,
        "init_s3": s3_0,
        "best_s1_score": round(best_s1_score, 4),
        "best_s3_score": round(best_s3_score, 4),
        "best_s3_checkpoint": str(args.output / "best_s3.pt") if (args.output / "best_s3.pt").exists() else None,
        "best_s1_checkpoint": str(args.output / "best_s1.pt") if (args.output / "best_s1.pt").exists() else None,
        "last_metrics": history[-1] if history else {},
    }
    (args.output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[R8 DONE] Finished {trainer.iteration} iters in {summary['total_wall_s']} s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
