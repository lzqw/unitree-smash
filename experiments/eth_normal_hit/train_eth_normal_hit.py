#!/usr/bin/env python3
"""Train Mocap-Driven ETH Normal Badminton Hitting Policy (PPO/N-P3O + SuperMimic WM + EMA + DEV_VAL).

Reuses the pinned QuadSmash + Isaac Lab framework cleanly in isolation:
  - Asset: `Go2_Piper_with_dock.usdc` by default (Unitree Go2 EDU + ExpansionDock + Go2_To_Piper_v2
    + AgileX PiPER + AXFORCE80; pass `--robot-usd legacy_v4_r3` or any custom `.usd/.usdc` path)
  - Sensing: Real-time optical motion capture (动捕) — NO active perception / camera FoV overhead!
  - Architecture & Training: Inherits the jump-smash LayerNorm decoupled-head actor, SuperMimic
    1-step Transition World Model with trust-region imagined gradients, hit-window sample upweighting,
    Go2 69%-SoC BMS guard, EMA shadow weights, and held-out deterministic DEV_VAL checkpoint selection.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

from eth_normal_hit.config import EthNormalHitConfig, build_preset_config, resolve_robot_usd_path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--preset",
        default="go2_mocap_ppo_wm",
        choices=("go2_mocap_ppo_wm", "eth_mocap_np3o", "go2_mocap_ppo_only"),
        help="Named training preset (default: go2_mocap_ppo_wm)",
    )
    p.add_argument("--config", type=Path, default=None, help="Optional JSON config overriding preset")
    p.add_argument("--output", type=Path, required=True, help="Output directory for checkpoints & logs")
    p.add_argument("--resume", type=Path, default=None, help="Checkpoint `.pt` path to resume training")
    p.add_argument(
        "--init-weights-only",
        action="store_true",
        help="Load model weights only from --resume (reset optimizer, schedules, and iter counter)",
    )
    p.add_argument(
        "--init-actor-only",
        action="store_true",
        help="Warm-start actor weights only from --resume (fresh critic, WM, and optimizer for new reward phase)",
    )
    p.add_argument(
        "--reset-leg-std",
        type=float,
        default=None,
        help="Optional leg exploration std to set when warm-starting with --init-actor-only (e.g. 0.36)",
    )
    p.add_argument(
        "--reset-arm-std",
        type=float,
        default=None,
        help="Optional arm exploration std to set when warm-starting with --init-actor-only (e.g. 0.35)",
    )
    p.add_argument(
        "--cap-obs-norm-count",
        type=float,
        default=None,
        help="Optional cap on actor obs_norm.count when warm-starting with --init-actor-only (e.g. 2e6)",
    )
    p.add_argument(
        "--hit-win-half",
        type=float,
        default=None,
        help="Override final hit window half-width (s), e.g. 0.01 (3-tick exact grid) in Stage 1, 0.0 in Stage 2",
    )
    p.add_argument(
        "--keep-pre-swing",
        action="store_true",
        help="Keep pre_swing_ee homing reward active at diff=1.0 (disable annealing to zero)",
    )
    p.add_argument("--ori-scale", type=float, default=None, help="Override ee_ori_scale (e.g. 2400 in Stage 2)")
    p.add_argument("--ori-sigma", type=float, default=None, help="Override ee_ori_sigma (legacy O(theta^4) kernel)")
    p.add_argument("--ori-angle-sigma", type=float, default=None, help="Override ee_ori_angle_sigma_rad2 (O(theta^2) kernel)")
    p.add_argument("--pos-scale", type=float, default=None, help="Override ee_pos_scale (e.g. 8000 for crisp <8 cm)")
    p.add_argument("--pos-sigma", type=float, default=None, help="Override ee_pos_sigma (e.g. 0.015 for 8 cm sweet spot)")
    p.add_argument("--vel-scale", type=float, default=None, help="Override ee_vel_scale (e.g. 2800 in Stage 2B)")
    p.add_argument("--vel-sigma", type=float, default=None, help="Override ee_vel_sigma (e.g. 0.60 in Stage 2B)")
    p.add_argument("--deflect-scale", type=float, default=None, help="Override deflection_quality_scale (e.g. 4500 in Stage 2B)")
    p.add_argument("--deflect-sigma", type=float, default=None, help="Override deflection_sigma_mps2 (e.g. 3.0 in Stage 2B)")
    p.add_argument("--deflect-y-weight", type=float, default=None, help="Override deflection_y_weight (lateral precision)")
    p.add_argument("--corridor-scale", type=float, default=None, help="Override swing_corridor_scale ([T-30ms, T+10ms])")
    p.add_argument("--legal-bonus", type=float, default=None, help="Override legal_return_bonus_scale at impact T")
    p.add_argument("--legal-fault-penalty", type=float, default=None, help="Override legal_fault_penalty_frac at impact T")
    p.add_argument("--arm-action-scale", type=float, default=None, help="Override robot.arm_action_scale_rad")
    p.add_argument("--leg-action-scale", type=float, default=None, help="Override robot.leg_action_scale_rad")
    p.add_argument("--high-z-prob", type=float, default=None, help="Override targets.high_overlap_z_prob")
    p.add_argument("--base-vel-scale", type=float, default=None, help="Override rewards.base_vel_track_scale")
    p.add_argument("--go2-kp", type=float, default=None, help="Override nominal Go2 leg PD kp")
    p.add_argument("--go2-kd", type=float, default=None, help="Override nominal Go2 leg PD kd")
    p.add_argument("--restitution", type=float, default=None, help="Override shuttlecock stringbed restitution e")
    p.add_argument("--tangential-retention", type=float, default=None, help="Override stringbed tangential retention alpha_t")
    p.add_argument("--front-drop-prob", type=float, default=None, help="Override front_drop tactical zone sampling probability")
    p.add_argument("--eval-interval", type=int, default=None, help="Override DEV_VAL evaluation interval (iters)")
    p.add_argument("--action-delay-prob", type=float, default=None, help="Override domain_rand.action_delay_prob")
    p.add_argument("--num-envs", type=int, default=None, help="Override parallel Isaac Lab env count")
    p.add_argument("--iterations", type=int, default=None, help="Override total training iterations")
    p.add_argument("--steps-per-iter", type=int, default=None, help="Override rollout steps per iter")
    p.add_argument("--physics-dt", type=float, default=None, help="Override PhysX dt (s), e.g. 0.002 or 0.001")
    p.add_argument("--control-dt", type=float, default=None, help="Override policy dt (s), default 0.01 (100 Hz)")
    p.add_argument("--lr", type=float, default=None, help="Override initial learning rate")
    p.add_argument("--min-lr", type=float, default=None, help="Override minimum learning rate")
    p.add_argument("--max-lr", type=float, default=None, help="Override maximum adaptive learning rate")
    p.add_argument("--lr-schedule", choices=("adaptive", "cosine", "fixed"), default=None, help="Override LR schedule")
    p.add_argument("--desired-kl", type=float, default=None, help="Override adaptive desired KL")
    p.add_argument("--entropy-coef", type=float, default=None, help="Override initial entropy_coef")
    p.add_argument(
        "--critic-warmup-iters",
        type=int,
        default=0,
        help="Freeze actor & EMA for the first N iters (trains Critic + Cost Critics + WM + obs_norm cleanly after --init-actor-only)",
    )
    p.add_argument("--wm-weight", type=float, default=None, help="Override SuperMimic WM imagined-grad weight (0 disables)")
    p.add_argument("--no-wm", action="store_true", help="Disable SuperMimic 1-step World Model")
    p.add_argument("--no-np3o", action="store_true", help="Disable N-P3O constraints (standard PPO)")
    p.add_argument("--no-curriculum", action="store_true", help="Start immediately at difficulty=1.0 full court")
    p.add_argument(
        "--loco-scale",
        type=float,
        default=None,
        help="Multiplier for dense locomotion shaping (base_vel_track, feet_air_time, base_approach, return_to_center; e.g. 1.0 in Stage 1A, 0.2 in Stage 1B, 0.1 in Stage 2)",
    )
    p.add_argument(
        "--hit-window-weight",
        type=float,
        default=None,
        help="Override hit_window_sample_weight (e.g. 1.5 during locomotion unlock, 2.5 during precision polish)",
    )
    p.add_argument(
        "--loco-pretrain",
        action="store_true",
        help="Stage 0 pure omnidirectional badminton footwork pretrain (zero hit spike, 100% locomotion signal, arm held ready)",
    )
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--physics-device", default=None)
    p.add_argument("--g07-execution-root", type=Path, default=None)
    p.add_argument("--quadsmash-code-root", type=Path, default=None)
    p.add_argument(
        "--backend",
        default="isaaclab",
        choices=("isaaclab", "mjx"),
        help="Physics backend: 'isaaclab' (local PhysX) or 'mjx' (pure-CUDA MuJoCo MJX for Colab)",
    )
    p.add_argument(
        "--mjcf-path",
        type=Path,
        default=None,
        help="Optional MJCF XML path for --backend mjx (defaults to assets/go2_piper_measured_calibrated.xml)",
    )
    p.add_argument(
        "--robot-usd",
        type=str,
        default=None,
        help="Override robot USD/USDC path (default: Go2_Piper_with_dock.usdc; use 'legacy_v4_r3' for old v4_r3)",
    )
    p.add_argument("--shuttle-physics", choices=("quadsmash_v2", "eth_real"), default=None)
    p.add_argument("--aero-length", type=float, default=None, help="Override feathered shuttle aero length L (m), e.g. 4.1")
    p.add_argument("--target-x-min", type=float, default=None, help="Override targets.target_x_range_m[0]")
    p.add_argument("--target-x-max", type=float, default=None, help="Override targets.target_x_range_m[1]")
    p.add_argument("--target-y-max", type=float, default=None, help="Override symmetric targets.target_y_range_m = (-y, +y)")
    p.add_argument("--target-z-max", type=float, default=None, help="Override targets.target_z_range_m[1] & high_overlap band")
    p.add_argument("--elev-max", type=float, default=None, help="Override targets.normal_elev_deg_range[1] (e.g. 66.0 for L=4.1m)")
    p.add_argument("--home-x", type=float, default=None, help="Override targets.court_home_xy_m[0]")
    p.add_argument("--swing-speed-max", type=float, default=None, help="Override targets.swing_speed_range_mps[1]")
    p.add_argument("--pd-lag-comp", type=float, default=None, help="Override targets.high_drag_pd_lag_comp_mps (e.g. 0.44)")
    p.add_argument("--termination-penalty", type=float, default=None, help="Override rewards.termination_penalty (e.g. -35.0)")
    p.add_argument("--stance-plant-scale", type=float, default=None, help="Override rewards.stance_plant_scale")
    p.add_argument("--stance-leg-vel-scale", type=float, default=None, help="Override rewards.stance_leg_vel_scale")
    p.add_argument("--stance-leg-da-scale", type=float, default=None, help="Override rewards.stance_leg_da_scale")
    p.add_argument("--micro-step-penalty", type=float, default=None, help="Override rewards.micro_step_penalty_scale")
    p.add_argument("--stance-actor-reg", type=float, default=None, help="Override np3o.stance_actor_reg_weight")
    p.add_argument("--stance-actor-deadzone", type=float, default=None, help="Override np3o.stance_actor_deadzone")
    p.add_argument("--value-huber-beta", type=float, default=None, help="Override np3o.value_huber_beta")
    p.add_argument("--kl-early-stop", type=float, default=None, help="Override np3o.kl_early_stop")
    p.add_argument("--unsaturate-leg-head", type=float, default=None, help="Scale leg_head[-1] weights/bias by factor at warm-start (e.g. 0.32) to break tanh CPG saturation")
    p.add_argument("--feet-min-air-s", type=float, default=None, help="Override rewards.feet_min_air_time_s")
    p.add_argument("--feet-trot-min-dist", type=float, default=None, help="Override rewards.feet_trot_min_dist_m")
    p.add_argument("--feet-trot-min-vel", type=float, default=None, help="Override rewards.feet_trot_min_vel_mps")
    p.add_argument("--action-rate-leg", type=float, default=None, help="Override rewards.action_rate_leg_scale")
    p.add_argument("--smoothness2-scale", type=float, default=None, help="Override rewards.action_smoothness2_scale")
    p.add_argument("--feet-air-scale", type=float, default=None, help="Override rewards.feet_air_time_scale")
    p.add_argument("--foot-clear-scale", type=float, default=None, help="Override rewards.foot_clearance_scale")
    p.add_argument("--ema-decay", type=float, default=None, help="Override np3o.ema_decay")
    p.add_argument("--piper-real-caps", dest="piper_real_caps", action="store_true", default=None)
    p.add_argument("--sim-arm-caps", dest="piper_real_caps", action="store_false")
    p.add_argument(
        "--dry-run-config",
        action="store_true",
        help="Resolve & dump final config JSON to --output without launching Isaac Sim or training",
    )
    return p


def resolve_config(args: argparse.Namespace) -> EthNormalHitConfig:
    cfg = EthNormalHitConfig.from_json(args.config) if args.config is not None else build_preset_config(args.preset)
    if args.num_envs is not None:
        cfg.np3o.num_envs = int(args.num_envs)
    if args.iterations is not None:
        cfg.np3o.iterations = int(args.iterations)
    if args.steps_per_iter is not None:
        cfg.np3o.steps_per_iter = int(args.steps_per_iter)
    if args.physics_dt is not None:
        cfg.robot.physics_dt_s = float(args.physics_dt)
    if args.control_dt is not None:
        cfg.robot.control_dt_s = float(args.control_dt)
    if args.lr is not None:
        cfg.np3o.learning_rate = float(args.lr)
    if getattr(args, "min_lr", None) is not None:
        cfg.np3o.min_lr = float(args.min_lr)
    if getattr(args, "max_lr", None) is not None:
        cfg.np3o.max_lr = float(args.max_lr)
    if getattr(args, "lr_schedule", None) is not None:
        cfg.np3o.lr_schedule = str(args.lr_schedule)
    if getattr(args, "desired_kl", None) is not None:
        cfg.np3o.desired_kl = float(args.desired_kl)
    if getattr(args, "entropy_coef", None) is not None:
        cfg.np3o.entropy_coef = float(args.entropy_coef)
        cfg.np3o.min_entropy_coef = min(cfg.np3o.min_entropy_coef, float(args.entropy_coef))
    if args.wm_weight is not None:
        cfg.world_model.wm_actor_weight = float(args.wm_weight)
        if cfg.world_model.wm_actor_weight <= 0.0:
            cfg.world_model.enabled = False
    if args.no_wm:
        cfg.world_model.enabled = False
    if args.no_np3o:
        cfg.constraints.use_np3o = False
    if args.no_curriculum:
        cfg.curriculum.enabled = False
        cfg.curriculum.initial_difficulty = 1.0
    if getattr(args, "loco_scale", None) is not None:
        ls = float(args.loco_scale)
        cfg.rewards.base_vel_track_scale *= ls
        cfg.rewards.feet_air_time_scale *= ls
        cfg.rewards.base_approach_scale *= ls
        cfg.rewards.return_to_center_scale *= ls
        cfg.rewards.foot_clearance_scale *= max(0.3, ls)
    if getattr(args, "hit_window_weight", None) is not None:
        cfg.np3o.hit_window_sample_weight = float(args.hit_window_weight)
    if getattr(args, "hit_win_half", None) is not None:
        cfg.rewards.hit_window_half_s_final = float(args.hit_win_half)
    if getattr(args, "keep_pre_swing", False):
        cfg.rewards.pre_swing_ee_anneal_to_zero = False
    if getattr(args, "ori_scale", None) is not None:
        cfg.rewards.ee_ori_scale = float(args.ori_scale)
    if getattr(args, "ori_sigma", None) is not None:
        cfg.rewards.ee_ori_sigma = float(args.ori_sigma)
    if getattr(args, "ori_angle_sigma", None) is not None:
        cfg.rewards.ee_ori_use_angle_sq = True
        cfg.rewards.ee_ori_angle_sigma_rad2 = float(args.ori_angle_sigma)
    if getattr(args, "pos_scale", None) is not None:
        cfg.rewards.ee_pos_scale = float(args.pos_scale)
    if getattr(args, "pos_sigma", None) is not None:
        cfg.rewards.ee_pos_sigma = float(args.pos_sigma)
    if getattr(args, "vel_scale", None) is not None:
        cfg.rewards.ee_vel_scale = float(args.vel_scale)
    if getattr(args, "vel_sigma", None) is not None:
        cfg.rewards.ee_vel_sigma = float(args.vel_sigma)
    if getattr(args, "deflect_scale", None) is not None:
        cfg.rewards.deflection_quality_scale = float(args.deflect_scale)
    if getattr(args, "deflect_sigma", None) is not None:
        cfg.rewards.deflection_sigma_mps2 = float(args.deflect_sigma)
    if getattr(args, "deflect_y_weight", None) is not None:
        cfg.rewards.deflection_y_weight = float(args.deflect_y_weight)
    if getattr(args, "corridor_scale", None) is not None:
        cfg.rewards.swing_corridor_scale = float(args.corridor_scale)
    if getattr(args, "legal_bonus", None) is not None:
        cfg.rewards.legal_return_bonus_scale = float(args.legal_bonus)
    if getattr(args, "legal_fault_penalty", None) is not None:
        cfg.rewards.legal_fault_penalty_frac = float(args.legal_fault_penalty)
    if getattr(args, "arm_action_scale", None) is not None:
        cfg.robot.arm_action_scale_rad = float(args.arm_action_scale)
    if getattr(args, "leg_action_scale", None) is not None:
        cfg.robot.leg_action_scale_rad = float(args.leg_action_scale)
    if getattr(args, "high_z_prob", None) is not None:
        cfg.targets.high_overlap_z_prob = float(args.high_z_prob)
    if getattr(args, "base_vel_scale", None) is not None:
        cfg.rewards.base_vel_track_scale = float(args.base_vel_scale)
    if getattr(args, "go2_kp", None) is not None:
        cfg.robot.go2_kp = float(args.go2_kp)
    if getattr(args, "go2_kd", None) is not None:
        cfg.robot.go2_kd = float(args.go2_kd)
    if getattr(args, "restitution", None) is not None:
        cfg.targets.shuttle_restitution = float(args.restitution)
    if getattr(args, "tangential_retention", None) is not None:
        cfg.targets.shuttle_tangential_retention = float(args.tangential_retention)
    if getattr(args, "front_drop_prob", None) is not None:
        cfg.targets.front_drop_zone_prob = float(args.front_drop_prob)
    if getattr(args, "eval_interval", None) is not None:
        cfg.np3o.eval_interval = int(args.eval_interval)
    if getattr(args, "action_delay_prob", None) is not None:
        cfg.domain_rand.action_delay_prob = float(args.action_delay_prob)
    if getattr(args, "loco_pretrain", False):
        cfg.rewards.loco_pretrain_mode = True
        cfg.rewards.ee_pos_scale = 0.0
        cfg.rewards.ee_pos_coarse_scale = 0.0
        cfg.rewards.ee_ori_scale = 0.0
        cfg.rewards.ee_vel_scale = 0.0
        cfg.rewards.deflection_quality_scale = 0.0
        cfg.rewards.pre_swing_ee_scale = 0.0
        # ETH Zurich legged_gym `only_positive_rewards=True` economy: V(suicide)==0, V(stand)==0,
        # zero fear cliff (termination_penalty=0.0), so any forward step has huge positive advantage!
        cfg.rewards.termination_penalty = 0.0
        cfg.rewards.base_height_scale = 0.0  # Replaced by zero-freebie quadratic height penalty in loco_pretrain_mode
        cfg.rewards.face_the_net_scale = 0.0  # Replaced by zero-freebie yaw penalty in loco_pretrain_mode
        cfg.rewards.stand_still_scale = 0.0
        cfg.rewards.return_to_center_scale = 0.0  # Replaced by active recovery velocity tracker in loco_pretrain_mode
        cfg.rewards.base_vel_track_scale = 6.0
        cfg.rewards.base_approach_scale = 6.0
        cfg.rewards.base_approach_anneal_to_zero = False
        cfg.rewards.feet_air_time_scale = 3.0
        cfg.rewards.foot_clearance_scale = 3.0
        cfg.np3o.hit_window_sample_weight = 1.0
        cfg.np3o.init_leg_noise_std = 0.65
        cfg.np3o.init_arm_noise_std = 0.20
        cfg.curriculum.enabled = False
        cfg.curriculum.initial_difficulty = 1.0
    if args.seed is not None:
        cfg.np3o.seed = int(args.seed)
    if args.physics_device is not None:
        cfg.physics_device = str(args.physics_device)
    if args.g07_execution_root is not None:
        cfg.g07_execution_root = str(args.g07_execution_root.resolve())
    if args.quadsmash_code_root is not None:
        cfg.quadsmash_code_root = str(args.quadsmash_code_root.resolve())
    if args.robot_usd is not None:
        cfg.robot_usd_path = str(args.robot_usd).strip()
    if args.shuttle_physics is not None:
        cfg.targets.shuttle_physics_mode = str(args.shuttle_physics)
    if getattr(args, "aero_length", None) is not None:
        al = float(args.aero_length)
        cfg.targets.eth_aero_length_range_m = (al, al)
    if getattr(args, "target_x_min", None) is not None or getattr(args, "target_x_max", None) is not None:
        x0 = float(args.target_x_min) if getattr(args, "target_x_min", None) is not None else float(cfg.targets.target_x_range_m[0])
        x1 = float(args.target_x_max) if getattr(args, "target_x_max", None) is not None else float(cfg.targets.target_x_range_m[1])
        cfg.targets.target_x_range_m = (x0, x1)
    if getattr(args, "target_y_max", None) is not None:
        ym = abs(float(args.target_y_max))
        cfg.targets.target_y_range_m = (-ym, ym)
    if getattr(args, "target_z_max", None) is not None:
        zm = float(args.target_z_max)
        z0 = float(cfg.targets.target_z_range_m[0])
        z_split = round(max(z0 + 0.25, zm - 0.10), 3)
        cfg.targets.target_z_range_m = (z0, zm)
        cfg.targets.core_z_range_m = (z0, z_split)
        cfg.targets.high_overlap_z_range_m = (z_split, zm)
    if getattr(args, "elev_max", None) is not None:
        cfg.targets.normal_elev_deg_range = (max(10.0, float(cfg.targets.normal_elev_deg_range[0])), float(args.elev_max))
    if getattr(args, "home_x", None) is not None:
        cfg.targets.court_home_xy_m = (float(args.home_x), float(cfg.targets.court_home_xy_m[1]))
    if getattr(args, "swing_speed_max", None) is not None:
        cfg.targets.swing_speed_range_mps = (float(cfg.targets.swing_speed_range_mps[0]), float(args.swing_speed_max))
    if getattr(args, "pd_lag_comp", None) is not None:
        cfg.targets.high_drag_pd_lag_comp_mps = float(args.pd_lag_comp)
    if getattr(args, "termination_penalty", None) is not None:
        cfg.rewards.termination_penalty = float(args.termination_penalty)
    if getattr(args, "stance_plant_scale", None) is not None:
        cfg.rewards.stance_plant_scale = float(args.stance_plant_scale)
    if getattr(args, "stance_leg_vel_scale", None) is not None:
        cfg.rewards.stance_leg_vel_scale = float(args.stance_leg_vel_scale)
    if getattr(args, "stance_leg_da_scale", None) is not None:
        cfg.rewards.stance_leg_da_scale = float(args.stance_leg_da_scale)
    if getattr(args, "micro_step_penalty", None) is not None:
        cfg.rewards.micro_step_penalty_scale = float(args.micro_step_penalty)
    if getattr(args, "stance_actor_reg", None) is not None:
        cfg.np3o.stance_actor_reg_weight = float(args.stance_actor_reg)
    if getattr(args, "stance_actor_deadzone", None) is not None:
        cfg.np3o.stance_actor_deadzone = float(args.stance_actor_deadzone)
    if getattr(args, "value_huber_beta", None) is not None:
        cfg.np3o.value_huber_beta = float(args.value_huber_beta)
    if getattr(args, "kl_early_stop", None) is not None:
        cfg.np3o.kl_early_stop = float(args.kl_early_stop)
    if getattr(args, "feet_min_air_s", None) is not None:
        cfg.rewards.feet_min_air_time_s = float(args.feet_min_air_s)
    if getattr(args, "feet_trot_min_dist", None) is not None:
        cfg.rewards.feet_trot_min_dist_m = float(args.feet_trot_min_dist)
    if getattr(args, "feet_trot_min_vel", None) is not None:
        cfg.rewards.feet_trot_min_vel_mps = float(args.feet_trot_min_vel)
    if getattr(args, "action_rate_leg", None) is not None:
        cfg.rewards.action_rate_leg_scale = float(args.action_rate_leg)
    if getattr(args, "smoothness2_scale", None) is not None:
        cfg.rewards.action_smoothness2_scale = float(args.smoothness2_scale)
    if getattr(args, "feet_air_scale", None) is not None:
        cfg.rewards.feet_air_time_scale = float(args.feet_air_scale)
    if getattr(args, "foot_clear_scale", None) is not None:
        cfg.rewards.foot_clearance_scale = float(args.foot_clear_scale)
    if getattr(args, "ema_decay", None) is not None:
        cfg.np3o.ema_decay = float(args.ema_decay)
    if args.piper_real_caps is not None:
        cfg.robot.piper_real_caps = bool(args.piper_real_caps)
    return cfg


def build_fixed_dev_val_panel(cfg: EthNormalHitConfig, count: int, seed: int = 999123) -> dict[str, np.ndarray]:
    """Build a deterministic, fixed held-out court validation panel (zero leakage from training)."""
    rng = np.random.default_rng(int(seed))
    t = cfg.targets
    xs = rng.uniform(t.target_x_range_m[0], t.target_x_range_m[1], size=count)
    ys = rng.uniform(t.target_y_range_m[0], t.target_y_range_m[1], size=count)
    zs = rng.uniform(t.target_z_range_m[0], t.target_z_range_m[1], size=count)
    elev = np.deg2rad(rng.uniform(t.normal_elev_deg_range[0], t.normal_elev_deg_range[1], size=count))
    yaw = np.deg2rad(rng.uniform(t.normal_yaw_deg_range[0], t.normal_yaw_deg_range[1], size=count))
    spd = rng.uniform(t.swing_speed_range_mps[0], t.swing_speed_range_mps[1], size=count)
    n_vec = np.stack((np.cos(elev) * np.cos(yaw), np.cos(elev) * np.sin(yaw), np.sin(elev)), axis=-1)
    v_vec = spd[:, None] * n_vec
    return {
        "pos": np.stack((xs, ys, zs), axis=-1).astype(np.float32),
        "normal": n_vec.astype(np.float32),
        "vel": v_vec.astype(np.float32),
        "t_hit": np.full(count, 1.55, dtype=np.float32),
    }


def _evaluate_dev_val_in_env(env, actor, panel: dict[str, np.ndarray]) -> dict[str, float]:
    """Run deterministic consistent-ballistic held-out DEV_VAL panel inside existing env."""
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

    env.eval_manual_target_override = True
    env.eval_deterministic_mocap = True
    actor.eval()

    try:
        env.reset()
        # Program first k lanes with 100% consistent ballistic trajectories & balanced 4 tactical zones!
        pos_t = torch.from_numpy(panel["pos"][:k]).to(dev)
        tids = (torch.arange(k, device=dev, dtype=torch.long) * 7) % env.traj_pool.pool_size
        v_in = env.traj_pool.v_at_hit[tids]
        gids = torch.tensor([i % 4 for i in range(k)], dtype=torch.long, device=dev)
        mode = tcfg.shuttle_physics_mode
        centers = torch.tensor(
            [get_tactical_zone_center(i, shuttle_physics_mode=mode) for i in range(4)], dtype=torch.float32, device=dev
        )
        aim_xy = centers[gids].clone()
        if mode == "eth_real":
            max_feas_x = torch.where(gids == 3, (pos_t[:, 0] + 3.05).clamp(1.98, 2.65), (pos_t[:, 0] + 3.55).clamp_min(2.75))
            aim_xy[:, 0] = torch.minimum(aim_xy[:, 0], max_feas_x)
        drag_k = (
            1.0 / (0.5 * sum(tcfg.eth_aero_length_range_m))
            if mode == "eth_real"
            else float(tcfg.quadsmash_drag_k_per_m)
        )
        n_cmd, v_cmd = solve_ballistic_return_command(
            pos_t,
            v_in,
            aim_xy,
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

        t_hit = float(panel["t_hit"][0])
        hit_tick = int(round(t_hit / env.step_dt))
        total_ticks = hit_tick + int(round(0.35 / env.step_dt))

        obs = env._get_observations()["policy"]
        pos_err = torch.full((k,), float("nan"), device=dev)
        ori_err = torch.full((k,), float("nan"), device=dev)
        vel_err = torch.full((k,), float("nan"), device=dev)
        defl_err = torch.full((k,), float("nan"), device=dev)
        ee_n_hit = torch.zeros((k, 3), device=dev)
        ee_v_hit = torch.zeros((k, 3), device=dev)
        fallen = torch.zeros(k, dtype=torch.bool, device=dev)
        max_arm_i = torch.zeros(k, device=dev)
        max_sum12 = torch.zeros(k, device=dev)
        max_vxy = torch.zeros(k, device=dev)
        air_sum = torch.zeros(k, device=dev)
        stance_air_sum = torch.zeros(k, device=dev)
        stance_ticks = torch.zeros(k, device=dev)
        micro_steps = torch.zeros(k, device=dev)
        base_rem = torch.full((k,), float("nan"), device=dev)

        with torch.no_grad():
            for step in range(1, total_ticks + 1):
                act = actor.mean_action(obs)
                obs_dict, _rew, term, _trunc, extras = env.step(act)
                obs = obs_dict["policy"]
                diag = extras["diagnostics"]
                fallen |= term[:k]
                max_arm_i = torch.maximum(max_arm_i, diag["arm_current_a"][:k])
                max_sum12 = torch.maximum(max_sum12, diag["sum12_tau_nm"][:k])
                if "base_speed_mps" in diag:
                    max_vxy = torch.maximum(max_vxy, diag["base_speed_mps"][:k])
                if "foot_air_frac" in diag:
                    air_sum += diag["foot_air_frac"][:k]
                if "in_stance_zone" in diag and "stance_foot_air_frac" in diag:
                    stance_air_sum += diag["stance_foot_air_frac"][:k]
                    stance_ticks += diag["in_stance_zone"][:k]
                if "micro_step_count" in diag:
                    micro_steps += diag["micro_step_count"][:k]
                if step == hit_tick:
                    pos_err.copy_(diag["ee_pos_err_m"][:k])
                    ori_err.copy_(diag["ee_ori_err_deg"][:k])
                    vel_err.copy_(diag["ee_vel_err_mps"][:k])
                    defl_err.copy_(diag["deflection_err_mps"][:k])
                    base_rem.copy_(diag["base_dist_to_standoff_m"][:k])
                    if hasattr(env, "ee_normal") and hasattr(env, "ee_vel"):
                        ee_n_hit.copy_(env.ee_normal[:k])
                        ee_v_hit.copy_(env.ee_vel[:k])
                    else:
                        from eth_normal_hit.shuttle_perception import quat_rotate
                        d_r = env.robot.data
                        ee_q = d_r.body_link_quat_w[:k, env.racket_body_id]
                        ee_n_hit.copy_(quat_rotate(ee_q, env.racket_normal_local.expand(k, -1)))
                        ee_v_hit.copy_(d_r.body_link_lin_vel_w[:k, env.racket_body_id])

        # Exact physical RK4 legal return & tactical zone accuracy on DEV_VAL!
        sign_flip = torch.where((ee_n_hit * n_cmd).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
        v_out_exec = compute_outgoing_velocity(
            v_in,
            ee_n_hit * sign_flip,
            ee_v_hit,
            restitution=tcfg.shuttle_restitution,
            tangential_retention=tcfg.shuttle_tangential_retention,
        )
        lxy, _nz, _cl, legal_fl = rollout_shuttle_flight_rk4(
            pos_t,
            v_out_exec,
            drag_k=drag_k,
            net_x_m=tcfg.net_plane_x_m,
            net_top_z_m=tcfg.net_center_top_m,
            dt=0.030 if mode == "eth_real" else 0.035,
            n_steps=100 if mode == "eth_real" else 80,
        )
        contact_ok = (pos_err <= 0.12) & (~fallen)
        legal_ok = contact_ok & legal_fl
        zh_cnt = 0
        lxy_np = lxy.cpu().numpy()
        gids_np = gids.cpu().numpy()
        leg_np = legal_ok.cpu().numpy()
        for i in range(k):
            if leg_np[i] and classify_landing_zone(float(lxy_np[i, 0]), float(lxy_np[i, 1]), shuttle_physics_mode=mode) == int(gids_np[i]):
                zh_cnt += 1

        hit8 = float(((pos_err <= 0.08) & (~fallen)).float().mean().item())
        hit10 = float(((pos_err <= 0.10) & (~fallen)).float().mean().item())
        hit15 = float(((pos_err <= 0.15) & (~fallen)).float().mean().item())
        legal_rate = float(legal_ok.float().mean().item())
        zone_rate = float(zh_cnt / max(1, int(legal_ok.sum().item()))) if bool(legal_ok.any()) else 0.0
        stance_air_pct = float((stance_air_sum.sum() / stance_ticks.sum().clamp_min(1.0)).item() * 100.0)
        return {
            "n_val": k,
            "hit_8cm": round(hit8, 4),
            "hit_10cm": round(hit10, 4),
            "hit_15cm": round(hit15, 4),
            "legal_return": round(legal_rate, 4),
            "zone_given_legal": round(zone_rate, 4),
            "pos_err_cm": round(float(pos_err.nanmean().item() * 100.0), 2),
            "ori_err_deg": round(float(ori_err.nanmean().item()), 2),
            "vel_err_mps": round(float(vel_err.nanmean().item()), 3),
            "defl_err_mps": round(float(defl_err.nanmean().item()), 3),
            "fall_rate": round(float(fallen.float().mean().item()), 4),
            "max_arm_i_a": round(float(max_arm_i.max().item()), 2),
            "max_sum12_nm": round(float(max_sum12.max().item()), 1),
            "vxy_max_mps": round(float(max_vxy.mean().item()), 2),
            "foot_air_pct": round(float((air_sum / max(1, total_ticks)).mean().item() * 100.0), 1),
            "stance_foot_air_pct": round(stance_air_pct, 1),
            "micro_steps_per_ep": round(float(micro_steps.mean().item()), 2),
            "base_rem_cm": round(float(base_rem.nanmean().item() * 100.0), 1),
        }
    finally:
        env.eval_manual_target_override = old_manual
        env.eval_deterministic_mocap = old_det


def main() -> None:
    parser = build_arg_parser()
    if "--dry-run-config" in sys.argv:
        args, _unknown = parser.parse_known_args()
        cfg = resolve_config(args)
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=True)
        cfg_path = args.output / "resolved_config.json"
        cfg.to_json(cfg_path)
        resolved_usd = resolve_robot_usd_path(cfg)
        print(f"[DRY-RUN CONFIG] Wrote resolved configuration ({cfg.preset_name}) to {cfg_path}")
        print(
            f"  robot_usd={resolved_usd}\n"
            f"  envs={cfg.np3o.num_envs} iters={cfg.np3o.iterations} steps/iter={cfg.np3o.steps_per_iter} "
            f"dt={cfg.robot.control_dt_s}s/{cfg.robot.physics_dt_s}s ep_len={cfg.episode_length_s:.2f}s "
            f"np3o={cfg.constraints.use_np3o} wm={cfg.world_model.enabled} "
            f"decoupled_heads={cfg.np3o.decoupled_leg_arm_heads} ln={cfg.np3o.use_layer_norm} "
            f"tanh_bound={cfg.robot.use_tanh_action_bound} drag={cfg.targets.shuttle_physics_mode} "
            f"z_range={cfg.targets.target_z_range_m}"
        )
        return

    # Pure-CUDA MJX backend (no Omniverse / Isaac Sim AppLauncher needed — runs natively on Colab!)
    if "--backend" in sys.argv and "mjx" in sys.argv:
        args, _unknown = parser.parse_known_args()
        if args.backend == "mjx":
            cfg = resolve_config(args)
            args.output = args.output.resolve()
            args.output.mkdir(parents=True, exist_ok=True)
            cfg.to_json(args.output / "resolved_config.json")
            stop_flag = {"signal": None}

            def _on_sig_mjx(sig, _frame):
                stop_flag["signal"] = signal.Signals(sig).name

            signal.signal(signal.SIGINT, _on_sig_mjx)
            signal.signal(signal.SIGTERM, _on_sig_mjx)
            _run_training(cfg, args, stop_flag)
            return

    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    cfg = resolve_config(args)

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg.to_json(args.output / "resolved_config.json")

    app = AppLauncher(args).app
    stop_flag = {"signal": None}

    def _on_signal(sig, _frame):
        stop_flag["signal"] = signal.Signals(sig).name

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        _run_training(cfg, args, stop_flag)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        if os.environ.get("QUADSMASH_SKIP_KIT_CLOSE") != "1":
            app.close()
        os._exit(0)


def _run_training(cfg: EthNormalHitConfig, args: argparse.Namespace, stop_flag: dict) -> None:
    import torch

    from eth_normal_hit.models import (
        ACT_DIM,
        ACTOR_OBS_DIM,
        CRITIC_OBS_DIM,
        NUM_COSTS,
        AsymmetricEthAgent,
    )
    from eth_normal_hit.np3o import NP3OWorldModelTrainer, RolloutStorage

    torch.manual_seed(cfg.np3o.seed)
    np.random.seed(cfg.np3o.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.np3o.seed)

    if getattr(args, "backend", "isaaclab") == "mjx":
        from eth_normal_hit.mjx_normal_hit_env import create_mjx_normal_hit_env

        env = create_mjx_normal_hit_env(cfg, xml_path=getattr(args, "mjcf_path", None))
    else:
        from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env

        env = create_eth_normal_hit_env(cfg)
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

    start_iter = 0
    if args.resume is not None:
        fresh_opt = bool(args.init_weights_only or getattr(args, "init_actor_only", False))
        ckpt = trainer.load_checkpoint(
            args.resume,
            load_optimizer=not fresh_opt,
            restore_rng=not fresh_opt,
            actor_only=bool(getattr(args, "init_actor_only", False)),
            reset_leg_std=getattr(args, "reset_leg_std", None),
            reset_arm_std=getattr(args, "reset_arm_std", None),
            cap_obs_norm_count=getattr(args, "cap_obs_norm_count", None),
        )
        old_arm_scale = float(
            ckpt.get("config", {}).get("robot", {}).get("arm_action_scale_rad", cfg.robot.arm_action_scale_rad)
        )
        new_arm_scale = float(cfg.robot.arm_action_scale_rad)
        if fresh_opt and old_arm_scale > 1e-4 and abs(old_arm_scale - new_arm_scale) > 1e-4:
            ratio = old_arm_scale / new_arm_scale
            with torch.no_grad():
                for act_mod in (agent.actor, trainer.ema_actor):
                    if act_mod.decoupled_leg_arm_heads and act_mod.arm_head is not None:
                        act_mod.arm_head[-1].weight.mul_(ratio)
                        act_mod.arm_head[-1].bias.mul_(ratio)
                    elif act_mod.mean_head is not None:
                        act_mod.mean_head.weight[12:].mul_(ratio)
                        act_mod.mean_head.bias[12:].mul_(ratio)
                    act_mod.obs_norm.mean[61:67].mul_(ratio)
                    act_mod.obs_norm.var[61:67].mul_(ratio * ratio)
                    if act_mod.log_std is not None and getattr(args, "reset_arm_std", None) is None:
                        act_mod.log_std[12:].add_(math.log(ratio))
                for crit_mod in (agent.critic, agent.cost_critics):
                    crit_mod.obs_norm.mean[61:67].mul_(ratio)
                    crit_mod.obs_norm.var[61:67].mul_(ratio * ratio)
            print(
                f"[RESUME] Rescaled arm_head & prev_act_arm obs_norm by ratio={ratio:.4f} "
                f"({old_arm_scale:.3f} -> {new_arm_scale:.3f})",
                flush=True,
            )
        if fresh_opt and getattr(args, "unsaturate_leg_head", None) is not None:
            uf = float(args.unsaturate_leg_head)
            with torch.no_grad():
                for act_mod in (agent.actor, trainer.ema_actor):
                    if act_mod.decoupled_leg_arm_heads and act_mod.leg_head is not None:
                        act_mod.leg_head[-1].weight.mul_(uf)
                        act_mod.leg_head[-1].bias.mul_(uf)
                    elif act_mod.mean_head is not None:
                        act_mod.mean_head.weight[:12].mul_(uf)
                        act_mod.mean_head.bias[:12].mul_(uf)
            print(f"[RESUME] Unsaturated leg_head[-1] by factor={uf:.4f} to break tanh CPG limit cycle", flush=True)
        if not fresh_opt:
            start_iter = trainer.iteration
            if ckpt.get("curriculum_state"):
                env.curriculum.load_state_dict(ckpt["curriculum_state"])
        print(
            f"[ETH MOCAP] Loaded {args.resume} (start_iter={start_iter}, diff={env.curriculum.difficulty:.2f}, "
            f"actor_only={bool(getattr(args, 'init_actor_only', False))})",
            flush=True,
        )

    storage = RolloutStorage(
        steps_per_iter=cfg.np3o.steps_per_iter,
        num_envs=env.num_envs,
        actor_obs_dim=ACTOR_OBS_DIM,
        critic_obs_dim=CRITIC_OBS_DIM,
        act_dim=ACT_DIM,
        num_costs=NUM_COSTS,
        device=device,
    )
    dev_val_panel = build_fixed_dev_val_panel(cfg, count=cfg.np3o.dev_val_trials, seed=cfg.np3o.seed + 7777)

    if args.resume is not None and cfg.np3o.eval_interval > 0:
        v0 = _evaluate_dev_val_in_env(env, agent.actor, dev_val_panel)
        print(
            f"  [DEV_VAL it=   0] init(leg={v0.get('legal_return',0)*100:5.1f}% <8={v0.get('hit_8cm',0)*100:4.1f}%) | "
            f"zone|leg={v0.get('zone_given_legal',0)*100:4.1f}% pos={v0['pos_err_cm']:4.1f}cm "
            f"ori={v0['ori_err_deg']:4.1f}deg vel={v0['vel_err_mps']:4.2f}m/s "
            f"stAir={v0.get('stance_foot_air_pct',0.0):4.1f}% uStep={v0.get('micro_steps_per_ep',0.0):4.2f} "
            f"s12={v0['max_sum12_nm']:5.1f}Nm fall={v0['fall_rate']*100:4.1f}%",
            flush=True,
        )

    obs_dict, _ = env.reset()
    actor_obs = obs_dict["policy"]
    critic_obs = obs_dict["critic"]

    t0 = time.perf_counter()
    best_val_score = -1e9
    metrics_jsonl = args.output / "training_metrics.jsonl"
    history: list[dict] = []

    print(
        f"[ETH MOCAP] Starting preset={cfg.preset_name} | envs={env.num_envs} T={cfg.np3o.steps_per_iter} "
        f"iters={start_iter}->{cfg.np3o.iterations} | np3o={cfg.constraints.use_np3o} | wm={cfg.world_model.enabled} "
        f"| ln={cfg.np3o.use_layer_norm} | decoupled_heads={cfg.np3o.decoupled_leg_arm_heads} "
        f"| tanh={cfg.robot.use_tanh_action_bound} | hit_w={cfg.np3o.hit_window_sample_weight}x",
        flush=True,
    )

    for it in range(start_iter + 1, cfg.np3o.iterations + 1):
        if stop_flag["signal"] is not None:
            print(f"[ETH MOCAP] Caught {stop_flag['signal']}, saving interrupt checkpoint...", flush=True)
            trainer.save_checkpoint(
                args.output / "interrupt_latest.pt",
                default_q18=default_q18_np,
                curriculum_state=env.curriculum.state_dict(),
                metrics=history[-1] if history else {},
                export_numpy_path=args.output / "policy_numpy_latest.npz",
            )
            break

        t_iter = time.perf_counter()
        storage.clear()
        agent.eval()

        hit_pos_errs: list[torch.Tensor] = []
        hit_ori_errs: list[torch.Tensor] = []
        hit_vel_errs: list[torch.Tensor] = []
        hit_defl_errs: list[torch.Tensor] = []
        hit_base_rems: list[torch.Tensor] = []
        arm_i_max = 0.0
        sum12_max = 0.0
        term_sum = 0.0
        vxy_sum = 0.0
        air_sum = 0.0

        with torch.no_grad():
            for _step in range(cfg.np3o.steps_per_iter):
                agent.update_normalizers(actor_obs, critic_obs)
                act, logp, mu, std, val, cost_val = agent.act_and_evaluate(actor_obs, critic_obs)

                next_obs_dict, rew, terminated, truncated, extras = env.step(act)
                next_actor_obs = next_obs_dict["policy"]
                next_critic_obs = next_obs_dict["critic"]
                costs = extras["costs"]
                diag = extras["diagnostics"]

                # Hit-window sample upweighting (exact step5 design: focus gradient on strike window!)
                t_rem = actor_obs[:, 102]
                t_val = actor_obs[:, 103] > 0.5
                in_hit_win = t_val & (t_rem >= -cfg.np3o.hit_window_post_s) & (t_rem <= cfg.np3o.hit_window_pre_s)
                sample_w = torch.where(
                    in_hit_win,
                    torch.full_like(rew, float(cfg.np3o.hit_window_sample_weight)),
                    torch.ones_like(rew),
                )

                boot_val = None
                boot_cost_val = None
                boot_mask = truncated & (~terminated)
                if bool(boot_mask.any()) and "final_critic_observation" in extras:
                    fc = extras["final_critic_observation"]
                    boot_val = agent.critic(fc)
                    boot_cost_val = agent.cost_critics(fc)

                storage.add(
                    actor_obs=actor_obs,
                    next_actor_obs=next_actor_obs,
                    critic_obs=critic_obs,
                    actions=act,
                    logp=logp,
                    old_mean=mu,
                    old_std=std,
                    rewards=rew,
                    costs=costs,
                    values=val,
                    cost_values=cost_val,
                    terminated=terminated,
                    truncated=truncated,
                    sample_weight=sample_w,
                    wm_aux=diag["wm_aux"],
                    timeout_bootstrap_val=boot_val,
                    timeout_bootstrap_cost_val=boot_cost_val,
                    gamma=cfg.np3o.gamma,
                    cost_gamma=cfg.np3o.cost_gamma,
                )

                hmask = diag["hit_mask"]
                if bool(hmask.any()):
                    hit_pos_errs.append(diag["ee_pos_err_m"][hmask].detach().cpu())
                    hit_ori_errs.append(diag["ee_ori_err_deg"][hmask].detach().cpu())
                    hit_vel_errs.append(diag["ee_vel_err_mps"][hmask].detach().cpu())
                    hit_defl_errs.append(diag["deflection_err_mps"][hmask].detach().cpu())
                    hit_base_rems.append(diag["base_dist_to_standoff_m"][hmask].detach().cpu())
                arm_i_max = max(arm_i_max, float(diag["arm_current_a"].max().item()))
                sum12_max = max(sum12_max, float(diag["sum12_tau_nm"].max().item()))
                term_sum += float(terminated.float().mean().item())
                if "base_speed_mps" in diag:
                    vxy_sum += float(diag["base_speed_mps"].mean().item())
                if "foot_air_frac" in diag:
                    air_sum += float(diag["foot_air_frac"].mean().item())

                actor_obs = next_actor_obs
                critic_obs = next_critic_obs

            last_val = agent.critic(critic_obs)
            last_cost_val = agent.cost_critics(critic_obs)
            storage.compute_gae(
                last_val,
                last_cost_val,
                gamma=cfg.np3o.gamma,
                gae_lambda=cfg.np3o.gae_lambda,
                cost_gamma=cfg.np3o.cost_gamma,
                cost_gae_lambda=cfg.np3o.cost_gae_lambda,
            )

        critic_warmup_n = int(getattr(args, "critic_warmup_iters", 0))
        upd = trainer.update(storage, critic_only=(it - start_iter) <= critic_warmup_n)
        iter_s = max(1e-4, time.perf_counter() - t_iter)
        fps = (env.num_envs * cfg.np3o.steps_per_iter) / iter_s
        mean_step_rew = float(storage.raw_rewards.mean().item())
        mean_term = term_sum / max(1, cfg.np3o.steps_per_iter)
        mean_vxy = vxy_sum / max(1, cfg.np3o.steps_per_iter)
        mean_air_pct = (air_sum / max(1, cfg.np3o.steps_per_iter)) * 100.0

        if hit_pos_errs:
            p_err = torch.cat(hit_pos_errs)
            o_err = torch.cat(hit_ori_errs)
            v_err = torch.cat(hit_vel_errs)
            d_err = torch.cat(hit_defl_errs)
            b_rem = torch.cat(hit_base_rems)
            n_hits = int(p_err.numel())
            hit_10cm = float((p_err <= 0.10).float().mean().item())
            pos_cm = float(p_err.mean().item() * 100.0)
            ori_deg = float(o_err.mean().item())
            vel_mps = float(v_err.mean().item())
            defl_mps = float(d_err.mean().item())
            brem_cm = float(b_rem.mean().item() * 100.0)
        else:
            n_hits = 0
            hit_10cm = 0.0
            pos_cm = ori_deg = vel_mps = defl_mps = brem_cm = float("nan")

        row = {
            "iter": it,
            "wall_s": round(time.perf_counter() - t0, 1),
            "fps": round(fps, 0),
            "mean_step_rew": round(mean_step_rew, 5),
            "n_hits": n_hits,
            "hit_10cm": round(hit_10cm, 4),
            "ee_pos_err_cm": None if not np.isfinite(pos_cm) else round(pos_cm, 2),
            "ee_ori_err_deg": None if not np.isfinite(ori_deg) else round(ori_deg, 2),
            "ee_vel_err_mps": None if not np.isfinite(vel_mps) else round(vel_mps, 3),
            "deflection_err_mps": None if not np.isfinite(defl_mps) else round(defl_mps, 3),
            "base_rem_cm": None if not np.isfinite(brem_cm) else round(brem_cm, 1),
            "base_vxy_mps": round(mean_vxy, 3),
            "foot_air_pct": round(mean_air_pct, 1),
            "arm_i_max_a": round(arm_i_max, 2),
            "sum12_max_nm": round(sum12_max, 1),
            "term_rate": round(mean_term, 5),
            "difficulty": round(env.curriculum.difficulty, 3),
            **{k: round(float(v), 6) for k, v in upd.items()},
        }
        history.append(row)
        with metrics_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

        if it == 1 or it % cfg.np3o.log_interval == 0 or it == cfg.np3o.iterations:
            print(
                f"[iter {it:4d}/{cfg.np3o.iterations}] ({row['wall_s']:6.1f}s, {fps:6.0f} sps) "
                f"rew={mean_step_rew:+7.4f} hits={n_hits:3d} <10cm={hit_10cm*100:5.1f}% "
                f"pos={pos_cm:5.1f}cm ori={ori_deg:4.1f}deg vel={vel_mps:4.2f}m/s "
                f"vxy={mean_vxy:4.2f}m/s air={mean_air_pct:4.1f}% brem={brem_cm:4.1f}cm "
                f"sum12={sum12_max:5.1f}Nm term={mean_term*100:4.2f}% "
                f"diff={env.curriculum.difficulty:.2f} wmL={upd['wm_loss']:.3f}({int(upd['wm_grad_active'])}) "
                f"kl={upd['kl']:.4f} lr={upd['lr']:.1e}",
                flush=True,
            )

        # Periodic Held-Out Deterministic DEV_VAL (compares Live vs EMA Actor, selects best.pt!)
        if cfg.np3o.eval_interval > 0 and (it % cfg.np3o.eval_interval == 0 or it == cfg.np3o.iterations):
            v_live = _evaluate_dev_val_in_env(env, agent.actor, dev_val_panel)
            v_ema = _evaluate_dev_val_in_env(env, trainer.ema_actor, dev_val_panel)

            def _val_score(v: dict[str, float]) -> float:
                if cfg.rewards.loco_pretrain_mode:
                    return -0.05 * v["base_rem_cm"] + 0.8 * v["vxy_max_mps"] - 8.0 * v["fall_rate"]
                anti_shuf = (
                    -0.015 * v.get("stance_foot_air_pct", 0.0) - 0.04 * v.get("micro_steps_per_ep", 0.0)
                    if float(getattr(cfg.rewards, "stance_plant_scale", 0.0)) > 0.0
                    else 0.0
                )
                return (
                    5.0 * v.get("legal_return", 0.0)
                    + 2.0 * v.get("zone_given_legal", 0.0)
                    + 2.0 * v.get("hit_8cm", v["hit_10cm"])
                    + 1.0 * v["hit_10cm"]
                    - 0.015 * v["ori_err_deg"]
                    - 0.10 * v["vel_err_mps"]
                    - 8.0 * v["fall_rate"]
                    + anti_shuf
                )

            s_live, s_ema = _val_score(v_live), _val_score(v_ema)
            use_ema = s_ema >= s_live
            win_v = v_ema if use_ema else v_live
            win_s = max(s_live, s_ema)
            is_best = win_s > best_val_score
            if is_best:
                best_val_score = win_s
                trainer.save_checkpoint(
                    args.output / "best.pt",
                    default_q18=default_q18_np,
                    curriculum_state=env.curriculum.state_dict(),
                    metrics={"iter": it, "dev_val": win_v, "source": "ema" if use_ema else "live"},
                    use_ema_for_primary=use_ema,
                    export_numpy_path=args.output / "policy_numpy_best.npz",
                )
            print(
                f"  [DEV_VAL it={it:4d}] live(leg={v_live.get('legal_return',0)*100:5.1f}% <8={v_live.get('hit_8cm',0)*100:4.1f}%) | "
                f"ema(leg={v_ema.get('legal_return',0)*100:5.1f}% <8={v_ema.get('hit_8cm',0)*100:4.1f}%) | "
                f"zone|leg={win_v.get('zone_given_legal',0)*100:4.1f}% pos={win_v['pos_err_cm']:4.1f}cm "
                f"ori={win_v['ori_err_deg']:4.1f}deg vel={win_v['vel_err_mps']:4.2f}m/s "
                f"stAir={win_v.get('stance_foot_air_pct',0.0):4.1f}% uStep={win_v.get('micro_steps_per_ep',0.0):4.2f} "
                f"s12={win_v['max_sum12_nm']:5.1f}Nm fall={win_v['fall_rate']*100:4.1f}% "
                f"{'*BEST(' + ('EMA' if use_ema else 'LIVE') + ')*' if is_best else ''}",
                flush=True,
            )
            # Reset env cleanly back into training distribution after DEV_VAL
            obs_dict, _ = env.reset()
            actor_obs = obs_dict["policy"]
            critic_obs = obs_dict["critic"]

        if it % cfg.np3o.save_interval == 0 or it == cfg.np3o.iterations:
            trainer.save_checkpoint(
                args.output / "latest.pt",
                default_q18=default_q18_np,
                curriculum_state=env.curriculum.state_dict(),
                metrics=row,
                use_ema_for_primary=False,
                export_numpy_path=args.output / "policy_numpy_latest.npz",
            )
            trainer.save_checkpoint(
                args.output / f"iter_{it:05d}.pt",
                default_q18=default_q18_np,
                curriculum_state=env.curriculum.state_dict(),
                metrics=row,
            )

    summary = {
        "preset": cfg.preset_name,
        "total_iterations": trainer.iteration,
        "total_wall_s": round(time.perf_counter() - t0, 1),
        "final_difficulty": round(env.curriculum.difficulty, 3),
        "best_dev_val_score": None if best_val_score <= -1e8 else round(best_val_score, 4),
        "latest_checkpoint": str((args.output / "latest.pt").resolve()),
        "best_checkpoint": str((args.output / "best.pt").resolve()) if (args.output / "best.pt").exists() else None,
        "numpy_export": str((args.output / "policy_numpy_best.npz").resolve())
        if (args.output / "policy_numpy_best.npz").exists()
        else str((args.output / "policy_numpy_latest.npz").resolve()),
        "last_metrics": history[-1] if history else {},
    }
    (args.output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[ETH MOCAP DONE] Saved training artifacts to {args.output}", flush=True)


if __name__ == "__main__":
    main()
