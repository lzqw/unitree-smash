#!/usr/bin/env python3
"""3-Mode Evaluation Suite for Mocap-Driven ETH Normal Badminton Hitting Policy.

Modes:
  - `--mode court_grid`:
      7x7 full-court Mocap interception sweep (ETH Fig. 3A-B: EE pos err < 0.10 m heatmap,
      orientation/velocity/deflection error, normalized mechanical power, PiPER current & Go2 BMS sum|tau|).
  - `--mode gait_sweep`:
      Distance & time-urgency gait adaptation sweep (ETH Fig. 5: distances 0.0..2.0 m at 1.6 s
      and 1.5 m at durations 1.6, 1.2, 0.8, 0.4 s).
  - `--mode physx16khz`:
      Locked 16 kHz (`dt = 6.25e-5 s`) `FullRacketEnvV4` real-shuttlecock + suspended 1.524 m
      regulation net + `RallyRulesV4` physical contact evaluation driven by real-time mocap RK4 planning!
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import traceback

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

from eth_normal_hit.config import EthNormalHitConfig, resolve_robot_usd_path


def build_eval_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="Trained `.pt` checkpoint path")
    p.add_argument("--use-ema", action="store_true", help="Force loading `ema_actor_state_dict` from checkpoint")
    p.add_argument(
        "--mode",
        default="court_grid",
        choices=("court_grid", "gait_sweep", "physx16khz"),
        help="Evaluation benchmark mode",
    )
    p.add_argument("--output", type=Path, required=True, help="Output directory for JSON report")
    p.add_argument("--trials-per-cell", type=int, default=8, help="Trials per grid cell (`court_grid`)")
    p.add_argument("--num-serves", type=int, default=64, help="Physical shuttle serves (`physx16khz`)")
    p.add_argument("--target-z", type=float, default=1.05, help="Nominal interception height z (m)")
    p.add_argument("--target-speed", type=float, default=3.80, help="Nominal swing velocity command (m/s)")
    p.add_argument(
        "--robot-usd",
        type=str,
        default=None,
        help="Optional robot USD/USDC override (defaults to checkpoint's robot_usd_path; accepts 'legacy_v4_r3')",
    )
    p.add_argument("--physics-device", default="cuda:0")
    p.add_argument("--seed", type=int, default=202699)
    return p


def load_actor_from_checkpoint(ckpt_path: Path, device: str, *, use_ema: bool = False):
    import torch
    from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, EthBadmintonActor

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = EthNormalHitConfig.from_dict(ckpt["config"])
    actor = EthBadmintonActor(
        obs_dim=int(ckpt.get("actor_obs_dim", ACTOR_OBS_DIM)),
        act_dim=int(ckpt.get("act_dim", ACT_DIM)),
        hidden_dims=cfg.np3o.actor_hidden_dims,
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
    sd_key = "ema_actor_state_dict" if (use_ema and ckpt.get("ema_actor_state_dict") is not None) else "actor_state_dict"
    actor.load_state_dict(ckpt[sd_key], strict=True)
    actor.eval()
    return actor, cfg, ckpt


def _run_court_grid_eval(args, actor, cfg: EthNormalHitConfig) -> dict:
    import torch
    from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env

    xs = np.linspace(-2.0, 0.9, 7)
    ys = np.linspace(-1.8, 1.8, 7)
    cells = [(float(x), float(y)) for x in xs for y in ys]
    trials = int(args.trials_per_cell)
    total_envs = len(cells) * trials

    eval_cfg = EthNormalHitConfig.from_dict(cfg.to_dict())
    eval_cfg.np3o.num_envs = total_envs
    eval_cfg.np3o.seed = int(args.seed)
    eval_cfg.physics_device = args.physics_device
    eval_cfg.domain_rand.enabled = False
    eval_cfg.obs_noise.enabled = False
    eval_cfg.mocap.add_mocap_noise = False
    eval_cfg.curriculum.enabled = False
    eval_cfg.curriculum.initial_difficulty = 1.0
    eval_cfg.targets.num_targets_per_episode = 1
    eval_cfg.targets.standing_env_ratio = 0.0

    env = create_eth_normal_hit_env(eval_cfg)
    env.eval_manual_target_override = True
    env.eval_deterministic_mocap = True
    dev = env.device
    env.reset()

    t_hit = 1.60
    elev = math.radians(30.0)
    n_cmd = torch.tensor([math.cos(elev), 0.0, math.sin(elev)], device=dev, dtype=torch.float32)
    v_cmd = float(args.target_speed) * n_cmd
    cell_coords = torch.tensor(
        [[cx, cy, float(args.target_z)] for (cx, cy) in cells for _ in range(trials)],
        device=dev,
        dtype=torch.float32,
    )
    env.scheduler.target_pos[:, 0] = cell_coords
    env.scheduler.target_times[:, 0] = t_hit
    env.scheduler.target_normal[:, 0] = n_cmd.unsqueeze(0)
    env.scheduler.target_vel[:, 0] = v_cmd.unsqueeze(0)
    env.scheduler.target_active[:, 0] = True
    env.scheduler.forecast_lock_delay[:, 0] = 0.08
    env.scheduler.slot_idx.zero_()
    env.scheduler.hit_fired.zero_()

    n_steps = int(round((t_hit + 0.40) / eval_cfg.robot.control_dt_s))
    hit_tick = int(round(t_hit / eval_cfg.robot.control_dt_s))

    obs = env._get_observations()["policy"]
    pos_err_at_hit = torch.full((total_envs,), float("nan"), device=dev)
    ori_err_at_hit = torch.full((total_envs,), float("nan"), device=dev)
    vel_err_at_hit = torch.full((total_envs,), float("nan"), device=dev)
    defl_err_at_hit = torch.full((total_envs,), float("nan"), device=dev)
    mech_power_accum = torch.zeros(total_envs, device=dev)
    max_arm_i = torch.zeros(total_envs, device=dev)
    max_sum12 = torch.zeros(total_envs, device=dev)
    fallen = torch.zeros(total_envs, dtype=torch.bool, device=dev)

    with torch.inference_mode():
        for step in range(1, n_steps + 1):
            act = actor.mean_action(obs)
            obs_dict, _rew, term, _trunc, extras = env.step(act)
            obs = obs_dict["policy"]
            diag = extras["diagnostics"]
            fallen |= term
            tau = env.robot.data.applied_torque[:, env.joint_ids]
            qd = env.robot.data.joint_vel[:, env.joint_ids]
            mech_power_accum += (tau * qd).clamp_min(0.0).sum(dim=-1) * eval_cfg.robot.control_dt_s
            max_arm_i = torch.maximum(max_arm_i, diag["arm_current_a"])
            max_sum12 = torch.maximum(max_sum12, diag["sum12_tau_nm"])

            if step == hit_tick:
                pos_err_at_hit.copy_(diag["ee_pos_err_m"])
                ori_err_at_hit.copy_(diag["ee_ori_err_deg"])
                vel_err_at_hit.copy_(diag["ee_vel_err_mps"])
                defl_err_at_hit.copy_(diag["deflection_err_mps"])

    home = np.array(eval_cfg.targets.court_home_xy_m, dtype=np.float64)
    pos_np = pos_err_at_hit.cpu().numpy()
    ori_np = ori_err_at_hit.cpu().numpy()
    vel_np = vel_err_at_hit.cpu().numpy()
    defl_np = defl_err_at_hit.cpu().numpy()
    fall_np = fallen.cpu().numpy()
    mpow_np = mech_power_accum.cpu().numpy()
    armi_np = max_arm_i.cpu().numpy()
    sum12_np = max_sum12.cpu().numpy()

    grid_rows = []
    for ci, (cx, cy) in enumerate(cells):
        s, e = ci * trials, (ci + 1) * trials
        dist_m = float(math.hypot(cx - home[0], cy - home[1]))
        ok10 = (pos_np[s:e] < 0.10) & (~fall_np[s:e])
        grid_rows.append(
            {
                "x_m": round(cx, 3),
                "y_m": round(cy, 3),
                "dist_from_home_m": round(dist_m, 3),
                "hit_10cm_rate": round(float(ok10.mean()), 4),
                "mean_ee_pos_err_cm": round(float(np.nanmean(pos_np[s:e]) * 100.0), 2),
                "mean_ee_ori_err_deg": round(float(np.nanmean(ori_np[s:e])), 2),
                "mean_ee_vel_err_mps": round(float(np.nanmean(vel_np[s:e])), 3),
                "mean_deflection_err_mps": round(float(np.nanmean(defl_np[s:e])), 3),
                "norm_mech_energy_j_per_m": None if dist_m < 0.15 else round(float(np.mean(mpow_np[s:e]) / dist_m), 2),
                "max_arm_current_a": round(float(np.max(armi_np[s:e])), 2),
                "max_sum12_tau_nm": round(float(np.max(sum12_np[s:e])), 1),
                "fall_rate": round(float(fall_np[s:e].mean()), 4),
            }
        )

    return {
        "mode": "court_grid",
        "checkpoint": str(args.checkpoint.resolve()),
        "robot_usd": str(env.robot_usd_path),
        "total_trials": total_envs,
        "overall_hit_10cm_rate": round(float(((pos_np < 0.10) & (~fall_np)).mean()), 4),
        "overall_mean_ee_pos_err_cm": round(float(np.nanmean(pos_np) * 100.0), 2),
        "overall_mean_ee_ori_err_deg": round(float(np.nanmean(ori_np)), 2),
        "overall_mean_ee_vel_err_mps": round(float(np.nanmean(vel_np)), 3),
        "overall_mean_deflection_err_mps": round(float(np.nanmean(defl_np)), 3),
        "overall_fall_rate": round(float(fall_np.mean()), 4),
        "overall_max_arm_current_a": round(float(np.max(armi_np)), 2),
        "overall_max_sum12_tau_nm": round(float(np.max(sum12_np)), 1),
        "grid": grid_rows,
    }


def _run_gait_sweep_eval(args, actor, cfg: EthNormalHitConfig) -> dict:
    import torch
    from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env

    scenarios = [
        ("dist_0.0m_1.6s", 0.0, 1.6),
        ("dist_0.5m_1.6s", 0.5, 1.6),
        ("dist_1.0m_1.6s", 1.0, 1.6),
        ("dist_1.5m_1.6s", 1.5, 1.6),
        ("dist_2.0m_1.6s", 2.0, 1.6),
        ("time_1.5m_1.2s", 1.5, 1.2),
        ("time_1.5m_0.8s", 1.5, 0.8),
        ("time_1.5m_0.4s", 1.5, 0.4),
    ]
    n = len(scenarios)
    eval_cfg = EthNormalHitConfig.from_dict(cfg.to_dict())
    eval_cfg.np3o.num_envs = n
    eval_cfg.physics_device = args.physics_device
    eval_cfg.domain_rand.enabled = False
    eval_cfg.obs_noise.enabled = False
    eval_cfg.mocap.add_mocap_noise = False
    eval_cfg.targets.num_targets_per_episode = 1
    eval_cfg.targets.standing_env_ratio = 0.0

    env = create_eth_normal_hit_env(eval_cfg)
    env.eval_manual_target_override = True
    env.eval_deterministic_mocap = True
    dev = env.device
    env.reset()

    hx, hy = eval_cfg.targets.court_home_xy_m
    elev = math.radians(30.0)
    n_cmd = torch.tensor([math.cos(elev), 0.0, math.sin(elev)], device=dev, dtype=torch.float32)
    v_cmd = float(args.target_speed) * n_cmd
    for i, (_name, dy, dur) in enumerate(scenarios):
        env.scheduler.target_pos[i, 0] = torch.tensor([hx + 0.35, hy + dy, float(args.target_z)], device=dev)
        env.scheduler.target_times[i, 0] = float(dur)
        env.scheduler.target_normal[i, 0] = n_cmd
        env.scheduler.target_vel[i, 0] = v_cmd
        env.scheduler.target_active[i, 0] = True
        env.scheduler.forecast_lock_delay[i, 0] = 0.0

    max_steps = int(round(2.6 / eval_cfg.robot.control_dt_s))
    obs = env._get_observations()["policy"]
    contacts_hist, base_y_hist, ee_y_hist = [], [], []
    hit_errs = [float("nan")] * n

    with torch.inference_mode():
        for step in range(1, max_steps + 1):
            act = actor.mean_action(obs)
            obs_dict, _r, _t, _tr, extras = env.step(act)
            obs = obs_dict["policy"]
            contacts_hist.append(env.observed_foot_contact.cpu().numpy().astype(int).tolist())
            base_y_hist.append((env.robot.data.root_pos_w - env.scene.env_origins)[:, 1].cpu().numpy().tolist())
            ee_y_hist.append(
                (env.robot.data.body_link_pos_w[:, env.racket_body_id] - env.scene.env_origins)[:, 1].cpu().numpy().tolist()
            )
            t_now = step * eval_cfg.robot.control_dt_s
            for i, (_name, _dy, dur) in enumerate(scenarios):
                if abs(t_now - dur) < 0.5 * eval_cfg.robot.control_dt_s:
                    hit_errs[i] = float(extras["diagnostics"]["ee_pos_err_m"][i].item())

    out_scenarios = []
    for i, (name, dy, dur) in enumerate(scenarios):
        c_seq = np.array([row[i] for row in contacts_hist])
        out_scenarios.append(
            {
                "name": name,
                "lateral_dist_m": dy,
                "duration_s": dur,
                "ee_pos_err_cm": round(hit_errs[i] * 100.0, 2),
                "duty_factor_fl_fr_rl_rr": [round(float(x), 3) for x in c_seq.mean(axis=0)],
                "max_base_y_m": round(float(max(row[i] for row in base_y_hist)), 3),
                "max_ee_y_m": round(float(max(row[i] for row in ee_y_hist)), 3),
            }
        )
    return {
        "mode": "gait_sweep",
        "checkpoint": str(args.checkpoint.resolve()),
        "robot_usd": str(env.robot_usd_path),
        "scenarios": out_scenarios,
    }


def _run_physx16khz_eval(args, actor, cfg: EthNormalHitConfig) -> dict:
    """Locked 16 kHz (`dt = 6.25e-5 s`) `FullRacketEnvV4` real shuttlecock + 1.524 m net mocap rally eval."""
    import torch
    from eth_normal_hit.deployment_adapter import MocapNormalHitCommandPlanner, make_m_phys_record
    from eth_normal_hit.models import ACT_DIM
    from eth_normal_hit.shuttle_perception import classify_landing_zone, quat_inverse_rotate, quat_rotate

    quad_root = str(Path(cfg.quadsmash_code_root).expanduser().resolve())
    if quad_root not in sys.path:
        sys.path.insert(0, quad_root)
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(Path(cfg.g07_execution_root).expanduser().resolve())

    from quadsmash.tasks.stand.full_racket_env_v4 import FullRacketEnvV4, full_racket_cfg

    num_serves = int(args.num_serves)
    rng = np.random.default_rng(int(args.seed))
    cases = []
    for i in range(num_serves):
        p0 = [float(rng.uniform(6.2, 7.6)), float(rng.uniform(-1.4, 1.4)), float(rng.uniform(1.0, 1.8))]
        v0 = [float(rng.uniform(-8.6, -6.4)), float(rng.uniform(-1.4, 1.4)), float(rng.uniform(4.2, 6.2))]
        cases.append({"case_id": f"mocap-normal-{i:03d}", "launch": {"position_m": p0, "velocity_mps": v0}})

    robot_usd = resolve_robot_usd_path(cfg)
    fr_cfg = full_racket_cfg(num_envs=num_serves, physics_dt=0.0000625)
    fr_cfg.robot.spawn.usd_path = str(robot_usd)
    fr_cfg.sim.device = args.physics_device
    fr_cfg.episode_length_s = 6.5
    env = FullRacketEnvV4(fr_cfg, cases=cases)
    dev = env.device

    jids = list(env.joint_ids)
    all_ids = torch.arange(num_serves, dtype=torch.long, device=dev)
    eff = env.robot.data.joint_effort_limits.clone()
    vel = env.robot.data.joint_vel_limits.clone()
    kp = env.robot.data.joint_stiffness.clone()
    kd = env.robot.data.joint_damping.clone()
    eff[:, jids[:8]] = cfg.robot.go2_hip_thigh_effort_nm
    eff[:, jids[8:12]] = cfg.robot.go2_calf_effort_nm
    vel[:, jids[:8]] = cfg.robot.go2_hip_thigh_vel_rad_s
    vel[:, jids[8:12]] = cfg.robot.go2_calf_vel_rad_s
    kp[:, jids[:12]] = cfg.robot.go2_kp
    kd[:, jids[:12]] = cfg.robot.go2_kd
    if cfg.robot.piper_real_caps:
        eff[:, jids[12:]] = torch.tensor(cfg.robot.piper_effort_nm, device=dev)[None, :]
        vel[:, jids[12:]] = torch.tensor(cfg.robot.piper_vel_rad_s, device=dev)[None, :]
    kp[:, jids[12:]] = cfg.robot.piper_kp
    kd[:, jids[12:]] = cfg.robot.piper_kd
    env.robot.write_joint_effort_limit_to_sim(eff, env_ids=all_ids)
    env.robot.write_joint_velocity_limit_to_sim(vel, env_ids=all_ids)
    env.robot.write_joint_stiffness_to_sim(kp, env_ids=all_ids)
    env.robot.write_joint_damping_to_sim(kd, env_ids=all_ids)
    for act_name in ("legs", "arm"):
        act_obj = env.robot.actuators.get(act_name)
        if act_obj is None:
            continue
        for attr, src in (
            ("effort_limit_sim", eff),
            ("effort_limit", eff),
            ("velocity_limit_sim", vel),
            ("velocity_limit", vel),
            ("stiffness", kp),
            ("damping", kd),
        ):
            buf = getattr(act_obj, attr, None)
            if buf is not None:
                buf.copy_(src[:, act_obj.joint_indices])

    # Ordered foot sensor mapping matching training [FL, FR, RL, RR]
    _, foot_names_ordered = env.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
    sensor_names = list(env.feet_contact.body_names)
    sensor_foot_perm = torch.tensor([sensor_names.index(nm) for nm in foot_names_ordered], dtype=torch.long, device=dev)

    env.reset()
    root = env.robot.data.default_root_state.clone()
    root[:, :3] += env.scene.env_origins
    root[:, 0] += float(cfg.targets.court_home_xy_m[0])
    root[:, 1] += float(cfg.targets.court_home_xy_m[1])
    env.robot.write_root_state_to_sim(root, env_ids=all_ids)
    env.sim.forward()

    planner = MocapNormalHitCommandPlanner(
        num_serves, cfg, target_height_z_m=float(args.target_z), device=dev
    )
    # Assign balanced 3-zone tactical landing targets (deep_left=0, deep_center=1, deep_right=2)
    tactical_goals = torch.tensor([i % 3 for i in range(num_serves)], dtype=torch.long, device=dev)
    planner.set_tactical_goal(goal_id=tactical_goals)

    default_q18 = env.robot.data.default_joint_pos[0, env.joint_ids].clone()
    limits18 = env.robot.data.joint_pos_limits[0, env.joint_ids].clone()
    prev_act18 = torch.zeros((num_serves, ACT_DIM), device=dev)
    prev_prev_act18 = torch.zeros((num_serves, ACT_DIM), device=dev)
    peak_sum12_tau = torch.zeros(num_serves, device=dev)
    bms_viol = torch.zeros(num_serves, dtype=torch.bool, device=dev)
    bms_surge_s = torch.zeros(num_serves, device=dev)
    max_jerk = torch.zeros(num_serves, device=dev)
    x_axis = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(num_serves, -1)
    scales18 = torch.cat(
        (
            torch.full((12,), cfg.robot.leg_action_scale_rad, device=dev),
            torch.full((6,), cfg.robot.arm_action_scale_rad, device=dev),
        )
    )

    n_steps = int(round(fr_cfg.episode_length_s / 0.01))
    with torch.inference_mode():
        for step in range(n_steps):
            now_s = torch.full((num_serves,), step * 0.01, device=dev)
            d = env.robot.data
            base_pos_c = d.root_pos_w - env.scene.env_origins
            base_q = d.root_link_quat_w
            omega_w = d.root_com_ang_vel_w
            base_vel_w = d.root_com_lin_vel_w - torch.linalg.cross(
                omega_w, quat_rotate(base_q, d.body_com_pos_b[:, 0])
            )
            v_b = quat_inverse_rotate(base_q, base_vel_w)
            w_b = quat_inverse_rotate(base_q, omega_w)
            fwd_w = quat_rotate(base_q, x_axis)
            h_xy = fwd_w[:, :2] / fwd_w[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)

            ee_pos_c = d.body_link_pos_w[:, env.racket_body_id] - env.scene.env_origins
            ee_q = d.body_link_quat_w[:, env.racket_body_id]
            ee_n_c = quat_rotate(ee_q, x_axis)
            ee_v_c = d.body_link_lin_vel_w[:, env.racket_body_id]
            rkt_p_b = quat_inverse_rotate(base_q, ee_pos_c - base_pos_c)
            rkt_n_b = quat_inverse_rotate(base_q, ee_n_c)
            rkt_v_b = quat_inverse_rotate(
                base_q, ee_v_c - base_vel_w - torch.linalg.cross(omega_w, ee_pos_c - base_pos_c, dim=-1)
            )
            foot_c = (env.feet_contact.data.net_forces_w.norm(dim=-1)[:, sensor_foot_perm] > 1.0).float()

            ball_pos_c = env.shuttle.data.root_pos_w - env.scene.env_origins
            ball_vis = env.ball_observation_enabled & (~env.rally.had_contact)
            plan = planner.step(
                dt_s=0.01,
                now_s=now_s,
                ball_pos_court=ball_pos_c,
                ball_present=ball_vis,
                ball_vel_court=None,  # Pure position-only mocap stream -> causal alpha-beta velocity!
                add_noise=False,
            )

            m_pres_f = plan["mocap_present"].float().unsqueeze(-1)
            mp_c = plan["mocap_pos_court"]
            mv_c = plan["mocap_vel_court"]
            ball_p_b = quat_inverse_rotate(base_q, mp_c - base_pos_c) * m_pres_f
            ball_v_b = (
                quat_inverse_rotate(base_q, mv_c - base_vel_w - torch.linalg.cross(omega_w, mp_c - base_pos_c, dim=-1))
                * m_pres_f
            )
            rel_bp = (ball_p_b - rkt_p_b) * m_pres_f
            rel_bv = (ball_v_b - rkt_v_b) * m_pres_f

            vis_f = plan["has_cmd"].float().unsqueeze(-1)
            rel_p = quat_inverse_rotate(base_q, plan["cmd_pos_court"] - ee_pos_c) * vis_f
            cmd_n = quat_inverse_rotate(base_q, plan["cmd_normal_court"]) * vis_f
            cmd_v = quat_inverse_rotate(base_q, plan["cmd_vel_court"]) * vis_f
            t_rem = plan["time_to_hit_s"].clamp(-0.6, 2.5).unsqueeze(-1) * vis_f

            actor_obs = torch.cat(
                (
                    v_b,
                    w_b,
                    d.projected_gravity_b,
                    h_xy,
                    base_pos_c[:, :2],
                    d.joint_pos[:, env.joint_ids] - default_q18.unsqueeze(0),
                    d.joint_vel[:, env.joint_ids],
                    prev_act18,
                    foot_c,
                    rkt_p_b,
                    rkt_n_b,
                    rkt_v_b,
                    ball_p_b,
                    ball_v_b,
                    m_pres_f,
                    rel_bp,
                    rel_bv,
                    rel_p,
                    cmd_n,
                    cmd_v,
                    t_rem,
                    vis_f,
                ),
                dim=-1,
            )
            raw = actor.mean_action(actor_obs).clamp(-cfg.robot.action_clip, cfg.robot.action_clip)
            jerk_step = (raw - 2.0 * prev_act18 + prev_prev_act18).abs().mean(dim=-1)
            max_jerk = torch.maximum(max_jerk, jerk_step)
            prev_prev_act18.copy_(prev_act18)
            prev_act18.copy_(raw)
            q_tgt = (default_q18.unsqueeze(0) + scales18.unsqueeze(0) * raw).clamp(limits18[:, 0], limits18[:, 1])
            norm_act = 2.0 * (q_tgt - limits18[:, 0]) / (limits18[:, 1] - limits18[:, 0]).clamp_min(1e-6) - 1.0
            env.step(norm_act.clamp(-1.0, 1.0))

            tau_leg_sum = env.robot.data.applied_torque[:, env.joint_ids[:12]].abs().sum(dim=-1)
            peak_sum12_tau = torch.maximum(peak_sum12_tau, tau_leg_sum)
            bms_surge_s = torch.where(
                tau_leg_sum > cfg.constraints.bms_sum12_tau_limit_nm,
                bms_surge_s + 0.01,
                torch.zeros_like(bms_surge_s),
            )
            bms_viol |= bms_surge_s > cfg.constraints.bms_max_burst_s

    r = env.rally
    out_spd = r.outgoing_velocity.norm(dim=-1)
    valid_spd = out_spd[r.released & torch.isfinite(out_spd)]

    # Build standardized per-serve M_phys records + tactical landing zone hit rate
    d_fin = env.robot.data
    fin_base_c = (d_fin.root_pos_w - env.scene.env_origins).cpu().numpy()
    fin_vel_w = d_fin.root_com_lin_vel_w.cpu().numpy()
    land_pos = getattr(r, "landing_position", None)
    net_z = getattr(r, "net_crossing_z", None)
    m_phys_records = []
    zone_hits = []
    for i in range(num_serves):
        gid = int(tactical_goals[i].item())
        legal = bool(r.landed_legal_court[i].item())
        lp = None
        zh = False
        if land_pos is not None and bool(torch.isfinite(land_pos[i, :2]).all().item()):
            lp = (float(land_pos[i, 0].item()), float(land_pos[i, 1].item()))
            if legal:
                zh = classify_landing_zone(lp[0], lp[1]) == gid
        zone_hits.append(zh)
        vo = None
        if bool(r.released[i].item()) and bool(torch.isfinite(r.outgoing_velocity[i]).all().item()):
            vo = tuple(float(x) for x in r.outgoing_velocity[i].cpu().numpy())
        nc = None
        if net_z is not None and bool(torch.isfinite(net_z[i]).item()):
            nc = float(net_z[i].item()) - float(cfg.targets.net_center_top_m)
        m_phys_records.append(
            make_m_phys_record(
                legal_return=legal,
                net_clearance=nc,
                p_land_xy=lp,
                v_out_xyz=vo,
                fall=bool(env.body_ground_seen[i].item()),
                bms_violation=bool(bms_viol[i].item()),
                peak_sum12_tau=float(peak_sum12_tau[i].item()),
                t_recovery=0.45,
                post_robot_state={
                    "base_pos_court": [round(float(x), 4) for x in fin_base_c[i]],
                    "base_vel_xy": [round(float(fin_vel_w[i, 0]), 3), round(float(fin_vel_w[i, 1]), 3)],
                },
                transition_jerk=float(max_jerk[i].item()),
                tactical_goal_id=gid,
                zone_hit=zh,
            )
        )

    legal_cnt = int(r.landed_legal_court.sum().item())
    return {
        "mode": "physx16khz",
        "checkpoint": str(args.checkpoint.resolve()),
        "robot_usd": str(robot_usd),
        "num_serves": num_serves,
        "string_hit_rate": round(float(r.string_hit.float().mean().item()), 4),
        "crossed_net_rate": round(float(r.crossed_net.float().mean().item()), 4),
        "landed_legal_court_rate": round(float(r.landed_legal_court.float().mean().item()), 4),
        "landed_target_box_rate": round(float(r.landed_target.float().mean().item()), 4),
        "tactical_zone_hit_rate": round(float(np.mean(zone_hits)), 4),
        "tactical_zone_hit_given_legal": None if legal_cnt == 0 else round(float(sum(zone_hits) / legal_cnt), 4),
        "robot_net_faults": int(r.robot_net_fault.sum().item()),
        "body_ground_falls": int(env.body_ground_seen.sum().item()),
        "bms_violations": int(bms_viol.sum().item()),
        "max_sum12_tau_nm": round(float(peak_sum12_tau.max().item()), 2),
        "mean_outgoing_speed_mps": None if valid_spd.numel() == 0 else round(float(valid_spd.mean().item()), 3),
        "sweep_misses": int(env.sweep_misses.sum().item()),
        "sweep_unresolved": int(env.sweep_unresolved.sum().item()),
        "m_phys_records": m_phys_records,
    }


def main() -> None:
    parser = build_eval_parser()
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    app = AppLauncher(args).app
    try:
        actor, cfg, _ckpt = load_actor_from_checkpoint(args.checkpoint, args.physics_device, use_ema=args.use_ema)
        if args.robot_usd is not None:
            cfg.robot_usd_path = str(args.robot_usd).strip()
        if args.mode == "court_grid":
            report = _run_court_grid_eval(args, actor, cfg)
        elif args.mode == "gait_sweep":
            report = _run_gait_sweep_eval(args, actor, cfg)
        else:
            report = _run_physx16khz_eval(args, actor, cfg)

        out_path = args.output / f"eval_{args.mode}.json"
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[ETH MOCAP EVAL DONE] Wrote {out_path}", flush=True)
        print(json.dumps({k: v for k, v in report.items() if k not in ("grid", "m_phys_records")}, indent=2), flush=True)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        if os.environ.get("QUADSMASH_SKIP_KIT_CLOSE") != "1":
            app.close()
        os._exit(0)


if __name__ == "__main__":
    main()
