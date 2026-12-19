#!/usr/bin/env python3
"""Train & Verify P0-4 Zero-Regression Gated Residual `ready_pos_xy` Repositioning Head on RTX 5080.

Trains ONLY the lightweight `ReadyPosResidualHead` (48D -> 128 -> 128 -> 12) on top of a FROZEN
104D hitting champion (`best_s3.pt`) under the live 1 kHz GPU dual guards (`8.0 A` arm / `40.0 A` leg),
then automatically executes the exact 3-branch same-ball causal intervention verification
(`left_cover=(0.50,+0.58)` vs `center_ready=(0.42,0.0)` vs `right_cover=(0.50,-0.58)`).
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
import torch.nn.functional as F

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

READY_ZONES = (
    (0.42, 0.00),   # 0: center_ready
    (0.50, +0.58),  # 1: left_cover
    (0.50, -0.58),  # 2: right_cover
)


def _yaw_from_quat_wxyz_torch(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _sample_ready_targets(n: int, device: torch.device) -> torch.Tensor:
    zones = torch.tensor(READY_ZONES, dtype=torch.float32, device=device)
    idx = torch.randint(0, 3, (n,), device=device)
    tgt = zones[idx].clone()
    # 25% continuous ready-pos sampling across the tactical mid-court for smooth generalization
    cont_m = torch.rand(n, device=device) < 0.25
    if bool(cont_m.any()):
        k = int(cont_m.sum().item())
        tgt[cont_m, 0] = 0.25 + 0.45 * torch.rand(k, device=device)
        tgt[cont_m, 1] = -0.85 + 1.70 * torch.rand(k, device=device)
    return tgt


@torch.no_grad()
def run_3branch_causal_intervention(
    env,
    base_actor,
    res_head,
    hook_state: dict[str, Any],
    panel: dict[str, np.ndarray],
    *,
    post_hit_s: float = 1.25,
) -> dict[str, Any]:
    """Exact 01_MASTER_PLAN §6.2 3-branch same-ball causal intervention test."""
    from eth_normal_hit.next_l41.ready_pos_residual import (
        build_residual_obs_from_actor_obs_torch,
        compute_reposition_gate_torch,
    )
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
    old_flags = (
        env.eval_manual_target_override,
        env.eval_deterministic_mocap,
        env.eth_cfg.domain_rand.enabled,
        env.eth_cfg.domain_rand.push_enabled,
        env.eth_cfg.obs_noise.enabled,
        env.eth_cfg.mocap.add_mocap_noise,
        hook_state["shaping_enabled"],
    )
    env.eval_manual_target_override = True
    env.eval_deterministic_mocap = True
    env.eth_cfg.domain_rand.enabled = False
    env.eth_cfg.domain_rand.push_enabled = False
    env.eth_cfg.obs_noise.enabled = False
    env.eth_cfg.mocap.add_mocap_noise = False
    hook_state["shaping_enabled"] = False
    base_actor.eval()
    res_head.eval()

    branch_xy: dict[int, np.ndarray] = {}
    branch_legal: dict[int, float] = {}
    branch_shub: dict[int, float] = {}
    branch_fall: dict[int, int] = {}
    max_arm_a = 0.0
    max_leg_a = 0.0
    arm_gt8p5 = 0.0
    leg_gt42 = 0.0

    try:
        for b_idx, r_xy in enumerate(READY_ZONES):
            torch.manual_seed(999500)
            np.random.seed(999500)
            env.reset()
            pos_t = torch.from_numpy(panel["pos"][:k]).to(dev)
            tids = (torch.arange(k, device=dev, dtype=torch.long) * 7) % env.traj_pool.pool_size
            v_in = env.traj_pool.v_at_hit[tids]
            gids = torch.tensor([i % 4 for i in range(k)], dtype=torch.long, device=dev)
            centers = torch.tensor([get_tactical_zone_center(i, shuttle_physics_mode="eth_real") for i in range(4)], dtype=torch.float32, device=dev)
            aim_xy = centers[gids].clone()
            max_fx = torch.where(gids == 3, (pos_t[:, 0] + 3.05).clamp(1.98, 2.65), (pos_t[:, 0] + 3.55).clamp_min(2.75))
            aim_xy[:, 0] = torch.minimum(aim_xy[:, 0], max_fx)
            drag_k = 1.0 / (0.5 * sum(tcfg.eth_aero_length_range_m))

            n_cmd, v_cmd = solve_ballistic_return_command(
                pos_t, v_in, aim_xy,
                net_x_m=tcfg.net_plane_x_m, net_clearance_z_m=tcfg.net_center_top_m + 0.30,
                drag_k=drag_k, restitution=tcfg.shuttle_restitution,
                tangential_retention=tcfg.shuttle_tangential_retention,
                speed_bounds=tcfg.swing_speed_range_mps,
                elev_deg_bounds=tcfg.normal_elev_deg_range,
                yaw_deg_bounds=tcfg.normal_yaw_deg_range,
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
            env.scheduler.target_active[:k, 1:] = False
            env.scheduler.forecast_lock_delay[:k, 0] = 0.08
            env.scheduler.slot_idx[:k] = 0
            env.scheduler.hit_fired[:k] = False

            ready_t = torch.tensor(r_xy, dtype=torch.float32, device=dev).unsqueeze(0).expand(n, 2)
            obs = env._get_observations()["policy"]
            hit_seen = torch.zeros(k, dtype=torch.bool, device=dev)
            legal_seen = torch.zeros(k, dtype=torch.bool, device=dev)
            fallen = torch.zeros(k, dtype=torch.bool, device=dev)
            final_xy = torch.zeros((k, 2), dtype=torch.float32, device=dev)
            final_shub = torch.zeros(k, dtype=torch.bool, device=dev)

            t_hit_t = torch.from_numpy(panel["t_hit"][:k]).to(dev)
            t_done_t = t_hit_t + float(post_hit_s)
            recorded = torch.zeros(k, dtype=torch.bool, device=dev)
            max_ticks = int((float(panel["t_hit"][:k].max()) + float(post_hit_s) + 0.15) / float(env.step_dt)) + 2

            for tick in range(max_ticks):
                now_s = (tick + 1) * float(env.step_dt)
                d = env.robot.data
                b_xy = d.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
                b_yaw = _yaw_from_quat_wxyz_torch(d.root_quat_w)
                base_act = base_actor.mean_action(obs)
                gate = compute_reposition_gate_torch(obs[:, 103], obs[:, 102])
                res_obs = build_residual_obs_from_actor_obs_torch(obs, b_xy, b_yaw, ready_t)
                delta_leg = res_head.mean_delta(res_obs)
                act = base_act.clone()
                act[:, :12] = (act[:, :12] + gate.unsqueeze(-1) * delta_leg).clamp(-1.0, 1.0)

                obs_d, _r, term, _tr, extras = env.step(act)
                obs = obs_d["policy"]
                diag = extras["diagnostics"]
                fallen |= term[:k]

                max_arm_a = max(max_arm_a, float(diag["post_arm_cons_max_a"][:k].max().item()))
                max_leg_a = max(max_leg_a, float(diag["post_leg_abs_max_a"][:k].max().item()))
                arm_gt8p5 += float(diag["post_arm_gt8p5_ms"][:k].sum().item())
                leg_gt42 += float(diag["post_leg_abs_gt42_ms"][:k].sum().item())

                hm = diag["hit_mask"][:k] & (~hit_seen)
                if bool(hm.any()):
                    from eth_normal_hit.eth_normal_hit_env import quat_rotate
                    h_ids = torch.where(hm)[0]
                    ee_q = env.robot.data.body_link_quat_w[h_ids, env.racket_body_id]
                    ee_n = quat_rotate(ee_q, env.racket_normal_local.expand(h_ids.numel(), 3))
                    ee_v = env.robot.data.body_link_lin_vel_w[h_ids, env.racket_body_id]
                    v_out = compute_outgoing_velocity(
                        v_in[h_ids], ee_n, ee_v,
                        restitution=tcfg.shuttle_restitution, tangential_retention=tcfg.shuttle_tangential_retention,
                    )
                    _lxy, _nc, lfl, _ = rollout_shuttle_flight_rk4(
                        pos_t[h_ids], v_out, drag_k=drag_k,
                        net_x_m=tcfg.net_plane_x_m, net_top_z_m=tcfg.net_center_top_m, dt=0.030, n_steps=100,
                    )
                    hit_seen[h_ids] = True
                    legal_seen[h_ids] = (diag["ee_pos_err_m"][h_ids] <= 0.12) & lfl

                rec_now = (~recorded) & (now_s >= t_done_t)
                if bool(rec_now.any()):
                    r_ids = torch.where(rec_now)[0]
                    d2 = env.robot.data
                    final_xy[r_ids] = (d2.root_pos_w[r_ids, :2] - env.scene.env_origins[r_ids, :2])
                    g_b = d2.projected_gravity_b[r_ids]
                    tilt_deg = torch.rad2deg(torch.asin(torch.hypot(g_b[:, 0], g_b[:, 1]).clamp(0.0, 1.0)))
                    v_xy = d2.root_com_lin_vel_w[r_ids, :2].norm(dim=-1)
                    qd_leg = d2.joint_vel[r_ids][:, env.joint_ids[:12]].abs().max(dim=-1).values
                    n_c = env.observed_foot_contact[r_ids].float().sum(dim=-1)
                    final_shub[r_ids] = (tilt_deg <= 10.0) & (v_xy <= 0.35) & (qd_leg <= 0.70) & (n_c >= 3.0)
                    recorded[r_ids] = True

            branch_xy[b_idx] = final_xy.cpu().numpy()
            branch_legal[b_idx] = float(legal_seen.float().mean().item())
            branch_shub[b_idx] = float(final_shub.float().mean().item())
            branch_fall[b_idx] = int(fallen.sum().item())

        y_c = branch_xy[0][:, 1]
        y_l = branch_xy[1][:, 1]
        y_r = branch_xy[2][:, 1]
        order_ok = (y_l > y_c) & (y_c > y_r)
        sep_lr = y_l - y_r
        err_c = np.hypot(branch_xy[0][:, 0] - READY_ZONES[0][0], branch_xy[0][:, 1] - READY_ZONES[0][1])
        err_l = np.hypot(branch_xy[1][:, 0] - READY_ZONES[1][0], branch_xy[1][:, 1] - READY_ZONES[1][1])
        err_r = np.hypot(branch_xy[2][:, 0] - READY_ZONES[2][0], branch_xy[2][:, 1] - READY_ZONES[2][1])
        return {
            "n_trials": k,
            "order_ok_rate": round(float(order_ok.mean()), 4),
            "mean_y_left_m": round(float(y_l.mean()), 3),
            "mean_y_center_m": round(float(y_c.mean()), 3),
            "mean_y_right_m": round(float(y_r.mean()), 3),
            "mean_sep_lr_m": round(float(sep_lr.mean()), 3),
            "mean_err_center_cm": round(float(err_c.mean() * 100.0), 1),
            "mean_err_left_cm": round(float(err_l.mean() * 100.0), 1),
            "mean_err_right_cm": round(float(err_r.mean() * 100.0), 1),
            "legal_rate_per_branch": [round(branch_legal[i], 4) for i in range(3)],
            "s_hub_rate_per_branch": [round(branch_shub[i], 4) for i in range(3)],
            "falls_per_branch": [branch_fall[i] for i in range(3)],
            "max_arm_cons_a": round(max_arm_a, 3),
            "max_leg_abs_a": round(max_leg_a, 3),
            "arm_gt8p5_ms": round(arm_gt8p5, 1),
            "leg_abs_gt42_ms": round(leg_gt42, 1),
        }
    finally:
        (
            env.eval_manual_target_override,
            env.eval_deterministic_mocap,
            env.eth_cfg.domain_rand.enabled,
            env.eth_cfg.domain_rand.push_enabled,
            env.eth_cfg.obs_noise.enabled,
            env.eth_cfg.mocap.add_mocap_noise,
            hook_state["shaping_enabled"],
        ) = old_flags


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-ckpt", type=Path, required=True, help="Frozen 104D champion checkpoint (e.g. R8 best_s3.pt)")
    p.add_argument("--base-config", type=Path, required=True, help="Matching resolved_config.json")
    p.add_argument("--output", type=Path, required=True, help="Output directory under runs/next_l41/P04/...")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--iterations", type=int, default=80)
    p.add_argument("--steps-per-iter", type=int, default=96)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--leg-dv-hip-thigh", type=float, default=2.0)
    p.add_argument("--leg-dv-calf", type=float, default=3.4)
    p.add_argument("--seed", type=int, default=20261217)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    from eth_normal_hit.next_l41.r8_train import verify_immutable_assets, install_r8_env_hooks
    verify_immutable_assets()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    try:
        from eth_normal_hit.config import EthNormalHitConfig
        from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env
        from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, NUM_COSTS, AsymmetricEthAgent
        from eth_normal_hit.next_l41.ready_pos_residual import (
            GatedReadyPosActor,
            RESIDUAL_OBS_DIM,
            ReadyPosResidualHead,
            ReadyPosValueNet,
            build_residual_obs_from_actor_obs_torch,
        )
        from eth_normal_hit.train_eth_normal_hit import build_fixed_dev_val_panel

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        cfg = EthNormalHitConfig.from_json(args.base_config)
        cfg.robot_usd_path = "measured_calibrated"
        cfg.domain_rand.added_mass_kg_range = (0.0, 0.0)
        cfg.np3o.num_envs = int(args.num_envs)
        cfg.targets.standing_env_ratio = 1.0  # Pure idle/post-hit repositioning (`target_valid == 0`, `gate == 1.0`)
        cfg.targets.init_xy_jitter_m = 0.85   # Cover realistic wide post-hit starting positions across court!

        env = create_eth_normal_hit_env(cfg)
        dev = env.device
        # Minimal args namespace for `install_r8_env_hooks`
        hook_ns = argparse.Namespace(
            arm_plan_a=8.0, leg_plan_a=40.0,
            leg_dv_hip_thigh=args.leg_dv_hip_thigh, leg_dv_calf=args.leg_dv_calf,
            excess_tilt_deg=18.0, excess_tilt_scale=-25.0, single_foot_run_pen=-5.0,
            req_arm_shape_scale=0.0, req_leg_shape_scale=0.0,
        )
        hook_state = install_r8_env_hooks(env, hook_ns)
        hook_state["shaping_enabled"] = False

        agent = AsymmetricEthAgent(
            actor_obs_dim=ACTOR_OBS_DIM, critic_obs_dim=CRITIC_OBS_DIM, act_dim=ACT_DIM, num_costs=NUM_COSTS,
            actor_hidden_dims=cfg.np3o.actor_hidden_dims, critic_hidden_dims=cfg.np3o.critic_hidden_dims,
            activation=cfg.np3o.activation, use_layer_norm=cfg.np3o.use_layer_norm,
            decoupled_leg_arm_heads=cfg.np3o.decoupled_leg_arm_heads,
            use_tanh_action_bound=cfg.robot.use_tanh_action_bound,
            state_dependent_std=cfg.np3o.state_dependent_std,
        ).to(dev)
        ckpt = torch.load(args.base_ckpt, map_location=dev, weights_only=False)
        if "actor_state_dict" in ckpt:
            agent.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
        else:
            agent.actor.load_state_dict({k[6:]: v for k, v in ckpt["agent_state_dict"].items() if k.startswith("actor.")}, strict=True)
        for param in agent.actor.parameters():
            param.requires_grad_(False)
        agent.actor.eval()

        res_head = ReadyPosResidualHead(hidden_dim=128, max_delta_act=0.85, init_std=0.18).to(dev)
        val_net = ReadyPosValueNet(hidden_dim=128).to(dev)
        opt = torch.optim.Adam(list(res_head.parameters()) + list(val_net.parameters()), lr=float(args.lr))
        wrapper = GatedReadyPosActor(agent.actor, res_head)

        panel = build_fixed_dev_val_panel(cfg, count=128, seed=999123)
        pre_res = run_3branch_causal_intervention(env, agent.actor, res_head, hook_state, panel)
        print(f"[P0-4 INIT] {json.dumps(pre_res)}", flush=True)

        n = env.num_envs
        T = int(args.steps_per_iter)
        obs_buf = torch.zeros((T, n, RESIDUAL_OBS_DIM), device=dev)
        act_buf = torch.zeros((T, n, 12), device=dev)
        logp_buf = torch.zeros((T, n), device=dev)
        rew_buf = torch.zeros((T, n), device=dev)
        val_buf = torch.zeros((T, n), device=dev)
        done_buf = torch.zeros((T, n), device=dev)

        obs_d, _ = env.reset()
        obs104 = obs_d["policy"]
        ready_xy = _sample_ready_targets(n, dev)
        prev_delta = torch.zeros((n, 12), device=dev)
        t0 = time.perf_counter()

        for it in range(1, int(args.iterations) + 1):
            res_head.eval()
            val_net.eval()
            dist_sum = 0.0
            shub_sum = 0.0
            term_sum = 0.0

            with torch.no_grad():
                for step_i in range(T):
                    d = env.robot.data
                    b_xy = d.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
                    b_yaw = _yaw_from_quat_wxyz_torch(d.root_quat_w)
                    r_obs = build_residual_obs_from_actor_obs_torch(obs104, b_xy, b_yaw, ready_xy)
                    delta_leg, logp, _mu = res_head.act_and_logp(r_obs, deterministic=False)
                    val = val_net(r_obs)

                    base_act = agent.actor.mean_action(obs104)
                    act18 = base_act.clone()
                    act18[:, :12] = (act18[:, :12] + delta_leg).clamp(-1.0, 1.0)
                    next_obs_d, _env_r, term, trunc, _extras = env.step(act18)
                    next_obs104 = next_obs_d["policy"]

                    d2 = env.robot.data
                    b_xy2 = d2.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
                    b_yaw2 = _yaw_from_quat_wxyz_torch(d2.root_quat_w)
                    v_xy2 = d2.root_com_lin_vel_w[:, :2]
                    v_spd = v_xy2.norm(dim=-1)
                    vec = ready_xy - b_xy2
                    dist = vec.norm(dim=-1)
                    d_hat = vec / dist.clamp_min(1e-4).unsqueeze(-1)
                    v_toward = (v_xy2 * d_hat).sum(dim=-1).clamp(-0.5, 1.8)

                    g_b = d2.projected_gravity_b
                    tilt_sq = g_b[:, :2].square().sum(dim=-1)
                    n_c = env.observed_foot_contact.float().sum(dim=-1)
                    qd_leg = d2.joint_vel[:, env.joint_ids[:12]]
                    qd_leg_max = qd_leg.abs().max(dim=-1).values

                    arrived = dist <= 0.16
                    r_pos = 3.5 * torch.exp(-(dist / 0.38).square()) + 2.5 * torch.exp(-(dist / 0.14).square())
                    r_vel = torch.where(arrived, 1.8 * torch.exp(-(v_spd / 0.16).square()), 2.2 * v_toward)
                    r_yaw = 0.8 * torch.exp(-(b_yaw2 / 0.25).square())
                    r_plant = torch.where(
                        arrived,
                        1.5 * (n_c >= 3.5).float() - 0.6 * (qd_leg_max - 0.35).clamp_min(0.0),
                        torch.zeros_like(dist),
                    )
                    r_stab = -12.0 * tilt_sq - 0.08 * (delta_leg - prev_delta).square().sum(dim=-1) - 0.015 * delta_leg.square().sum(dim=-1)
                    r_term = -150.0 * term.float()
                    step_rew = 0.01 * (r_pos + r_vel + r_yaw + r_plant + r_stab) + r_term

                    obs_buf[step_i] = r_obs
                    act_buf[step_i] = delta_leg
                    logp_buf[step_i] = logp
                    rew_buf[step_i] = step_rew
                    val_buf[step_i] = val
                    done_buf[step_i] = (term | trunc).float()

                    dist_sum += float(dist.mean().item())
                    shub_sum += float(((tilt_sq <= 0.03) & (v_spd <= 0.35) & (qd_leg_max <= 0.70) & (n_c >= 3.0)).float().mean().item())
                    term_sum += float(term.float().mean().item())

                    reset_m = term | trunc
                    prev_delta = torch.where(reset_m.unsqueeze(-1), torch.zeros_like(delta_leg), delta_leg)
                    if bool(reset_m.any()):
                        r_idx = torch.where(reset_m)[0]
                        ready_xy[r_idx] = _sample_ready_targets(int(r_idx.numel()), dev)
                    # Also randomly switch target mid-episode with 1% prob/step so it learns agile re-targeting!
                    sw_m = (~reset_m) & (torch.rand(n, device=dev) < 0.006)
                    if bool(sw_m.any()):
                        s_idx = torch.where(sw_m)[0]
                        ready_xy[s_idx] = _sample_ready_targets(int(s_idx.numel()), dev)
                    obs104 = next_obs104

                # GAE
                d_end = env.robot.data
                b_xy_e = d_end.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
                b_yaw_e = _yaw_from_quat_wxyz_torch(d_end.root_quat_w)
                last_val = val_net(build_residual_obs_from_actor_obs_torch(obs104, b_xy_e, b_yaw_e, ready_xy))
                adv = torch.zeros_like(rew_buf)
                last_gae = torch.zeros(n, device=dev)
                for t in reversed(range(T)):
                    nv = last_val if t == T - 1 else val_buf[t + 1]
                    nt = 1.0 - done_buf[t]
                    delta = rew_buf[t] + 0.99 * nv * nt - val_buf[t]
                    last_gae = delta + 0.99 * 0.95 * nt * last_gae
                    adv[t] = last_gae
                ret = adv + val_buf
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            # PPO update (4 epochs x 8 minibatches)
            res_head.train()
            val_net.train()
            b_obs = obs_buf.reshape(-1, RESIDUAL_OBS_DIM)
            b_act = act_buf.reshape(-1, 12)
            b_logp = logp_buf.reshape(-1)
            b_adv = adv.reshape(-1)
            b_ret = ret.reshape(-1)
            total_b = b_obs.shape[0]
            mb_size = total_b // 8
            for _ep in range(4):
                perm = torch.randperm(total_b, device=dev)
                for st in range(0, total_b, mb_size):
                    idx = perm[st : st + mb_size]
                    new_lp, ent = res_head.evaluate_logp_entropy(b_obs[idx], b_act[idx])
                    ratio = torch.exp((new_lp - b_logp[idx]).clamp(-10.0, 10.0))
                    surr1 = ratio * b_adv[idx]
                    surr2 = ratio.clamp(0.8, 1.2) * b_adv[idx]
                    p_loss = -torch.minimum(surr1, surr2).mean()
                    v_loss = F.mse_loss(val_net(b_obs[idx]), b_ret[idx])
                    loss = p_loss + 0.5 * v_loss - 0.002 * ent.mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(res_head.parameters()) + list(val_net.parameters()), 1.0)
                    opt.step()

            if it == 1 or it % 10 == 0 or it == int(args.iterations):
                print(
                    f"[P0-4 it {it:3d}/{args.iterations}] ({time.perf_counter()-t0:5.1f}s) "
                    f"rew={float(rew_buf.mean()):+.4f} dist={dist_sum/T*100:4.1f}cm "
                    f"shub={shub_sum/T*100:4.1f}% term={term_sum/T*100:5.3f}% std={float(res_head.log_std.exp().mean()):.3f}",
                    flush=True,
                )

        post_res = run_3branch_causal_intervention(env, agent.actor, res_head, hook_state, panel)
        print(f"[P0-4 FINAL 3-BRANCH] {json.dumps(post_res)}", flush=True)
        ckpt_path = args.output / "ready_pos_residual_champion.pt"
        wrapper.save_residual_checkpoint(str(ckpt_path), base_checkpoint_path=str(args.base_ckpt), metrics={"init": pre_res, "final": post_res})
        (args.output / "p04_verification.json").write_text(json.dumps({"init": pre_res, "final": post_res}, indent=2) + "\n", encoding="utf-8")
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
