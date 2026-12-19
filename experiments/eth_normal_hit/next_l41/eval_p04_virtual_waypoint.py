#!/usr/bin/env python3
"""Fast 3-Branch Same-Ball Causal Intervention Verification for Zero-Shot P0-4 `VirtualWaypointReadyPosController`."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-ckpt", type=Path, required=True)
    p.add_argument("--base-config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--post-hit-s", type=float, default=1.40)
    p.add_argument("--use-loco", action="store_true", help="Use calibrated LocoReadyPosController (`loco_v4_sprint_champion.pt`)")
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    from eth_normal_hit.next_l41.r8_train import install_r8_env_hooks, verify_immutable_assets
    verify_immutable_assets()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    try:
        from eth_normal_hit.config import EthNormalHitConfig
        from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env, quat_rotate
        from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, NUM_COSTS, AsymmetricEthAgent
        from eth_normal_hit.next_l41.ready_pos_residual import LocoReadyPosController, VirtualWaypointReadyPosController
        from eth_normal_hit.shuttle_perception import (
            compute_outgoing_velocity,
            get_tactical_zone_center,
            rollout_shuttle_flight_rk4,
            solve_ballistic_return_command,
        )
        from eth_normal_hit.train_eth_normal_hit import build_fixed_dev_val_panel

        cfg = EthNormalHitConfig.from_json(args.base_config)
        cfg.robot_usd_path = "measured_calibrated"
        cfg.domain_rand.added_mass_kg_range = (0.0, 0.0)
        cfg.domain_rand.enabled = False
        cfg.domain_rand.push_enabled = False
        cfg.obs_noise.enabled = False
        cfg.mocap.add_mocap_noise = False
        cfg.np3o.num_envs = int(args.num_envs)
        env = create_eth_normal_hit_env(cfg)
        dev = env.device
        env.eval_manual_target_override = True
        env.eval_deterministic_mocap = True

        hook_ns = argparse.Namespace(
            arm_plan_a=8.0, leg_plan_a=40.0, leg_dv_hip_thigh=2.0, leg_dv_calf=3.4,
            excess_tilt_deg=18.0, excess_tilt_scale=0.0, single_foot_run_pen=0.0,
            roll_rate_pen=0.0, ori_sharp_bonus=0.0, zone_sharp_bonus=0.0,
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
        ck = torch.load(args.base_ckpt, map_location=dev, weights_only=False)
        agent.actor.load_state_dict(ck["actor_state_dict"], strict=True)
        agent.actor.eval()

        panel = build_fixed_dev_val_panel(cfg, count=int(args.num_envs), seed=999123)
        k = int(args.num_envs)
        tcfg = env.eth_cfg.targets
        ctrl = (
            LocoReadyPosController(k, dev, post_hit_start_s=-0.22)
            if args.use_loco
            else VirtualWaypointReadyPosController(standoff_x_m=0.28, arrive_radius_m=0.12, leave_radius_m=0.20)
        )

        branch_xy = {}
        branch_legal = {}
        branch_shub = {}
        branch_fall = {}
        max_arm_a = max_leg_a = arm_gt8p5 = leg_gt42 = 0.0
        t0 = time.perf_counter()

        with torch.inference_mode():
            for b_idx, r_xy in enumerate(READY_ZONES):
                torch.manual_seed(999500)
                np.random.seed(999500)
                env.reset()
                ctrl.reset()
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

                ready_t = torch.tensor(r_xy, dtype=torch.float32, device=dev).unsqueeze(0).expand(k, 2)
                obs = env._get_observations()["policy"]
                hit_seen = torch.zeros(k, dtype=torch.bool, device=dev)
                legal_seen = torch.zeros(k, dtype=torch.bool, device=dev)
                fallen = torch.zeros(k, dtype=torch.bool, device=dev)
                final_xy = torch.zeros((k, 2), dtype=torch.float32, device=dev)
                final_shub = torch.zeros(k, dtype=torch.bool, device=dev)

                t_hit_t = torch.from_numpy(panel["t_hit"][:k]).to(dev)
                t_done_t = t_hit_t + float(args.post_hit_s)
                recorded = torch.zeros(k, dtype=torch.bool, device=dev)
                max_ticks = int((float(panel["t_hit"][:k].max()) + float(args.post_hit_s) + 0.15) / float(env.step_dt)) + 2

                for tick in range(max_ticks):
                    now_s = (tick + 1) * float(env.step_dt)
                    d = env.robot.data
                    b_pos = d.root_pos_w - env.scene.env_origins
                    b_quat = d.root_quat_w
                    ee_pos = d.body_link_pos_w[:, env.racket_body_id] - env.scene.env_origins
                    if args.use_loco:
                        act, _rep_m = ctrl.act_batch(
                            agent.actor, obs, base_pos_w=b_pos, base_quat_wxyz=b_quat,
                            ready_pos_xy=ready_t, default_q18=env.default_q18, limits18=env.limits18,
                            allow_reposition_mask=hit_seen,
                        )
                    else:
                        act = ctrl.act_batch(agent.actor, obs, base_pos_w=b_pos, base_quat_wxyz=b_quat, ee_pos_w=ee_pos, ready_pos_xy=ready_t, allow_reposition_mask=hit_seen)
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
                        h_ids = torch.where(hm)[0]
                        ee_q = env.robot.data.body_link_quat_w[h_ids, env.racket_body_id]
                        ee_n = quat_rotate(ee_q, env.racket_normal_local.expand(h_ids.numel(), 3))
                        ee_v = env.robot.data.body_link_lin_vel_w[h_ids, env.racket_body_id]
                        v_out = compute_outgoing_velocity(v_in[h_ids], ee_n, ee_v, restitution=tcfg.shuttle_restitution, tangential_retention=tcfg.shuttle_tangential_retention)
                        _lxy, _nc, lfl, _ = rollout_shuttle_flight_rk4(pos_t[h_ids], v_out, drag_k=drag_k, net_x_m=tcfg.net_plane_x_m, net_top_z_m=tcfg.net_center_top_m, dt=0.030, n_steps=100)
                        hit_seen[h_ids] = True
                        legal_seen[h_ids] = (diag["ee_pos_err_m"][h_ids] <= 0.12) & lfl

                    rec_now = (~recorded) & (now_s >= t_done_t)
                    if bool(rec_now.any()):
                        r_ids = torch.where(rec_now)[0]
                        d2 = env.robot.data
                        final_xy[r_ids] = d2.root_pos_w[r_ids, :2] - env.scene.env_origins[r_ids, :2]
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

        y_c, y_l, y_r = branch_xy[0][:, 1], branch_xy[1][:, 1], branch_xy[2][:, 1]
        order_ok = (y_l > y_c) & (y_c > y_r)
        sep_lr = y_l - y_r
        err_c = np.hypot(branch_xy[0][:, 0] - READY_ZONES[0][0], branch_xy[0][:, 1] - READY_ZONES[0][1])
        err_l = np.hypot(branch_xy[1][:, 0] - READY_ZONES[1][0], branch_xy[1][:, 1] - READY_ZONES[1][1])
        err_r = np.hypot(branch_xy[2][:, 0] - READY_ZONES[2][0], branch_xy[2][:, 1] - READY_ZONES[2][1])
        res = {
            "method": "VirtualWaypointReadyPosController (zero-shot, zero-regression)",
            "wall_s": round(time.perf_counter() - t0, 1),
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
        (args.output / "p04_virtual_waypoint_verification.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"[P0-4 VIRTUAL-WAYPOINT DONE] {json.dumps(res, indent=2)}", flush=True)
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
