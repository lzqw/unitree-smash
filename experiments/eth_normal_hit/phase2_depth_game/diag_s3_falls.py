#!/usr/bin/env python3
"""Read-only S3 (512-env, 1310-tick, seed=202901) per-fall root-cause profiler for R8-v7."""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cfg", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=202901)
    ap.add_argument("--ticks", type=int, default=1310)
    ap.add_argument("--arm-plan-a", type=float, default=8.0)
    ap.add_argument("--leg-plan-a", type=float, default=39.5)
    ap.add_argument("--leg-dv-hip-thigh", type=float, default=2.2)
    ap.add_argument("--leg-dv-calf", type=float, default=4.2)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    from eth_normal_hit.next_l41.r8_train import verify_immutable_assets, install_r8_env_hooks
    verify_immutable_assets()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    app = AppLauncher(args).app
    try:
        from eth_normal_hit.config import EthNormalHitConfig
        from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env, quat_inverse_rotate
        from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, NUM_COSTS, AsymmetricEthAgent
        from eth_normal_hit.next_l41.termination_audit import euler_xyz_from_quat_pure, wrap_to_pi_pure

        cfg = EthNormalHitConfig.from_json(args.cfg)
        cfg.robot_usd_path = "measured_calibrated"
        cfg.domain_rand.added_mass_kg_range = (0.0, 0.0)
        cfg.np3o.num_envs = 512
        cfg.domain_rand.enabled = False
        cfg.domain_rand.push_enabled = False
        cfg.obs_noise.enabled = False
        cfg.mocap.add_mocap_noise = False
        cfg.targets.standing_env_ratio = 0.0
        cfg.targets.no_target_slot_prob = 0.0
        cfg.targets.post_jump_reset_prob = 0.25

        # Dummy args for install_r8_env_hooks
        class _HArgs:
            arm_plan_a = args.arm_plan_a
            leg_plan_a = args.leg_plan_a
            leg_dv_hip_thigh = args.leg_dv_hip_thigh
            leg_dv_calf = args.leg_dv_calf
            excess_tilt_deg = 16.0
            excess_tilt_scale = -25.0
            single_foot_run_pen = -30.0
            roll_rate_pen = -18.0
            ori_sharp_bonus = 0.0
            zone_sharp_bonus = 0.0
            req_arm_shape_scale = 0.0
            req_leg_shape_scale = 0.0
            reversal_curriculum_frac = 0.0

        env = create_eth_normal_hit_env(cfg)
        env.eval_deterministic_mocap = True
        env.eval_manual_target_override = False
        hook_state = install_r8_env_hooks(env, _HArgs())
        hook_state["shaping_enabled"] = False
        dev = env.device

        agent = AsymmetricEthAgent(
            actor_obs_dim=ACTOR_OBS_DIM, critic_obs_dim=CRITIC_OBS_DIM, act_dim=ACT_DIM, num_costs=NUM_COSTS,
            actor_hidden_dims=cfg.np3o.actor_hidden_dims, critic_hidden_dims=cfg.np3o.critic_hidden_dims,
            activation=cfg.np3o.activation, use_layer_norm=cfg.np3o.use_layer_norm,
            decoupled_leg_arm_heads=cfg.np3o.decoupled_leg_arm_heads,
            use_tanh_action_bound=cfg.robot.use_tanh_action_bound,
            state_dependent_std=cfg.np3o.state_dependent_std,
        ).to(dev)
        ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
        if "actor_state_dict" in ck:
            agent.actor.load_state_dict(ck["actor_state_dict"], strict=True)
        else:
            agent.actor.load_state_dict({k[6:]: v for k, v in ck["agent_state_dict"].items() if k.startswith("actor.")}, strict=True)
        agent.actor.eval()

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        obs_dict, _ = env.reset()
        obs = obs_dict["policy"]

        # Capture pre-reset snapshot at every tick (because env.step auto-resets terminated envs)
        events = []
        fallen_ever = torch.zeros(512, dtype=torch.bool, device=dev)
        rows = torch.arange(512, device=dev)
        t0 = time.perf_counter()

        # Rolling 10-tick history of key kinematics for each env
        hist_len = 15
        h_vy = np.zeros((hist_len, 512), dtype=np.float32)
        h_vx = np.zeros((hist_len, 512), dtype=np.float32)
        h_roll = np.zeros((hist_len, 512), dtype=np.float32)
        h_pitch = np.zeros((hist_len, 512), dtype=np.float32)
        h_z = np.zeros((hist_len, 512), dtype=np.float32)
        h_nf = np.zeros((hist_len, 512), dtype=np.float32)
        h_leglim = np.zeros((hist_len, 512), dtype=np.float32)
        h_armlim = np.zeros((hist_len, 512), dtype=np.float32)
        h_idx = 0

        with torch.no_grad():
            for step in range(1, args.ticks + 1):
                d = env.robot.data
                pre_pos = (d.root_pos_w - env.scene.env_origins).cpu().numpy()
                pre_vel = d.root_com_lin_vel_w.cpu().numpy()
                pre_q = d.root_quat_w.cpu().numpy()
                pre_w_b = quat_inverse_rotate(d.root_quat_w, d.root_com_ang_vel_w).cpu().numpy()
                r_pre, p_pre, y_pre = euler_xyz_from_quat_pure(d.root_quat_w)
                r_deg = np.degrees(wrap_to_pi_pure(r_pre).cpu().numpy())
                p_deg = np.degrees(wrap_to_pi_pure(p_pre).cpu().numpy())
                y_deg = np.degrees(wrap_to_pi_pure(y_pre).cpu().numpy())
                pre_fc = env.observed_foot_contact.float().cpu().numpy()
                pre_slot = env.scheduler.slot_idx.cpu().numpy()
                pre_trem = obs[:, 102].cpu().numpy()
                pre_tval = obs[:, 103].cpu().numpy()
                pre_tgt = env.scheduler.target_pos[rows, env.scheduler.slot_idx].cpu().numpy()

                h_vx[h_idx] = pre_vel[:, 0]
                h_vy[h_idx] = pre_vel[:, 1]
                h_roll[h_idx] = r_deg
                h_pitch[h_idx] = p_deg
                h_z[h_idx] = pre_pos[:, 2]
                h_nf[h_idx] = pre_fc.sum(axis=-1)

                act = agent.actor.mean_action(obs)
                obs_dict, _rew, term, _trunc, extras = env.step(act)
                obs = obs_dict["policy"]
                diag = extras["diagnostics"]
                h_leglim[h_idx] = diag["leg_guard_lim_frac"].cpu().numpy()
                h_armlim[h_idx] = diag["arm_guard_lim_frac"].cpu().numpy()

                if bool(term.any()):
                    tids = torch.where(term)[0].cpu().tolist()
                    fallen_ever |= term
                    for ei in tids:
                        # Peak values over last 15 ticks
                        max_abs_vy = float(np.max(np.abs(h_vy[:, ei])))
                        max_abs_vx = float(np.max(np.abs(h_vx[:, ei])))
                        min_nf = float(np.min(h_nf[:, ei]))
                        mean_leglim = float(np.mean(h_leglim[:, ei]))
                        mean_armlim = float(np.mean(h_armlim[:, ei]))
                        events.append({
                            "tick": step,
                            "env_id": ei,
                            "slot": int(pre_slot[ei]),
                            "t_rem": round(float(pre_trem[ei]), 3),
                            "t_val": int(pre_tval[ei] > 0.5),
                            "base_xy": [round(float(pre_pos[ei, 0]), 2), round(float(pre_pos[ei, 1]), 2)],
                            "tgt_xy": [round(float(pre_tgt[ei, 0]), 2), round(float(pre_tgt[ei, 1]), 2)],
                            "z": round(float(pre_pos[ei, 2]), 3),
                            "roll_deg": round(float(r_deg[ei]), 1),
                            "pitch_deg": round(float(p_deg[ei]), 1),
                            "yaw_deg": round(float(y_deg[ei]), 1),
                            "vx": round(float(pre_vel[ei, 0]), 2),
                            "vy": round(float(pre_vel[ei, 1]), 2),
                            "wx_b": round(float(pre_w_b[ei, 0]), 2),
                            "wy_b": round(float(pre_w_b[ei, 1]), 2),
                            "fc4": [int(x) for x in pre_fc[ei].tolist()],
                            "peak_abs_vx_150ms": round(max_abs_vx, 2),
                            "peak_abs_vy_150ms": round(max_abs_vy, 2),
                            "min_feet_150ms": int(min_nf),
                            "mean_leglim_150ms": round(mean_leglim, 3),
                            "mean_armlim_150ms": round(mean_armlim, 3),
                        })
                h_idx = (h_idx + 1) % hist_len

        # Aggregate summary
        n_ev = len(events)
        n_envs_fall = int(fallen_ever.sum().item())
        by_slot = Counter(e["slot"] for e in events)
        by_phase = Counter(
            "early_reset(t<40)" if e["tick"] < 40 else (
                "swing(|t_rem|<=0.25)" if (e["t_val"] and abs(e["t_rem"]) <= 0.25) else (
                    "approach(t_rem>0.25)" if (e["t_val"] and e["t_rem"] > 0.25) else "post_hit_or_reposition"
                )
            )
            for e in events
        )
        by_tilt_mode = Counter(
            "neg_roll(<-25)" if e["roll_deg"] < -25 else (
                "pos_roll(>+25)" if e["roll_deg"] > 25 else (
                    "pitch(|p|>25)" if abs(e["pitch_deg"]) > 25 else "low_z_or_body_contact"
                )
            )
            for e in events
        )
        high_vy = sum(1 for e in events if e["peak_abs_vy_150ms"] >= 0.70)
        high_vx = sum(1 for e in events if e["peak_abs_vx_150ms"] >= 0.70)
        rear_off = sum(1 for e in events if (e["fc4"][2] == 0 and e["fc4"][3] == 0))
        front_off = sum(1 for e in events if (e["fc4"][0] == 0 and e["fc4"][1] == 0))
        leglim_hi = sum(1 for e in events if e["mean_leglim_150ms"] >= 0.20)
        armlim_hi = sum(1 for e in events if e["mean_armlim_150ms"] >= 0.50)

        summary = {
            "ckpt": str(args.ckpt),
            "wall_s": round(time.perf_counter() - t0, 1),
            "fall_envs": n_envs_fall,
            "fall_rate": round(n_envs_fall / 512.0, 4),
            "total_term_events": n_ev,
            "by_slot": dict(sorted(by_slot.items())),
            "by_phase": dict(by_phase),
            "by_tilt_mode": dict(by_tilt_mode),
            "high_vy_ge_0p7_cnt": high_vy,
            "high_vx_ge_0p7_cnt": high_vx,
            "both_rear_feet_off_cnt": rear_off,
            "both_front_feet_off_cnt": front_off,
            "leg_guard_active_ge20pct_cnt": leglim_hi,
            "arm_guard_active_ge50pct_cnt": armlim_hi,
            "median_peak_abs_vy_150ms": round(float(np.median([e["peak_abs_vy_150ms"] for e in events])), 3) if events else 0.0,
            "median_peak_abs_vx_150ms": round(float(np.median([e["peak_abs_vx_150ms"] for e in events])), 3) if events else 0.0,
            "sample_events": events[:15],
        }
        (args.output / "s3_fall_diag.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in summary.items() if k != "sample_events"}, indent=2), flush=True)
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
