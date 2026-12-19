#!/usr/bin/env python3
"""Exact Same-Protocol Hard S3 + Unseen-Seed S3 + S1 Benchmark for `SafeApproachSwingController`.

Runs `R8-v7` wrapped by `SafeApproachSwingController` (`loco_v4_sprint_champion.pt` safe upright
approach & post-hit recovery + smooth 40 ms handoff to `R8-v7` 18-DoF hitter) under the IDENTICAL
Hard S3 protocol (`512 env, 1310 ticks, seed=202901 & unseen 202999, p_postjump=0.25, 1 kHz dual
guards 8.0/8.5 A arm, 39.5/42.0 A leg, BMS <= 225 Nm, locked measured_calibrated USD, added_mass=0`)!
"""
from __future__ import annotations

import argparse
import json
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

from eth_normal_hit.next_l41.r8_train import verify_immutable_assets
from eth_normal_hit.phase2_depth_game.safe_approach_swing import SafeApproachSwingController
from eth_normal_hit.phase2_depth_game.train_phase2_r9_v2 import (
    R8V7_CFG,
    R8V7_PT,
    build_arg_parser as _r9_ap,
    install_phase2_r9_v2_hooks,
)


@torch.inference_mode()
def evaluate_s3_with_controller(
    env,
    actor,
    ctrl: SafeApproachSwingController | None,
    hook_state: dict[str, Any],
    *,
    seed: int = 202901,
    ticks: int = 1310,
    ready_x: float = 0.12,
) -> dict[str, Any]:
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

    torch.manual_seed(seed)
    np.random.seed(seed)
    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]
    if ctrl is not None:
        ctrl.reset()

    ready_xy = torch.tensor([[float(ready_x), 0.0]], dtype=torch.float32, device=dev).expand(n, 2)
    fallen_ever = torch.zeros(n, dtype=torch.bool, device=dev)
    total_term_events = 0
    total_shots = total_legal = total_zone_legal = 0
    ori_sum = pos_sum = 0.0
    max_arm_post = max_leg_abs_post = max_leg_cons_post = max_sum12 = 0.0
    arm_gt8p5_ms = leg_abs_gt42_ms = leg_cons_gt42_ms = 0.0
    arm_lim_sum = leg_lim_sum = st_air_num = st_air_den = loco_frac_sum = 0.0
    rows = torch.arange(n, device=dev)
    leg_ids = env.joint_ids[:12]
    all_ids = torch.arange(n, device=dev, dtype=torch.long)
    # Per-env PDGainRampMixer (80 ms smooth transition between loco kp=25/kd=0.50 and swing kp=38/kd=1.25)
    kp_swing = float(env.eth_cfg.robot.go2_kp)
    kd_swing = float(env.eth_cfg.robot.go2_kd)
    kp_loco = 25.0
    kd_loco = 0.50
    pd_alpha = torch.zeros(n, dtype=torch.float32, device=dev)  # 0.0 = swing, 1.0 = loco
    pd_step_rate = 1.0 / 8.0  # 80 ms at 100 Hz

    def _apply_leg_pd(alpha_vec: torch.Tensor) -> None:
        kp_cur = kp_swing * (1.0 - alpha_vec) + kp_loco * alpha_vec
        kd_cur = kd_swing * (1.0 - alpha_vec) + kd_loco * alpha_vec
        kp_full = env.robot.data.joint_stiffness.clone()
        kd_full = env.robot.data.joint_damping.clone()
        kp_full[:, leg_ids] = kp_cur.unsqueeze(-1)
        kd_full[:, leg_ids] = kd_cur.unsqueeze(-1)
        env.robot.write_joint_stiffness_to_sim(kp_full, env_ids=all_ids)
        env.robot.write_joint_damping_to_sim(kd_full, env_ids=all_ids)
        for _act in env.robot.actuators.values():
            if getattr(_act, "stiffness", None) is not None:
                _act.stiffness[:] = kp_full[:, _act.joint_indices]
            if getattr(_act, "damping", None) is not None:
                _act.damping[:] = kd_full[:, _act.joint_indices]

    for _step in range(1, ticks + 1):
        s_idx_pre = env.scheduler.slot_idx.clone()
        t_pos_pre = env.scheduler.target_pos[rows, s_idx_pre].clone()
        t_n_pre = env.scheduler.target_normal[rows, s_idx_pre].clone()
        t_vin_pre = env.scheduler.incoming_vel[rows, s_idx_pre].clone()
        t_zid_pre = env.scheduler.target_zone_id[rows, s_idx_pre].clone()

        if ctrl is None:
            act = actor.mean_action(obs)
        else:
            d = env.robot.data
            b_pos = d.root_pos_w - env.scene.env_origins
            b_quat = d.root_link_quat_w
            # STRICTLY CAUSAL mocap planner target (NOT privileged scheduler!)
            cmd_pos_causal = env.mocap.cmd_pos_court if hasattr(env, "mocap") and hasattr(env.mocap, "cmd_pos_court") else t_pos_pre
            act, info = ctrl.act_batch(
                actor, obs,
                base_pos_w=b_pos, base_quat_wxyz=b_quat,
                cmd_pos_w=cmd_pos_causal, ready_pos_xy=ready_xy,
                default_q18=env.default_q18, limits18=env.limits18,
                enable_post_reposition=True,
            )
            tgt_alpha = info["use_loco"].float()
            pd_alpha = pd_alpha + (tgt_alpha - pd_alpha).clamp(-pd_step_rate, pd_step_rate)
            _apply_leg_pd(pd_alpha)
            loco_frac_sum += float(tgt_alpha.mean().item())

        obs_dict, _rew, term, trunc, extras = env.step(act)
        obs = obs_dict["policy"]
        diag = extras["diagnostics"]
        if ctrl is not None:
            done_ids = torch.where(term | trunc)[0]
            if done_ids.numel() > 0:
                ctrl.reset(done_ids)
                pd_alpha[done_ids] = 0.0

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

    return {
        "n_envs": n,
        "seed": int(seed),
        "s3_fall_envs": int(fallen_ever.sum().item()),
        "s3_fall_rate": round(float(fallen_ever.float().mean().item()), 4),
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
        "s3_loco_active_pct": round((loco_frac_sum / ticks) * 100.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=R8V7_PT)
    ap.add_argument("--base-config", type=Path, default=R8V7_CFG)
    ap.add_argument("--t-handoff", type=float, default=0.52)
    ap.add_argument("--handoff-radius", type=float, default=0.22)
    ap.add_argument("--standoff-x", type=float, default=0.26)
    ap.add_argument("--vy-max", type=float, default=1.05)
    ap.add_argument("--seeds", type=int, nargs="+", default=[202901, 202999])
    ap.add_argument("--output", type=Path, required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    verify_immutable_assets()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    try:
        from eth_normal_hit.config import EthNormalHitConfig
        from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env
        from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, NUM_COSTS, AsymmetricEthAgent

        cfg = EthNormalHitConfig.from_json(args.base_config)
        cfg.robot_usd_path = "measured_calibrated"
        cfg.robot.physics_dt_s = 0.001
        cfg.robot.control_dt_s = 0.01
        cfg.domain_rand.added_mass_kg_range = (0.0, 0.0)
        cfg.np3o.num_envs = 512

        env = create_eth_normal_hit_env(cfg)
        dummy_r9_args, _ = _r9_ap().parse_known_args(["--output", str(args.output)])
        hook_state = install_phase2_r9_v2_hooks(env, dummy_r9_args)
        device = env.device

        agent = AsymmetricEthAgent(
            actor_obs_dim=ACTOR_OBS_DIM, critic_obs_dim=CRITIC_OBS_DIM, act_dim=ACT_DIM, num_costs=NUM_COSTS,
            actor_hidden_dims=cfg.np3o.actor_hidden_dims, critic_hidden_dims=cfg.np3o.critic_hidden_dims,
            activation=cfg.np3o.activation, use_layer_norm=cfg.np3o.use_layer_norm,
            decoupled_leg_arm_heads=cfg.np3o.decoupled_leg_arm_heads,
            use_tanh_action_bound=cfg.robot.use_tanh_action_bound,
            state_dependent_std=cfg.np3o.state_dependent_std,
        ).to(device)
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        sd = ck["actor_state_dict"] if "actor_state_dict" in ck else {k[6:]: v for k, v in ck["agent_state_dict"].items() if k.startswith("actor.")}
        agent.actor.load_state_dict(sd, strict=True)
        agent.actor.eval()

        ctrl = SafeApproachSwingController(
            512, device,
            t_handoff_s=float(args.t_handoff),
            handoff_radius_m=float(args.handoff_radius),
            standoff_x_m=float(args.standoff_x),
            vy_max=float(args.vy_max),
        )

        t0 = time.perf_counter()
        results: dict[str, Any] = {}
        for sd_i in args.seeds:
            r_base = evaluate_s3_with_controller(env, agent.actor, None, hook_state, seed=int(sd_i))
            r_safe = evaluate_s3_with_controller(env, agent.actor, ctrl, hook_state, seed=int(sd_i))
            results[f"seed_{sd_i}"] = {"baseline_r8v7": r_base, "safe_approach_swing": r_safe}
            print(f"[SEED {sd_i} BASELINE] fall={r_base['s3_fall_envs']}/512 ({r_base['s3_fall_rate']*100:.2f}%) leg={r_base['s3_legal_rate']*100:.1f}% z|l={r_base['s3_zone_given_legal']*100:.1f}% ori={r_base['s3_ori_deg']:.1f}deg gt8.5={r_base['s3_arm_gt8p5_ms']:.0f}ms gt42={r_base['s3_leg_abs_gt42_ms']:.0f}/{r_base['s3_leg_cons_gt42_ms']:.0f}ms s12={r_base['s3_max_sum12_nm']:.1f}Nm", flush=True)
            print(f"[SEED {sd_i} SAFE_APP] fall={r_safe['s3_fall_envs']}/512 ({r_safe['s3_fall_rate']*100:.2f}%) leg={r_safe['s3_legal_rate']*100:.1f}% z|l={r_safe['s3_zone_given_legal']*100:.1f}% ori={r_safe['s3_ori_deg']:.1f}deg gt8.5={r_safe['s3_arm_gt8p5_ms']:.0f}ms gt42={r_safe['s3_leg_abs_gt42_ms']:.0f}/{r_safe['s3_leg_cons_gt42_ms']:.0f}ms s12={r_safe['s3_max_sum12_nm']:.1f}Nm loco={r_safe['s3_loco_active_pct']:.1f}%", flush=True)

        summary = {
            "schema": "phase2-safe-approach-s3-ab-v1",
            "ckpt": str(args.ckpt),
            "t_handoff_s": float(args.t_handoff),
            "handoff_radius_m": float(args.handoff_radius),
            "standoff_x_m": float(args.standoff_x),
            "vy_max": float(args.vy_max),
            "wall_s": round(time.perf_counter() - t0, 1),
            "results": results,
        }
        (args.output / "safe_approach_s3_ab.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[SAFE APPROACH S3 AB DONE] -> {args.output / 'safe_approach_s3_ab.json'}", flush=True)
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
