#!/usr/bin/env python3
"""Paired 512-Env 1 kHz S3 A/B Test: Uniform Leg Guard vs Support-Aware Leg Guard.

Implements the exact minimal discriminating experiment (`q-87119fbe62248bae41d62619`):
  - Fixed checkpoint & identical 512-env S3 seed (`202901`, 1310 ticks = 6,707,200 substeps/arm).
  - Arm A: Uniform directional velocity-box leg guard (`dv = (2.0)*8 + (3.4)*4`, `B_plan = 40.0 A`).
  - Arm B: Support-aware directional velocity-box leg guard (`alpha_i(beta) = beta + boost*s_i*beta*(1-beta)`
           using filtered foot support `s_i in [0, 1]`, same `B_plan = 40.0 A` & `dv`).
  - Reports exact paired rescued vs newly-fallen env IDs, legal return, `ori_err`, `stAir`,
    1 kHz post-step arm/leg peaks, abs/cons `> 42 A` ms, and BMS `sum12`.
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--use-ema", action="store_true")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--ticks", type=int, default=1310)
    p.add_argument("--seed", type=int, default=202901)
    p.add_argument("--support-boost", type=float, default=0.25)
    p.add_argument("--leg-dv-hip-thigh", type=float, default=2.0)
    p.add_argument("--leg-dv-calf", type=float, default=3.4)
    p.add_argument("--output", type=Path, required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()

    from eth_normal_hit.next_l41.r8_train import (
        evaluate_s3_multishot_guarded,
        install_r8_env_hooks,
        verify_immutable_assets,
    )
    verify_immutable_assets()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    try:
        from eth_normal_hit.config import EthNormalHitConfig
        from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env
        from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, NUM_COSTS, AsymmetricEthAgent

        cfg = EthNormalHitConfig.from_json(args.config)
        cfg.robot_usd_path = "measured_calibrated"
        cfg.domain_rand.added_mass_kg_range = (0.0, 0.0)
        cfg.np3o.num_envs = int(args.num_envs)
        env = create_eth_normal_hit_env(cfg)
        dev = env.device

        hook_ns = argparse.Namespace(
            arm_plan_a=8.0, leg_plan_a=40.0,
            leg_dv_hip_thigh=args.leg_dv_hip_thigh, leg_dv_calf=args.leg_dv_calf,
            excess_tilt_deg=15.0, excess_tilt_scale=0.0, single_foot_run_pen=0.0,
            roll_rate_pen=0.0, ori_sharp_bonus=0.0,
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
        ck = torch.load(args.checkpoint, map_location=dev, weights_only=False)
        sd_key = "ema_actor_state_dict" if (args.use_ema and ck.get("ema_actor_state_dict") is not None) else "actor_state_dict"
        agent.actor.load_state_dict(ck[sd_key], strict=True)
        agent.actor.eval()

        def _run_arm(mode: str) -> tuple[dict[str, Any], list[int]]:
            guard = hook_state["guard"]
            orig_proj_leg = guard.project_leg
            if mode == "support_aware":
                def _sup_proj(q_req, q_pre, qd_pre, kp=38.0, kd=1.25):
                    sup4 = env.observed_foot_contact.float()
                    return guard.project_leg_support_aware(q_req, q_pre, qd_pre, sup4, kp, kd, support_boost=float(args.support_boost))
                guard.project_leg = _sup_proj
            elif mode == "arm_only_native_legs":
                def _noop_leg(q_req, q_pre, qd_pre, kp=38.0, kd=1.25):
                    zeros_b = torch.zeros(q_req.shape[0], dtype=torch.bool, device=q_req.device)
                    ones_f = torch.ones(q_req.shape[0], dtype=torch.float64, device=q_req.device)
                    zeros_f = torch.zeros(q_req.shape[0], dtype=torch.float32, device=q_req.device)
                    return q_req, zeros_b, ones_f, zeros_f
                guard.project_leg = _noop_leg
            try:
                # Track exact fallen env IDs via a wrapper around env.step
                fallen_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
                orig_step = env.step
                def _track_step(a):
                    o, r, tm, tr, ex = orig_step(a)
                    fallen_mask.logical_or_(tm)
                    return o, r, tm, tr, ex
                env.step = _track_step
                try:
                    t0 = time.perf_counter()
                    res = evaluate_s3_multishot_guarded(env, agent.actor, hook_state, seed=int(args.seed), ticks=int(args.ticks))
                    res["wall_s"] = round(time.perf_counter() - t0, 1)
                finally:
                    env.step = orig_step
                return res, torch.where(fallen_mask)[0].cpu().tolist()
            finally:
                guard.project_leg = orig_proj_leg

        res_n, fell_n = _run_arm("arm_only_native_legs")
        res_u, fell_u = _run_arm("uniform")
        res_s, fell_s = _run_arm("support_aware")

        set_n, set_u, set_s = set(fell_n), set(fell_u), set(fell_s)
        rescued = sorted(set_u - set_s)
        newly_fallen = sorted(set_s - set_u)
        out = {
            "checkpoint": str(args.checkpoint),
            "sd_key": sd_key,
            "seed": int(args.seed),
            "num_envs": int(args.num_envs),
            "ticks": int(args.ticks),
            "support_boost": float(args.support_boost),
            "arm_only_native_legs": res_n,
            "uniform_arm": res_u,
            "support_aware_arm": res_s,
            "paired_delta_support_vs_uniform": {
                "fall_delta_support_minus_uniform": len(fell_s) - len(fell_u),
                "fall_delta_uniform_minus_native": len(fell_u) - len(fell_n),
                "fall_delta_support_minus_native": len(fell_s) - len(fell_n),
                "rescued_count": len(rescued),
                "newly_fallen_count": len(newly_fallen),
                "both_fallen_count": len(set_u & set_s),
                "rescued_env_ids_sample": rescued[:20],
                "newly_fallen_env_ids_sample": newly_fallen[:20],
                "legal_rate_delta": round(res_s["s3_legal_rate"] - res_u["s3_legal_rate"], 4),
                "ori_deg_delta": round(res_s["s3_ori_deg"] - res_u["s3_ori_deg"], 2),
                "leg_abs_gt42_ms_delta": round(res_s["s3_leg_abs_gt42_ms"] - res_u["s3_leg_abs_gt42_ms"], 1),
                "leg_cons_gt42_ms_delta": round(res_s["s3_leg_cons_gt42_ms"] - res_u["s3_leg_cons_gt42_ms"], 1),
            },
        }
        (args.output / "ab_support_guard.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"[PAIRED SUPPORT-GUARD A/B] {json.dumps(out, indent=2)}", flush=True)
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
