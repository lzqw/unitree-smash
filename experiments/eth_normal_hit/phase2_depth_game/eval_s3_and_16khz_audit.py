#!/usr/bin/env python3
"""Exact Apples-to-Apples Hard S3 + Unseen-Seed S3 + Depth-Breakdown Evaluator.

Loads ANY normal-hit checkpoint under the EXACT `R8-v7` S3 protocol (`512 envs, 1310 ticks,
seed=202901` and unseen `seed=202999`, `p_postjump=0.25`, `1 kHz` dual guards `8.0/8.5 A` arm,
`39.5/42.0 A` leg, `BMS <= 225 Nm`, locked `Go2_Piper_measured_calibrated.usda`, `added_mass=0`)
so every candidate is compared 100% fairly against `R8-v7`'s `86/512 (16.80%)` baseline!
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
from eth_normal_hit.phase2_depth_game.train_phase2_r9_v2 import (
    R8V7_CFG,
    build_arg_parser as _r9_ap,
    install_phase2_r9_v2_hooks,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--base-config", type=Path, default=R8V7_CFG)
    ap.add_argument("--seeds", type=int, nargs="+", default=[202901, 202999])
    ap.add_argument("--ticks", type=int, default=1310)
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
        from eth_normal_hit.train_eth_normal_hit import build_fixed_dev_val_panel

        cfg = EthNormalHitConfig.from_json(args.base_config)
        cfg.robot_usd_path = "measured_calibrated"
        cfg.robot.physics_dt_s = 0.001
        cfg.robot.control_dt_s = 0.01
        cfg.domain_rand.added_mass_kg_range = (0.0, 0.0)
        cfg.np3o.num_envs = 512

        env = create_eth_normal_hit_env(cfg)
        dummy_r9_args, _ = _r9_ap().parse_known_args(["--output", str(args.output)])
        hook_state = install_phase2_r9_v2_hooks(env, dummy_r9_args)
        hook_state["shaping_enabled"] = False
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

        t0 = time.perf_counter()
        dev_val_panel = build_fixed_dev_val_panel(cfg, count=128, seed=999123)
        s1 = evaluate_s1_guarded(env, agent.actor, dev_val_panel, hook_state)
        s3_by_seed = {}
        for sd_i in args.seeds:
            s3 = evaluate_s3_multishot_guarded(env, agent.actor, hook_state, seed=int(sd_i), ticks=int(args.ticks))
            s3_by_seed[str(sd_i)] = s3
            print(
                f"[S3 AUDIT seed={sd_i}] fall={s3['s3_fall_envs']}/512 ({s3['s3_fall_rate']*100:.2f}%) "
                f"leg={s3['s3_legal_rate']*100:.1f}% z|l={s3['s3_zone_given_legal']*100:.1f}% ori={s3['s3_ori_deg']:.1f}deg "
                f"armPk={s3['s3_post_arm_cons_pk']:.2f}A({s3['s3_arm_gt8p5_ms']:.0f}ms) "
                f"legPk={s3['s3_post_leg_abs_pk']:.2f}/{s3['s3_post_leg_cons_pk']:.2f}A "
                f"(gt42={s3['s3_leg_abs_gt42_ms']:.0f}/{s3['s3_leg_cons_gt42_ms']:.0f}ms) "
                f"s12={s3['s3_max_sum12_nm']:.1f}Nm lim={s3['s3_arm_lim_pct']:.1f}%/{s3['s3_leg_lim_pct']:.1f}%",
                flush=True,
            )

        out = {
            "schema": "phase2-apples-to-apples-s3-audit-v1",
            "ckpt": str(args.ckpt),
            "base_config": str(args.base_config),
            "wall_s": round(time.perf_counter() - t0, 1),
            "s1": s1,
            "s3_by_seed": s3_by_seed,
        }
        (args.output / "s3_audit.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"[S3 AUDIT DONE] -> {args.output / 's3_audit.json'}", flush=True)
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
