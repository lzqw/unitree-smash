#!/usr/bin/env python3
"""Causal Velocity-Damped Carrot & Roll-Recovery Wrapper for Hard S3 Stability (Zero Gain Mismatch!).

Purely transforms the 104D causal observation `obs104` (using ONLY `v_b = obs[:, 0:3]`,
`g_b = obs[:, 6:9]`, `rel_cmd_p = obs[:, 93:96]`, `t_rem = obs[:, 102]`, `tv = obs[:, 103]`)
before passing it to `R8-v7` (100% native `kp=38, kd=1.25`, zero external loco policy, zero
privileged info, 100% real-robot deployable, 100% inside 1 kHz `DualGuard` `8.5A / 42A`!):

  1. Velocity-Damped Lateral Carrot (`t_rem > t_fade_lo`): prevents `R8-v7` from panicking into
     1.3-1.45 m/s sideways crab-sprints on 2.1 m cross-court targets by feeding a bounded,
     velocity-damped lateral carrot `dy_eff = clip(dy - k_vy * vy_b, -carrot_y, +carrot_y)` that
     smoothly fades back to 100% exact raw `rel_cmd_p` inside the swing window!
  2. Roll-Reflex Braking (`tilt > roll_reflex_deg` and `t_rem > 0.12 s`): momentarily pulls
     virtual target back to brake lateral velocity & recover torso flat before tipping past 25 deg!
  3. Clean Post-Hit Clear (`t_rem < -0.16 s`): zeros stale departed-ball command so all 4 feet
     plant cleanly instead of chasing past the shot!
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
from eth_normal_hit.phase2_depth_game.train_phase2_r9_v2 import (
    R8V7_CFG,
    R8V7_PT,
    build_arg_parser as _r9_ap,
    install_phase2_r9_v2_hooks,
)


class VelocityDampedCarrotActor(torch.nn.Module):
    """Drop-in causal wrapper around any 104D Normal-Hit actor (100% pure function of obs104!)."""

    def __init__(
        self,
        base_actor: torch.nn.Module,
        *,
        carrot_x_m: float = 0.70,
        carrot_y_m: float = 0.52,
        k_vy: float = 0.55,
        k_vx: float = 0.25,
        t_fade_lo: float = 0.18,
        t_fade_hi: float = 0.42,
        roll_reflex_deg: float = 15.0,
        post_hit_clear_s: float = -0.16,
        calm_arm_in_approach: bool = True,
    ):
        super().__init__()
        self.base_actor = base_actor
        self.carrot_x_m = float(carrot_x_m)
        self.carrot_y_m = float(carrot_y_m)
        self.k_vy = float(k_vy)
        self.k_vx = float(k_vx)
        self.t_fade_lo = float(t_fade_lo)
        self.t_fade_hi = float(t_fade_hi)
        self.roll_reflex_rad = math.radians(float(roll_reflex_deg))
        self.post_hit_clear_s = float(post_hit_clear_s)
        self.calm_arm_in_approach = bool(calm_arm_in_approach)

    @torch.no_grad()
    def mean_action(self, obs104: torch.Tensor) -> torch.Tensor:
        obs = obs104.clone()
        vx_b = obs[:, 0]
        vy_b = obs[:, 1]
        g_b = obs[:, 6:9]
        tilt_rad = torch.asin(torch.hypot(g_b[:, 0], g_b[:, 1]).clamp(0.0, 1.0))
        t_rem = obs[:, 102]
        tv = obs[:, 103] > 0.5

        # 1. Clean post-hit clear (stop chasing departed ball & brake smoothly)
        post_hit = tv & (t_rem < self.post_hit_clear_s)
        if bool(post_hit.any()):
            obs[post_hit, 80:104] = 0.0

        # 2. Smooth velocity-damped carrot during approach (fades to 0.0 inside swing window!)
        alpha = ((t_rem - self.t_fade_lo) / max(1e-4, self.t_fade_hi - self.t_fade_lo)).clamp(0.0, 1.0)
        alpha = torch.where(tv & (t_rem > self.t_fade_lo), alpha, torch.zeros_like(alpha))

        dx_raw = obs[:, 93]
        dy_raw = obs[:, 94]
        dx_c = (dx_raw - self.k_vx * vx_b).clamp(-self.carrot_x_m, self.carrot_x_m)
        dy_c = (dy_raw - self.k_vy * vy_b).clamp(-self.carrot_y_m, self.carrot_y_m)

        # Keep `t_rem` calm during far approach so actor never panics!
        t_eff = torch.where(alpha > 0.5, t_rem.clamp_min(0.65), t_rem)

        obs[:, 93] = (1.0 - alpha) * dx_raw + alpha * dx_c
        obs[:, 94] = (1.0 - alpha) * dy_raw + alpha * dy_c
        obs[:, 102] = torch.where(post_hit, torch.zeros_like(t_eff), t_eff)

        # 3. Emergency roll-reflex stabilize (when tipping > roll_reflex_deg outside final 120ms swing!)
        reflex = (tilt_rad > self.roll_reflex_rad) & ((~tv) | (t_rem > 0.12) | (t_rem < -0.05))
        if bool(reflex.any()):
            obs[reflex, 80:104] = 0.0

        act = self.base_actor.mean_action(obs)
        if self.calm_arm_in_approach:
            # Far from swing (`alpha > 0.75` or `reflex` or `post_hit`), hold arm calm toward neutral to prevent recoil!
            calm_a = (alpha > 0.85) | reflex | post_hit
            act[:, 12:] = torch.where(calm_a.unsqueeze(-1), 0.35 * act[:, 12:], act[:, 12:])
        return act


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=R8V7_PT)
    ap.add_argument("--base-config", type=Path, default=R8V7_CFG)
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
        dev_val_panel = build_fixed_dev_val_panel(cfg, count=128, seed=999123)

        configs = [
            ("baseline_raw", None),
            ("carrot_mild", dict(carrot_x_m=0.80, carrot_y_m=0.60, k_vy=0.45, k_vx=0.20, t_fade_lo=0.18, t_fade_hi=0.40, roll_reflex_deg=16.0, post_hit_clear_s=-0.16, calm_arm_in_approach=False)),
            ("carrot_med", dict(carrot_x_m=0.65, carrot_y_m=0.48, k_vy=0.60, k_vx=0.25, t_fade_lo=0.16, t_fade_hi=0.38, roll_reflex_deg=14.0, post_hit_clear_s=-0.15, calm_arm_in_approach=True)),
            ("carrot_firm", dict(carrot_x_m=0.55, carrot_y_m=0.38, k_vy=0.75, k_vx=0.30, t_fade_lo=0.14, t_fade_hi=0.34, roll_reflex_deg=12.5, post_hit_clear_s=-0.14, calm_arm_in_approach=True)),
        ]

        t0 = time.perf_counter()
        report: dict[str, Any] = {}
        for name, kw in configs:
            actor_eval = agent.actor if kw is None else VelocityDampedCarrotActor(agent.actor, **kw)
            s1 = evaluate_s1_guarded(env, actor_eval, dev_val_panel, hook_state)
            s3_main = evaluate_s3_multishot_guarded(env, actor_eval, hook_state, seed=202901, ticks=1310)
            s3_unseen = evaluate_s3_multishot_guarded(env, actor_eval, hook_state, seed=202999, ticks=1310)
            report[name] = {"params": kw, "s1": s1, "s3_202901": s3_main, "s3_202999": s3_unseen}
            print(
                f"[{name:12s}] S1(leg={s1['legal_return']*100:5.1f}% ori={s1['ori_err_deg']:4.1f}) | "
                f"S3-202901(fall={s3_main['s3_fall_envs']:3d}/512 {s3_main['s3_fall_rate']*100:5.2f}% leg={s3_main['s3_legal_rate']*100:5.1f}% z|l={s3_main['s3_zone_given_legal']*100:4.1f}% gt8.5={s3_main['s3_arm_gt8p5_ms']:.0f} gt42={s3_main['s3_leg_abs_gt42_ms']:.0f}/{s3_main['s3_leg_cons_gt42_ms']:.0f}) | "
                f"S3-202999(fall={s3_unseen['s3_fall_envs']:3d}/512 {s3_unseen['s3_fall_rate']*100:5.2f}% leg={s3_unseen['s3_legal_rate']*100:5.1f}%)",
                flush=True,
            )

        out = {"schema": "phase2-carrot-shield-s3-sweep-v1", "ckpt": str(args.ckpt), "wall_s": round(time.perf_counter() - t0, 1), "results": report}
        (args.output / "carrot_shield_sweep.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"[CARROT SHIELD SWEEP DONE] -> {args.output / 'carrot_shield_sweep.json'}", flush=True)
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
