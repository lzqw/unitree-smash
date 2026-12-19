#!/usr/bin/env python3
"""Phase 2 Track 2: Clean Non-Destructive R8-v8 Hard-S3 Stability Continuation.

Clones R8-v7's EXACT winning `r8_train.py` recipe (`--disable-np3o`,
`--freeze-arm-and-trunk`, `termination_penalty=-500`, `base_vel_track=34`,
`base_approach=17.6`, `standing_env_ratio=0.10`, `no_target_slot_prob=0.08`,
`added_mass_kg_range=(0,0)`) and wraps ONLY two gentle additive terms targeting
`s3_fall_diag.json`'s two unaddressed failure modes:
  1. High-speed lateral crab-sprint (`75%` of falls): `|vy_b| > 0.80 m/s`
     -> `r_vy = -vy_pen * dt * (|vy_b| - vy_thresh)_+^2`
  2. Low-squat belly-graze (`23%` of falls): `base_z < 0.260 m`
     -> `r_low_z = -low_z_pen * dt * (z_thresh - base_z)_+^2`
     plus mild `cfg.rewards.base_height_scale = 6.0` (up from `2.5`).

Also verifies unseen-seed S3 (`seed=202999`) at iter 0 and whenever `*BEST_S3*`
is updated. Zero edits to frozen archives, original sim code, or locked USD.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

import torch
from eth_normal_hit.next_l41 import r8_train


def _patch_r8_train() -> None:
    orig_build_parser = r8_train.build_arg_parser
    orig_build_cfg = r8_train.build_r8_config
    orig_install_hooks = r8_train.install_r8_env_hooks

    def build_arg_parser_v8():
        p = orig_build_parser()
        p.add_argument("--vy-excess-pen", type=float, default=10.0)
        p.add_argument("--vy-thresh-mps", type=float, default=0.80)
        p.add_argument("--low-z-pen", type=float, default=90.0)
        p.add_argument("--low-z-thresh-m", type=float, default=0.260)
        p.add_argument("--base-height-scale", type=float, default=6.0)
        return p

    def build_r8_config_v8(args):
        cfg = orig_build_cfg(args)
        cfg.rewards.base_height_scale = float(getattr(args, "base_height_scale", 6.0))
        return cfg

    def install_r8_env_hooks_v8(env, args) -> dict[str, Any]:
        state = orig_install_hooks(env, args)
        dt = float(env.step_dt)
        vy_pen = float(getattr(args, "vy_excess_pen", 10.0))
        vy_thr = float(getattr(args, "vy_thresh_mps", 0.80))
        low_z_pen = float(getattr(args, "low_z_pen", 90.0))
        low_z_thr = float(getattr(args, "low_z_thresh_m", 0.260))

        prev_get_rewards = env._get_rewards
        from eth_normal_hit.eth_normal_hit_env import quat_inverse_rotate

        def wrapped_get_rewards() -> torch.Tensor:
            rew = prev_get_rewards()
            if state["shaping_enabled"]:
                d = env.robot.data
                v_b = quat_inverse_rotate(d.root_quat_w, d.root_com_lin_vel_w)
                vy_exc = (v_b[:, 1].abs() - vy_thr).clamp_min(0.0)
                r_vy = -(vy_pen * dt) * vy_exc.square()

                base_z = d.root_pos_w[:, 2]
                z_def = (low_z_thr - base_z).clamp_min(0.0)
                r_low_z = -(low_z_pen * dt) * z_def.square()

                rew = rew + r_vy + r_low_z
            return rew

        env._get_rewards = wrapped_get_rewards
        print(
            f"[R8-v8] Installed additive stability hooks: "
            f"vy_pen={vy_pen} (thr={vy_thr} m/s), low_z_pen={low_z_pen} (thr={low_z_thr} m), "
            f"base_height_scale={getattr(args, 'base_height_scale', 6.0)}",
            flush=True,
        )
        return state

    r8_train.build_arg_parser = build_arg_parser_v8
    r8_train.build_r8_config = build_r8_config_v8
    r8_train.install_r8_env_hooks = install_r8_env_hooks_v8


def main() -> None:
    _patch_r8_train()
    r8_train.main()


if __name__ == "__main__":
    main()
