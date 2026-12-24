#!/usr/bin/env python3
"""Exact 16 kHz verification probe for `RunningJumpBridge v5` across settled & high-momentum entries."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bridge-ckpt", type=Path, required=True)
    ap.add_argument("--calf-nm", type=float, default=32.0)
    ap.add_argument("--clamp-pos-err-m", type=float, default=0.35)
    ap.add_argument("--physics-dt", type=float, default=6.25e-5)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    _ = AppLauncher(args).app

    from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi
    from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset, load_racket
    from quadsmash.tasks.stand.jump_env import JumpEnv, JumpEnvCfg
    from clean_highjump_controller import (
        Go2BMS69SoCGuard, apply_robot_usd_override, resolve_robot_usd_override,
    )
    from fast_crouch_bridge_runner import FastCrouchBridgeRunner

    device = torch.device("cuda:0")
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    # (name, dx0, dy0, vx0, vy0, dyaw_deg, T_ep)
    cases = [
        ("settled_d0_T30",   0.00,  0.00,  0.00,  0.00,  0.0, 30),
        ("settled_d0_T22",   0.00,  0.00,  0.00,  0.00,  0.0, 22),
        ("med_fwd_18cm",    -0.18,  0.00, +0.65,  0.00,  0.0, 30),
        ("med_bwd_18cm",    +0.18,  0.00, -0.55,  0.00,  0.0, 30),
        ("med_latL_18cm",    0.00, +0.18,  0.00, -0.60, +5.0, 30),
        ("med_latR_18cm",    0.00, -0.18,  0.00, +0.60, -5.0, 30),
        ("hi_fwd_30cm",     -0.30,  0.00, +1.05,  0.00, +6.0, 30),
        ("hi_latL_28cm",     0.00, +0.28,  0.00, -0.90, -8.0, 30),
        ("hi_latR_28cm",     0.00, -0.28,  0.00, +0.90, +8.0, 30),
        ("hi_diag_30cm",    -0.21, +0.21, +0.75, -0.75, +9.0, 30),
        ("fast_mov_T22",    -0.15, +0.10, +0.55, -0.40, +5.0, 22),
        ("slow_mov_T34",    -0.25, -0.15, +0.85, +0.50, -6.0, 34),
    ]
    N = len(cases)

    racket = load_racket()
    cfg = JumpEnvCfg()
    cfg.robot.spawn.usd_path = str(exec_root / racket["output_asset"])
    apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))
    cfg = apply_neutral_arm_reset(cfg)
    cfg.scene.num_envs = N
    cfg.scene.env_spacing = 0.0
    cfg.ground_size_m = (128.0, 128.0, 0.1)
    cfg.sim.device = "cuda:0"
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = int(round(0.01 / cfg.sim.dt))
    cfg.sim.render_interval = cfg.decimation
    cfg.episode_length_s = 2.0
    cfg.event_goal_enabled = False
    cfg.seed = 20261210

    class FullRangeJumpEnv(JumpEnv):
        """Matches SuperMimicEnvV1 exact full-range [-1, 1] -> [q_min, q_max] action decoding."""
        def _pre_physics_step(self, actions: torch.Tensor):
            act = actions.clamp(-1.0, 1.0)
            self._record_action(act)
            lim = self.robot.data.joint_pos_limits[:, self.joint_ids]
            q_des = lim[..., 0] + 0.5 * (act + 1.0) * (lim[..., 1] - lim[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = q_des

    env = FullRangeJumpEnv(cfg)
    leg_ids = list(env.joint_ids[:12])
    kp = env.robot.data.default_joint_stiffness.clone()
    kd = env.robot.data.default_joint_damping.clone()
    eff = env.robot.data.joint_effort_limits.clone()
    kp[:, leg_ids] = 25.0; kd[:, leg_ids] = 0.50
    eff[:, leg_ids[:8]] = 23.5; eff[:, leg_ids[8:12]] = float(args.calf_nm)
    env.robot.write_joint_stiffness_to_sim(kp)
    env.robot.write_joint_damping_to_sim(kd)
    env.robot.write_joint_effort_limit_to_sim(eff)
    leg_act = env.robot.actuators.get("legs")
    if leg_act is not None:
        for attr in ("effort_limit_sim", "effort_limit"):
            buf = getattr(leg_act, attr, None)
            if buf is not None:
                buf.copy_(eff[:, leg_act.joint_indices])

    bridge = FastCrouchBridgeRunner(args.bridge_ckpt, N, device)
    bms_guard = Go2BMS69SoCGuard(N, leg_ids, device, dt_s=0.01)
    default_q = env.robot.data.default_joint_pos[0, env.joint_ids].clone()
    limits = env.robot.data.joint_pos_limits[0, env.joint_ids].clone()
    ax, ay = bridge.anchor_xy

    with torch.inference_mode():
        env.reset()
        root = env.robot.data.default_root_state.clone()
        root[:, :3] += env.scene.env_origins
        t_ep_t = torch.tensor([c[6] for c in cases], dtype=torch.long, device=device)
        for i, (_, dx0, dy0, vx0, vy0, dyaw_d, _) in enumerate(cases):
            root[i, 0] = env.scene.env_origins[i, 0] + ax + dx0
            root[i, 1] = env.scene.env_origins[i, 1] + ay + dy0
            root[i, 2] = env.scene.env_origins[i, 2] + 0.323
            dyr = math.radians(dyaw_d)
            root[i, 3] = math.cos(0.5 * dyr); root[i, 4] = 0.0; root[i, 5] = 0.0; root[i, 6] = math.sin(0.5 * dyr)
            root[i, 7] = vx0; root[i, 8] = vy0; root[i, 9:] = 0.0
        env.robot.write_root_state_to_sim(root)
        env.robot.write_joint_state_to_sim(env.robot.data.default_joint_pos.clone(), torch.zeros_like(env.robot.data.default_joint_pos))
        bridge.reset(); bms_guard.reset()
        bridge.t_ep.copy_(t_ep_t)

        fell = torch.zeros(N, dtype=torch.bool, device=device)
        end_pos = np.zeros((N, 3)); end_v = np.zeros((N, 3)); end_qrmse = np.zeros(N); end_yaw = np.zeros(N)
        t0 = time.perf_counter()
        for tk in range(int(t_ep_t.max().item())):
            active = tk < t_ep_t
            act = bridge.step_action(env, default_q, limits, active_mask=active, clamp_pos_err_m=args.clamp_pos_err_m)
            env.step(act)
            bms_guard.update(env.robot.data.applied_torque, active_mask=active)
            bf = sum(s.data.force_matrix_w.norm(dim=-1).sum((1, 2)) for s in env.ground_sensors)
            fell |= active & ((bf > 1.0) | (env.robot.data.root_pos_w[:, 2] < 0.120))

            done_now = (tk + 1) == t_ep_t
            if bool(done_now.any()):
                d = env.robot.data
                rloc = d.root_link_pos_w - env.scene.env_origins
                _, _, yw = euler_xyz_from_quat(d.root_link_quat_w)
                ref_lq = bridge.ref_leg_q[bridge.t_ref]
                for i in torch.where(done_now)[0].cpu().tolist():
                    end_pos[i] = rloc[i].cpu().numpy()
                    end_v[i] = d.root_com_lin_vel_w[i].cpu().numpy()
                    end_qrmse[i] = float((d.joint_pos[i, env.joint_ids[:12]] - ref_lq).square().mean().sqrt().item())
                    end_yaw[i] = math.degrees(float(wrap_to_pi(yw[i]).item()))

        bms = bms_guard.summary_dict()
        print(f"\n[EXACT 16 kHz BRIDGE PROBE] ckpt={args.bridge_ckpt.name} | calf={args.calf_nm:.1f}Nm | wall={time.perf_counter()-t0:.1f}s")
        print(f"  BMS safe: {bms['bms_69soc_safe_count']}/{N} | pk12={bms['peak_sum12_tau_nm']}Nm | gt230={bms['max_cont_gt230nm_ms']}ms | falls={int(fell.sum())}/{N}")
        print(f"  {'Case':16s} | {'T_ep':>4s} | {'err_xy':>7s} | {'z_end':>6s} | {'v_end':>6s} | {'vz_end':>6s} | {'q_rmse':>6s} | {'yaw':>6s} | {'fall'}")
        print("  " + "-" * 86)
        for i, (nm, *_, tep) in enumerate(cases):
            exy = math.hypot(end_pos[i, 0] - ax, end_pos[i, 1] - ay)
            vxy = math.hypot(end_v[i, 0], end_v[i, 1])
            print(
                f"  {nm:16s} | {tep:4d} | {exy*100:5.1f}cm | {end_pos[i,2]:6.3f} | {vxy:5.2f}m | {end_v[i,2]:+6.2f} | "
                f"{end_qrmse[i]:6.3f} | {end_yaw[i]:+5.1f}° | {'YES' if bool(fell[i]) else 'no'}"
            )
    os._exit(0)


if __name__ == "__main__":
    main()
