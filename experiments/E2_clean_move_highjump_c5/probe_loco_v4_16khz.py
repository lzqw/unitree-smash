#!/usr/bin/env python3
"""Exact 16 kHz verification probe for `loco_v4_sprint` over 1.46 s simultaneous walk budget.

Measures exact 16 kHz displacement, settling accuracy, standing height z0, tilt, L/R symmetry,
body falls, and Go2 BMS 69% SoC compliance across forward/backward/lateral/diagonal/zero spawns
(plus optional yaw-assisted diagonal sprint comparison).
"""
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
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
for p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE), str(EXP1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def main() -> None:
    from isaaclab.app import AppLauncher
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--loco-ckpt", type=Path, required=True)
    ap.add_argument("--duration-s", type=float, default=1.46)
    ap.add_argument("--vx-fwd", type=float, default=1.65)
    ap.add_argument("--vx-bwd", type=float, default=1.20)
    ap.add_argument("--vy-max", type=float, default=1.15)
    ap.add_argument("--wz-max", type=float, default=1.85)
    ap.add_argument("--calf-nm", type=float, default=35.0)
    ap.add_argument("--kp-xy", type=float, default=3.60)
    ap.add_argument("--kd-xy", type=float, default=0.28)
    ap.add_argument("--ki-xy", type=float, default=1.80)
    ap.add_argument("--yaw-sprint", action="store_true")
    ap.add_argument("--physics-dt", type=float, default=6.25e-5)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    _ = AppLauncher(args).app

    from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi
    from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset, load_racket
    from quadsmash.tasks.stand.jump_env import JumpEnv, JumpEnvCfg
    from quadsmash.tasks.stand.observation_contract import inverse_rotate
    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from clean_highjump_controller import (
        Go2BMS69SoCGuard, apply_robot_usd_override, resolve_robot_usd_override,
    )

    device = torch.device("cuda:0")
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    # 12 canonical simultaneous-sprint test scenarios (target = (0.7924, 0.0098), yaw = 0)
    # Name, (dx0, dy0) relative to target (so robot must move by (-dx0, -dy0))
    scenarios = [
        ("d0_idle",        ( 0.00,  0.00)),
        ("zoneA_fwd_0.25", (-0.25,  0.00)),
        ("zoneA_latL_0.25",( 0.00, +0.25)),
        ("zoneA_latR_0.25",( 0.00, -0.25)),
        ("zoneB_fwd_0.75", (-0.75,  0.00)),
        ("zoneB_bwd_0.45", (+0.45,  0.00)),
        ("zoneB_latL_0.75",( 0.00, +0.75)),
        ("zoneB_latR_0.75",( 0.00, -0.75)),
        ("zoneC_fwd_1.25", (-1.25,  0.00)),
        ("zoneC_latL_1.25",( 0.00, +1.25)),
        ("zoneC_latR_1.25",( 0.00, -1.25)),
        ("zoneC_diag_1.25",(-0.884, +0.884)),
        ("zoneC_diagR_1.25",(-0.884, -0.884)),
        ("zoneC_fwd_1.55", (-1.55,  0.00)),
        ("zoneC_bwd_1.00", (+1.00,  0.00)),
        ("zoneC_latL_1.00",( 0.00, +1.00)),
    ]
    N = len(scenarios)

    racket = load_racket()
    cfg = JumpEnvCfg()
    cfg.robot.spawn.usd_path = str(exec_root / racket["output_asset"])
    active_usd = apply_robot_usd_override(cfg, resolve_robot_usd_override("measured_calibrated"))
    cfg = apply_neutral_arm_reset(cfg)
    cfg.scene.num_envs = N
    cfg.scene.env_spacing = 0.0
    cfg.ground_size_m = (128.0, 128.0, 0.1)
    cfg.sim.device = "cuda:0"
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = int(round(0.01 / cfg.sim.dt))
    cfg.sim.render_interval = cfg.decimation
    cfg.episode_length_s = 5.0
    cfg.event_goal_enabled = False
    cfg.seed = 20261209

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
    kp[:, leg_ids] = 25.0
    kd[:, leg_ids] = 0.50
    eff[:, leg_ids[:8]] = 23.5
    eff[:, leg_ids[8:12]] = float(args.calf_nm)
    env.robot.write_joint_stiffness_to_sim(kp)
    env.robot.write_joint_damping_to_sim(kd)
    env.robot.write_joint_effort_limit_to_sim(eff)
    leg_act = env.robot.actuators.get("legs")
    if leg_act is not None:
        for attr in ("effort_limit_sim", "effort_limit"):
            buf = getattr(leg_act, attr, None)
            if buf is not None:
                buf.copy_(eff[:, leg_act.joint_indices])
        if getattr(leg_act, "stiffness", None) is not None:
            leg_act.stiffness.copy_(kp[:, leg_act.joint_indices])
        if getattr(leg_act, "damping", None) is not None:
            leg_act.damping.copy_(kd[:, leg_act.joint_indices])

    bms_guard = Go2BMS69SoCGuard(N, leg_ids, device, dt_s=0.01)

    loco_cfg = BasicLocomotionConfig(
        kp_x=args.kp_xy, kd_x=args.kd_xy, vx_max_fwd=args.vx_fwd, vx_max_bwd=args.vx_bwd,
        kp_y=args.kp_xy, kd_y=args.kd_xy, vy_max=args.vy_max,
        ki_xy=args.ki_xy, i_max_mps=0.18, i_radius_m=0.18,
        kp_yaw=2.80, kd_yaw=0.22, wz_max=args.wz_max,
        deadband_pos_m=0.008, deadband_yaw_rad=0.020,
        ramp_delay_s=0.00, ramp_duration_s=0.06,
        walk_actor_gain=1.0, thigh_offset_rad=0.0, calf_offset_rad=0.0,
        arm_prepose_mode="neutral", settle_leg_blend_alpha=0.0,
    )
    loco = BasicLocomotionPolicy(N, device, cfg=loco_cfg, locomotion_checkpoint=args.loco_ckpt)

    default_q = env.robot.data.default_joint_pos[0, env.joint_ids].clone()
    limits = env.robot.data.joint_pos_limits[0, env.joint_ids].clone()
    foot_ids_ord, foot_names_ord = env.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
    sensor_names = list(env.feet_contact.body_names)
    sensor_perm = torch.tensor([sensor_names.index(nm) for nm in foot_names_ord], dtype=torch.long, device=device)

    ax, ay = 0.7924, 0.0098
    tgt_xy = torch.tensor([[ax, ay]], device=device).expand(N, 2).clone()
    tgt_yaw = torch.zeros(N, device=device)

    with torch.inference_mode():
        env.reset()
        root = env.robot.data.default_root_state.clone()
        root[:, :3] += env.scene.env_origins
        for i, (_, (dx0, dy0)) in enumerate(scenarios):
            root[i, 0] = env.scene.env_origins[i, 0] + ax + dx0
            root[i, 1] = env.scene.env_origins[i, 1] + ay + dy0
        env.robot.write_root_state_to_sim(root)
        env.robot.write_joint_state_to_sim(env.robot.data.default_joint_pos.clone(), torch.zeros_like(env.robot.data.default_joint_pos))
        loco.reset(); bms_guard.reset()

        ticks = int(round(args.duration_s / 0.01))
        fell = torch.zeros(N, dtype=torch.bool, device=device)
        pk_spd = torch.zeros(N, device=device)
        pk_tau12 = torch.zeros(N, device=device)
        t0 = time.perf_counter()

        for tk in range(ticks):
            d = env.robot.data
            q = d.root_link_quat_w
            omega = d.root_com_ang_vel_w
            vel_w = d.root_com_lin_vel_w - torch.linalg.cross(
                omega, inverse_rotate(torch.cat((q[:, :1], -q[:, 1:]), -1), d.body_com_pos_b[:, 0])
            )
            v_b = inverse_rotate(q, vel_w)
            w_b = inverse_rotate(q, omega)
            g_b = d.projected_gravity_b
            leg_q_off = (d.joint_pos - d.default_joint_pos)[:, env.joint_ids[:12]]
            arm_q_off = (d.joint_pos - d.default_joint_pos)[:, env.joint_ids[12:]]
            leg_qd = d.joint_vel[:, env.joint_ids[:12]]
            fc = (env.feet_contact.data.net_forces_w.norm(dim=-1)[:, sensor_perm] > 1.0).float()

            pub = torch.zeros((N, 69), device=device)
            pub[:, 0:3] = v_b; pub[:, 3:6] = w_b; pub[:, 6:9] = g_b
            pub[:, 9:21] = leg_q_off; pub[:, 21:27] = arm_q_off
            pub[:, 27:39] = leg_qd; pub[:, 57:61] = fc

            rloc = d.root_link_pos_w - env.scene.env_origins
            eff_tgt_yaw = tgt_yaw
            if args.yaw_sprint:
                t_rem_walk = args.duration_s - tk * 0.01
                d_vec = tgt_xy - rloc[:, :2]
                pos_err_now = d_vec.norm(dim=-1)
                use_turn = (pos_err_now > 0.35) & (t_rem_walk > 0.48) & (d_vec[:, 1].abs() > 0.45 * d_vec[:, 0].abs() + 0.10)
                phi_go = torch.atan2(d_vec[:, 1], d_vec[:, 0].clamp_min(0.15)).clamp(-math.radians(55.0), math.radians(55.0))
                eff_tgt_yaw = torch.where(use_turn, phi_go, tgt_yaw)
            act_norm, _ = loco.act(
                public_obs=pub, root_xy=rloc[:, :2], root_yaw=yaw_from_quat_wxyz(q),
                target_xy=tgt_xy, target_yaw=eff_tgt_yaw,
                default_joint_pos=default_q, joint_limits=limits,
            )
            env.step(act_norm)

            d = env.robot.data
            tau_all = d.applied_torque
            bms_guard.update(tau_all)
            s12 = tau_all[:, leg_ids].abs().sum(dim=-1)
            pk_tau12 = torch.maximum(pk_tau12, s12)
            pk_spd = torch.maximum(pk_spd, d.root_com_lin_vel_w[:, :2].norm(dim=-1))
            roll, pitch, _ = euler_xyz_from_quat(d.root_quat_w)
            bf = sum(s.data.force_matrix_w.norm(dim=-1).sum((1, 2)) for s in env.ground_sensors)
            fell |= (d.root_pos_w[:, 2] < 0.18) | (wrap_to_pi(roll).abs() > 0.65) | (wrap_to_pi(pitch).abs() > 0.65) | (bf > 1.0)

        d = env.robot.data
        rloc = d.root_link_pos_w - env.scene.env_origins
        roll, pitch, yaw = euler_xyz_from_quat(d.root_quat_w)
        tilt_deg = torch.rad2deg(torch.hypot(wrap_to_pi(roll), wrap_to_pi(pitch)))
        yaw_deg = torch.rad2deg(wrap_to_pi(yaw))
        v_end = d.root_com_lin_vel_w[:, :2].norm(dim=-1)
        bms = bms_guard.summary_dict()

        print(f"\n[EXACT 16 kHz PROBE] ckpt={args.loco_ckpt.name} | dur={args.duration_s:.2f}s | calf={args.calf_nm:.1f}Nm | wall={time.perf_counter()-t0:.1f}s")
        print(f"  BMS 69% SoC safe: {bms['bms_69soc_safe_count']}/{N} | peak_sum12={bms['peak_sum12_tau_nm']} Nm | max_cont_gt230ms={bms['max_cont_gt230nm_ms']} ms | falls={int(fell.sum())}/{N}")
        print(f"  {'Scenario':18s} | {'d0(m)':>5s} | {'moved':>6s} | {'err_xy':>7s} | {'dx_end':>7s} | {'dy_end':>7s} | {'v_pk':>5s} | {'v_end':>5s} | {'z_end':>6s} | {'tilt':>5s} | {'yaw':>5s} | {'pk12':>5s} | {'fall'}")
        print("  " + "-" * 116)
        for i, (nm, (dx0, dy0)) in enumerate(scenarios):
            d0 = math.hypot(dx0, dy0)
            px, py, pz = float(rloc[i, 0]), float(rloc[i, 1]), float(rloc[i, 2])
            moved = math.hypot(px - (ax + dx0), py - (ay + dy0))
            ex, ey = px - ax, py - ay
            err = math.hypot(ex, ey)
            print(
                f"  {nm:18s} | {d0:5.2f} | {moved:5.2f}m | {err*100:5.1f}cm | {ex*100:+6.1f} | {ey*100:+6.1f} | "
                f"{float(pk_spd[i]):5.2f} | {float(v_end[i]):5.2f} | {pz:6.3f} | {float(tilt_deg[i]):4.1f}° | "
                f"{float(yaw_deg[i]):+4.1f}° | {float(pk_tau12[i]):5.1f} | {'YES' if bool(fell[i]) else 'no'}"
            )
    os._exit(0)


if __name__ == "__main__":
    main()
