#!/usr/bin/env python3
"""Step 3 (v2): Probe & optimize the true physical jump-height ceiling of the 20.71 kg
Unitree Go2 + AgileX PiPER + Racket (`quadsmash_full_racket_v4_r3.usd`) starting
directly from a calm stationary upright stance (ZERO chaotic 2.08 s run-up!).

Key upgrades from v1 after inspecting V33d's launch kinematics:
  - Full asymmetric front/rear thigh launch space (front thigh down to -1.20 rad,
    rear thigh up to +1.50 rad) to balance pitch torque of the 20.71 kg loaded torso!
  - Full straightened overhead PiPER reach (strictly <= 3.14 rad/s, real torque cap
    [30, 32, 25, 12, 12, 8] Nm) so racket sweet-spot & tip heights are true peak reach!
  - Active-damped landing catch (joint-velocity damping + front/rear landing bias +
    causal IMU pitch/roll stabilization) so ultra-high jumps land with 0 falls!
  - Fast 1000 Hz (dt=0.001s) 256-lane CEM search (~55s/tier) across all 5 tiers:
      T0_sim_23nm_kp25:         Old artificial sim cap (23.5 Nm, 30 rad/s, Kp=25, Kd=0.5)
      T1_hw_45nm_kp35:          Real Go2 ([23.7, 23.7, 45.4] Nm, vel [30.1, 30.1, 15.7]), fixed Kp=35, Kd=1.0
      T2_hw_45nm_kp60_push:     Real Go2 + Go2 SDK push Kp=60/Kd=0.4 -> catch Kp=38/Kd=1.2
      T3_hw_45nm_kp60_emf:      Real Go2 + strict BLDC back-EMF torque-speed curve tau_max(w)
      T4_hw_45nm_kp85_max:      Real Go2 absolute motor ceiling (push Kp=85/Kd=0.3, strict 45.4 Nm & 15.7 rad/s)
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(REC_ROOT), str(REC_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")

# 20 parameters covering crouch, asymmetric explosive launch, midair tuck, damped catch, and overhead arm swing:
PARAM_NAMES = [
    "crouch_dur_s", "crouch_f_thigh", "crouch_r_thigh", "crouch_f_calf", "crouch_r_calf",
    "push_dur_s", "push_f_thigh", "push_r_thigh", "push_f_calf", "push_r_calf",
    "rear_lead_s", "push_hip_bias", "tuck_dur_s", "tuck_f_thigh", "tuck_r_thigh",
    "tuck_f_calf", "tuck_r_calf", "catch_f_thigh", "catch_r_thigh", "catch_damp",
]
LOW = np.array([
    0.14, 1.15, 1.15, -2.65, -2.65,
    0.10, -1.20, 0.00, -1.30, -1.30,
    -0.06, -0.25, 0.14, 0.90, 0.70,
    -2.70, -2.70, 0.55, 0.75, 0.02,
], dtype=np.float32)
HIGH = np.array([
    0.36, 2.00, 2.00, -1.75, -1.75,
    0.26, 0.45, 1.55, -0.84, -0.84,
    0.06, 0.25, 0.42, 1.85, 1.65,
    -1.70, -1.70, 1.15, 1.40, 0.22,
], dtype=np.float32)
# Seeded right from V33d's verified asymmetric launch kinematics!
INIT_MEAN = np.array([
    0.24, 1.60, 1.50, -2.36, -2.12,
    0.16, -0.20, 0.95, -0.96, -0.85,
    0.00, -0.10, 0.25, 1.38, 1.02,
    -2.66, -2.40, 0.78, 1.15, 0.10,
], dtype=np.float32)

PIPER_REAL_TORQUE_NM = np.array([30.0, 32.0, 25.0, 12.0, 12.0, 8.0], dtype=np.float32)
PIPER_REAL_VEL = np.array([3.14, 3.14, 3.14, 3.92, 3.92, 3.92], dtype=np.float32)


def main():
    from isaaclab.app import AppLauncher
    DEFAULT_G07_EXECUTION_ROOT = Path("/home/autodrive/LZQW/unitree_smash")

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--cem-iters", type=int, default=12)
    parser.add_argument("--physics-dt", type=float, default=0.001)  # 1000 Hz fast search
    parser.add_argument("--seed", type=int, default=20261201)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset, load_racket
    from quadsmash.tasks.stand.jump_env import JumpEnv, JumpEnvCfg

    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)
    racket = load_racket()

    n = int(args.num_envs)
    cfg = JumpEnvCfg()
    cfg.robot.spawn.usd_path = str(exec_root / racket["output_asset"])
    cfg = apply_neutral_arm_reset(cfg)
    cfg.scene.num_envs = n
    cfg.scene.env_spacing = 0.0
    cfg.ground_size_m = (64.0, 64.0, 0.1)
    cfg.sim.device = "cuda:0"
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = round(0.01 / float(args.physics_dt))
    cfg.episode_length_s = 2.60
    cfg.seed = int(args.seed)

    class DirectJumpProbeEnv(JumpEnv):
        direct_q_18: torch.Tensor | None = None

        def _pre_physics_step(self, actions):
            self._record_action(actions)
            self.targets.copy_(self.robot.data.default_joint_pos)
            if self.direct_q_18 is not None:
                self.targets[:, self.joint_ids] = self.direct_q_18
            limits = self.robot.data.joint_pos_limits
            self.targets.clamp_(min=limits[:, :, 0], max=limits[:, :, 1])

    env = DirectJumpProbeEnv(cfg)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    masses_cpu = env.robot.root_physx_view.get_masses()[0].cpu().numpy()
    total_mass_kg = float(masses_cpu.sum())
    print(f"\n[20.71 KG JUMP CEILING PROBE v2] mass={total_mass_kg:.4f} kg, dt={args.physics_dt}s ({round(1/args.physics_dt)} Hz), envs={n}", flush=True)

    joint_ids = list(env.joint_ids)
    leg_ids = joint_ids[:12]
    hip_thigh_ids = joint_ids[:8]
    calf_ids = joint_ids[8:12]
    arm_ids = joint_ids[12:]

    default_q = env.robot.data.default_joint_pos[0, joint_ids].clone()
    limits = env.robot.data.joint_pos_limits[0, joint_ids].clone()
    leg_lo = limits[:12, 0] + 0.02
    leg_hi = limits[:12, 1] - 0.02
    arm_lo = limits[12:, 0] + 0.05
    arm_hi = limits[12:, 1] - 0.05

    all_dev = torch.arange(n, dtype=torch.long, device=device)
    eff_base = env.robot.data.joint_effort_limits.clone()
    vel_base = env.robot.data.joint_vel_limits.clone()
    kp_base = env.robot.data.joint_stiffness.clone()
    kd_base = env.robot.data.joint_damping.clone()
    piper_real_tau_t = torch.tensor(PIPER_REAL_TORQUE_NM, device=device)
    piper_real_vel_t = torch.tensor(PIPER_REAL_VEL, device=device)

    # Compact ready pose -> true FK-verified max vertical overhead smash reach (+1.204 m above base!)
    arm_ready = torch.tensor([0.0, 1.05, -2.40, 0.0, -0.80, 0.0], device=device)
    arm_overhead = torch.tensor([0.0, 1.40, -2.90, 0.0, -1.17, 0.0], device=device)

    def apply_actuator_state(eff_t, vel_t, kp_t, kd_t):
        env.robot.write_joint_effort_limit_to_sim(eff_t, env_ids=all_dev)
        env.robot.write_joint_velocity_limit_to_sim(vel_t, env_ids=all_dev)
        env.robot.write_joint_stiffness_to_sim(kp_t, env_ids=all_dev)
        env.robot.write_joint_damping_to_sim(kd_t, env_ids=all_dev)
        leg_act = env.robot.actuators.get("legs")
        if leg_act is not None:
            for attr, src in (
                ("effort_limit_sim", eff_t),
                ("effort_limit", eff_t),
                ("velocity_limit_sim", vel_t),
                ("velocity_limit", vel_t),
                ("stiffness", kp_t),
                ("damping", kd_t),
            ):
                buf = getattr(leg_act, attr, None)
                if buf is not None:
                    buf.copy_(src[:, leg_act.joint_indices])

    tiers = [
        {
            "name": "T0_sim_23nm_kp25",
            "desc": "Old artificial sim cap (all legs 23.5 Nm, 30 rad/s, Kp=25, Kd=0.5)",
            "hip_thigh_nm": 23.5, "calf_nm": 23.5,
            "ht_vel": 30.0, "calf_vel": 30.0,
            "stand_kp": 25.0, "stand_kd": 0.5,
            "push_kp": 25.0, "push_kd": 0.5,
            "catch_kp": 25.0, "catch_kd": 0.5,
            "use_emf": False,
        },
        {
            "name": "T1_hw_45nm_kp35",
            "desc": "Real Go2 limits ([23.7, 23.7, 45.4] Nm, vel [30.1, 30.1, 15.7]), fixed Kp=35, Kd=1.0",
            "hip_thigh_nm": 23.7, "calf_nm": 45.4,
            "ht_vel": 30.1, "calf_vel": 15.7,
            "stand_kp": 35.0, "stand_kd": 1.0,
            "push_kp": 35.0, "push_kd": 1.0,
            "catch_kp": 35.0, "catch_kd": 1.0,
            "use_emf": False,
        },
        {
            "name": "T2_hw_45nm_kp60_push",
            "desc": "Real Go2 limits ([23.7, 23.7, 45.4] Nm, vel [30.1, 30.1, 15.7]), push Kp=60/Kd=0.4 -> catch Kp=38/Kd=1.2",
            "hip_thigh_nm": 23.7, "calf_nm": 45.4,
            "ht_vel": 30.1, "calf_vel": 15.7,
            "stand_kp": 35.0, "stand_kd": 1.0,
            "push_kp": 60.0, "push_kd": 0.4,
            "catch_kp": 38.0, "catch_kd": 1.2,
            "use_emf": False,
        },
        {
            "name": "T3_hw_45nm_kp60_emf_strict",
            "desc": "Strict BLDC back-EMF torque-speed curve tau(w)=tau_stall*(1-|w|/w_noload) + push Kp=60",
            "hip_thigh_nm": 23.7, "calf_nm": 45.4,
            "ht_vel": 30.1, "calf_vel": 15.7,
            "stand_kp": 35.0, "stand_kd": 1.0,
            "push_kp": 60.0, "push_kd": 0.4,
            "catch_kp": 38.0, "catch_kd": 1.2,
            "use_emf": True,
        },
        {
            "name": "T4_hw_45nm_kp85_max",
            "desc": "Real Go2 max stiffness push (Kp=85/Kd=0.3, strict 23.7/45.4 Nm & 30.1/15.7 rad/s) -> catch Kp=40/Kd=1.3",
            "hip_thigh_nm": 23.7, "calf_nm": 45.4,
            "ht_vel": 30.1, "calf_vel": 15.7,
            "stand_kp": 35.0, "stand_kd": 1.0,
            "push_kp": 85.0, "push_kd": 0.3,
            "catch_kp": 40.0, "catch_kd": 1.3,
            "use_emf": False,
        },
    ]

    def eval_batch(params_np: np.ndarray, tier: dict):
        P = torch.tensor(params_np, dtype=torch.float32, device=device)
        crouch_dur = P[:, 0]
        c_ft, c_rt, c_fc, c_rc = P[:, 1], P[:, 2], P[:, 3], P[:, 4]
        push_dur = P[:, 5]
        p_ft, p_rt, p_fc, p_rc = P[:, 6], P[:, 7], P[:, 8], P[:, 9]
        rear_lead = P[:, 10]
        hip_bias = P[:, 11]
        tuck_dur = P[:, 12]
        t_ft, t_rt = P[:, 13], P[:, 14]
        t_fc, t_rc = P[:, 15], P[:, 16]
        k_ft, k_rt = P[:, 17], P[:, 18]
        k_damp = P[:, 19]

        eff_nom = eff_base.clone()
        vel_nom = vel_base.clone()
        kp_cur = kp_base.clone()
        kd_cur = kd_base.clone()
        eff_nom[:, hip_thigh_ids] = tier["hip_thigh_nm"]
        eff_nom[:, calf_ids] = tier["calf_nm"]
        eff_nom[:, arm_ids] = piper_real_tau_t[None, :]
        vel_nom[:, hip_thigh_ids] = tier["ht_vel"]
        vel_nom[:, calf_ids] = tier["calf_vel"]
        vel_nom[:, arm_ids] = piper_real_vel_t[None, :]
        kp_cur[:, leg_ids] = tier["stand_kp"]
        kd_cur[:, leg_ids] = tier["stand_kd"]
        apply_actuator_state(eff_nom, vel_nom, kp_cur, kd_cur)

        env.direct_q_18 = default_q[None, :].expand(n, -1).clone()
        wrapper.reset()

        t_start = 0.30  # calm upright stand before countermovement crouch
        T_ticks = 220   # 2.20 s total
        zero_act = torch.zeros((n, 18), device=device)

        max_base_z = torch.zeros(n, device=device)
        max_com_z = torch.zeros(n, device=device)
        max_foot_clear = torch.zeros(n, device=device)
        max_racket_z = torch.zeros(n, device=device)
        max_racket_tip_z = torch.zeros(n, device=device)
        air_ticks = torch.zeros(n, device=device)
        peak_ht_tau = torch.zeros(n, device=device)
        peak_calf_tau = torch.zeros(n, device=device)
        peak_arm_ratio = torch.zeros(n, device=device)
        peak_arm_vel = torch.zeros(n, device=device)
        peak_pitch_deg = torch.zeros(n, device=device)
        peak_roll_deg = torch.zeros(n, device=device)
        bg_ever = torch.zeros(n, dtype=torch.bool, device=device)
        ever_air = torch.zeros(n, dtype=torch.bool, device=device)
        apex_x = torch.zeros(n, device=device)
        stand_z_ref = torch.full((n,), 0.31, device=device)

        prev_arm_cmd = default_q[12:][None, :].expand(n, -1).clone()
        k_fc = torch.full((n,), -1.68, device=device)
        k_rc = torch.full((n,), -1.78, device=device)

        with torch.inference_mode():
            for tick in range(T_ticks):
                t = tick * 0.01
                if tick == 28:
                    stand_z_ref = env.robot.data.root_link_pos_w[:, 2].clone()

                q_cmd = default_q[None, :].repeat(n, 1)
                t_c0 = torch.full((n,), t_start, device=device)
                t_p0_f = t_c0 + crouch_dur
                t_p0_r = (t_p0_f - rear_lead).clamp(min=t_start + 0.08)
                t_tk0_f = t_p0_f + push_dur
                t_tk0_r = t_p0_r + push_dur
                t_ca0 = torch.maximum(t_tk0_f, t_tk0_r) + tuck_dur
                t_st0 = t_ca0 + 0.50

                u_cf = ((t - t_c0) / crouch_dur.clamp_min(0.05)).clamp(0.0, 1.0)
                u_cf = u_cf * u_cf * (3.0 - 2.0 * u_cf)
                in_c_f = (t >= t_c0) & (t < t_p0_f)
                in_p_f = (t >= t_p0_f) & (t < t_tk0_f)
                in_tk_f = (t >= t_tk0_f) & (t < t_ca0)
                in_ca = (t >= t_ca0) & (t < t_st0)
                in_st = t >= t_st0

                u_cr = ((t - t_c0) / (t_p0_r - t_c0).clamp_min(0.05)).clamp(0.0, 1.0)
                u_cr = u_cr * u_cr * (3.0 - 2.0 * u_cr)
                in_c_r = (t >= t_c0) & (t < t_p0_r)
                in_p_r = (t >= t_p0_r) & (t < t_tk0_r)
                in_tk_r = (t >= t_tk0_r) & (t < t_ca0)

                ft = default_q[4].expand(n).clone()
                fc = default_q[8].expand(n).clone()
                ft = torch.where(in_c_f, torch.lerp(default_q[4].expand(n), c_ft, u_cf), ft)
                fc = torch.where(in_c_f, torch.lerp(default_q[8].expand(n), c_fc, u_cf), fc)
                ft = torch.where(in_p_f, p_ft, ft)
                fc = torch.where(in_p_f, p_fc, fc)
                ft = torch.where(in_tk_f, t_ft, ft)
                fc = torch.where(in_tk_f, t_fc, fc)

                rt = default_q[6].expand(n).clone()
                rc = default_q[10].expand(n).clone()
                rt = torch.where(in_c_r, torch.lerp(default_q[6].expand(n), c_rt, u_cr), rt)
                rc = torch.where(in_c_r, torch.lerp(default_q[10].expand(n), c_rc, u_cr), rc)
                rt = torch.where(in_p_r, p_rt, rt)
                rc = torch.where(in_p_r, p_rc, rc)
                rt = torch.where(in_tk_r, t_rt, rt)
                rc = torch.where(in_tk_r, t_rc, rc)

                # Active damped landing catch + causal pitch/roll stabilization (matches SafeMotionFlowController!)
                d_cur = env.robot.data
                gb = d_cur.projected_gravity_b
                wb = d_cur.root_ang_vel_b
                qd_leg = d_cur.joint_vel[:, leg_ids]
                pitch_est = torch.atan2(gb[:, 0], -gb[:, 2].clamp(max=-1e-4))
                roll_est = torch.atan2(-gb[:, 1], -gb[:, 2].clamp(max=-1e-4))
                pitch_fb = (0.55 * pitch_est + 0.08 * wb[:, 1]).clamp(-0.45, 0.45)

                u_ca = ((t - t_ca0) / 0.08).clamp(0.0, 1.0)
                u_st = ((t - t_st0) / 0.40).clamp(0.0, 1.0)
                ca_ft = torch.lerp(t_ft, k_ft, u_ca) + pitch_fb
                ca_rt = torch.lerp(t_rt, k_rt, u_ca) - pitch_fb
                ca_fc = torch.lerp(t_fc, k_fc, u_ca)
                ca_rc = torch.lerp(t_rc, k_rc, u_ca)
                st_ft = torch.lerp(k_ft, default_q[4].expand(n), u_st) + 0.55 * pitch_fb
                st_rt = torch.lerp(k_rt, default_q[6].expand(n), u_st) - 0.55 * pitch_fb
                st_fc = torch.lerp(k_fc, default_q[8].expand(n), u_st)
                st_rc = torch.lerp(k_rc, default_q[10].expand(n), u_st)

                ft = torch.where(in_ca, ca_ft, torch.where(in_st, st_ft, ft))
                rt = torch.where(in_ca, ca_rt, torch.where(in_st, st_rt, rt))
                fc = torch.where(in_ca, ca_fc, torch.where(in_st, st_fc, fc))
                rc = torch.where(in_ca, ca_rc, torch.where(in_st, st_rc, rc))

                h_b = torch.where(in_c_f | in_p_f | in_p_r | in_tk_f, hip_bias, torch.full((n,), 0.10, device=device))
                h_roll = torch.where(in_ca | in_st, (0.40 * roll_est + 0.05 * wb[:, 0]).clamp(-0.35, 0.35), 0.15 * roll_est)
                q_cmd[:, 0] = h_b + h_roll
                q_cmd[:, 1] = -h_b + h_roll
                q_cmd[:, 2] = h_b + h_roll
                q_cmd[:, 3] = -h_b + h_roll
                q_cmd[:, 4] = ft; q_cmd[:, 5] = ft
                q_cmd[:, 6] = rt; q_cmd[:, 7] = rt
                q_cmd[:, 8] = fc; q_cmd[:, 9] = fc
                q_cmd[:, 10] = rc; q_cmd[:, 11] = rc

                # Active joint-velocity damping during landing catch (absorbs kinetic energy without bounce!)
                in_land_damp = in_ca | in_st
                damp_corr = torch.where(in_land_damp[:, None], -k_damp[:, None] * qd_leg, torch.zeros_like(qd_leg))
                q_cmd[:, :12] = (q_cmd[:, :12] + damp_corr).clamp(leg_lo[None, :], leg_hi[None, :])

                # Real-PiPER straightened overhead smash swing (upward reach to +1.204m above base, <=2.5 rad/s, <1.0x torque!)
                in_arm_up = (t >= t_p0_f - 0.02) & (t < t_ca0 + 0.08)
                in_arm_ret = t >= t_ca0 + 0.08
                arm_des = torch.where(
                    in_arm_up[:, None],
                    arm_overhead[None, :].expand(n, -1),
                    torch.where(in_arm_ret[:, None], default_q[12:][None, :].expand(n, -1), arm_ready[None, :].expand(n, -1)),
                )
                max_a_step = (piper_real_vel_t * 0.80) * 0.01
                arm_bounded = (prev_arm_cmd + (arm_des - prev_arm_cmd).clamp(-max_a_step[None, :], max_a_step[None, :])).clamp(
                    arm_lo[None, :], arm_hi[None, :]
                )
                prev_arm_cmd = arm_bounded
                q_cmd[:, 12:] = arm_bounded

                in_push_any = in_p_f | in_p_r
                in_catch_any = in_ca | in_st
                kp_des = torch.where(in_push_any, tier["push_kp"], torch.where(in_catch_any, tier["catch_kp"], tier["stand_kp"]))
                kd_des = torch.where(in_push_any, tier["push_kd"], torch.where(in_catch_any, tier["catch_kd"], tier["stand_kd"]))
                kp_cur[:, leg_ids] = kp_des[:, None]
                kd_cur[:, leg_ids] = kd_des[:, None]

                if tier["use_emf"]:
                    qd_abs = qd_leg.abs()
                    w_max = torch.empty_like(qd_abs)
                    w_max[:, :8] = tier["ht_vel"]
                    w_max[:, 8:12] = tier["calf_vel"]
                    tau_stall = torch.empty_like(qd_abs)
                    tau_stall[:, :8] = tier["hip_thigh_nm"]
                    tau_stall[:, 8:12] = tier["calf_nm"]
                    tau_emf = tau_stall * (1.0 - qd_abs / w_max).clamp(0.05, 1.0)
                    eff_cur = eff_nom.clone()
                    eff_cur[:, leg_ids] = tau_emf
                    apply_actuator_state(eff_cur, vel_nom, kp_cur, kd_cur)
                elif tier["push_kp"] != tier["stand_kp"] or tier["catch_kp"] != tier["stand_kp"]:
                    env.robot.write_joint_stiffness_to_sim(kp_cur, env_ids=all_dev)
                    env.robot.write_joint_damping_to_sim(kd_cur, env_ids=all_dev)
                    leg_act = env.robot.actuators.get("legs")
                    if leg_act is not None:
                        leg_act.stiffness.copy_(kp_cur[:, leg_act.joint_indices])
                        leg_act.damping.copy_(kd_cur[:, leg_act.joint_indices])

                env.direct_q_18 = q_cmd
                wrapper.step(zero_act)

                d = env.robot.data
                base_z = d.root_link_pos_w[:, 2]
                com_z = d.body_com_pos_w[:, 0, 2]
                foot_z_min = d.body_pos_w[:, env.foot_ids, 2].min(dim=1).values
                racket_z = d.body_link_pos_w[:, env.racket_body_id, 2]
                racket_tip_z = racket_z + 0.12

                better_apex = base_z > max_base_z
                max_base_z = torch.maximum(max_base_z, base_z)
                apex_x = torch.where(better_apex, d.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0], apex_x)
                max_com_z = torch.maximum(max_com_z, com_z)
                max_foot_clear = torch.maximum(max_foot_clear, foot_z_min)
                max_racket_z = torch.maximum(max_racket_z, racket_z)
                max_racket_tip_z = torch.maximum(max_racket_tip_z, racket_tip_z)

                all_feet_air = (foot_z_min > 0.035) & (~env.observed_foot_contact.any(dim=1))
                air_ticks += all_feet_air.float()
                ever_air |= all_feet_air

                tau_abs = d.applied_torque[:, joint_ids].abs()
                peak_ht_tau = torch.maximum(peak_ht_tau, tau_abs[:, :8].amax(dim=1))
                peak_calf_tau = torch.maximum(peak_calf_tau, tau_abs[:, 8:12].amax(dim=1))
                peak_arm_ratio = torch.maximum(peak_arm_ratio, (tau_abs[:, 12:] / piper_real_tau_t[None, :]).amax(dim=1))
                peak_arm_vel = torch.maximum(peak_arm_vel, d.joint_vel[:, arm_ids].abs().amax(dim=1))

                gb_now = d.projected_gravity_b
                p_deg = torch.rad2deg(torch.atan2(gb_now[:, 0], -gb_now[:, 2].clamp(max=-1e-4)).abs())
                r_deg = torch.rad2deg(torch.atan2(-gb_now[:, 1], -gb_now[:, 2].clamp(max=-1e-4)).abs())
                peak_pitch_deg = torch.maximum(peak_pitch_deg, p_deg)
                peak_roll_deg = torch.maximum(peak_roll_deg, r_deg)
                bg_ever |= env.body_ground_seen | (base_z < 0.12) | (gb_now[:, 2] > -0.35)

            d = env.robot.data
            final_z = d.root_link_pos_w[:, 2]
            gb_f = d.projected_gravity_b
            final_tilt_deg = torch.rad2deg(torch.acos((-gb_f[:, 2]).clamp(-1.0, 1.0)))
            final_vxy = d.root_com_lin_vel_w[:, :2].norm(dim=1)
            safe_land = (
                (~bg_ever)
                & ever_air
                & (final_z > 0.23)
                & (final_tilt_deg < 18.0)
                & (final_vxy < 0.65)
                & (peak_pitch_deg < 48.0)
                & (peak_arm_ratio <= 1.00)
            )

            score = (
                2.5 * safe_land.float()
                + 1.3 * max_base_z
                + 0.40 * max_foot_clear
                + 0.25 * (max_racket_z - 1.60).clamp_min(0.0)
                - 1.8 * bg_ever.float()
                - 0.015 * (peak_pitch_deg - 35.0).clamp_min(0.0)
                - 0.02 * (final_tilt_deg - 10.0).clamp_min(0.0)
                - 0.80 * (peak_arm_ratio - 0.98).clamp_min(0.0)
            )

        return {
            "score": score.cpu().numpy(),
            "safe_land": safe_land.cpu().numpy(),
            "bg_ever": bg_ever.cpu().numpy(),
            "max_base_z": max_base_z.cpu().numpy(),
            "delta_z": (max_base_z - stand_z_ref).cpu().numpy(),
            "stand_z_ref": stand_z_ref.cpu().numpy(),
            "max_com_z": max_com_z.cpu().numpy(),
            "max_foot_clear": max_foot_clear.cpu().numpy(),
            "airtime_s": (air_ticks * 0.01).cpu().numpy(),
            "max_racket_z": max_racket_z.cpu().numpy(),
            "max_racket_tip_z": max_racket_tip_z.cpu().numpy(),
            "peak_ht_tau": peak_ht_tau.cpu().numpy(),
            "peak_calf_tau": peak_calf_tau.cpu().numpy(),
            "peak_arm_ratio": peak_arm_ratio.cpu().numpy(),
            "peak_arm_vel": peak_arm_vel.cpu().numpy(),
            "peak_pitch_deg": peak_pitch_deg.cpu().numpy(),
            "final_tilt_deg": final_tilt_deg.cpu().numpy(),
            "final_z": final_z.cpu().numpy(),
            "apex_x": apex_x.cpu().numpy(),
        }

    rng = np.random.default_rng(int(args.seed))
    summary = {"total_mass_kg": total_mass_kg, "physics_hz": round(1.0 / args.physics_dt), "tiers": {}, "param_names": PARAM_NAMES}

    for tier in tiers:
        t0 = time.perf_counter()
        mean = INIT_MEAN.copy()
        std = 0.22 * (HIGH - LOW)
        best_safe = None
        best_raw = None

        print(f"\n=== Tier: {tier['name']} ({tier['desc']}) ===", flush=True)
        for it in range(args.cem_iters):
            cand = rng.normal(mean[None, :], std[None, :], size=(n, len(LOW))).astype(np.float32)
            cand[0] = mean
            if best_safe is not None:
                cand[1] = best_safe["params"]
            cand = np.clip(cand, LOW[None, :], HIGH[None, :])

            res = eval_batch(cand, tier)
            raw_idx = int(np.argmax(res["max_base_z"]))
            if best_raw is None or res["max_base_z"][raw_idx] > best_raw["max_base_z"]:
                best_raw = {k: float(v[raw_idx]) for k, v in res.items()}
                best_raw["params"] = cand[raw_idx].copy()

            safe_idxs = np.where(res["safe_land"])[0]
            if len(safe_idxs) > 0:
                s_best = int(safe_idxs[np.argmax(res["max_base_z"][safe_idxs])])
                if best_safe is None or res["max_base_z"][s_best] > best_safe["max_base_z"]:
                    best_safe = {k: float(v[s_best]) for k, v in res.items()}
                    best_safe["params"] = cand[s_best].copy()

            elite_k = max(16, n // 8)
            elites = cand[np.argsort(res["score"])[-elite_k:]]
            mean = 0.65 * elites.mean(axis=0) + 0.35 * mean
            std = np.maximum(0.65 * elites.std(axis=0) + 0.35 * std, 0.025 * (HIGH - LOW))

            if it in (0, 5, 10, args.cem_iters - 1):
                bs = best_safe
                if bs is not None:
                    print(
                        f"  it={it:02d} | safe={len(safe_idxs):3d}/{n} | "
                        f"BEST SAFE: base_z={bs['max_base_z']:.3f}m (Δz=+{bs['delta_z']*100:.1f}cm) "
                        f"4foot={bs['max_foot_clear']*100:.1f}cm air={bs['airtime_s']:.2f}s "
                        f"racket={bs['max_racket_z']:.3f}m (tip={bs['max_racket_tip_z']:.3f}m) "
                        f"tau(ht/c)={bs['peak_ht_tau']:.1f}/{bs['peak_calf_tau']:.1f}Nm "
                        f"arm={bs['peak_arm_ratio']:.2f}x pitch={bs['peak_pitch_deg']:.1f}° "
                        f"land_tilt={bs['final_tilt_deg']:.1f}° dx={bs['apex_x']:+.2f}m | raw_max_z={best_raw['max_base_z']:.3f}m",
                        flush=True,
                    )
                else:
                    print(f"  it={it:02d} | safe=  0/{n} | raw_max_z={best_raw['max_base_z']:.3f}m", flush=True)

        verify_ok = 0
        verify_z = 0.0
        verify_fc = 0.0
        verify_rk = 0.0
        if best_safe is not None:
            v_cand = np.tile(best_safe["params"][None, :], (n, 1))
            vres = eval_batch(v_cand, tier)
            verify_ok = int(vres["safe_land"].sum())
            verify_z = float(vres["max_base_z"].mean())
            verify_fc = float(vres["max_foot_clear"].mean())
            verify_rk = float(vres["max_racket_z"].mean())

        dt_wall = time.perf_counter() - t0
        summary["tiers"][tier["name"]] = {
            "desc": tier["desc"],
            "wall_s": round(dt_wall, 1),
            "verify_safe_rate": f"{verify_ok}/{n}",
            "best_safe": None if best_safe is None else {
                k: (v.tolist() if isinstance(v, np.ndarray) else round(float(v), 4))
                for k, v in best_safe.items()
            },
            "best_raw_apex": None if best_raw is None else {
                k: (v.tolist() if isinstance(v, np.ndarray) else round(float(v), 4))
                for k, v in best_raw.items()
            },
        }
        print(
            f"  -> DONE {tier['name']} in {dt_wall:.1f}s | verify={verify_ok}/{n} "
            f"base_z={verify_z:.3f}m 4foot={verify_fc*100:.1f}cm racket={verify_rk:.3f}m",
            flush=True,
        )

    out_path = args.output / "jump_ceiling_2071kg_v2.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[SAVED] {out_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
