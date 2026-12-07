#!/usr/bin/env python3
"""60-second 2000 Hz test of the two exact fixes exposed by the 16 kHz X-ray:
  1. Remove V33d's +2.5 m/s leftward vy bias via takeoff yaw (-6 deg) or j1/yaw trim!
  2. Pull vx from 7.5-8.7 m/s into 5.6-6.4 m/s via arm_velocity_gain (0.72..0.85) + mild -0.35*dq_unit!
Also checks 2000 Hz fidelity vs 16 kHz on A0_nom (Group 0) so Step 5D PPO+WM runs at 2000 Hz with exact ball physics!
"""
from __future__ import annotations

import argparse, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
for p in (str(HERE), str(MOVE_ROOT), str(REC_ROOT), str(REC_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def main():
    from isaaclab.app import AppLauncher
    from champion_registry import CHAMPION_CHECKPOINT, DEFAULT_G07_EXECUTION_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--physics-dt", type=float, default=0.0005)  # 2000 Hz!
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.control.full_racket_train_evaluation_v4 import training_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import make_task_cfg, resolve_task_contract, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from clean_highjump_controller import (
        CleanHighJumpParams, CleanStandingHighJumpLegs, configure_env_actuators,
        decode_norm_to_q, encode_q_to_norm, update_leg_pd_gains,
    )

    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    trained = torch.load(CHAMPION_CHECKPOINT, map_location="cpu", weights_only=False)
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    rec_mode = resolve_contract(trained)[0]["recovery_gate"]
    all_train, _ = training_cases(exec_root, protocol)
    sub32 = all_train[:32]
    n_sub = 32
    total_lanes = 128  # 4 configs x 32 serves

    hj_p = CleanHighJumpParams()
    J_CLOCK_START = 1.90
    T_EP = 240

    cfgs = [
        {"name": "S0_A0_2kHz_ref",    "yaw_deg":  0.0, "arm_vg": 1.0756, "dq_s":  0.00, "j1_off":  0.00, "push_kp": 57.75},
        {"name": "S1_yaw_m6_vg082",   "yaw_deg": -6.0, "arm_vg": 0.82,   "dq_s": -0.25, "j1_off":  0.00, "push_kp": 59.0},
        {"name": "S2_yaw_m8_vg072",   "yaw_deg": -8.0, "arm_vg": 0.72,   "dq_s": -0.35, "j1_off":  0.00, "push_kp": 59.0},
        {"name": "S3_yaw0_j1m14_vg78","yaw_deg":  0.0, "arm_vg": 0.78,   "dq_s": -0.30, "j1_off": -0.14, "push_kp": 60.0},
    ]

    cfg = make_task_cfg(total_lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = cfg.sim.render_interval = round(0.01 / float(args.physics_dt))
    cfg.episode_length_s = 3.0
    cfg.seed = 20261208
    cfg.sim.device = "cuda:0"

    class Fast2kEnv(SuperMimicEnvV1, FrozenPanelEnv):
        def _pre_physics_step(self, actions):
            self._sm_final_action = actions.detach().clone()
            self.action_delta.copy_((actions.clamp(-1.0, 1.0) - self.last_action).square().sum(1))
            self._record_action(actions)
            limits = self.robot.data.joint_pos_limits[:, self.joint_ids]
            targets = limits[..., 0] + 0.5 * (self.last_action + 1.0) * (limits[..., 1] - limits[..., 0])
            self.targets.copy_(self.robot.data.default_joint_pos)
            self.targets[:, self.joint_ids] = targets
            self._contact_bonus.zero_()
            if self._v4_ready and self.cases is not None:
                j_clock = J_CLOCK_START + self.episode_length_buf.float() * self.step_dt
                ids = torch.where((~self.launch_done) & (j_clock >= 2.00 - 1e-6))[0]
                if len(ids):
                    self.initialize_rally_launch(ids)

    rn = zero_panel_reset_noise(total_lanes, 20261208)
    rn["root_xy_m"][:, 0] = hj_p.takeoff_x_m
    rn["root_xy_m"][:, 1] = hj_p.takeoff_y_m
    for gi, c in enumerate(cfgs):
        rn["root_yaw_rad"][gi*n_sub:(gi+1)*n_sub] = math.radians(c["yaw_deg"])

    env = Fast2kEnv(
        cfg, cases=sub32 * 4, reset_noise=rn,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.7, calf_nm=45.4,
        hip_thigh_vel=30.1, calf_vel=15.7, leg_kp=hj_p.stand_kp, leg_kd=hj_p.stand_kd,
    )
    v33d_actor, _ = load_ppo_initialized_actor(source_path, device)
    v33d_actor.load_state_dict(trained["actor"], strict=True)
    v33d_actor.configure_approach_gate(0.25)
    v33d_actor.eval()
    loco_rec = BasicLocomotionPolicy(
        total_lanes, device,
        cfg=BasicLocomotionConfig(
            kp_x=0.8, kd_x=0.4, vx_max_fwd=0.35, vx_max_bwd=0.35,
            kp_y=0.8, kd_y=0.4, vy_max=0.30, kp_yaw=1.2, kd_yaw=0.25, wz_max=0.50,
            deadband_pos_m=0.10, deadband_yaw_rad=0.10, ramp_delay_s=0.0, ramp_duration_s=0.05,
            walk_actor_gain=1.0, thigh_offset_rad=0.0, calf_offset_rad=0.0,
            arm_prepose_mode="neutral", settle_leg_blend_alpha=0.0,
        ),
        locomotion_checkpoint=MOVE_ROOT / "runs/loco_ppo_v2_polish/basic_locomotion_best.pt",
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )
    hj_legs = CleanStandingHighJumpLegs(total_lanes, device, hj_p)
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    arm_lo, arm_hi = limits[12:, 0] + 0.02, limits[12:, 1] - 0.02
    prejump_arm_np = np.array([-0.980, 1.182, -2.370, -1.739, -0.992, -0.706], dtype=np.float32)
    rn["joint_position_rad"][:, 12:] = (prejump_arm_np - default_q[12:].cpu().numpy())[None, :]
    env.reset_noise = rn

    dq_unit = torch.tensor([-0.13, -0.12, +0.06, -0.01, +0.19, -0.02], device=device)
    d_arm_t = torch.zeros((total_lanes, 6), device=device)
    arm_vg_t = torch.ones(total_lanes, device=device)
    kp_ov = torch.full((total_lanes,), hj_p.push_kp, device=device)
    for gi, c in enumerate(cfgs):
        sl = slice(gi * n_sub, (gi + 1) * n_sub)
        d_arm_t[sl] = c["dq_s"] * dq_unit[None, :]
        d_arm_t[sl, 0] += c["j1_off"]
        arm_vg_t[sl] = c["arm_vg"]
        kp_ov[sl] = c["push_kp"]

    t0 = time.perf_counter()
    with torch.inference_mode():
        env._sm_residual_controller.reset()
        env._episode_has_stepped.zero_()
        env.episode_index.fill_(-1)
        hj_legs.reset()
        loco_rec.reset()
        obs, _ = wrapper.reset()

        rc = env._sm_residual_controller.reference_controller
        landed_tick = torch.full((total_lanes,), -1, dtype=torch.long, device=device)
        land_xy = torch.zeros((total_lanes, 2), device=device)
        bg_ever = torch.zeros(total_lanes, dtype=torch.bool, device=device)
        max_z = torch.zeros(total_lanes, device=device)

        for tick in range(T_EP):
            pub = obs["policy"] if hasattr(obs, "keys") else obs
            j_clock = torch.full((total_lanes,), J_CLOCK_START + tick * 0.01, device=device)
            j_obs = pub.clone(); j_obs[:, 775] = j_clock
            if tick < 10:
                j_obs[:, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device)
            rc.parameters[:, 7] = arm_vg_t

            rg = recovery_gate(env.rally, j_obs, mode=rec_mode).reshape(-1, 1)
            v33d_res = v33d_actor._gated_distribution(j_obs, rg, release_time=env.rally.release_time + J_CLOCK_START).loc.clamp(-1.0, 1.0)
            arm_res = torch.zeros_like(v33d_res); arm_res[:, 12:] = v33d_res[:, 12:]
            g07_act = env._sm_residual_controller.apply_residual({"policy": j_obs}, arm_res, default_q, limits).detach()

            newly = rc.planned & (~hj_legs.jump_triggered)
            if bool(newly.any()):
                hj_legs.latch_plan(torch.where(newly)[0], rc.event_time, j_clock, rc.target_offset_world)

            q_leg, kp_l, kd_l, ph = hj_legs.compute(j_obs, j_clock, default_q, limits, released=None)
            kp_l = torch.where(ph["in_push"], kp_ov, kp_l)
            ft_cnt = (j_obs[:, 57:61] > 0.5).sum(dim=1)
            jl = (landed_tick < 0) & env.observed_airborne_seen & (ft_cnt >= 2) & (j_clock >= hj_legs.t_crouch0 + 0.52)
            if bool(jl.any()):
                ji = torch.where(jl)[0]
                landed_tick[ji] = tick
                land_xy[ji] = (env.robot.data.root_link_pos_w[ji] - env.scene.env_origins[ji])[:, :2]
                loco_rec.reset(ji)
            in_lrec = (landed_tick >= 0) & ((tick - landed_tick) >= 10)
            if bool(in_lrec.any()):
                rl = env.robot.data.root_link_pos_w - env.scene.env_origins
                ry = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                la, _ = loco_rec.act(public_obs=j_obs, root_xy=rl[:, :2], root_yaw=ry, target_xy=land_xy, target_yaw=torch.zeros(total_lanes, device=device), default_joint_pos=default_q, joint_limits=limits, active_mask=in_lrec)
                q_leg = torch.where(in_lrec[:, None], decode_norm_to_q(la, limits)[:, :12], q_leg)
                kp_l = torch.where(in_lrec, torch.full_like(kp_l, 28.0), kp_l)
                kd_l = torch.where(in_lrec, torch.full_like(kd_l, 0.70), kd_l)

            q_comb = decode_norm_to_q(g07_act, limits)
            q_comb[:, :12] = q_leg
            in_swing = (~env.rally.had_contact) & ((rc.event_time - j_clock).abs() < 0.25)
            q_comb[:, 12:] = (q_comb[:, 12:] + torch.where(in_swing[:, None], d_arm_t, torch.zeros_like(d_arm_t))).clamp(arm_lo[None], arm_hi[None])
            update_leg_pd_gains(env, act_state, kp_l, kd_l)
            obs, _, _, _ = wrapper.step(encode_q_to_norm(q_comb, limits))
            max_z = torch.maximum(max_z, env.robot.data.root_link_pos_w[:, 2])
            bg_ever |= env.body_ground_seen | (env.robot.data.root_link_pos_w[:, 2] < 0.13) | (env.robot.data.projected_gravity_b[:, 2] > -0.45)

        r = env.rally
        print(f"\n=== 2000 Hz YAW + SPEED SWEEP in {time.perf_counter()-t0:.1f}s ===", flush=True)
        for gi, c in enumerate(cfgs):
            sl = slice(gi * n_sub, (gi + 1) * n_sub)
            qstr = (r.legal_initial_contact[sl] & r.string_hit[sl] & r.airborne_string_hit[sl])
            rel_ok = qstr & r.released[sl] & (r.outgoing_velocity[sl, 0] > 0) & (r.outgoing_velocity[sl].norm(dim=1) >= 5.0) & (~r.faulted()[sl])
            tgt = rel_ok & r.crossed_net[sl] & r.landed_target[sl]
            down = rel_ok & (r.outgoing_velocity[sl, 2] <= -1.0)
            safe = (~bg_ever[sl]) & (env.robot.data.root_link_pos_w[sl, 2] > 0.23)
            lx = r.landing_point[sl, 0]; ly = r.landing_point[sl, 1]
            loob = int((qstr & torch.isfinite(lx) & (lx > 4.0)).sum())
            woob = int((qstr & torch.isfinite(ly) & (ly.abs() > 1.0)).sum())
            bnet = int((qstr & r.shuttle_net_contact[sl]).sum())
            med_lx = float(lx[qstr & torch.isfinite(lx)].median()) if (qstr & torch.isfinite(lx)).any() else float("nan")
            med_ly = float(ly[qstr & torch.isfinite(ly)].median()) if (qstr & torch.isfinite(ly)).any() else float("nan")
            med_vx = float(r.outgoing_velocity[sl, 0][qstr].median()) if qstr.any() else float("nan")
            med_vy = float(r.outgoing_velocity[sl, 1][qstr].median()) if qstr.any() else float("nan")
            med_vz = float(r.outgoing_velocity[sl, 2][qstr].median()) if qstr.any() else float("nan")
            print(
                f"  {c['name']:18s} | qstr={int(qstr.sum()):2d}/32 b_rel={int(tgt.sum()):2d} b_str={int((tgt&down).sum()):2d} "
                f"REL_c5={int((tgt&safe).sum()):2d}/32 ({100*float((tgt&safe).sum())/32:4.1f}%) STR_c5={int((tgt&down&safe).sum()):2d}/32 ({100*float((tgt&down&safe).sum())/32:4.1f}%) "
                f"| loob={loob:2d} woob={woob:2d} bnet={bnet:2d} bg={int(bg_ever[sl].sum()):2d} rnet={int(r.robot_net_fault[sl].sum())} "
                f"| land=({med_lx:.2f},{med_ly:+.2f}) v=({med_vx:+.1f},{med_vy:+.1f},{med_vz:+.1f}) z={float(max_z[sl].median()):.3f}m",
                flush=True,
            )

    os._exit(0)


if __name__ == "__main__":
    main()
