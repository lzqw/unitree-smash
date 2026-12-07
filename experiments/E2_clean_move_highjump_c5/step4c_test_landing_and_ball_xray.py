#!/usr/bin/env python3
"""25-second 3-way landing recovery & ball-fault X-ray on 16 disjoint TRAIN serves (48 lanes):
  - Group 0 (lanes  0..15): Static damped catch
  - Group 1 (lanes 16..31): Active catch (0.14s) -> loco_ppo_v2_polish(vel_cmd=0) Dynamic Stepping Recovery!
  - Group 2 (lanes 32..47): V33d Native Recovery (Go2StandingTransfer + PersistentRecovery + V33d actor.recovery)!
Also prints exact per-lane contact, outgoing speed, landing (lx, ly), fault flags, pitch_at_hit, and t_bg!
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path
import numpy as np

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
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from quadsmash.control.full_racket_train_evaluation_v4 import training_cases
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import make_task_cfg, resolve_task_contract, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol, score_terminal_episode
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
    scoring_rel = dict(protocol, _root=str(exec_root), relaxed_scoring=run_contract["relaxed_scoring"])
    scoring_str = dict(protocol, _root=str(exec_root), relaxed_scoring=None)
    rec_mode = resolve_contract(trained)[0]["recovery_gate"]
    all_train, _ = training_cases(exec_root, protocol)
    sub16 = all_train[:16]
    n_sub = 16
    total_lanes = 3 * n_sub  # 48 lanes

    # Use level-pitch Step 4B params (p_hit ~ 10-14 deg, NOT the 32-deg it=04!)
    hj_p = CleanHighJumpParams(
        takeoff_x_m=0.58, takeoff_y_m=-0.02, t_jump_to_hit_s=0.62,
        crouch_dur_s=0.21, crouch_f_thigh=1.62, crouch_r_thigh=1.55, crouch_f_calf=-2.37, crouch_r_calf=-2.14,
        push_dur_s=0.145, push_f_thigh=-0.65, push_r_thigh=1.08, push_f_calf=-0.85, push_r_calf=-1.08,
        rear_lead_s=-0.042, push_hip_bias=-0.10,
        tuck_dur_s=0.19, tuck_f_thigh=1.22, tuck_r_thigh=1.00,
        catch_f_thigh=0.76, catch_r_thigh=1.28, catch_damp=0.075,
        stand_kp=35.0, stand_kd=1.0, push_kp=65.0, push_kd=0.35, catch_kp=38.0, catch_kd=1.2,
    )

    J_CLOCK_START = 1.90
    cfg = make_task_cfg(total_lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 0.001
    cfg.decimation = cfg.sim.render_interval = 10
    cfg.episode_length_s = 5.00  # j_clock: 1.90 -> 6.90 s!
    cfg.seed = 882072
    cfg.sim.device = "cuda:0"

    class XrayEnv(SuperMimicEnvV1, FrozenPanelEnv):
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

    prejump_arm_np = np.array([-0.980, 1.182, -2.370, -1.739, -0.992, -0.706], dtype=np.float32)
    default_arm_np = np.array([0.0786861032, 1.20102334, -2.585356, -0.156469598, -1.056915283, 0.13533029], dtype=np.float32)
    noise = zero_panel_reset_noise(total_lanes, 882072)
    noise["root_xy_m"][:, 0] = hj_p.takeoff_x_m
    noise["root_xy_m"][:, 1] = hj_p.takeoff_y_m
    noise["joint_position_rad"][:, 12:] = (prejump_arm_np - default_arm_np)[None, :]

    env = XrayEnv(
        cfg, cases=sub16 * 3, reset_noise=noise,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device
    act_state = configure_env_actuators(env, hw_unlocked=True, leg_kp=hj_p.stand_kp, leg_kd=hj_p.stand_kd)

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained["actor"], strict=True)
    actor.configure_approach_gate(0.25)
    actor.eval()

    # Dynamic stepping recovery policy (loco_ppo_v2_polish with vel_cmd = 0!)
    loco_ckpt = MOVE_ROOT / "runs/loco_ppo_v2_polish/basic_locomotion_best.pt"
    loco_rec_cfg = BasicLocomotionConfig(
        kp_x=0.8, kd_x=0.4, vx_max_fwd=0.35, vx_max_bwd=0.35,
        kp_y=0.8, kd_y=0.4, vy_max=0.30,
        kp_yaw=1.2, kd_yaw=0.25, wz_max=0.50,
        deadband_pos_m=0.10, deadband_yaw_rad=0.10,
        ramp_delay_s=0.0, ramp_duration_s=0.05,
        walk_actor_gain=1.0, thigh_offset_rad=0.0, calf_offset_rad=0.0,
        arm_prepose_mode="neutral", settle_leg_blend_alpha=0.0,
    )
    loco_rec = BasicLocomotionPolicy(
        total_lanes, device, cfg=loco_rec_cfg, locomotion_checkpoint=loco_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )
    hj_legs = CleanStandingHighJumpLegs(total_lanes, device, hj_p)
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits

    env._episode_has_stepped.zero_()
    env.episode_index.fill_(-1)
    env.rally_records.clear()
    env.episode_records.clear()
    obs, _ = wrapper.reset()

    grp_id = torch.tensor([0]*n_sub + [1]*n_sub + [2]*n_sub, device=device)
    landed_tick = torch.full((total_lanes,), -1, dtype=torch.long, device=device)
    land_anchor_xy = torch.zeros((total_lanes, 2), device=device)
    bg_t = torch.full((total_lanes,), -1.0, device=device)
    apex_z = torch.zeros(total_lanes, device=device)
    pitch_hit = torch.zeros(total_lanes, device=device)
    first_recs = {}
    rec_cursor = 0

    with torch.inference_mode():
        for tick in range(530):
            pub = obs["policy"] if hasattr(obs, "keys") else obs
            j_clock = torch.full((total_lanes,), J_CLOCK_START + tick * 0.01, device=device)
            j_obs = pub.clone()
            j_obs[:, 775] = j_clock
            if tick < 10:
                j_obs[:, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device)

            rg = recovery_gate(env.rally, j_obs, mode=rec_mode).reshape(-1, 1)
            local_rel_t = env.rally.release_time + J_CLOCK_START
            v33d_res = actor._gated_distribution(j_obs, rg, release_time=local_rel_t).loc.clamp(-1.0, 1.0)
            # Group 2 uses full V33d residual on recovery; Groups 0/1 use V33d arm approach only
            use_res = v33d_res.clone()
            use_res[grp_id != 2, :12] = 0.0
            g07_act = env._sm_residual_controller.apply_residual({"policy": j_obs}, use_res, default_q, limits).detach()

            rc = env._sm_residual_controller.reference_controller
            newly = rc.planned & (~hj_legs.jump_triggered)
            if bool(newly.any()):
                np_ids = torch.where(newly)[0]
                hj_legs.latch_plan(np_ids, rc.event_time, j_clock, rc.target_offset_world)

            q_leg, kp_l, kd_l, ph = hj_legs.compute(j_obs, j_clock, default_q, limits, released=None)
            q_comb = decode_norm_to_q(g07_act, limits)
            q_comb[:, :12] = q_leg

            # Detect post-apex foot touchdown for Groups 1 & 2!
            ft_cnt = (j_obs[:, 57:61] > 0.5).sum(dim=1)
            just_landed = (landed_tick < 0) & env.observed_airborne_seen & (ft_cnt >= 2) & (j_clock >= hj_legs.t_crouch0 + 0.55)
            if bool(just_landed.any()):
                jl = torch.where(just_landed)[0]
                landed_tick[jl] = tick
                rloc = env.robot.data.root_link_pos_w[jl] - env.scene.env_origins[jl]
                land_anchor_xy[jl] = rloc[:, :2]
                loco_rec.reset(jl)

            # Group 1: 0.10s damped catch after touchdown -> loco_ppo_v2_polish dynamic stepping balancer!
            in_loco_rec = (grp_id == 1) & (landed_tick >= 0) & ((tick - landed_tick) >= 10)
            if bool(in_loco_rec.any()):
                rloc = env.robot.data.root_link_pos_w - env.scene.env_origins
                ryaw = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                l_act, _ = loco_rec.act(
                    public_obs=j_obs, root_xy=rloc[:, :2], root_yaw=ryaw,
                    target_xy=land_anchor_xy, target_yaw=torch.zeros(total_lanes, device=device),
                    default_joint_pos=default_q, joint_limits=limits, active_mask=in_loco_rec,
                )
                q_lrec = decode_norm_to_q(l_act, limits)
                q_comb[:, :12] = torch.where(in_loco_rec[:, None], q_lrec[:, :12], q_comb[:, :12])
                # Also calm Kp=28/Kd=0.8 so loco_v2_polish operates in its trained gain regime!
                kp_l = torch.where(in_loco_rec, torch.full_like(kp_l, 28.0), kp_l)
                kd_l = torch.where(in_loco_rec, torch.full_like(kd_l, 0.7), kd_l)

            # Group 2: after touchdown (or local >= 1.397 -> j_clock >= 2.80), hand legs over to V33d Native Recovery!
            in_v33d_rec = (grp_id == 2) & ((landed_tick >= 0) | (j_clock >= rc.event_time + 0.08))
            if bool(in_v33d_rec.any()):
                q_g07 = decode_norm_to_q(g07_act, limits)
                q_comb[:, :12] = torch.where(in_v33d_rec[:, None], q_g07[:, :12], q_comb[:, :12])
                kp_l = torch.where(in_v33d_rec, torch.full_like(kp_l, 25.0), kp_l)
                kd_l = torch.where(in_v33d_rec, torch.full_like(kd_l, 0.5), kd_l)

            update_leg_pd_gains(env, act_state, kp_l, kd_l)
            obs, _, dones, _ = wrapper.step(encode_q_to_norm(q_comb, limits))

            alive = torch.tensor([i not in first_recs for i in range(total_lanes)], device=device)
            apex_z = torch.where(alive, torch.maximum(apex_z, env.robot.data.root_link_pos_w[:, 2]), apex_z)
            near_h = alive & ((j_clock - rc.event_time).abs() < 0.05)
            p_abs = torch.rad2deg(torch.atan2(env.robot.data.projected_gravity_b[:, 0], -env.robot.data.projected_gravity_b[:, 2].clamp(max=-1e-4)).abs())
            pitch_hit = torch.where(near_h, torch.maximum(pitch_hit, p_abs), pitch_hit)
            nbg = alive & env.body_ground_seen & (bg_t < 0)
            bg_t = torch.where(nbg, j_clock, bg_t)

            if len(env.rally_records) > rec_cursor:
                for row in env.rally_records[rec_cursor:]:
                    eid = int(row["env_id"])
                    if eid not in first_recs:
                        first_recs[eid] = row
                rec_cursor = len(env.rally_records)
            if len(first_recs) >= total_lanes:
                break

    for g_idx, gname in enumerate(["G0_static_catch", "G1_loco_v2_stepping_rec", "G2_v33d_native_rec"]):
        s0, s1 = g_idx * n_sub, (g_idx + 1) * n_sub
        qstr = sum(1 for i in range(s0, s1) if first_recs[i].get("qualified_airborne_string_contact"))
        bg = sum(1 for i in range(s0, s1) if first_recs[i].get("body_ground_seen"))
        b_rel = sum(1 for i in range(s0, s1) if score_terminal_episode(first_recs[i], scoring_rel)["ball_side_complete_except_recovery"])
        b_str = sum(1 for i in range(s0, s1) if score_terminal_episode(first_recs[i], scoring_str)["ball_side_complete_except_recovery"])
        rel_c5 = sum(1 for i in range(s0, s1) if score_terminal_episode(first_recs[i], scoring_rel)["complete5"])
        str_c5 = sum(1 for i in range(s0, s1) if score_terminal_episode(first_recs[i], scoring_str)["complete5"])
        rnet = sum(1 for i in range(s0, s1) if first_recs[i].get("robot_net_fault"))
        print(f"\n=== {gname} | qstr={qstr}/16 b_rel={b_rel}/16 b_str={b_str}/16 bg={bg}/16 rnet={rnet} | REL_c5={rel_c5}/16 STR_c5={str_c5}/16 | med_z={float(apex_z[s0:s1].median()):.3f}m med_p={float(pitch_hit[s0:s1].median()):.1f}° ===")
        for i in range(s0, s0 + 8):
            r = first_recs[i]
            sr = score_terminal_episode(r, scoring_rel)
            lm = r.get("first_landing_m", [0,0,0])
            ov = r.get("outgoing_velocity_mps", [0,0,0])
            faults = [k for k, v in r.items() if k.endswith("_fault") and v]
            print(f"  L{i-s0:02d}: qstr={int(r.get('qualified_airborne_string_contact',0))} crs={int(r.get('crossed_net',0))} tgt={int(r.get('landed_target',0))} b_rel={int(sr['ball_side_complete_except_recovery'])} rec={int(sr['recovery_success'])} c5={int(sr['complete5'])} bg={int(r.get('body_ground_seen',0))}(t={float(bg_t[i]):.2f}) | land=({lm[0]:.2f},{lm[1]:+.2f}) vout={np.linalg.norm(ov):.1f} faults={faults}")

    os._exit(0)


if __name__ == "__main__":
    main()
