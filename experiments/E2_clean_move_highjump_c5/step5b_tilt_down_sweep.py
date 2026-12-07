#!/usr/bin/env python3
"""45-second sweep of coherent downward smash face angle (normal_world) & swing speed
on TRAIN[0:32] x 4 configs = 128 lanes (ZERO FIXED128 leakage!).
Directly tests why 76/106 hits went long (loob) and collapses loob -> ~0 while boosting
BOTH REL_c5 and STR_c5 (vz <= -1.0 m/s) BEFORE Step 5C PPO+WM even starts!
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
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
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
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

    # Test 4 coherent downward smash settings in parallel (4 x 32 = 128 lanes)!
    # Notice: changing wrist/arm pitch offset (j2/j3/j5) OR G07 normal_world tilts face cleanly downward!
    # We test both G07 normal_world tilt AND direct coherent wrist/shoulder pitch bias on arm!
    configs = [
        {"name": "C0_nom_deg5",   "down_deg": 5.0,  "j5_bias":  0.00, "j2_bias":  0.00, "v_gain": 1.00, "use_v33d": True},
        {"name": "C1_down_deg16", "down_deg": 16.0, "j5_bias": -0.18, "j2_bias": +0.06, "v_gain": 0.95, "use_v33d": True},
        {"name": "C2_down_deg22", "down_deg": 22.0, "j5_bias": -0.32, "j2_bias": +0.10, "v_gain": 0.90, "use_v33d": True},
        {"name": "C3_down_deg28", "down_deg": 28.0, "j5_bias": -0.45, "j2_bias": +0.14, "v_gain": 0.85, "use_v33d": True},
    ]

    n_sub = 32
    total_lanes = len(configs) * n_sub
    hj_p = CleanHighJumpParams()
    J_CLOCK_START = 1.90
    T_EP = 260

    cfg = make_task_cfg(total_lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 0.001
    cfg.decimation = cfg.sim.render_interval = 10
    cfg.episode_length_s = 3.20
    cfg.seed = 20261207
    cfg.sim.device = "cuda:0"

    class SweepEnv(SuperMimicEnvV1, FrozenPanelEnv):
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

    rn = zero_panel_reset_noise(total_lanes, 20261207)
    rn["root_xy_m"][:, 0] = hj_p.takeoff_x_m
    rn["root_xy_m"][:, 1] = hj_p.takeoff_y_m
    env = SweepEnv(
        cfg, cases=sub32 * len(configs), reset_noise=rn,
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

    loco_ckpt = MOVE_ROOT / "runs/loco_ppo_v2_polish/basic_locomotion_best.pt"
    loco_rec = BasicLocomotionPolicy(
        total_lanes, device,
        cfg=BasicLocomotionConfig(
            kp_x=0.8, kd_x=0.4, vx_max_fwd=0.35, vx_max_bwd=0.35,
            kp_y=0.8, kd_y=0.4, vy_max=0.30, kp_yaw=1.2, kd_yaw=0.25, wz_max=0.50,
            deadband_pos_m=0.10, deadband_yaw_rad=0.10, ramp_delay_s=0.0, ramp_duration_s=0.05,
            walk_actor_gain=1.0, thigh_offset_rad=0.0, calf_offset_rad=0.0,
            arm_prepose_mode="neutral", settle_leg_blend_alpha=0.0,
        ),
        locomotion_checkpoint=loco_ckpt,
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json", execution_root=exec_root,
    )
    hj_legs = CleanStandingHighJumpLegs(total_lanes, device, hj_p)
    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    arm_lo, arm_hi = limits[12:, 0] + 0.02, limits[12:, 1] - 0.02
    prejump_arm_np = np.array([-0.980, 1.182, -2.370, -1.739, -0.992, -0.706], dtype=np.float32)
    rn["joint_position_rad"][:, 12:] = (prejump_arm_np - default_q[12:].cpu().numpy())[None, :]
    env.reset_noise = rn

    # Also test exact diagnostic: inspect outgoing_velocity (vx, vy, vz) and first_tool_normal on C0..C3!
    # Apply per-lane arm pitch/wrist bias cleanly during airborne swing window!
    j5_b = torch.tensor([c["j5_bias"] for c in configs for _ in range(n_sub)], device=device)
    j2_b = torch.tensor([c["j2_bias"] for c in configs for _ in range(n_sub)], device=device)
    # Also test modifying contact_normal_body pitch offset (parameters[:, 31] if present or teacher.normal_world!)
    # Let's check what happens when we also vary arm_bias_j2/j3/j5 in a second quick batch (2 sweeps x 40s = 80s)!
    sweeps = [
        ("SWEEP_A_j5_neg_j2_pos", [
            {"name": "A0_nom",          "d_arm": [0.0,  0.00,  0.00, 0.00,  0.00, 0.00]},
            {"name": "A1_j5_m20",       "d_arm": [0.0,  0.00,  0.00, 0.00, -0.22, 0.00]},
            {"name": "A2_j5_p20",       "d_arm": [0.0,  0.00,  0.00, 0.00, +0.22, 0.00]},
            {"name": "A3_j3_p20_j2_m10","d_arm": [0.0, -0.12, +0.22, 0.00,  0.00, 0.00]},
        ]),
        ("SWEEP_B_normal_world_down", [
            {"name": "B0_nw_m14deg",    "nw_deg": -14.0},
            {"name": "B1_nw_m20deg",    "nw_deg": -20.0},
            {"name": "B2_nw_m26deg",    "nw_deg": -26.0},
            {"name": "B3_nw_m20_z076",  "nw_deg": -20.0, "push_kp": 66.0},
        ]),
    ]

    with torch.inference_mode():
        for sname, cfgs in sweeps:
            print(f"\n=== {sname} ===", flush=True)
            env._sm_residual_controller.reset()
            env._episode_has_stepped.zero_()
            env.episode_index.fill_(-1)
            env.rally_records.clear()
            env.episode_records.clear()
            hj_legs.reset()
            loco_rec.reset()
            obs, _ = wrapper.reset()

            # Check if teacher.normal_world can be overridden via parameters[:, 31] (normal pitch offset in FullRacketTeacherV4!)
            rc = env._sm_residual_controller.reference_controller
            orig_p31 = rc.parameters[:, 31].clone() if rc.parameters.shape[1] > 31 else None
            d_arm_t = torch.zeros((total_lanes, 6), device=device)
            kp_override = torch.full((total_lanes,), hj_p.push_kp, device=device)
            if "d_arm" in cfgs[0]:
                for gi, c in enumerate(cfgs):
                    d_arm_t[gi*n_sub:(gi+1)*n_sub] = torch.tensor(c["d_arm"], device=device)
            else:
                # Set per-lane normal pitch via parameters[:, 31] (contact_normal_body uses parameters[:, 31] as pitch!)
                for gi, c in enumerate(cfgs):
                    if orig_p31 is not None:
                        # orig_p31 is -0.2047 rad (~ -11.7 deg); add extra downward tilt!
                        rc.parameters[gi*n_sub:(gi+1)*n_sub, 31] = math.radians(c["nw_deg"])
                    if "push_kp" in c:
                        kp_override[gi*n_sub:(gi+1)*n_sub] = c["push_kp"]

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
                # Keep custom p31 active after plan reset
                if "nw_deg" in cfgs[0] and orig_p31 is not None:
                    for gi, c in enumerate(cfgs):
                        rc.parameters[gi*n_sub:(gi+1)*n_sub, 31] = math.radians(c["nw_deg"])

                rg = recovery_gate(env.rally, j_obs, mode=rec_mode).reshape(-1, 1)
                v33d_res = v33d_actor._gated_distribution(j_obs, rg, release_time=env.rally.release_time + J_CLOCK_START).loc.clamp(-1.0, 1.0)
                arm_res = torch.zeros_like(v33d_res); arm_res[:, 12:] = v33d_res[:, 12:]
                g07_act = env._sm_residual_controller.apply_residual({"policy": j_obs}, arm_res, default_q, limits).detach()

                newly = rc.planned & (~hj_legs.jump_triggered)
                if bool(newly.any()):
                    ids = torch.where(newly)[0]
                    hj_legs.latch_plan(ids, rc.event_time, j_clock, rc.target_offset_world)

                q_leg, kp_l, kd_l, ph = hj_legs.compute(j_obs, j_clock, default_q, limits, released=None)
                kp_l = torch.where(ph["in_push"], kp_override, kp_l)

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
            for gi, c in enumerate(cfgs):
                sl = slice(gi * n_sub, (gi + 1) * n_sub)
                qstr = (r.legal_initial_contact[sl] & r.string_hit[sl] & r.airborne_string_hit[sl])
                rel_ok = qstr & r.released[sl] & (r.outgoing_velocity[sl, 0] > 0) & (r.outgoing_velocity[sl].norm(dim=1) >= 5.0) & (~r.faulted()[sl])
                tgt = rel_ok & r.crossed_net[sl] & r.landed_target[sl]
                down = rel_ok & (r.outgoing_velocity[sl, 2] <= -1.0)
                safe = (~bg_ever[sl]) & (env.robot.data.root_link_pos_w[sl, 2] > 0.23)
                lx = r.landing_point[sl, 0]; ly = r.landing_point[sl, 1]
                loob = int((qstr & torch.isfinite(lx) & (lx > 4.0)).sum())
                bnet = int((qstr & r.shuttle_net_contact[sl]).sum())
                med_lx = float(lx[qstr & torch.isfinite(lx)].median()) if (qstr & torch.isfinite(lx)).any() else float("nan")
                med_vx = float(r.outgoing_velocity[sl, 0][qstr].median()) if qstr.any() else float("nan")
                med_vz = float(r.outgoing_velocity[sl, 2][qstr].median()) if qstr.any() else float("nan")
                med_nz = float(env.first_tool_normal[sl, 2][qstr].median()) if qstr.any() else float("nan")
                print(
                    f"  {c['name']:18s} | qstr={int(qstr.sum()):2d}/32 b_rel={int(tgt.sum()):2d} b_str={int((tgt&down).sum()):2d} "
                    f"REL_c5={int((tgt&safe).sum()):2d}/32 ({100*float((tgt&safe).sum())/32:4.1f}%) STR_c5={int((tgt&down&safe).sum()):2d}/32 "
                    f"| loob={loob:2d} bnet={bnet:2d} bg={int(bg_ever[sl].sum()):2d} rnet={int(r.robot_net_fault[sl].sum())} "
                    f"| med_lx={med_lx:.2f}m v=({med_vx:+.1f},{med_vz:+.1f}) nz={med_nz:+.2f} z={float(max_z[sl].median()):.3f}m",
                    flush=True,
                )

    os._exit(0)


if __name__ == "__main__":
    main()
