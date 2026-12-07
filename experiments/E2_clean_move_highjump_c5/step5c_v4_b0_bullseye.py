#!/usr/bin/env python3
"""Step 5C-V4: 8-Arm Surgical Aiming Calibration around proven B0 (qstr=13/16, bg=2/16, rnet=0, ly=+0.29m).

Keeps B0's exact calm-standing 45.4 Nm leg jump (yaw=0, rl=-0.0466, kp=57.75, bg=2/16, rnet=0)
100% locked while sweeping 7 surgical aiming knobs to pull med_lx from 4.66m -> ~3.15m bullseye
and maximize zero-shot REL_c5 & STR_c5 BEFORE 16 kHz Antithetic PPO + World Model training!
"""
from __future__ import annotations

import argparse
import gzip
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

HERE = Path(__file__).resolve().parent
MOVE_ROOT = Path("/home/autodrive/LZQW/experiments/move_to_takeoff_jumpspike")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
APP_ROOT = Path("/home/autodrive/supermimic_e1_v2_approach_scale")
for p in (str(REC_ROOT / "scripts"), str(REC_ROOT), str(MOVE_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")


def reserved_case_ids(execution_root: Path) -> set[str]:
    ids: set[str] = set()
    p01 = execution_root / "reports/G07_full_racket_v4/protocol_frozen01"
    for name in ("training_cases.json", "A_cases.json", "B_cases.json"):
        p = p01 / name
        if p.is_file():
            d = json.loads(p.read_text())
            rows = d.get("cases", d) if isinstance(d, dict) else d
            ids.update(r["case_id"] for r in rows)
    rs = APP_ROOT / "reports/supermimic_research_scale_20261121"
    for name in ("fixed128.json.gz", "independent512.json.gz"):
        p = rs / name
        if p.is_file():
            d = json.loads(gzip.decompress(p.read_bytes()))
            ids.update(r["case_id"] for r in d["cases"])
    return ids


def main():
    from isaaclab.app import AppLauncher
    from champion_registry import CHAMPION_CHECKPOINT, DEFAULT_G07_EXECUTION_ROOT
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from freeze_full_racket_protocol_v4 import incoming_cases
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

    assert str(REC_ROOT) in inspect.getfile(load_ppo_initialized_actor)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    trained = torch.load(CHAMPION_CHECKPOINT, map_location="cpu", weights_only=False)
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    rec_mode = resolve_contract(trained)[0]["recovery_gate"]

    forb = reserved_case_ids(exec_root)
    pa = [c for c in incoming_cases(64, 910001, "A") if c["case_id"] not in forb][:8]
    pb = [c for c in incoming_cases(64, 920001, "B") if c["case_id"] not in forb][:8]
    serves16 = pa + pb
    n_s = len(serves16)

    arms = [
        {"name": "C0_B0_exact",         "tx": 0.645, "d_norm": 0.00, "v_w": [0.80, 0.0, -1.20], "vg": 1.00, "dq":  0.00},
        {"name": "C1_B0_tx70",          "tx": 0.700, "d_norm": 0.00, "v_w": [0.80, 0.0, -1.20], "vg": 1.00, "dq":  0.00},
        {"name": "C2_B0_dn12",          "tx": 0.645, "d_norm": 0.12, "v_w": [0.70, 0.0, -1.55], "vg": 1.00, "dq":  0.00},
        {"name": "C3_B0_dn22",          "tx": 0.645, "d_norm": 0.22, "v_w": [0.60, 0.0, -1.75], "vg": 1.00, "dq":  0.00},
        {"name": "C4_B0_vg080",         "tx": 0.645, "d_norm": 0.00, "v_w": [0.80, 0.0, -1.20], "vg": 0.80, "dq":  0.00},
        {"name": "C5_B0_tx69_vg82_dn14","tx": 0.690, "d_norm": 0.14, "v_w": [0.68, 0.0, -1.60], "vg": 0.82, "dq":  0.00},
        {"name": "C6_B0_dq_p070",       "tx": 0.645, "d_norm": 0.00, "v_w": [0.80, 0.0, -1.20], "vg": 1.00, "dq": +0.70},
        {"name": "C7_B0_dq_m070",       "tx": 0.645, "d_norm": 0.00, "v_w": [0.80, 0.0, -1.20], "vg": 1.00, "dq": -0.70},
    ]
    n_arms = len(arms)
    lanes = n_arms * n_s  # 128

    J_CLOCK_START = 1.90
    T_EP = 190

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 2.6
    cfg.seed = 20261214
    cfg.sim.device = "cuda:0"

    class Probe16kEnv(SuperMimicEnvV1, FrozenPanelEnv):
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

    rn = zero_panel_reset_noise(lanes, 20261214)
    for ai, a in enumerate(arms):
        sl = slice(ai * n_s, (ai + 1) * n_s)
        rn["root_xy_m"][sl, 0] = a["tx"]
        rn["root_xy_m"][sl, 1] = -0.02

    env = Probe16kEnv(
        cfg, cases=serves16 * n_arms, reset_noise=rn,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.7, calf_nm=45.4,
        hip_thigh_vel=30.1, calf_vel=15.7, leg_kp=35.0, leg_kd=1.0,
    )
    v33d_actor, _ = load_ppo_initialized_actor(source_path, device)
    v33d_actor.load_state_dict(trained["actor"], strict=True)
    v33d_actor.configure_approach_gate(0.25)
    v33d_actor.eval()

    loco_rec = BasicLocomotionPolicy(
        lanes, device,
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

    rc = env._sm_residual_controller.reference_controller
    base_p7 = float(rc.parameters[0, 7].item())
    base_p37 = float(rc.parameters[0, 37].item())
    p7_vec = torch.full((lanes,), base_p7, device=device)
    p37_vec = torch.full((lanes,), base_p37, device=device)
    vel_ovr = torch.zeros((lanes, 3), device=device)
    dq_unit = torch.tensor([-0.13, -0.12, +0.06, -0.01, +0.19, -0.02], device=device)
    dq_vec = torch.zeros((lanes, 6), device=device)
    hj_list = []

    for ai, a in enumerate(arms):
        sl = slice(ai * n_s, (ai + 1) * n_s)
        p7_vec[sl] = base_p7 * float(a["vg"])
        p37_vec[sl] = base_p37 + float(a["d_norm"])
        vel_ovr[sl] = torch.tensor(a["v_w"], device=device)[None, :]
        dq_vec[sl] = float(a["dq"]) * dq_unit[None, :]
        hj_list.append(CleanStandingHighJumpLegs(n_s, device, CleanHighJumpParams(takeoff_x_m=a["tx"])))

    rc.teacher.velocity_world_override = vel_ovr

    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    arm_lo, arm_hi = limits[12:, 0] + 0.02, limits[12:, 1] - 0.02
    prejump_arm_np = np.array([-0.980, 1.182, -2.370, -1.739, -0.992, -0.706], dtype=np.float32)
    rn["joint_position_rad"][:, 12:] = (prejump_arm_np - default_q[12:].cpu().numpy())[None, :]
    env.reset_noise = rn

    t0 = time.perf_counter()
    with torch.inference_mode():
        env._sm_residual_controller.reset()
        env._episode_has_stepped.zero_()
        env.episode_index.fill_(-1)
        for h in hj_list:
            h.reset()
        loco_rec.reset()
        obs, _ = wrapper.reset()
        rc.parameters[:, 7] = p7_vec
        rc.parameters[:, 37] = p37_vec

        landed_tick = torch.full((lanes,), -1, dtype=torch.long, device=device)
        land_xy = torch.zeros((lanes, 2), device=device)
        bg_ever = torch.zeros(lanes, dtype=torch.bool, device=device)
        max_z = torch.zeros(lanes, device=device)
        base_x_hit = torch.zeros(lanes, device=device)
        hit_rec = torch.zeros(lanes, dtype=torch.bool, device=device)

        for tick in range(T_EP):
            pub = obs["policy"] if hasattr(obs, "keys") else obs
            j_clock = torch.full((lanes,), J_CLOCK_START + tick * 0.01, device=device)
            j_obs = pub.clone(); j_obs[:, 775] = j_clock
            if tick < 10:
                j_obs[:, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device)

            rg = recovery_gate(env.rally, j_obs, mode=rec_mode).reshape(-1, 1)
            v33d_res = v33d_actor._gated_distribution(j_obs, rg, release_time=env.rally.release_time + J_CLOCK_START).loc.clamp(-1.0, 1.0)
            arm_res = torch.zeros_like(v33d_res); arm_res[:, 12:] = v33d_res[:, 12:]
            g07_act = env._sm_residual_controller.apply_residual({"policy": j_obs}, arm_res, default_q, limits).detach()

            q_leg_all = torch.zeros((lanes, 12), device=device)
            kp_all = torch.zeros(lanes, device=device)
            kd_all = torch.zeros(lanes, device=device)
            tc0_all = torch.zeros(lanes, device=device)
            for ai, hj in enumerate(hj_list):
                sl = slice(ai * n_s, (ai + 1) * n_s)
                newly = rc.planned[sl] & (~hj.jump_triggered)
                if bool(newly.any()):
                    hj.latch_plan(torch.where(newly)[0], rc.event_time[sl], j_clock[sl], rc.target_offset_world[sl])
                ql, kpl, kdl, _ = hj.compute(j_obs[sl], j_clock[sl], default_q, limits, released=None)
                q_leg_all[sl] = ql; kp_all[sl] = kpl; kd_all[sl] = kdl; tc0_all[sl] = hj.t_crouch0

            ft_cnt = (j_obs[:, 57:61] > 0.5).sum(dim=1)
            jl = (landed_tick < 0) & env.observed_airborne_seen & (ft_cnt >= 2) & (j_clock >= tc0_all + 0.52)
            if bool(jl.any()):
                ji = torch.where(jl)[0]
                landed_tick[ji] = tick
                land_xy[ji] = (env.robot.data.root_link_pos_w[ji] - env.scene.env_origins[ji])[:, :2]
                loco_rec.reset(ji)
            in_lrec = (landed_tick >= 0) & ((tick - landed_tick) >= 10)
            if bool(in_lrec.any()):
                rl = env.robot.data.root_link_pos_w - env.scene.env_origins
                ry = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                la, _ = loco_rec.act(public_obs=j_obs, root_xy=rl[:, :2], root_yaw=ry, target_xy=land_xy, target_yaw=torch.zeros(lanes, device=device), default_joint_pos=default_q, joint_limits=limits, active_mask=in_lrec)
                q_leg_all = torch.where(in_lrec[:, None], decode_norm_to_q(la, limits)[:, :12], q_leg_all)
                kp_all = torch.where(in_lrec, torch.full_like(kp_all, 28.0), kp_all)
                kd_all = torch.where(in_lrec, torch.full_like(kd_all, 0.70), kd_all)

            q_comb = decode_norm_to_q(g07_act, limits)
            q_comb[:, :12] = q_leg_all
            in_swing = (~env.rally.released) & ((rc.event_time - j_clock).abs() < 0.25)
            q_comb[:, 12:] = (q_comb[:, 12:] + torch.where(in_swing[:, None], dq_vec, torch.zeros_like(dq_vec))).clamp(arm_lo[None], arm_hi[None])
            update_leg_pd_gains(env, act_state, kp_all, kd_all)
            obs, _, _, _ = wrapper.step(encode_q_to_norm(q_comb, limits))

            d = env.robot.data
            max_z = torch.maximum(max_z, d.root_link_pos_w[:, 2])
            bg_ever |= env.body_ground_seen
            near_h = (~hit_rec) & ((j_clock - rc.event_time).abs() < 0.015)
            if bool(near_h.any()):
                rl = d.root_link_pos_w - env.scene.env_origins
                base_x_hit = torch.where(near_h, rl[:, 0], base_x_hit)
                hit_rec |= near_h

        r = env.rally
        print(f"\n=== STEP 5C-V4 B0 BULLSEYE SWEEP EXACT 16 kHz (16 unseen: 8PA+8PB) in {time.perf_counter()-t0:.1f}s ===", flush=True)
        for ai, a in enumerate(arms):
            sl = slice(ai * n_s, (ai + 1) * n_s)
            qstr = r.legal_initial_contact[sl] & r.string_hit[sl] & r.airborne_string_hit[sl]
            rel_ok = qstr & r.released[sl] & (r.outgoing_velocity[sl, 0] > 0) & (r.outgoing_velocity[sl].norm(dim=1) >= 5.0) & (~r.faulted()[sl])
            tgt = rel_ok & r.crossed_net[sl] & r.landed_target[sl]
            down = tgt & (r.outgoing_velocity[sl, 2] <= -1.0)
            safe = (~bg_ever[sl]) & (env.robot.data.root_link_pos_w[sl, 2] > 0.23) & (~r.robot_net_fault[sl])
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
                f"  {a['name']:22s} | qstr={int(qstr.sum()):2d}/16 b_rel={int(tgt.sum()):2d} b_str={int(down.sum()):2d} "
                f"| REL_c5={int((tgt&safe).sum()):2d}/16 ({100*float((tgt&safe).sum())/16:5.1f}%) STR_c5={int((down&safe).sum()):2d}/16 ({100*float((down&safe).sum())/16:5.1f}%) "
                f"| loob={loob:2d} woob={woob:2d} bnet={bnet:2d} bg={int(bg_ever[sl].sum()):2d} rnet={int(r.robot_net_fault[sl].sum())} "
                f"| land=({med_lx:.2f},{med_ly:+.2f}) v=({med_vx:+.1f},{med_vy:+.1f},{med_vz:+.1f}) | z={float(max_z[sl].median()):.3f}m xh={float(base_x_hit[sl].median()):.2f}",
                flush=True,
            )
    os._exit(0)


if __name__ == "__main__":
    main()
