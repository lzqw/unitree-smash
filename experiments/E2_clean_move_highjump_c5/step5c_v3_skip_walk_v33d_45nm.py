#!/usr/bin/env python3
"""Step 5C-V3: 8-Arm Exact 16 kHz Probe — 100% Chaos-Free (Zero Go2WalkTransfer)
Calm Stand -> Direct V33d Strike PWA + V33d Approach + V33d Recovery + Real 45.4 Nm Go2 Calf Unlock!

Completely eliminates the chaotic 0.00-2.08 s Go2WalkTransfer run-up while
preserving 100% of V33d's proven strike PWA, Approach, and Recovery networks!
Tests real 20.71 kg Go2 hardware unlock ([23.7, 23.7, 45.4] Nm, [30.1, 30.1, 15.7] rad/s)
with phase-scheduled push Kp (25 -> 46) during the 0.18s takeoff impulse ONLY
while keeping V33d's exact native Kp=25/Kd=0.5 during landing recovery!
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
    from basic_locomotion_policy import yaw_from_quat_wxyz
    from clean_highjump_controller import (
        configure_env_actuators, decode_norm_to_q, encode_q_to_norm, update_leg_pd_gains,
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

    # 8 arms x 16 unseen serves = 128 lanes (ZERO Go2WalkTransfer in ALL 8 arms!)
    arms = [
        {"name": "S0_23nm_kp25_x65_ym6", "hw": False, "push_kp": 25.0, "push_kd": 0.50, "tx": 0.650, "ty":  0.010, "yaw": -6.0},
        {"name": "S1_23nm_kp25_x70_ym6", "hw": False, "push_kp": 25.0, "push_kd": 0.50, "tx": 0.700, "ty": -0.010, "yaw": -6.0},
        {"name": "S2_45nm_kp25_x70_ym6", "hw": True,  "push_kp": 25.0, "push_kd": 0.50, "tx": 0.700, "ty": -0.010, "yaw": -6.0},
        {"name": "S3_45nm_kp32_x70_ym6", "hw": True,  "push_kp": 32.0, "push_kd": 0.45, "tx": 0.700, "ty": -0.010, "yaw": -6.0},
        {"name": "S4_45nm_kp38_x70_ym6", "hw": True,  "push_kp": 38.0, "push_kd": 0.40, "tx": 0.700, "ty": -0.010, "yaw": -6.0},
        {"name": "S5_45nm_kp46_x70_ym6", "hw": True,  "push_kp": 46.0, "push_kd": 0.35, "tx": 0.700, "ty": -0.010, "yaw": -6.0},
        {"name": "S6_45nm_kp38_x67_ym6", "hw": True,  "push_kp": 38.0, "push_kd": 0.40, "tx": 0.670, "ty":  0.000, "yaw": -6.0},
        {"name": "S7_45nm_kp38_x72_y0",  "hw": True,  "push_kp": 38.0, "push_kd": 0.40, "tx": 0.720, "ty": -0.010, "yaw":  0.0},
    ]
    n_arms = len(arms)
    lanes = n_arms * n_s  # 128

    J_CLOCK_START = 1.92
    T_EP = 200  # j_clock 1.92 -> 3.92s

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 2.6
    cfg.seed = 20261213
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

    rn = zero_panel_reset_noise(lanes, 20261213)
    for ai, a in enumerate(arms):
        sl = slice(ai * n_s, (ai + 1) * n_s)
        rn["root_xy_m"][sl, 0] = a["tx"]
        rn["root_xy_m"][sl, 1] = a["ty"]
        rn["root_yaw_rad"][sl] = np.deg2rad(a["yaw"])

    env = Probe16kEnv(
        cfg, cases=serves16 * n_arms, reset_noise=rn,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    # Configure per-lane hardware torque/velocity limits (S0-S1 = 23.5 Nm old sim; S2-S7 = 45.4 Nm real Go2!)
    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.7, calf_nm=45.4,
        hip_thigh_vel=30.1, calf_vel=15.7, leg_kp=25.0, leg_kd=0.5,
    )
    eff = act_state["eff"]
    vel = act_state["vel"]
    leg_ids = act_state["leg_ids"]
    for ai, a in enumerate(arms):
        if not a["hw"]:
            sl = slice(ai * n_s, (ai + 1) * n_s)
            eff[sl, leg_ids] = 23.5
            vel[sl, leg_ids] = 30.0
    env.robot.write_joint_effort_limit_to_sim(eff, env_ids=act_state["all_dev"])
    env.robot.write_joint_velocity_limit_to_sim(vel, env_ids=act_state["all_dev"])
    leg_act = env.robot.actuators.get("legs")
    if leg_act is not None:
        for attr, src in (("effort_limit_sim", eff), ("effort_limit", eff), ("velocity_limit_sim", vel), ("velocity_limit", vel)):
            buf = getattr(leg_act, attr, None)
            if buf is not None:
                buf.copy_(src[:, leg_act.joint_indices])

    push_kp_arm = torch.zeros(lanes, device=device)
    push_kd_arm = torch.zeros(lanes, device=device)
    for ai, a in enumerate(arms):
        sl = slice(ai * n_s, (ai + 1) * n_s)
        push_kp_arm[sl] = a["push_kp"]
        push_kd_arm[sl] = a["push_kd"]

    v33d_actor, _ = load_ppo_initialized_actor(source_path, device)
    v33d_actor.load_state_dict(trained["actor"], strict=True)
    v33d_actor.configure_approach_gate(0.25)
    v33d_actor.eval()

    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    prejump_arm_np = np.array([-0.980, 1.182, -2.370, -1.739, -0.992, -0.706], dtype=np.float32)
    rn["joint_position_rad"][:, 12:] = (prejump_arm_np - default_q[12:].cpu().numpy())[None, :]
    env.reset_noise = rn

    rc = env._sm_residual_controller.reference_controller
    p_leg_start = float(rc.parameters[0, 2].item())
    p_leg_scale = float(rc.parameters[0, 4].item())
    print(f"[V33d NATIVE] leg_phase_start={p_leg_start:.4f} leg_clock_scale={p_leg_scale:.4f} -> local=0.75 @ t={p_leg_start + 0.75/p_leg_scale:.3f}s", flush=True)

    t0 = time.perf_counter()
    with torch.inference_mode():
        env._sm_residual_controller.reset()
        env._episode_has_stepped.zero_()
        env.episode_index.fill_(-1)
        obs, _ = wrapper.reset()

        bg_ever = torch.zeros(lanes, dtype=torch.bool, device=device)
        max_z = torch.zeros(lanes, device=device)
        signed_pitch_hit = torch.zeros(lanes, device=device)
        yaw_hit = torch.zeros(lanes, device=device)
        base_x_hit = torch.zeros(lanes, device=device)
        hit_rec = torch.zeros(lanes, dtype=torch.bool, device=device)
        ht_idx = torch.tensor(act_state["hip_thigh_ids"], device=device)
        cf_idx = torch.tensor(act_state["calf_ids"], device=device)
        peak_ht = torch.zeros(lanes, device=device)
        peak_cf = torch.zeros(lanes, device=device)

        for tick in range(T_EP):
            pub = obs["policy"] if hasattr(obs, "keys") else obs
            j_clock = torch.full((lanes,), J_CLOCK_START + tick * 0.01, device=device)
            j_obs = pub.clone(); j_obs[:, 775] = j_clock
            if tick < 8:
                j_obs[:, 770:775] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device)

            rg = recovery_gate(env.rally, j_obs, mode=rec_mode).reshape(-1, 1)
            local_rel_t = env.rally.release_time + J_CLOCK_START
            # Full V33d residual (Approach + Recovery — 100% preserved!)
            v33d_res = v33d_actor._gated_distribution(j_obs, rg, release_time=local_rel_t).loc.clamp(-1.0, 1.0)
            full_act = env._sm_residual_controller.apply_residual({"policy": j_obs}, v33d_res, default_q, limits).detach()

            # Compute exact native local strike clock: local < 0.75 would invoke chaotic Go2WalkTransfer!
            ev_t = torch.where(rc.planned, rc.event_time, torch.full((lanes,), 2.75, device=device))
            local = (j_clock - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t - 2.75)) * rc.parameters[:, 4]

            # ZERO Go2WalkTransfer: for local < 0.75 hold calm upright stance, then smoothly blend [0.75, 0.85] -> 100% V33d strike+Approach+Recovery!
            q_full = decode_norm_to_q(full_act, limits)
            alpha_strike = ((local - 0.75) / 0.10).clamp(0.0, 1.0)
            q_stand = default_q[:12][None, :].expand(lanes, -1)
            q_full[:, :12] = torch.lerp(q_stand, q_full[:, :12], alpha_strike[:, None])

            # Phase-scheduled Go2 push Kp boost ONLY during explosive takeoff push-off (local in [1.02, 1.25])!
            # Keeps V33d's exact native Kp=25/Kd=0.5 during crouch, flight, AND landing recovery!
            in_push = (local >= 1.02) & (local <= 1.25)
            kp_l = torch.where(in_push, push_kp_arm, torch.full((lanes,), 25.0, device=device))
            kd_l = torch.where(in_push, push_kd_arm, torch.full((lanes,), 0.50, device=device))

            update_leg_pd_gains(env, act_state, kp_l, kd_l)
            obs, _, _, _ = wrapper.step(encode_q_to_norm(q_full, limits))

            d = env.robot.data
            max_z = torch.maximum(max_z, d.root_link_pos_w[:, 2])
            bg_ever |= env.body_ground_seen
            peak_ht = torch.maximum(peak_ht, d.applied_torque[:, ht_idx].abs().amax(dim=1))
            peak_cf = torch.maximum(peak_cf, d.applied_torque[:, cf_idx].abs().amax(dim=1))
            near_h = (~hit_rec) & ((j_clock - ev_t).abs() < 0.015)
            if bool(near_h.any()):
                gb = d.projected_gravity_b
                sp = torch.rad2deg(torch.atan2(gb[:, 0], -gb[:, 2].clamp(max=-1e-4)))
                ry = torch.rad2deg(yaw_from_quat_wxyz(d.root_link_quat_w))
                rl = d.root_link_pos_w - env.scene.env_origins
                signed_pitch_hit = torch.where(near_h, sp, signed_pitch_hit)
                yaw_hit = torch.where(near_h, ry, yaw_hit)
                base_x_hit = torch.where(near_h, rl[:, 0], base_x_hit)
                hit_rec |= near_h

        r = env.rally
        print(f"\n=== STEP 5C-V3 ZERO-WALK + DIRECT V33D STRIKE/APP/REC + 45.4NM UNLOCK (16 unseen: 8PA+8PB) in {time.perf_counter()-t0:.1f}s ===", flush=True)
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
                f"| land=({med_lx:.2f},{med_ly:+.2f}) v=({med_vx:+.1f},{med_vy:+.1f},{med_vz:+.1f}) "
                f"| z={float(max_z[sl].median()):.3f}m xh={float(base_x_hit[sl].median()):.2f} p={float(signed_pitch_hit[sl].median()):+.1f}° yaw={float(yaw_hit[sl].median()):+.1f}° "
                f"| tau={float(peak_ht[sl].max()):.1f}/{float(peak_cf[sl].max()):.1f}Nm",
                flush=True,
            )
    os._exit(0)


if __name__ == "__main__":
    main()
