#!/usr/bin/env python3
"""Step 7A-V2: 4-Arm Exact 16 kHz Comparison of Unlocked 45.4 Nm Go2 Calf Torque
(WITHOUT choking calf_vel below original sim's 30.0 rad/s!) after REAL Chaos-Free
RunInBridge, scored with 100% EXACT official env.rally_recovery_success & complete5!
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

R03_CKPT = Path("/home/autodrive/LZQW/experiments/E1_v2_recovery_scale/v26a_recovery_opt/ppo_run03_dyna_wm/iter_02.pt")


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
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from freeze_full_racket_protocol_v4 import incoming_cases
    from quadsmash.control.full_racket_walk_heading_v4 import walk_heading_arguments
    from quadsmash.rl.supermimic_policy_execution_v1 import recovery_gate, resolve_contract
    from quadsmash.rl.supermimic_task_contract import make_task_cfg, resolve_task_contract, validate_sweep_contract, zero_panel_reset_noise
    from quadsmash.rl.supermimic_terminal_scoring import relaxed_scoring_protocol
    from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
    from quadsmash.tasks.stand.full_racket_eval_env_v4 import FrozenPanelEnv
    from quadsmash.tasks.stand.supermimic_env_v1 import SuperMimicEnvV1
    from basic_locomotion_policy import BasicLocomotionConfig, BasicLocomotionPolicy, yaw_from_quat_wxyz
    from clean_highjump_controller import configure_env_actuators, update_leg_pd_gains

    assert str(REC_ROOT) in inspect.getfile(load_ppo_initialized_actor)
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    trained = torch.load(R03_CKPT, map_location="cpu", weights_only=False)
    source_path = Path(trained["metadata"]["init_policy_checkpoint"]["path"])
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    contract, protocol, _, receipt = resolve_task_contract(source, source_path, execution_root=exec_root, root=exec_root)
    run_contract = dict(contract, relaxed_scoring=relaxed_scoring_protocol())
    rec_mode = resolve_contract(trained)[0]["recovery_gate"]

    forb = reserved_case_ids(exec_root)
    pa = [c for c in incoming_cases(96, 930001, "A") if c["case_id"] not in forb][:16]
    pb = [c for c in incoming_cases(96, 930002, "B") if c["case_id"] not in forb][:16]
    serves32 = pa + pb
    n_s = 32

    arms = [
        {"name": "H0_sim23nm_v30_kp25",    "ht_nm": 23.5, "cf_nm": 23.5, "cf_v": 30.0, "pkp": 25.0, "pkd": 0.50, "ax":  0.000},
        {"name": "H1_hw45nm_v30_kp25",     "ht_nm": 23.7, "cf_nm": 45.4, "cf_v": 30.1, "pkp": 25.0, "pkd": 0.50, "ax":  0.000},
        {"name": "H2_hw45nm_v30_pkp28",    "ht_nm": 23.7, "cf_nm": 45.4, "cf_v": 30.1, "pkp": 28.0, "pkd": 0.45, "ax": -0.020},
        {"name": "H3_hw45nm_v30_pkp32",    "ht_nm": 23.7, "cf_nm": 45.4, "cf_v": 30.1, "pkp": 32.0, "pkd": 0.42, "ax": -0.035},
    ]
    n_arms = len(arms)
    lanes = n_arms * n_s  # 128
    T_BRIDGE = 200
    T_JUMP = 280  # t = 2.00 -> 4.80 s (full official relaxed & strict recovery window!)

    cfg = make_task_cfg(lanes, run_contract, protocol, receipt, execution_root=exec_root)
    cfg.sim.dt = 6.25e-5
    cfg.decimation = cfg.sim.render_interval = 160
    cfg.episode_length_s = 6.0
    cfg.seed = 20261250
    cfg.sim.device = "cuda:0"
    validate_sweep_contract(cfg, run_contract, None)

    class HwProbeEnv(SuperMimicEnvV1, FrozenPanelEnv):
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
                ids = torch.where((~self.launch_done) & (self.episode_length_buf >= T_BRIDGE))[0]
                if len(ids):
                    self.initialize_rally_launch(ids)

    rr = np.random.default_rng(20261250)
    dx_s = rr.uniform(-0.025, 0.025, n_s).astype(np.float32)
    dy_s = rr.uniform(-0.025, 0.025, n_s).astype(np.float32)
    dyaw_s = np.deg2rad(rr.uniform(-2.5, 2.5, n_s)).astype(np.float32)
    dq_s = rr.uniform(-0.02, 0.02, (n_s, 12)).astype(np.float32)
    # 8 clean + 24 perturbed (identical across all 4 arms!)
    dx_s[:8] = 0.0; dy_s[:8] = 0.0; dyaw_s[:8] = 0.0; dq_s[:8] = 0.0

    rn = zero_panel_reset_noise(lanes, 20261250)
    for ai, a in enumerate(arms):
        sl = slice(ai * n_s, (ai + 1) * n_s)
        rn["root_xy_m"][sl, 0] = a["ax"] + dx_s
        rn["root_xy_m"][sl, 1] = dy_s
        rn["root_yaw_rad"][sl] = dyaw_s
        rn["joint_position_rad"][sl, :12] = dq_s

    env = HwProbeEnv(
        cfg, cases=serves32 * n_arms, reset_noise=rn,
        residual_policy_checkpoint=source, g07_execution_root=exec_root,
        contact_flight_recovery=run_contract["contact_flight_recovery"],
        relaxed_protocol=run_contract["relaxed_scoring"],
        relaxed_survival_diagnostic=True,
    )
    wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
    device = env.device

    act_state = configure_env_actuators(
        env, hw_unlocked=True, hip_thigh_nm=23.7, calf_nm=45.4,
        hip_thigh_vel=30.1, calf_vel=30.1, leg_kp=25.0, leg_kd=0.50,
    )
    eff, vel = act_state["eff"], act_state["vel"]
    ht_ids, cf_ids = act_state["hip_thigh_ids"], act_state["calf_ids"]
    pkp_vec = torch.zeros(lanes, device=device)
    pkd_vec = torch.zeros(lanes, device=device)
    anchor_xy = torch.zeros((lanes, 2), device=device)
    for ai, a in enumerate(arms):
        sl = slice(ai * n_s, (ai + 1) * n_s)
        eff[sl, ht_ids] = a["ht_nm"]
        eff[sl, cf_ids] = a["cf_nm"]
        vel[sl, cf_ids] = a["cf_v"]
        pkp_vec[sl] = a["pkp"]
        pkd_vec[sl] = a["pkd"]
        anchor_xy[sl, 0] = a["ax"]
    env.robot.write_joint_effort_limit_to_sim(eff, env_ids=act_state["all_dev"])
    env.robot.write_joint_velocity_limit_to_sim(vel, env_ids=act_state["all_dev"])
    leg_act = env.robot.actuators.get("legs")
    if leg_act is not None:
        for attr, src in (("effort_limit_sim", eff), ("effort_limit", eff), ("velocity_limit_sim", vel), ("velocity_limit", vel)):
            buf = getattr(leg_act, attr, None)
            if buf is not None:
                buf.copy_(src[:, leg_act.joint_indices])

    actor, _ = load_ppo_initialized_actor(source_path, device)
    actor.load_state_dict(trained["actor"], strict=True)
    actor.configure_approach_gate(0.25)
    actor.eval()

    loco = BasicLocomotionPolicy(
        lanes, device,
        cfg=BasicLocomotionConfig(
            kp_x=2.40, kd_x=0.25, vx_max_fwd=0.72, vx_max_bwd=0.52,
            kp_y=2.40, kd_y=0.25, vy_max=0.46, kp_yaw=2.50, kd_yaw=0.20, wz_max=0.85,
            deadband_pos_m=0.015, deadband_yaw_rad=0.020, ramp_delay_s=0.04, ramp_duration_s=0.18,
            walk_actor_gain=1.0, thigh_offset_rad=0.0, calf_offset_rad=0.0,
            arm_prepose_mode="neutral", settle_leg_blend_alpha=0.0,
        ),
        locomotion_checkpoint=MOVE_ROOT / "runs/loco_ppo_v2_polish/basic_locomotion_best.pt",
        run_in_bridge_checkpoint=MOVE_ROOT / "runs/run_in_bridge_v2_polish/run_in_bridge_best.pt",
        manifest_path=exec_root / "configs/g07_go2_walk_transfer.json",
        execution_root=exec_root,
    )

    default_q = env._sm_residual_default
    limits = env._sm_residual_limits
    rc = env._sm_residual_controller.reference_controller
    ht_idx_t = torch.tensor(ht_ids, device=device)
    cf_idx_t = torch.tensor(cf_ids, device=device)

    t0 = time.perf_counter()
    with torch.inference_mode():
        env._sm_residual_controller.reset()
        env._episode_has_stepped.zero_()
        env.episode_index.fill_(-1)
        loco.reset()
        obs, _ = wrapper.reset()
        pub = obs["policy"].clone()

        target_xy = anchor_xy + loco.bridge_ref_pos[-1, :2][None, :]
        target_yaw = torch.zeros(lanes, device=device)
        loco.subphase.fill_(1)
        loco.bridge_anchor_xy.copy_(anchor_xy)
        loco.bridge_idx.zero_()
        loco.bridge_last_act.zero_()
        shadow_walk_raw = torch.zeros((lanes, 12), device=device)

        max_z = torch.zeros(lanes, device=device)
        max_rkt = torch.zeros(lanes, device=device)
        peak_ht = torch.zeros(lanes, device=device)
        peak_cf = torch.zeros(lanes, device=device)
        rel_rec_ever = torch.zeros(lanes, dtype=torch.bool, device=device)
        str_rec_ever = torch.zeros(lanes, dtype=torch.bool, device=device)

        for tick in range(T_BRIDGE + T_JUMP):
            if tick < T_BRIDGE:
                if (tick % 2) == 0:
                    sh_obs = pub.clone()
                    t_sh = torch.full((lanes,), tick * 0.01, device=device)
                    sh_obs[:, 775] = t_sh
                    forward, up = sh_obs[:, 763:766], -sh_obs[:, 6:9]
                    sh_obs[:, 760:763] -= (1.10 - rc.parameters[:, 1:2]) * forward + 1.50 * up
                    wp = rc.teacher.walk_seed[None].repeat(lanes, 1)
                    wp[:, 0] = rc.parameters[:, 0]; wp[:, 7] *= rc.parameters[:, 17]
                    if rc.parameters.shape[1] >= 22:
                        wp[:, 3] += rc.parameters[:, 20]; wp[:, 5] += rc.parameters[:, 21]
                    speed, kp_w, kd_w = wp[:, :3].unbind(1)
                    delay = wp[:, 14] if wp.shape[1] == 15 else wp[:, 10]
                    ramp = ((t_sh - delay) / 0.35).clamp(0.0, 1.0)
                    cmds = torch.zeros((lanes, 3), device=device, dtype=pub.dtype)
                    cmds[:, 0] = (speed * torch.tanh(kp_w * sh_obs[:, 760] - kd_w * sh_obs[:, 0])).clamp(-0.4, 1.0) * ramp
                    cmds[:, 1] = (1.5 * sh_obs[:, 761] - 0.3 * sh_obs[:, 1]).clamp(-0.3, 0.3) * ramp
                    h_args = walk_heading_arguments(sh_obs, rc.teacher.walk_heading_gain)
                    if h_args.get("heading_error") is not None:
                        cmds[:, 2] = (h_args["heading_kp"] * h_args["heading_error"]).clamp(-0.6, 0.6) * ramp
                    src = torch.cat((sh_obs[:, :9], cmds, sh_obs[:, 9:21], sh_obs[:, 27:39], shadow_walk_raw), dim=1)
                    shadow_walk_raw = rc.teacher.walk.actor(src)

                rl = env.robot.data.root_link_pos_w - env.scene.env_origins
                ry = yaw_from_quat_wxyz(env.robot.data.root_link_quat_w)
                act, _ = loco.act(
                    public_obs=pub, root_xy=rl[:, :2], root_yaw=ry,
                    target_xy=target_xy, target_yaw=target_yaw,
                    default_joint_pos=default_q, joint_limits=limits,
                    active_mask=torch.ones(lanes, dtype=torch.bool, device=device),
                )
                obs, _, _, _ = wrapper.step(act)
                pub = obs["policy"].clone()
            else:
                if tick == T_BRIDGE:
                    rc.teacher.walk.last_raw.copy_(shadow_walk_raw)
                    if isinstance(rc.teacher.walk.tick, int):
                        rc.teacher.walk.tick = T_BRIDGE
                    else:
                        rc.teacher.walk.tick.fill_(T_BRIDGE)
                    env.observed_airborne[:] = False
                    env.observed_airborne_seen[:] = False
                    env._observed_air_time[:] = 0.0
                    print(f"[HANDOFF @ t=2.00s] bridge_bg={int(env.body_ground_seen.sum())}/{lanes}", flush=True)

                j_clock = torch.full((lanes,), tick * 0.01, device=device)
                j_obs = pub.clone(); j_obs[:, 775] = j_clock
                rg = recovery_gate(env.rally, j_obs, mode=rec_mode).reshape(-1, 1)
                res = actor._gated_distribution(j_obs, rg, release_time=env.rally.release_time).loc.clamp(-1.0, 1.0)
                act = env._sm_residual_controller.apply_residual({"policy": j_obs}, res, default_q, limits).detach()

                ev_t = torch.where(rc.planned, rc.event_time, torch.full((lanes,), 2.75, device=device))
                local = (j_clock - rc.parameters[:, 2] - rc.teacher.leg_event_time_gain * (ev_t - 2.75)) * rc.parameters[:, 4]
                in_push = (local >= 1.02) & (local <= 1.24)
                kp_l = torch.where(in_push, pkp_vec, torch.full((lanes,), 25.0, device=device))
                kd_l = torch.where(in_push, pkd_vec, torch.full((lanes,), 0.50, device=device))
                update_leg_pd_gains(env, act_state, kp_l, kd_l)

                obs, _, _, _ = wrapper.step(act)
                pub = obs["policy"].clone()
                d = env.robot.data
                max_z = torch.maximum(max_z, d.root_link_pos_w[:, 2])
                max_rkt = torch.maximum(max_rkt, d.body_link_pos_w[:, env.racket_body_id, 2])
                peak_ht = torch.maximum(peak_ht, d.applied_torque[:, ht_idx_t].abs().amax(dim=1))
                peak_cf = torch.maximum(peak_cf, d.applied_torque[:, cf_idx_t].abs().amax(dim=1))
                rel_rec_ever |= env.rally_recovery_success
                if env.contact_recovery is not None:
                    str_rec_ever |= env.contact_recovery.success(env) & (~env.body_ground_seen) & (d.root_pos_w[:, 2] >= 0.12)

        r = env.rally
        print(f"\n=== STEP 7A-V2 EXACT OFFICIAL SCORING: 23.5 Nm vs UNLOCKED 45.4 Nm (vel=30.1, 32 unseen: 16PA+16PB) in {time.perf_counter()-t0:.1f}s ===", flush=True)
        for ai, a in enumerate(arms):
            sl = slice(ai * n_s, (ai + 1) * n_s)
            qstr = r.legal_initial_contact[sl] & r.string_hit[sl] & r.airborne_string_hit[sl]
            rel_c5 = r.complete5(rel_rec_ever, 4.5)[sl] & r.crossed_net[sl]
            str_c5 = r.complete5(str_rec_ever, 5.0)[sl] & r.crossed_net[sl] & (r.outgoing_velocity[sl, 2] < 0.0)
            b_rel = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 4.5)[sl] & r.crossed_net[sl]
            b_str = r.complete5(torch.ones(lanes, dtype=torch.bool, device=device), 5.0)[sl] & r.crossed_net[sl] & (r.outgoing_velocity[sl, 2] < 0.0)
            lx = r.landing_point[sl, 0]; ly = r.landing_point[sl, 1]
            loob = int((qstr & torch.isfinite(lx) & (lx > 4.0)).sum())
            woob = int((qstr & torch.isfinite(ly) & (ly.abs() > 1.0)).sum())
            bnet = int((qstr & r.shuttle_net_contact[sl]).sum())
            med_lx = float(lx[qstr & torch.isfinite(lx)].median()) if (qstr & torch.isfinite(lx)).any() else float("nan")
            med_ly = float(ly[qstr & torch.isfinite(ly)].median()) if (qstr & torch.isfinite(ly)).any() else float("nan")
            print(
                f"  {a['name']:22s} | qstr={int(qstr.sum()):2d}/32 b_rel={int(b_rel.sum()):2d} b_str={int(b_str.sum()):2d} rec={int(rel_rec_ever[sl].sum()):2d}/32 "
                f"| REL_c5={int(rel_c5.sum()):2d}/32 ({100*float(rel_c5.sum())/32:5.1f}%) [clean={int(rel_c5[:8].sum())}/8 pert={int(rel_c5[8:].sum())}/24] "
                f"| STR_c5={int(str_c5.sum()):2d}/32 ({100*float(str_c5.sum())/32:5.1f}%) "
                f"| loob={loob:2d} woob={woob:2d} bnet={bnet:2d} bg={int(env.body_ground_seen[sl].sum()):2d} rnet={int(r.robot_net_fault[sl].sum())} "
                f"| land=({med_lx:.2f},{med_ly:+.2f}) z={float(max_z[sl].median()):.3f}m rkt={float(max_rkt[sl].median()):.3f}m tau={float(peak_ht[sl].max()):.1f}/{float(peak_cf[sl].max()):.1f}Nm",
                flush=True,
            )
    os._exit(0)


if __name__ == "__main__":
    main()
