#!/usr/bin/env python3
"""Fast 4-Way Vectorized 512-Lane Exact 16 kHz Aim Sweep for Real Feathered Shuttlecock Ground-Hit.

Tests 4 (aim_x, z_sweet) targets SIMULTANEOUSLY on all 128 val128 serves (4 x 128 = 512 lanes)
in ONE single 16 kHz PhysX pass! Zero leakage onto held-out FIXED128!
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
import traceback

import numpy as np
import torch

signal.signal(signal.SIGPIPE, signal.SIG_IGN)

REAL_ROOT = Path("/home/autodrive/LZQW/REAL_SHUTTLE")
EXPERIMENTS_DIR = Path("/home/autodrive/LZQW/experiments")
EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
E2_DIR = EXPERIMENTS_DIR / "E2_clean_move_highjump_c5"
MOVE_ROOT = EXPERIMENTS_DIR / "move_to_takeoff_jumpspike"
for _p in (str(REAL_ROOT), str(EXPERIMENTS_DIR), str(EXP1_DIR), str(E2_DIR), str(MOVE_ROOT), str(REC_ROOT / "scripts"), str(REC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
ETH_CKPT = EXPERIMENTS_DIR / "eth_normal_hit/runs/champion_physx_v2/champion_physx_v2.pt"
NET_X_M = 1.50


def main() -> None:
    from isaaclab.app import AppLauncher
    from real_shuttle_trajectories import REAL_SHUTTLE_AERO_LENGTH_M, convert_cases_to_real_highclear_batch

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=ETH_CKPT)
    ap.add_argument("--val-spec", type=Path, default=Path("/home/autodrive/LZQW/experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json"))
    ap.add_argument("--aero-length-m", type=float, default=REAL_SHUTTLE_AERO_LENGTH_M)
    ap.add_argument("--dt-clear", type=float, default=1.05)
    ap.add_argument("--aims", type=str, default="4.20,4.80,5.50,6.20")
    ap.add_argument("--z-sweet", type=float, default=1.18)
    ap.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    aim_list = [float(x) for x in args.aims.split(",")]
    assert len(aim_list) == 4
    drag_k = 1.0 / float(args.aero_length_m)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    _ = AppLauncher(args).app

    from clean_highjump_controller import Go2BMS69SoCGuard
    from eth_normal_hit.config import resolve_robot_usd_path
    from eth_normal_hit.deployment_adapter import MocapNormalHitCommandPlanner
    from eth_normal_hit.eval_eth_normal_hit import load_actor_from_checkpoint
    from eth_normal_hit.models import ACT_DIM
    from eth_normal_hit.shuttle_perception import quat_inverse_rotate, quat_rotate
    from quadsmash.tasks.stand.full_racket_env_v4 import FullRacketEnvV4, full_racket_cfg

    device = torch.device("cuda:0")
    val256_all = json.loads(args.val_spec.read_text())["cases"]
    f128 = [c for c in val256_all if c["panel"] == "A"][:64] + [c for c in val256_all if c["panel"] == "B"][:64]
    hc128 = convert_cases_to_real_highclear_batch(f128, dt_clear_s=float(args.dt_clear), drag_k=drag_k)

    actor, cfg, _ = load_actor_from_checkpoint(args.ckpt, str(device), use_ema=False)
    cfg.targets.target_z_range_m = (0.78, 1.30)
    cfg.targets.shuttle_physics_mode = "eth_real"
    cfg.targets.eth_aero_length_range_m = (float(args.aero_length_m), float(args.aero_length_m))
    robot_usd = resolve_robot_usd_path(cfg)

    lanes = 512
    fr_cfg = full_racket_cfg(num_envs=lanes, physics_dt=6.25e-5)
    fr_cfg.robot.spawn.usd_path = str(robot_usd)
    if cfg.robot.use_badminton_ready_arm_default:
        for i, qv in enumerate(cfg.robot.badminton_ready_arm_rad):
            fr_cfg.robot.init_state.joint_pos[f"joint{i + 1}"] = float(qv)
    fr_cfg.sim.device = str(device)
    fr_cfg.episode_length_s = 4.80
    fr_cfg.seed = 882072
    fr_cfg.drag_k_per_m = float(drag_k)

    env = FullRacketEnvV4(fr_cfg, cases=hc128 * 4)
    env.court_config["rally_preparation_seconds"] = 0.0

    jids = list(env.joint_ids)
    all_ids = torch.arange(lanes, dtype=torch.long, device=device)
    eff = env.robot.data.joint_effort_limits.clone()
    vel = env.robot.data.joint_vel_limits.clone()
    kp = env.robot.data.joint_stiffness.clone()
    kd = env.robot.data.joint_damping.clone()
    eff[:, jids[:8]] = cfg.robot.go2_hip_thigh_effort_nm
    eff[:, jids[8:12]] = cfg.robot.go2_calf_effort_nm
    vel[:, jids[:8]] = cfg.robot.go2_hip_thigh_vel_rad_s
    vel[:, jids[8:12]] = cfg.robot.go2_calf_vel_rad_s
    kp[:, jids[:12]] = cfg.robot.go2_kp
    kd[:, jids[:12]] = cfg.robot.go2_kd
    if cfg.robot.piper_real_caps:
        eff[:, jids[12:]] = torch.tensor(cfg.robot.piper_effort_nm, device=device)[None, :]
        vel[:, jids[12:]] = torch.tensor(cfg.robot.piper_vel_rad_s, device=device)[None, :]
    kp[:, jids[12:]] = cfg.robot.piper_kp
    kd[:, jids[12:]] = cfg.robot.piper_kd
    bms_guard = Go2BMS69SoCGuard(lanes, jids[:12], device, dt_s=0.01)

    t0 = time.perf_counter()
    with torch.inference_mode():
        env.robot.write_joint_effort_limit_to_sim(eff, env_ids=all_ids)
        env.robot.write_joint_velocity_limit_to_sim(vel, env_ids=all_ids)
        env.robot.write_joint_stiffness_to_sim(kp, env_ids=all_ids)
        env.robot.write_joint_damping_to_sim(kd, env_ids=all_ids)
        for act_name in ("legs", "arm"):
            act_obj = env.robot.actuators.get(act_name)
            if act_obj is None: continue
            for attr, src_t in (("effort_limit_sim", eff), ("effort_limit", eff), ("velocity_limit_sim", vel), ("velocity_limit", vel), ("stiffness", kp), ("damping", kd)):
                buf = getattr(act_obj, attr, None)
                if buf is not None: buf.copy_(src_t[:, act_obj.joint_indices])

        _, foot_names_ordered = env.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
        sensor_names = list(env.feet_contact.body_names)
        sensor_foot_perm = torch.tensor([sensor_names.index(nm) for nm in foot_names_ordered], dtype=torch.long, device=device)
        default_q18 = env.robot.data.default_joint_pos[0, env.joint_ids].clone()
        limits18 = env.robot.data.joint_pos_limits[0, env.joint_ids].clone()
        x_axis = torch.tensor([1.0, 0.0, 0.0], device=device).expand(lanes, -1)
        scales18 = torch.cat((torch.full((12,), cfg.robot.leg_action_scale_rad, device=device), torch.full((6,), cfg.robot.arm_action_scale_rad, device=device)))

        planner = MocapNormalHitCommandPlanner(lanes, cfg, target_height_z_m=float(args.z_sweet), aim_opponent_xy_m=(4.5, 0.0), device=device)
        aim_t = torch.zeros((lanes, 2), device=device)
        for ci_idx, ax in enumerate(aim_list):
            aim_t[ci_idx * 128 : (ci_idx + 1) * 128, 0] = ax
        planner.set_tactical_goal(goal_id=1, external_target_landing_xy=aim_t)

        env.reset()
        bms_guard.reset(); planner.reset()
        planner.set_tactical_goal(goal_id=1, external_target_landing_xy=aim_t)
        root = env.robot.data.default_root_state.clone()
        root[:, :3] += env.scene.env_origins
        root[:, 0] = env.scene.env_origins[:, 0] + 0.526
        root[:, 1] = env.scene.env_origins[:, 1] + 0.010
        env.robot.write_root_state_to_sim(root, env_ids=all_ids)
        env.sim.forward()
        planner.set_ready_pos_xy(np.tile(np.array([[0.526, 0.010]], dtype=np.float32), (lanes, 1)))

        prev_act18 = torch.zeros((lanes, ACT_DIM), device=device)
        for step in range(410):
            now_s = env.episode_length_buf.float() * env.step_dt
            d = env.robot.data
            base_pos_c = d.root_pos_w - env.scene.env_origins
            base_q = d.root_link_quat_w
            omega_w = d.root_com_ang_vel_w
            base_vel_w = d.root_com_lin_vel_w - torch.linalg.cross(omega_w, quat_rotate(base_q, d.body_com_pos_b[:, 0]))
            v_b = quat_inverse_rotate(base_q, base_vel_w)
            w_b = quat_inverse_rotate(base_q, omega_w)
            fwd_w = quat_rotate(base_q, x_axis)
            h_xy = fwd_w[:, :2] / fwd_w[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
            ee_pos_c = d.body_link_pos_w[:, env.racket_body_id] - env.scene.env_origins
            ee_q = d.body_link_quat_w[:, env.racket_body_id]
            ee_n_c = quat_rotate(ee_q, x_axis)
            ee_v_c = d.body_link_lin_vel_w[:, env.racket_body_id]
            rkt_p_b = quat_inverse_rotate(base_q, ee_pos_c - base_pos_c)
            rkt_n_b = quat_inverse_rotate(base_q, ee_n_c)
            rkt_v_b = quat_inverse_rotate(base_q, ee_v_c)
            foot_c = (env.feet_contact.data.net_forces_w.norm(dim=-1)[:, sensor_foot_perm] > 1.0).float()
            ball_pos_c = env.shuttle.data.root_pos_w - env.scene.env_origins
            ball_vis = env.ball_observation_enabled & (~env.rally.had_contact)
            plan = planner.step(dt_s=0.01, now_s=now_s, ball_pos_court=ball_pos_c, ball_present=ball_vis, ball_vel_court=None, base_pos_court=base_pos_c, base_vel_xy=base_vel_w[:, :2], add_noise=False)
            m_pres_f = plan["mocap_present"].float().unsqueeze(-1)
            ball_p_b = quat_inverse_rotate(base_q, plan["mocap_pos_court"] - base_pos_c) * m_pres_f
            ball_v_b = quat_inverse_rotate(base_q, plan["mocap_vel_court"]) * m_pres_f
            vis_f = plan["has_cmd"].float().unsqueeze(-1)
            rel_p = quat_inverse_rotate(base_q, plan["cmd_pos_court"] - ee_pos_c) * vis_f
            cmd_n = quat_inverse_rotate(base_q, plan["cmd_normal_court"]) * vis_f
            cmd_v = quat_inverse_rotate(base_q, plan["cmd_vel_court"]) * vis_f
            t_rem = plan["time_to_hit_s"].clamp(-0.6, 2.5).unsqueeze(-1) * vis_f
            actor_obs = torch.cat((
                v_b, w_b, d.projected_gravity_b, h_xy, base_pos_c[:, :2],
                d.joint_pos[:, env.joint_ids] - default_q18.unsqueeze(0), d.joint_vel[:, env.joint_ids],
                prev_act18, foot_c, rkt_p_b, rkt_n_b, rkt_v_b, ball_p_b, ball_v_b, m_pres_f,
                (ball_p_b - rkt_p_b) * m_pres_f, (ball_v_b - rkt_v_b) * m_pres_f, rel_p, cmd_n, cmd_v, t_rem, vis_f,
            ), dim=-1)
            raw = actor.mean_action(actor_obs).clamp(-cfg.robot.action_clip, cfg.robot.action_clip)
            prev_act18.copy_(raw)
            q_tgt = (default_q18.unsqueeze(0) + scales18.unsqueeze(0) * raw).clamp(limits18[:, 0], limits18[:, 1])
            norm_act = 2.0 * (q_tgt - limits18[:, 0]) / (limits18[:, 1] - limits18[:, 0]).clamp_min(1e-6) - 1.0
            env.step(norm_act.clamp(-1.0, 1.0))
            bms_guard.update(env.robot.data.applied_torque, active_mask=env.rally.in_play)
            if step >= 220 and bool((env.launch_done & (~env.rally.in_play)).all()):
                break

        cursor = len(env.rally_records)
        env._inside_step = True
        try:
            env.reset_time_outs[:] = True; env._reset_idx(all_ids)
        finally:
            env._inside_step = False
        recs = {int(r["env_id"]): r for r in env.rally_records[cursor:]}

    wall = time.perf_counter() - t0
    out_summ = []
    print(f"\n=== 4-WAY REAL-SHUTTLE GROUND-HIT AIM SWEEP DONE (wall={wall:.1f}s) ===", flush=True)
    for ci_idx, ax in enumerate(aim_list):
        s0, s1 = ci_idx * 128, (ci_idx + 1) * 128
        hr = lrs = dsr = sn = bg = rn = 0
        zs, ths, vs, ds, topps = [], [], [], [], []
        for i in range(s0, s1):
            r = recs[i]
            cp = r.get("contact_point_m") or [float("nan")] * 3
            vo = r.get("outgoing_velocity_mps") or [float("nan")] * 3
            land = r.get("first_landing_m") or [float("nan")] * 2
            xt = float(r.get("crossing_time_s", float("nan")))
            lt = float(r.get("first_landing_time_s", float("nan")))
            cp_ok = all(math.isfinite(float(x)) for x in cp)
            vel_ok = all(math.isfinite(float(x)) for x in vo) and bool(r.get("released", False))
            land_ok = all(math.isfinite(float(x)) for x in land)
            vh = bool(r.get("legal_initial_contact", False) and r.get("string_hit", False) and cp_ok and float(cp[0]) < NET_X_M)
            b_bg = bool(r.get("jump", {}).get("body_landing", False))
            b_rn = bool(r.get("robot_net_fault", False))
            b_bn = bool(r.get("shuttle_net_contact", False))
            in_sc = land_ok and (NET_X_M <= float(land[0]) <= 8.20) and (abs(float(land[1])) <= 2.59)
            ok_lrs = bool(vh and r.get("crossed_net", False) and (not b_bn) and (not b_rn) and (not b_bg) and in_sc)
            hr += int(vh); lrs += int(ok_lrs); sn += int(vh and b_bn); bg += int(b_bg); rn += int(b_rn)
            if vh: zs.append(float(cp[2]))
            if vh and vel_ok:
                vs.append(math.sqrt(sum(float(x) ** 2 for x in vo)))
                th = math.degrees(math.atan2(float(vo[2]), math.hypot(float(vo[0]), float(vo[1]))))
                ths.append(th)
                if ok_lrs and th < 0.0: dsr += 1
            if ok_lrs:
                ds.append(float(land[0]) - NET_X_M)
                if math.isfinite(lt) and math.isfinite(xt) and lt >= xt: topps.append(lt - xt)
        row = dict(
            aim_x=ax, z_sweet=float(args.z_sweet), HR_pct=round(100*hr/128, 2), LRS_pct=round(100*lrs/128, 2),
            DSR_pct=round(100*dsr/128, 2), sn=sn, bg=bg, rn=rn,
            z_hit=round(float(np.mean(zs)), 3) if zs else None,
            th_deg=round(float(np.mean(ths)), 2) if ths else None,
            v_out=round(float(np.mean(vs)), 2) if vs else None,
            d_land=round(float(np.mean(ds)), 2) if ds else None,
            T_opp=round(float(np.mean(topps)), 3) if topps else None,
        )
        out_summ.append(row)
        print(
            f"  [aim_x={ax:.2f}m] HR={row['HR_pct']:5.2f}% LRS={row['LRS_pct']:5.2f}% DSR={row['DSR_pct']:4.2f}% | "
            f"sn={sn:2d} bg={bg} rn={rn} | z={row['z_hit']}m th={row['th_deg']}deg v={row['v_out']} d={row['d_land']}m Topp={row['T_opp']}s",
            flush=True,
        )
    (args.output / "gh_sweep_summary.json").write_text(json.dumps({"wall_s": round(wall, 1), "results": out_summ}, indent=2) + "\n")
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
