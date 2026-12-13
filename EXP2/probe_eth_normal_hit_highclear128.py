#!/usr/bin/env python3
"""Quick 16 kHz diagnostic probe of eth_normal_hit (champion_physx_v2.pt) on identical
held-out Zone-HighClear128 serves (d=0 + Zone A/B) to verify:
  1. RK4 downstream interception inside z* in [0.78, 1.30] m
  2. Exact LRS, HR, z_hit, t_int, theta_out, v_out, d_land, T_opp, DSR, falls, BMS
  3. Sensitivity to tactical aim (deep_center vs mid_court 3.80 m vs front_drop)
"""
from __future__ import annotations

import json
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np

EXP1_DIR = Path("/home/autodrive/LZQW/EXP.1")
EXP2_DIR = Path("/home/autodrive/LZQW/EXP2")
EXPERIMENTS_DIR = Path("/home/autodrive/LZQW/experiments")
REC_ROOT = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
E2_DIR = EXPERIMENTS_DIR / "E2_clean_move_highjump_c5"
MOVE_ROOT = EXPERIMENTS_DIR / "move_to_takeoff_jumpspike"
for _p in (str(EXPERIMENTS_DIR), str(EXP1_DIR), str(E2_DIR), str(MOVE_ROOT), str(REC_ROOT / "scripts"), str(REC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
signal.signal(signal.SIGPIPE, signal.SIG_IGN)

ETH_CKPT = EXPERIMENTS_DIR / "eth_normal_hit/runs/champion_physx_v2/champion_physx_v2.pt"
JS_CKPT = E2_DIR / "final_2147kg_calibrated_champion/step31v_downaim_4regime_champion.pt"


def main() -> None:
    import argparse
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser()
    ap.add_argument("--aim-x", type=float, default=5.30)
    ap.add_argument("--aim-y", type=float, default=0.00)
    ap.add_argument("--goal-id", type=int, default=1)
    ap.add_argument("--z-min", type=float, default=0.78)
    ap.add_argument("--z-max", type=float, default=1.30)
    ap.add_argument("--z-sweet", type=float, default=1.05)
    ap.add_argument("--use-ema", action="store_true")
    ap.add_argument("--ckpt", type=Path, default=ETH_CKPT)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    _ = AppLauncher(args).app

    import torch
    from champion_registry import DEFAULT_G07_EXECUTION_ROOT
    from clean_highjump_controller import Go2BMS69SoCGuard
    from highclear_trajectories import convert_cases_to_highclear_batch
    from quadsmash.rl.supermimic_task_contract import resolve_task_contract
    from eth_normal_hit.config import resolve_robot_usd_path
    from eth_normal_hit.deployment_adapter import MocapNormalHitCommandPlanner
    from eth_normal_hit.eval_eth_normal_hit import load_actor_from_checkpoint
    from eth_normal_hit.models import ACT_DIM
    from eth_normal_hit.shuttle_perception import quat_inverse_rotate, quat_rotate

    device = torch.device("cuda:0")
    exec_root = DEFAULT_G07_EXECUTION_ROOT.resolve()
    os.environ["QUADSMASH_G07_EXECUTION_ROOT"] = str(exec_root)

    # Load EXACT held-out HighClear128 serves (identical to Exp. 1 v3!)
    js_ck = torch.load(JS_CKPT, map_location="cpu", weights_only=False)
    src_p = Path(js_ck["metadata"]["init_policy_checkpoint"]["path"])
    src = torch.load(src_p, map_location="cpu", weights_only=False)
    _, _, cases_raw, _ = resolve_task_contract(src, src_p, execution_root=exec_root, root=exec_root)
    hc128 = convert_cases_to_highclear_batch(cases_raw, dt_clear_s=1.05, handoff_slice_rem_s=None, flight_time_mode="add_dt")

    # Load exact Zone A + Zone B spawns from Exp. 1 v3 M_ours_sim (first 128 = Zone A, next 128 = Zone B)
    v3_eps = json.loads((EXP1_DIR / "results_sim_highclear_v3/M_ours_sim/episodes.json").read_text())["episodes"]
    za_eps = [e for e in v3_eps if e["zone_key"] == "zone_a_micro"]
    zb_eps = [e for e in v3_eps if e["zone_key"] == "zone_b_approach"]
    trials = za_eps + zb_eps  # 256 trials (128 Zone A + 128 Zone B)
    num_envs = len(trials)
    case_by_idx = {i: c for i, c in enumerate(hc128)}
    env_cases = [case_by_idx[int(t["case_idx"])] for t in trials]

    # Load ETH Normal-Hit Champion
    actor, cfg, _ = load_actor_from_checkpoint(args.ckpt, str(device), use_ema=args.use_ema)
    cfg.targets.target_z_range_m = (float(args.z_min), float(args.z_max))
    robot_usd = resolve_robot_usd_path(cfg)

    from quadsmash.tasks.stand.full_racket_env_v4 import FullRacketEnvV4, full_racket_cfg

    fr_cfg = full_racket_cfg(num_envs=num_envs, physics_dt=6.25e-5)
    fr_cfg.robot.spawn.usd_path = str(robot_usd)
    if cfg.robot.use_badminton_ready_arm_default:
        for i, qv in enumerate(cfg.robot.badminton_ready_arm_rad):
            fr_cfg.robot.init_state.joint_pos[f"joint{i + 1}"] = float(qv)
    fr_cfg.sim.device = str(device)
    fr_cfg.episode_length_s = 5.50
    fr_cfg.seed = 882072
    env = FullRacketEnvV4(fr_cfg, cases=env_cases)
    env.court_config["rally_preparation_seconds"] = 0.0  # t = 0 simultaneous launch!

    jids = list(env.joint_ids)
    all_ids = torch.arange(num_envs, dtype=torch.long, device=device)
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

    leg_ids = jids[:12]
    bms_guard = Go2BMS69SoCGuard(num_envs, leg_ids, device, dt_s=0.01)

    with torch.inference_mode():
        env.robot.write_joint_effort_limit_to_sim(eff, env_ids=all_ids)
        env.robot.write_joint_velocity_limit_to_sim(vel, env_ids=all_ids)
        env.robot.write_joint_stiffness_to_sim(kp, env_ids=all_ids)
        env.robot.write_joint_damping_to_sim(kd, env_ids=all_ids)
        for act_name in ("legs", "arm"):
            act_obj = env.robot.actuators.get(act_name)
            if act_obj is None:
                continue
            for attr, src_t in (
                ("effort_limit_sim", eff), ("effort_limit", eff),
                ("velocity_limit_sim", vel), ("velocity_limit", vel),
                ("stiffness", kp), ("damping", kd),
            ):
                buf = getattr(act_obj, attr, None)
                if buf is not None:
                    buf.copy_(src_t[:, act_obj.joint_indices])

        _, foot_names_ordered = env.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
        sensor_names = list(env.feet_contact.body_names)
        sensor_foot_perm = torch.tensor([sensor_names.index(nm) for nm in foot_names_ordered], dtype=torch.long, device=device)

        env.reset()
        bms_guard.reset()
        root = env.robot.data.default_root_state.clone()
        root[:, :3] += env.scene.env_origins
        for i, tr in enumerate(trials):
            root[i, 0] = env.scene.env_origins[i, 0] + float(tr["start_xy_m"][0])
            root[i, 1] = env.scene.env_origins[i, 1] + float(tr["start_xy_m"][1])
        env.robot.write_root_state_to_sim(root, env_ids=all_ids)
        env.sim.forward()

        planner = MocapNormalHitCommandPlanner(
            num_envs, cfg,
            target_height_z_m=float(args.z_sweet),
            aim_opponent_xy_m=(float(args.aim_x), float(args.aim_y)),
            device=device,
        )
        planner.set_tactical_goal(goal_id=int(args.goal_id), external_target_landing_xy=(float(args.aim_x), float(args.aim_y)))
        planner.set_ready_pos_xy(np.array([tr["anchor_xy_m"] for tr in trials], dtype=np.float32))

        default_q18 = env.robot.data.default_joint_pos[0, env.joint_ids].clone()
        limits18 = env.robot.data.joint_pos_limits[0, env.joint_ids].clone()
        prev_act18 = torch.zeros((num_envs, ACT_DIM), device=device)
        x_axis = torch.tensor([1.0, 0.0, 0.0], device=device).expand(num_envs, -1)
        scales18 = torch.cat((
            torch.full((12,), cfg.robot.leg_action_scale_rad, device=device),
            torch.full((6,), cfg.robot.arm_action_scale_rad, device=device),
        ))

        cursor = len(env.rally_records)
        first_rec: dict[int, dict] = {}
        ep0_active = torch.ones(num_envs, dtype=torch.bool, device=device)

        t0 = time.perf_counter()
        for step in range(440):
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
            ball_vis = env.ball_observation_enabled & (~env.rally.had_contact) & ep0_active
            plan = planner.step(
                dt_s=0.01, now_s=now_s, ball_pos_court=ball_pos_c, ball_present=ball_vis,
                ball_vel_court=None, base_pos_court=base_pos_c, base_vel_xy=base_vel_w[:, :2], add_noise=False,
            )

            m_pres_f = plan["mocap_present"].float().unsqueeze(-1)
            mp_c = plan["mocap_pos_court"]
            mv_c = plan["mocap_vel_court"]
            ball_p_b = quat_inverse_rotate(base_q, mp_c - base_pos_c) * m_pres_f
            ball_v_b = quat_inverse_rotate(base_q, mv_c) * m_pres_f
            rel_bp = (ball_p_b - rkt_p_b) * m_pres_f
            rel_bv = (ball_v_b - rkt_v_b) * m_pres_f

            vis_f = plan["has_cmd"].float().unsqueeze(-1)
            rel_p = quat_inverse_rotate(base_q, plan["cmd_pos_court"] - ee_pos_c) * vis_f
            cmd_n = quat_inverse_rotate(base_q, plan["cmd_normal_court"]) * vis_f
            cmd_v = quat_inverse_rotate(base_q, plan["cmd_vel_court"]) * vis_f
            t_rem = plan["time_to_hit_s"].clamp(-0.6, 2.5).unsqueeze(-1) * vis_f

            actor_obs = torch.cat((
                v_b, w_b, d.projected_gravity_b, h_xy, base_pos_c[:, :2],
                d.joint_pos[:, env.joint_ids] - default_q18.unsqueeze(0),
                d.joint_vel[:, env.joint_ids], prev_act18, foot_c,
                rkt_p_b, rkt_n_b, rkt_v_b, ball_p_b, ball_v_b, m_pres_f,
                rel_bp, rel_bv, rel_p, cmd_n, cmd_v, t_rem, vis_f,
            ), dim=-1)
            raw = actor.mean_action(actor_obs).clamp(-cfg.robot.action_clip, cfg.robot.action_clip)
            prev_act18.copy_(raw)
            q_tgt = (default_q18.unsqueeze(0) + scales18.unsqueeze(0) * raw).clamp(limits18[:, 0], limits18[:, 1])
            norm_act = 2.0 * (q_tgt - limits18[:, 0]) / (limits18[:, 1] - limits18[:, 0]).clamp_min(1e-6) - 1.0
            env.step(norm_act.clamp(-1.0, 1.0))
            bms_guard.update(env.robot.data.applied_torque, active_mask=ep0_active)

            for rec in env.rally_records[cursor:]:
                ln = int(rec["env_id"])
                if ln not in first_rec:
                    first_rec[ln] = rec
                    ep0_active[ln] = False
            cursor = len(env.rally_records)

            if (step + 1) % 100 == 0:
                print(f"[PROBE] step={step+1:3d}/440 wall={time.perf_counter()-t0:.1f}s finished={len(first_rec)}/{num_envs} has_cmd={int(plan['has_cmd'].sum())}", flush=True)
            if len(first_rec) == num_envs:
                break

        # Flush any unfinished
        rem = [i for i in range(num_envs) if i not in first_rec]
        if rem:
            rids = torch.tensor(rem, dtype=torch.long, device=device)
            env._inside_step = True
            try:
                env.reset_time_outs[rids] = True
                env._reset_idx(rids)
            finally:
                env._inside_step = False
            for rec in env.rally_records[cursor:]:
                ln = int(rec["env_id"])
                if ln not in first_rec:
                    first_rec[ln] = rec

        print(f"\n=== ETH NORMAL-HIT PROBE ON HighClear128 (Zone A + Zone B, N={num_envs}, wall={time.perf_counter()-t0:.1f}s) ===")
        for label, idxs in [("Zone A [0,0.06)m", range(0, 128)), ("Zone B [0.06,0.34)m", range(128, 256)), ("A+B Combined", range(0, 256))]:
            n = len(idxs)
            hr = lrs = dsr = falls = bnet = rnet = bms_ok = 0
            zh, ti, th, vo, dl, topp = [], [], [], [], [], []
            for i in idxs:
                raw = first_rec[i]
                cp = raw.get("contact_point_m") or [float("nan")] * 3
                vel = raw.get("outgoing_velocity_mps") or [float("nan")] * 3
                land = raw.get("first_landing_m") or [float("nan")] * 2
                ct = float(raw.get("contact_time_s", float("nan")))
                xt = float(raw.get("crossing_time_s", float("nan")))
                lt = float(raw.get("first_landing_time_s", float("nan")))
                cp_ok = all(math.isfinite(float(x)) for x in cp)
                vel_ok = all(math.isfinite(float(x)) for x in vel) and bool(raw.get("released", False))
                land_ok = all(math.isfinite(float(x)) for x in land)
                bg = bool(raw.get("jump", {}).get("body_landing", False))
                rn = bool(raw.get("robot_net_fault", False))
                bn = bool(raw.get("shuttle_net_contact", False))
                vh = bool(raw.get("legal_initial_contact", False) and raw.get("string_hit", False) and cp_ok and float(cp[0]) < 1.50)
                in_c = land_ok and (1.50 <= float(land[0]) <= 8.20) and (abs(float(land[1])) <= 2.59)
                ok_lrs = bool(vh and raw.get("crossed_net", False) and (not bn) and (not rn) and (not bg) and in_c)
                pk = float(bms_guard.peak_sum12_nm[i].item())
                gt = float(bms_guard.max_gt230_s[i].item()) * 1000.0
                bok = (gt <= 40.0 + 1e-4) and (pk <= 288.1)
                hr += int(vh); lrs += int(ok_lrs); falls += int(bg); bnet += int(vh and bn); rnet += int(rn); bms_ok += int(bok)
                if vh and vel_ok:
                    vm = math.sqrt(sum(float(x)**2 for x in vel))
                    td = math.degrees(math.atan2(float(vel[2]), math.hypot(float(vel[0]), float(vel[1]))))
                    zh.append(float(cp[2]))
                    if math.isfinite(ct): ti.append(ct)
                    th.append(td); vo.append(vm)
                    if ok_lrs:
                        dsr += int(td < 0.0)
                        dl.append(float(land[0]) - 1.50)
                        if math.isfinite(lt) and math.isfinite(xt) and lt >= xt:
                            topp.append(lt - xt)
            def fm(a, nd=2): return f"{np.mean(a):.{nd}f}±{np.std(a):.{nd}f}" if a else "n/a"
            print(f"  {label:20s}: HR={100*hr/n:5.2f}% LRS={100*lrs/n:5.2f}% DSR={100*dsr/n:5.2f}% | "
                  f"z_hit={fm(zh,3)}m t_int={fm(ti,3)}s th={fm(th,1)}deg v_out={fm(vo,2)}m/s "
                  f"d_land={fm(dl,2)}m T_opp={fm(topp,3)}s | falls={falls} bnet={bnet} rnet={rnet} BMS={bms_ok}/{n}")
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
